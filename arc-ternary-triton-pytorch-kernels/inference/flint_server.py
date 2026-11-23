"""Flint-40B on the OpenCL runtime (flint_rt.py) as a small llama-server look-alike.

Endpoints (the llama-server subset most clients use): GET /health, POST /tokenize, POST /detokenize,
POST /completion (streamed SSE or one JSON), GET /v1/models, POST /v1/chat/completions (OpenAI style).
  python flint_server.py --gguf Ternary-Flint-40B-PQ2_0-Calibrated-11GB.gguf --tokenizer tokenizer.json
                         [--cache flint_cache] [--dev 0] [--port 8091] [--ctx 16384] [--think off|on|auto]
  python flint_server.py --fake --tokenizer tokenizer.json      # no GPU/model: protocol tests only

Prompts for /completion may be written in Flint's own format (<|system|>...<|user|>...<|assistant|>) or in ChatML
(<|im_start|>role\\n...<|im_end|>); ChatML is converted to Flint's format. When the prompt ends with the assistant
tag: --think off (default) appends an empty "<think></think>" (answer directly), --think on appends "<think>" (the
model reasons first), --think auto appends nothing. A request may override it with "think": "off"|"on"|"auto".
Sampling as llama.cpp: penalties over the last 64 tokens, top-k, top-p, temperature (0 = greedy).
Prefix cache: a new prompt that shares its start with the previous request reuses that part of the KV cache.
The sliding-window layers keep a 513-token ring buffer, so their state is saved every --ckpt tokens and restored.
"""
import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

EOS_IDS = (150001, 150003, 150005, 150018)       # <|end_of_text|>, <|user|>, <|observation|>, <|developer|>
REPEAT_LAST_N = 64
_CHATML = re.compile(r"<\|im_start\|>(system|user|assistant|developer|tool)\n(.*?)(?:<\|im_end\|>\n?|$)", re.S)
_FLINT_TAG = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>",
              "developer": "<|developer|>", "tool": "<|observation|>"}


def to_flint(prompt: str) -> str:
    """ChatML -> Flint's template; anything else is returned unchanged."""
    if "<|im_start|>" not in prompt:
        return prompt
    out, end = [], 0
    for m in _CHATML.finditer(prompt):
        out.append(prompt[end:m.start()])
        role, body = m.group(1), m.group(2)
        if role == "tool":
            body = f"<tool_response>{body}</tool_response>"
        out.append(_FLINT_TAG[role] + body)
        end = m.end()
    out.append(prompt[end:])
    return "".join(out)


# ----------------------------------------------------------------------------------------------- engines
class FlintEngine:
    """flint_rt.FlintRT plus a prefix cache. One request at a time (the server holds a lock).
    kv_ids: the tokens whose K/V are in the cache (positions 0..len-1); the sliding ring holds the state after the
    last of them. ckpt[p]: saved sliding rings from just before position p (all p are multiples of `every`)."""

    def __init__(self, rt=None, every=1024, win=None, flush_every=96):
        self.rt, self.every, self.flush_every = rt, every, flush_every
        if rt is not None:
            import flint_rt as F
            self.win = F.WIN
            self.ctx = rt.max_ctx
            self.sl = [d for d in rt.L if d["sliding"]]
            self.slot_bytes = self.sl[0]["kc"].size if self.sl else 0
            self.pool = []
        else:
            self.win = win
        self.kv_ids, self.ckpt = [], {}

    # --- low-level ops (overridden by the simulation in the tests) --------------------------------------
    def _snap(self, p):
        cl, rt = self.rt.cl, self.rt
        b = self.pool.pop() if self.pool else cl.Buffer(rt.ctx, cl.mem_flags.READ_WRITE,
                                                         2 * len(self.sl) * self.slot_bytes)
        off = 0
        for d in self.sl:
            for name in ("kc", "vc"):
                cl.enqueue_copy(rt.q, b, d[name], dst_offset=off, byte_count=self.slot_bytes)
                off += self.slot_bytes
        self.ckpt[p] = b

    def _restore(self, p):
        cl, rt = self.rt.cl, self.rt
        b, off = self.ckpt[p], 0
        for d in self.sl:
            for name in ("kc", "vc"):
                cl.enqueue_copy(rt.q, d[name], b, src_offset=off, byte_count=self.slot_bytes)
                off += self.slot_bytes

    def _drop(self, p):
        b = self.ckpt.pop(p)
        if self.rt is not None:
            self.pool.append(b)

    def _run_plan(self):
        cl, q = self.rt.cl, self.rt.q
        for i, (kern, g, l) in enumerate(self.rt.plan):
            cl.enqueue_nd_range_kernel(q, kern, g, l)
            if self.flush_every and (i + 1) % self.flush_every == 0:
                q.flush()                                 # start the GPU while the host queues the rest

    def _queue_prompt(self, ids, start):
        """process ids[start:] (positions start..len-1) on the GPU; the prompt tokens are fed by a kernel"""
        cl, rt = self.rt.cl, self.rt
        cl.enqueue_copy(rt.q, rt.prompt_buf, np.asarray(ids, np.int32))
        cl.enqueue_copy(rt.q, rt.pc, np.array([start + 1], np.int32))
        cl.enqueue_copy(rt.q, rt.tp, np.array([ids[start]], np.int32))
        cl.enqueue_copy(rt.q, rt.posb, np.array([start], np.int64))
        for p in range(start, len(ids)):
            self._maybe_snap(p)
            self._run_plan()
            if p < len(ids) - 1:
                cl.enqueue_nd_range_kernel(rt.q, rt.k_prompt, (1,), (1,))
            rt.q.flush()

    def _queue_one(self, tok, pos):
        cl, rt = self.rt.cl, self.rt
        cl.enqueue_copy(rt.q, rt.tp, np.array([tok], np.int32))
        cl.enqueue_copy(rt.q, rt.posb, np.array([pos], np.int64))
        self._maybe_snap(pos)
        self._run_plan()

    def _logits(self):
        rt = self.rt
        rt.cl.enqueue_copy(rt.q, rt.logits_h, rt.logits)    # blocking read
        return rt.logits_h.astype(np.float32)

    # --- cache logic ---------------------------------------------------------------------------------------
    def _maybe_snap(self, p):
        if self.every and p > 0 and p % self.every == 0 and p not in self.ckpt:
            self._snap(p)

    def resume_point(self, ids):
        """-> position to restart from: the longest reusable prefix (at least the last prompt token is run)"""
        n = 0
        lim = min(len(self.kv_ids), len(ids) - 1)
        while n < lim and self.kv_ids[n] == ids[n]:
            n += 1
        if n == len(self.kv_ids):                         # the new prompt extends everything in the cache
            return n
        return max([c for c in self.ckpt if c <= n], default=0)

    def prefill(self, ids):
        if len(ids) > self.ctx:
            raise ValueError(f"prompt is {len(ids)} tokens; this server holds {self.ctx}")
        r = self.resume_point(ids)
        if r < len(self.kv_ids):
            for c in [c for c in self.ckpt if c > r]:
                self._drop(c)
            if r > 0:
                self._restore(r)
        self.kv_ids = list(ids[:r])
        self._queue_prompt(ids, r)
        self.kv_ids = list(ids)
        self.reused = r
        return self._logits()

    def step(self, tok):
        pos = len(self.kv_ids)
        if pos >= self.ctx:
            raise ValueError("context full")
        self._queue_one(tok, pos)
        self.kv_ids.append(tok)
        return self._logits()


class FakeEngine:
    """No model: steers greedy decoding through a scripted answer (for protocol tests)."""

    def __init__(self, tok, script, ctx=16384):
        self.vocab = tok.get_vocab_size()
        self.script = tok.encode(script, add_special_tokens=False).ids + [EOS_IDS[0]]
        self.i, self.ctx, self.reused = 0, ctx, 0

    def _l(self):
        lg = np.zeros(self.vocab, np.float32)
        lg[self.script[min(self.i, len(self.script) - 1)]] = 20.0
        self.i += 1
        return lg

    def prefill(self, ids):
        self.i = 0
        return self._l()

    def step(self, tok):
        return self._l()


def sample(lg, hist, p, rng):
    """llama.cpp order: penalties (last 64 tokens) -> top-k -> top-p -> temperature."""
    rp, fp, pp = float(p.get("repeat_penalty", 1.0)), float(p.get("frequency_penalty", 0.0)), \
        float(p.get("presence_penalty", 0.0))
    if hist and (rp != 1.0 or fp or pp):
        lg = lg.copy()
        ids, cnt = np.unique(np.array(hist[-REPEAT_LAST_N:]), return_counts=True)
        v = lg[ids]
        lg[ids] = np.where(v > 0, v / rp, v * rp) - fp * cnt - pp
    t = float(p.get("temperature", 0.8))
    if t <= 0.0:
        return int(np.argmax(lg))
    k = int(p.get("top_k", 40) or 0)
    idx = np.argpartition(-lg, k - 1)[:k] if 0 < k < lg.size else np.arange(lg.size)
    v = lg[idx]
    o = np.argsort(-v)
    idx, v = idx[o], v[o]
    tp = float(p.get("top_p", 0.95) or 1.0)
    pr = np.exp((v - v[0]) / t)
    pr /= pr.sum()
    if tp < 1.0:
        keep = int(np.searchsorted(np.cumsum(pr), tp) + 1)
        idx, pr = idx[:keep], pr[:keep] / pr[:keep].sum()
    return int(rng.choice(idx, p=pr))


# ----------------------------------------------------------------------------------------------- server
class Server:
    def __init__(self, a, engine, tok):
        self.a, self.eng, self.tok = a, engine, tok
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(a.seed)

    def prepare(self, prompt, think=None):
        prompt = to_flint(prompt)
        if prompt.endswith("<|assistant|>"):
            mode = think if think in ("off", "on", "auto") else self.a.think
            prompt += {"off": "<think></think>", "on": "<think>", "auto": ""}[mode]
        return prompt

    def generate(self, body, emit):
        """emit(text) streams pieces; returns the final event (llama-server field names)."""
        prompt = self.prepare(str(body.get("prompt", "")), body.get("think"))
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("empty prompt")
        n_predict = int(body.get("n_predict", 512))
        if n_predict < 0:
            n_predict = self.eng.ctx
        room = self.eng.ctx - len(ids)
        if room < 1:
            raise ValueError(f"prompt is {len(ids)} tokens; this server holds {self.eng.ctx}")
        n_predict = min(n_predict, room)
        stops = [s for s in (body.get("stop") or []) if s]
        hold = max((len(s) for s in stops), default=1) - 1
        with self.lock:
            t0 = time.perf_counter()
            lg = self.eng.prefill(ids)
            t1 = time.perf_counter()
            reused = getattr(self.eng, "reused", 0)
            hist, gen, stop_type, word = list(ids), [], "limit", ""
            text, sent = "", 0                  # text: decoded so far; sent: chars emitted
            base, base_txt = 0, ""              # incremental decoding: gen[base:] is decoded each step
            while len(gen) < n_predict:
                t = sample(lg, hist, body, self.rng)
                if t in EOS_IDS:
                    stop_type = "eos"
                    break
                gen.append(t)
                hist.append(t)
                tail = self.tok.decode(gen[base:], skip_special_tokens=False)
                if tail.endswith("�"):    # half of a multi-byte character: wait for the rest
                    if len(gen) < n_predict:
                        lg = self.eng.step(t)
                    continue
                text = base_txt + tail
                if len(gen) - base > 32:        # move the decode window on (keeps each decode short)
                    base, base_txt = len(gen), text
                hits = [(text.find(s), s) for s in stops if s in text]
                if hits:
                    cut, word = min(hits)
                    text, stop_type = text[:cut], "word"
                    break
                if len(text) - hold > sent:
                    emit(text[sent:len(text) - hold])
                    sent = len(text) - hold
                if len(gen) < n_predict:
                    lg = self.eng.step(t)
            if len(text) > sent:
                emit(text[sent:])
            t2 = time.perf_counter()
        pm, gm, pn = (t1 - t0) * 1e3, (t2 - t1) * 1e3, len(ids) - reused
        if self.a.log:
            print(f"[flint] prompt {len(ids)} tok ({reused} cached, {pn} run in {pm / 1e3:.1f} s), "
                  f"{len(gen)} new tok in {gm / 1e3:.1f} s = {len(gen) / max(gm, 1e-6) * 1e3:.1f} tok/s, "
                  f"stop: {stop_type}", flush=True)
        return {"content": "", "stop": True, "stop_type": stop_type, "stopped_eos": stop_type == "eos",
                "stopped_word": stop_type == "word", "stopped_limit": stop_type == "limit", "stopping_word": word,
                "tokens_predicted": len(gen), "tokens_evaluated": len(ids), "tokens_cached": reused,
                "timings": {"prompt_n": pn, "cache_n": reused, "prompt_ms": round(pm, 1),
                            "prompt_per_second": round(pn / max(pm, 1e-6) * 1e3, 1),
                            "predicted_n": len(gen), "predicted_ms": round(gm, 1),
                            "predicted_per_second": round(len(gen) / max(gm, 1e-6) * 1e3, 1)}}


def chat_prompt(messages):
    parts = []
    for m in messages:
        c = m.get("content") or ""
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        role = m.get("role", "user")
        if role == "tool":
            c = f"<tool_response>{c}</tool_response>"
        parts.append(_FLINT_TAG.get(role, "<|user|>") + c)
    return "".join(parts) + "<|assistant|>"


def split_reasoning(text):
    if "</think>" in text:
        r, _, a = text.partition("</think>")
        return r.replace("<think>", "").strip(), a.strip()
    return "", text.replace("<think>", "").strip()


def handler_for(srv):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = self.path.rstrip("/")
            if path == "/health":
                return self._json({"status": "ok"})
            if path == "/v1/models":
                return self._json({"object": "list", "data": [{"id": "flint-40b", "object": "model"}]})
            self._json({"error": "not found"}, 404)

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except ValueError:
                return self._json({"error": "bad JSON"}, 400)
            path = self.path.rstrip("/")
            if path == "/tokenize":
                ids = srv.tok.encode(str(body.get("content", "")), add_special_tokens=False).ids
                return self._json({"tokens": ids})
            if path == "/detokenize":
                return self._json({"content": srv.tok.decode([int(t) for t in body.get("tokens") or []],
                                                             skip_special_tokens=False)})
            if path == "/v1/chat/completions":
                return self._chat(body)
            if path != "/completion":
                return self._json({"error": f"{path} is not supported by flint_server"}, 404)
            if not body.get("stream"):
                parts = []
                try:
                    fin = srv.generate(body, parts.append)
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                fin["content"] = "".join(parts)
                return self._json(fin)
            self._start_stream()
            try:
                fin = srv.generate(body, lambda piece: self._sse({"content": piece, "stop": False}))
                self._sse(fin)
            except ValueError as e:
                self._sse({"error": str(e), "stop": True, "content": ""})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                print("[flint] client closed the connection (abort)", flush=True)

        def _start_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _chat(self, body):
            """OpenAI-style chat: messages -> Flint template; reasoning returned as reasoning_content"""
            req = {"prompt": chat_prompt(body.get("messages") or []),
                   "n_predict": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                   "temperature": body.get("temperature", 1.0), "top_p": body.get("top_p", 0.95),
                   "top_k": body.get("top_k", 20), "stop": body.get("stop") or [], "think": body.get("think"),
                   "repeat_penalty": body.get("repeat_penalty", 1.0)}
            if isinstance(req["stop"], str):
                req["stop"] = [req["stop"]]
            cid, now = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())
            if not body.get("stream"):
                parts = []
                try:
                    fin = srv.generate(req, parts.append)
                except ValueError as e:
                    return self._json({"error": {"message": str(e)}}, 400)
                reasoning, answer = split_reasoning("".join(parts))
                msg = {"role": "assistant", "content": answer}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                return self._json({"id": cid, "object": "chat.completion", "created": now, "model": "flint-40b",
                                   "choices": [{"index": 0, "message": msg,
                                                "finish_reason": "length" if fin["stop_type"] == "limit" else "stop"}],
                                   "usage": {"prompt_tokens": fin["tokens_evaluated"],
                                             "completion_tokens": fin["tokens_predicted"],
                                             "total_tokens": fin["tokens_evaluated"] + fin["tokens_predicted"]}})
            self._start_stream()
            state = {"thinking": None, "buf": ""}

            def emit(piece):                     # route text inside <think>...</think> to reasoning_content
                state["buf"] += piece
                while state["buf"]:
                    b = state["buf"]
                    if state["thinking"] is None:
                        if b.lstrip().startswith("<think>"):
                            state["thinking"], state["buf"] = True, b.lstrip()[len("<think>"):]
                            continue
                        if len(b.lstrip()) < len("<think>") and "<think>".startswith(b.lstrip()):
                            return
                        state["thinking"] = False
                    key = "</think>" if state["thinking"] else None
                    if key and key in b:
                        head, _, rest = b.partition(key)
                        if head:
                            self._delta({"reasoning_content": head}, cid, now)
                        state["thinking"], state["buf"] = False, rest.lstrip("\n")
                        continue
                    if key:
                        keep = next((i for i in range(1, len(key)) if b.endswith(key[:i])), 0)
                        out, state["buf"] = (b[:-keep], b[-keep:]) if keep else (b, "")
                        if out:
                            self._delta({"reasoning_content": out}, cid, now)
                        return
                    self._delta({"content": b}, cid, now)
                    state["buf"] = ""
            try:
                fin = srv.generate(req, emit)
                if state["buf"]:
                    self._delta({"content": state["buf"]}, cid, now)
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": now, "model": "flint-40b",
                           "choices": [{"index": 0, "delta": {},
                                        "finish_reason": "length" if fin["stop_type"] == "limit" else "stop"}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except ValueError as e:
                self._sse({"error": {"message": str(e)}})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                print("[flint] client closed the connection (abort)", flush=True)

        def _delta(self, delta, cid, now):
            self._sse({"id": cid, "object": "chat.completion.chunk", "created": now, "model": "flint-40b",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cache", default="flint_cache", help="folder for the repacked weights")
    ap.add_argument("--dev", type=int, default=0, help="OpenCL GPU index")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx", type=int, default=16384, help="context length (prompt + answer)")
    ap.add_argument("--ckpt", type=int, default=1024, help="prefix cache: save the sliding-window state every N "
                                                         "tokens (0 = only reuse a prompt that extends the last one)")
    ap.add_argument("--think", choices=("off", "on", "auto"), default="off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake", action="store_true", help="no model, scripted answer (protocol tests)")
    ap.add_argument("--fake-script", default="Hello! This is the scripted answer.")
    ap.add_argument("--log", action="store_true", help="one line per request (tokens, cache, speed)")
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    if a.fake:
        eng = FakeEngine(tok, a.fake_script, a.ctx)
    else:
        if not a.gguf:
            sys.exit("--gguf is needed (or --fake)")
        import flint_rt as F
        F.CFG.update(tokenizer=a.tokenizer, cache=a.cache)
        rt = F.FlintRT(a.dev, a.ctx, gguf=a.gguf, log=lambda s="": print(f"[flint] {s}", flush=True),
                       fast=True, fuse=False, plan="k18")
        eng = FlintEngine(rt, every=a.ckpt)
    srv = Server(a, eng, tok)
    httpd = ThreadingHTTPServer((a.host, a.port), handler_for(srv))
    print(f"[flint] ready on http://{a.host}:{a.port} (think {a.think}, context {a.ctx}"
          f"{', FAKE engine' if a.fake else ''})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("[flint] stopped (Ctrl+C)")
    return httpd


if __name__ == "__main__":
    main()
