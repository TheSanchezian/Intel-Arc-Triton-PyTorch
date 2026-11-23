"""Batch-4 concurrent server for FlintRTLoraFast (run3 LoRA adapters on phase-2 GGUF).

Serves up to 4 requests concurrently using FlintRTLoraFast.step_batch() with continuous
slot refilling: each slot keeps its own KV cache and sampling state; finished slots are
refilled with the next queued request.
"""
import argparse
import collections
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

sys.path.insert(0, r"E:\bench_data")
sys.path.insert(0, r"E:\flint_train")
sys.path.insert(0, r"E:\flint_ov\server")

import flint_rt as F
import flint_server as FS
from flint_rt_lora_fast import FlintRTLoraFast

LORA_NPZ = r"E:\bench_data\run3_lora.npz"
END_THINK_ID = 150007


class FlintRTLoraFastB4(FlintRTLoraFast):
    """FlintRTLoraFast with exposed per-slot KV buffers (self.kv_b) for slot refilling."""

    def __init__(self, save_pt=LORA_NPZ, scaling=2.0, dev=0, max_ctx=4608, batch_ctx=4608, gguf=None, log=print):
        super().__init__(save_pt, scaling=scaling, dev=dev, max_ctx=max_ctx, gguf=gguf, log=log)
        self.init_batch(batch_ctx=batch_ctx)

    def init_batch(self, batch_ctx=4608):
        """Allocate B=4 batch buffers, save self.kv_b, and build the B=4 token plan."""
        cl = self.cl
        B = 4
        self.batch_ctx = batch_ctx
        self.tp_b = [self.buf(arr=np.zeros(1, np.int32)) for _ in range(B)]
        self.posb_b = [self.buf(arr=np.zeros(1, np.int64)) for _ in range(B)]
        self.x_b4 = self.buf(B * F.HID * 4)
        self.xh_b4 = self.buf(B * F.HID * 2)
        self.qkv_b4 = self.buf(B * 5120 * 2)
        self.att_b4 = self.buf(B * 4096 * 2)
        self.gub_b4 = self.buf(B * 12288 * 2)
        self.moe_b4 = self.buf(B * F.HID * 4)
        self.logits_b4 = self.buf(B * self.V * 2)
        self.logits_b4_h = np.empty((B, self.V), np.float16)

        sub = lambda buf, nbytes: [buf.get_sub_region(b * nbytes, nbytes) for b in range(B)]
        x_s = sub(self.x_b4, F.HID * 4)
        xh_s = sub(self.xh_b4, F.HID * 2)
        qkv_s = sub(self.qkv_b4, 5120 * 2)
        att_s = sub(self.att_b4, 4096 * 2)
        gub_s = sub(self.gub_b4, 12288 * 2)
        moe_s = sub(self.moe_b4, F.HID * 4)
        self.keep.extend(x_s + xh_s + qkv_s + att_s + gub_s + moe_s)

        b_nsplit = {F.WIN: -(-F.WIN // 64), batch_ctx: -(-batch_ctx // 64)}
        part_s = [self.buf(F.H * max(b_nsplit.values()) * 130 * 4) for _ in range(B)]
        rlog_s = [self.buf(256 * 4) for _ in range(B)]
        idx_s = [self.buf(6 * 4) for _ in range(B)]
        rw_s = [self.buf(6 * 4) for _ in range(B)]
        eact_s = [self.buf(6 * 512 * 4) for _ in range(B)]
        xrot_s = [self.buf(F.HID * 4) for _ in range(B)]
        eact_rot_s = [self.buf(6 * 512 * 4) for _ in range(B)]
        lg_s = [self.buf(512 * 4) for _ in range(B)]
        lu_s = [self.buf(512 * 4) for _ in range(B)]

        kv_b = []
        for L, d in enumerate(self.L):
            nslot = F.WIN if d["sliding"] else batch_ctx
            kv_b.append([(self.buf(F.KVH * nslot * F.HD * 2), self.buf(F.KVH * nslot * F.HD * 2), nslot) for _ in range(B)])
        self.kv_b = kv_b

        P = []

        def k(prog, name, gws, lws, *args):
            kern = cl.Kernel(prog, name)
            kern.set_args(*args)
            P.append((kern, gws, lws))

        for b in range(B):
            k(self.p_rt, "embed", (F.HID,), None, self.emb, self.tp_b[b], x_s[b])
        for L, d in enumerate(self.L):
            k(self.p_b4[8], "gemv_f16_norm_b4", (d["qkv"]["N"], 8), (16, 8),
              d["qkv"]["w"], self.x_b4, d["attn_norm"], self.qkv_b4, np.int32(d["qkv"]["K16"]), np.int32(5120))
            win = F.WIN if d["sliding"] else 0
            for b in range(B):
                kc, vc, nslot = kv_b[L][b]
                ns = b_nsplit[nslot]
                k(self.p_rt, "attn_part_kv", (F.H * 64, ns), (64, 1), qkv_s[b], self.posb_b[b], kc, vc, d["qn"], d["kn"],
                  self.invf, part_s[b], np.int32(nslot), np.int32(win), np.int32(d["sliding"]), np.int32(ns))
                k(self.p_rt, "attn_combine", (F.H * 128,), (128,), part_s[b], d["sinks"], self.posb_b[b], att_s[b],
                  np.int32(win), np.int32(ns))
            k(self.p_b4[16], "gemv_f16_acc_b4", (d["o"]["N"], 16), (16, 16),
              d["o"]["w"], self.att_b4, self.x_b4, np.int32(d["o"]["K16"]), np.int32(F.HID))
            if L >= 2:
                for b in range(B):
                    k(self.p_rt, "router_norm", (256 * 64,), (64,), d["router"], x_s[b], d["ffn_norm"], rlog_s[b])
                    k(self.p_rt, "topk_prep", (5 * 256,), (256,), rlog_s[b], idx_s[b], rw_s[b], x_s[b], d["ffn_norm"],
                      xh_s[b], xrot_s[b])
                    k(self.p_lora, "lora_gate_up_exps", (16 * 256,), (256,), xrot_s[b],
                      self.lora_exps[f"L{L}.ffn_gate_exps.A"], self.lora_exps[f"L{L}.ffn_gate_exps.B"],
                      self.lora_exps[f"L{L}.ffn_up_exps.A"], self.lora_exps[f"L{L}.ffn_up_exps.B"],
                      lg_s[b], lu_s[b], self.lora_scaling)
                    k(self.p_gu_rot_lora, "flint_gate_up", (6 * 32 * 16, self.KSG), (16, self.KSG),
                      xrot_s[b], idx_s[b], d["wg"], d["sg"], d["wu"], d["su"], eact_s[b], lg_s[b], lu_s[b])
                k(self.p_b4[16], "gemv_f16_b4", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.xh_b4, self.gub_b4, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
                for b in range(B):
                    k(self.p_f16[16], "gemv_f16_rot6", (6 * 16, 16), (16, 16),
                      d["gu"]["w"], xh_s[b], gub_s[b], np.int32(d["gu"]["K16"]), np.int32(0), eact_s[b], eact_rot_s[b])
                    k(self.p_dn_rot, "flint_down", (128 * 16, self.KSD), (16, self.KSD),
                      eact_rot_s[b], idx_s[b], rw_s[b], d["wd"], d["sd"], moe_s[b])
                    k(self.p_lora, "lora_exp_down_rot", (16 * 256,), (256,), eact_rot_s[b], rw_s[b],
                      self.lora_exps[f"L{L}.ffn_down_exps.A"], self.lora_exps[f"L{L}.ffn_down_exps.B"],
                      moe_s[b], self.lora_scaling)
            else:
                k(self.p_b4[16], "gemv_f16_norm_b4", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.x_b4, d["ffn_norm"], self.gub_b4, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
            k(self.p_b4[16], "gemv_f16_acc_glu_add_b4", (d["down"]["N"], 16), (16, 16),
              d["down"]["w"], self.gub_b4, self.x_b4, np.int32(d["down"]["K16"]), np.int32(d["ffn"]),
              self.moe_b4, np.int32(L >= 2))

        k(self.p_b4[16], "gemv_q41_norm_b4", (self.head["N"], 16), (16, 16),
          self.head["w"], self.head["d"], self.head["m"], self.x_b4, self.out_norm, self.logits_b4,
          np.int32(self.head["G"]), np.int32(self.V))
        self.plan_b4 = P
        self.log(f"batch-4 token plan: {len(P)} launches (batch_ctx={batch_ctx})")

    def copy_kv_to_slot(self, b, n_tok):
        """Copy prefilled single-stream KV cache (positions 0..n_tok-1) into batch slot b."""
        cl = self.cl
        slide_bytes = F.KVH * F.WIN * F.HD * 2
        row_bytes = n_tok * F.HD * 2
        for L, d in enumerate(self.L):
            dst_kc, dst_vc, dst_nslot = self.kv_b[L][b]
            if d["sliding"]:
                cl.enqueue_copy(self.q, dst_kc, d["kc"], byte_count=slide_bytes)
                cl.enqueue_copy(self.q, dst_vc, d["vc"], byte_count=slide_bytes)
            else:
                src_nslot = d["nslot"]
                for h in range(F.KVH):
                    so = h * src_nslot * F.HD * 2
                    do = h * dst_nslot * F.HD * 2
                    cl.enqueue_copy(self.q, dst_kc, d["kc"], src_offset=so, dst_offset=do, byte_count=row_bytes)
                    cl.enqueue_copy(self.q, dst_vc, d["vc"], src_offset=so, dst_offset=do, byte_count=row_bytes)


class _Req:
    """Per-request state for continuous batch-4 decoding."""

    def __init__(self, ids, n_predict, body, stops, hold, emit, rng):
        self.ids = ids
        self.n_predict = n_predict
        self.body = body
        self.stops = stops
        self.hold = hold
        self.emit = emit
        self.rng = rng
        self.done = threading.Event()
        self.result = None
        self.error = None

        self.lg = None
        self.reused = 0
        self.t_queued = time.perf_counter()
        self.t_prefill_start = 0.0
        self.t_prefill_end = 0.0
        self.hist = list(ids)
        self.gen = []
        self.stop_type = "limit"
        self.word = ""
        self.text = ""
        self.sent = 0
        self.base = 0
        self.base_txt = ""
        self.pos = len(ids)
        self.think_closed = False


class Batch4Server:
    """Drop-in replacement for flint_server.Server that executes up to 4 requests in batch-4."""

    def __init__(self, a, engine, tok):
        self.a = a
        self.eng = engine
        self.rt = engine.rt
        self.tok = tok
        self.batch_ctx = self.rt.batch_ctx
        self.rng_lock = threading.Lock()
        self.seed_counter = a.seed
        self.cond = threading.Condition()
        self.queue = collections.deque()
        self.stop_flag = False
        self.last_progress = time.perf_counter()
        self.active_count = 0
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def is_healthy(self, stall_s=240.0):
        if self.stop_flag or not self.worker.is_alive():
            return False, "worker_dead"
        if (self.active_count > 0 or len(self.queue) > 0) and (time.perf_counter() - self.last_progress > stall_s):
            return False, "stalled"
        return True, "ok"

    def prepare(self, prompt, think=None):
        prompt = FS.to_flint(prompt)
        if prompt.endswith("<|assistant|>"):
            mode = think if think in ("off", "on", "auto") else self.a.think
            prompt += {"off": "<think></think>", "on": "<think>", "auto": ""}[mode]
        return prompt

    def _next_rng(self):
        with self.rng_lock:
            s = self.seed_counter
            self.seed_counter += 1
        return np.random.default_rng(s)

    def generate(self, body, emit):
        if self.stop_flag or not self.worker.is_alive():
            raise RuntimeError("batch-4 worker thread is not alive")
        prompt = self.prepare(str(body.get("prompt", "")), body.get("think"))
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("empty prompt")
        n_predict = int(body.get("n_predict", 512))
        if n_predict < 0:
            n_predict = self.batch_ctx
        room = min(self.eng.ctx, self.batch_ctx) - len(ids)
        if room < 1:
            raise ValueError(f"prompt is {len(ids)} tokens; batch_ctx is {self.batch_ctx}")
        n_predict = min(n_predict, room)
        stops = [s for s in (body.get("stop") or []) if s]
        hold = max((len(s) for s in stops), default=1) - 1
        req = _Req(ids, n_predict, body, stops, hold, emit, self._next_rng())
        with self.cond:
            self.queue.append(req)
            self.cond.notify()
        while not req.done.wait(timeout=5.0):
            if self.stop_flag or not self.worker.is_alive():
                raise RuntimeError("batch-4 worker thread stopped")
        if req.error is not None:
            raise req.error
        return req.result

    def _prefill_into_slot(self, req, b):
        req.t_prefill_start = time.perf_counter()
        req.lg = self.eng.prefill(req.ids)
        req.reused = getattr(self.eng, "reused", 0)
        self.rt.copy_kv_to_slot(b, len(req.ids))
        req.t_prefill_end = time.perf_counter()

    def _finish_slot(self, req):
        if len(req.text) > req.sent:
            req.emit(req.text[req.sent:])
        t2 = time.perf_counter()
        pm = (req.t_prefill_end - req.t_prefill_start) * 1e3
        gm = (t2 - req.t_prefill_end) * 1e3
        pn = len(req.ids) - req.reused
        if self.a.log:
            print(f"[flint-b4] prompt {len(req.ids)} tok ({req.reused} cached, {pn} run in {pm / 1e3:.2f}s), "
                  f"{len(req.gen)} new tok in {gm / 1e3:.1f}s = {len(req.gen) / max(gm, 1e-6) * 1e3:.1f} tok/s, "
                  f"stop: {req.stop_type}", flush=True)
        req.result = {
            "content": "",
            "stop": True,
            "stop_type": req.stop_type,
            "stopped_eos": req.stop_type == "eos",
            "stopped_word": req.stop_type == "word",
            "stopped_limit": req.stop_type == "limit",
            "stopping_word": req.word,
            "tokens_predicted": len(req.gen),
            "tokens_evaluated": len(req.ids),
            "tokens_cached": req.reused,
            "timings": {
                "prompt_n": pn,
                "cache_n": req.reused,
                "prompt_ms": round(pm, 1),
                "prompt_per_second": round(pn / max(pm, 1e-6) * 1e3, 1),
                "predicted_n": len(req.gen),
                "predicted_ms": round(gm, 1),
                "predicted_per_second": round(len(req.gen) / max(gm, 1e-6) * 1e3, 1),
            },
        }
        req.done.set()

    def _advance_slot_from_logits(self, req):
        """Sample one token from req.lg, update text/stops, and return next_tok or None if finished."""
        if len(req.gen) >= req.n_predict:
            req.stop_type = "limit"
            return None
        budget = getattr(self.a, "think_budget", 0) or 0
        if budget > 0 and not req.think_closed and len(req.gen) >= budget:
            t = END_THINK_ID
            req.think_closed = True
        else:
            t = FS.sample(req.lg, req.hist, req.body, req.rng)
            if t == END_THINK_ID:
                req.think_closed = True
            elif t in FS.EOS_IDS:
                req.stop_type = "eos"
                return None
        req.gen.append(t)
        req.hist.append(t)
        tail = self.tok.decode(req.gen[req.base:], skip_special_tokens=False)
        if tail.endswith("\ufffd"):
            if len(req.gen) >= req.n_predict:
                req.stop_type = "limit"
                return None
            return t
        req.text = req.base_txt + tail
        if len(req.gen) - req.base > 32:
            req.base, req.base_txt = len(req.gen), req.text
        hits = [(req.text.find(s), s) for s in req.stops if s in req.text]
        if hits:
            cut, word = min(hits)
            req.text, req.stop_type, req.word = req.text[:cut], "word", word
            return None
        if len(req.text) - req.hold > req.sent:
            req.emit(req.text[req.sent:len(req.text) - req.hold])
            req.sent = len(req.text) - req.hold
        if len(req.gen) >= req.n_predict:
            req.stop_type = "limit"
            return None
        return t

    def _fill_empty_slots(self, slots):
        for b in range(4):
            if slots[b] is not None:
                continue
            with self.cond:
                req = self.queue.popleft() if self.queue else None
            if req is None:
                break
            try:
                self._prefill_into_slot(req, b)
                slots[b] = req
            except Exception as e:
                req.error = e
                req.done.set()

    def _fail_slot(self, slots, b, err):
        req = slots[b]
        if req is not None:
            print(f"[flint-b4] slot {b} failed: {err!r}", flush=True)
            req.error = err
            req.done.set()
            slots[b] = None

    def _worker_loop(self):
        slots = [None, None, None, None]
        while not self.stop_flag:
            with self.cond:
                while not self.queue and all(s is None for s in slots) and not self.stop_flag:
                    self.cond.wait()
            if self.stop_flag:
                break
            self.last_progress = time.perf_counter()
            self._fill_empty_slots(slots)

            next_tok = [0, 0, 0, 0]
            next_pos = [0, 0, 0, 0]
            any_active = False

            for b in range(4):
                req = slots[b]
                if req is None:
                    continue
                try:
                    t = self._advance_slot_from_logits(req)
                    if t is None:
                        self._finish_slot(req)
                        slots[b] = None
                        # Immediately refill freed slot if a queued request is waiting
                        self._fill_empty_slots(slots)
                        req = slots[b]
                        if req is None:
                            continue
                        t = self._advance_slot_from_logits(req)
                        if t is None:
                            self._finish_slot(req)
                            slots[b] = None
                            continue
                except Exception as e:
                    self._fail_slot(slots, b, e)
                    continue
                next_tok[b] = t
                next_pos[b] = req.pos
                req.pos += 1
                any_active = True

            self.active_count = sum(1 for s in slots if s is not None)
            if not any_active:
                continue

            try:
                lg_b4 = self.rt.step_batch(next_tok, next_pos)
            except Exception as e:
                print(f"[flint-b4] step_batch failed: {e!r}", flush=True)
                for b in range(4):
                    self._fail_slot(slots, b, e)
                self.active_count = 0
                continue
            self.last_progress = time.perf_counter()
            for b in range(4):
                if slots[b] is not None:
                    slots[b].lg = lg_b4[b]


def handler_for(srv):
    Base = FS.handler_for(srv)

    class B4Handler(Base):
        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                ok, reason = srv.is_healthy()
                return self._json(
                    {"status": "ok" if ok else "unhealthy", "reason": reason, "active": srv.active_count},
                    code=200 if ok else 503,
                )
            return super().do_GET()

        def _chat(self, body):
            try:
                return super()._chat(body)
            except RuntimeError as e:
                return self._json({"error": {"message": str(e)}}, 500)

    return B4Handler


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--lora", default=LORA_NPZ, help="path to LoRA .npz")
    ap.add_argument("--cache", default="flint_cache", help="folder for the repacked weights")
    ap.add_argument("--dev", type=int, default=0, help="OpenCL GPU index")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx", type=int, default=4608, help="prefill/batch context length (prompt + answer)")
    ap.add_argument("--ckpt", type=int, default=1024, help="prefix cache checkpoint interval")
    ap.add_argument("--think", choices=("off", "on", "auto"), default="off")
    ap.add_argument("--think-budget", type=int, default=0, help="Force </think> after N thinking tokens (0=off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", action="store_true", help="one line per request (tokens, cache, speed)")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    F.CFG.update(tokenizer=a.tokenizer, cache=a.cache)
    rt = FlintRTLoraFastB4(a.lora, scaling=2.0, dev=a.dev, max_ctx=a.ctx, batch_ctx=a.ctx, gguf=a.gguf,
                           log=lambda s="": print(f"[flint-b4] {s}", flush=True))
    eng = FS.FlintEngine(rt, every=a.ckpt)
    srv = Batch4Server(a, eng, tok)
    httpd = ThreadingHTTPServer((a.host, a.port), handler_for(srv))
    print(f"[flint-b4] ready on http://{a.host}:{a.port} (think {a.think}, ctx {a.ctx}, batch 4)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("[flint-b4] stopped (Ctrl+C)")
    return httpd


if __name__ == "__main__":
    main()
