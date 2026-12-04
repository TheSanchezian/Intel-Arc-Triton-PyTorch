"""Memory-mapped streaming safetensors loader for google/gemma-4-26B-A4B-it.

Loads only requested modules (embed_tokens, individual decoder layers, final norm,
vision_tower, embed_vision) directly from safetensors shards so host RAM stays low.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4MultimodalEmbedder,
    Gemma4RMSNorm,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
    Gemma4TextScaledWordEmbedding,
    Gemma4VisionModel,
)

DEFAULT_MODEL_DIR = Path(os.environ.get("GEMMA4_MODEL_DIR", "/path/to/gemma-4-26B-A4B-it"))


class Gemma4ShardReader:
    """Lazy safetensors shard reader indexed by model.safetensors.index.json."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self._handles: Dict[str, object] = {}
        self.config = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=True)
        self.text_config = self.config.text_config
        self.vision_config = self.config.vision_config

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            shard_path = self.model_dir / shard_name
            self._handles[shard_name] = safe_open(str(shard_path), framework="pt", device="cpu")
        return self._handles[shard_name]

    def get_tensor(self, key: str, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> torch.Tensor:
        shard_name = self.weight_map[key]
        t = self._get_handle(shard_name).get_tensor(key)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        if str(device) != "cpu":
            t = t.to(device=device)
        return t

    def load_prefix_state_dict(
        self,
        prefix: str,
        strip_prefix: bool = True,
        dtype: torch.dtype | None = None,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, shard_name in self.weight_map.items():
            if k.startswith(prefix):
                t = self._get_handle(shard_name).get_tensor(k)
                if dtype is not None and t.dtype != dtype:
                    t = t.to(dtype=dtype)
                new_k = k[len(prefix):] if strip_prefix else k
                out[new_k] = t
        return out

    def load_embed_tokens(self, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16) -> Gemma4TextScaledWordEmbedding:
        cfg = self.text_config
        mod = Gemma4TextScaledWordEmbedding(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.pad_token_id,
            embed_scale=cfg.hidden_size ** 0.5,
        )
        w = self.get_tensor("model.language_model.embed_tokens.weight", device="cpu", dtype=dtype)
        with torch.no_grad():
            mod.weight = torch.nn.Parameter(w, requires_grad=False)
        return mod.to(device=device, dtype=dtype).eval()

    def load_final_norm(self, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16) -> Gemma4RMSNorm:
        cfg = self.text_config
        mod = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        w = self.get_tensor("model.language_model.norm.weight", device="cpu", dtype=dtype)
        with torch.no_grad():
            mod.weight = torch.nn.Parameter(w, requires_grad=False)
        return mod.to(device=device, dtype=dtype).eval()

    def build_rotary_emb(self, device: str | torch.device = "cpu") -> Gemma4TextRotaryEmbedding:
        return Gemma4TextRotaryEmbedding(self.text_config, device=device).eval()

    def load_decoder_layer(
        self,
        layer_idx: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Gemma4TextDecoderLayer:
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(self.text_config, layer_idx)
        prefix = f"model.language_model.layers.{layer_idx}."
        sd = self.load_prefix_state_dict(prefix, strip_prefix=True, dtype=dtype)
        missing, unexpected = layer.load_state_dict(sd, strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"Layer {layer_idx} load mismatch: missing={missing}, unexpected={unexpected}")
        return layer.to(device=device, dtype=dtype).eval()

    def load_vision_modules(
        self,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Gemma4VisionModel, Gemma4MultimodalEmbedder]:
        with torch.device("meta"):
            vision_tower = Gemma4VisionModel(self.vision_config)
            embed_vision = Gemma4MultimodalEmbedder(self.vision_config, self.text_config)
        vt_sd = self.load_prefix_state_dict("model.vision_tower.", strip_prefix=True, dtype=dtype)
        ev_sd = self.load_prefix_state_dict("model.embed_vision.", strip_prefix=True, dtype=dtype)
        missing_vt, unexp_vt = vision_tower.load_state_dict(vt_sd, strict=False, assign=True)
        # Re-init non-persistent rotary buffers on CPU
        vision_tower.encoder.rotary_emb = type(vision_tower.encoder.rotary_emb)(self.vision_config, device=device)
        missing_ev, unexp_ev = embed_vision.load_state_dict(ev_sd, strict=True, assign=True)
        # Verify only non-persistent rotary buffers were missing in vision_tower
        real_missing = [k for k in missing_vt if "inv_freq" not in k]
        if real_missing or unexp_vt or missing_ev or unexp_ev:
            raise RuntimeError(
                f"Vision load mismatch: real_missing={real_missing}, unexp_vt={unexp_vt}, "
                f"missing_ev={missing_ev}, unexp_ev={unexp_ev}"
            )
        return vision_tower.to(device=device, dtype=dtype).eval(), embed_vision.to(device=device, dtype=dtype).eval()

    def close(self):
        self._handles.clear()
