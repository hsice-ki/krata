"""Standalone Qwen3.5-2B-MoE-A1.3B on one GPU: decode in one fused kernel (qwen35.cu), batched prefill in cuBLAS
matrix products and the kernels of qwen35_prefill.cu.

    runner = Qwen35Runner(model_dir)
    tokens = runner.generate(prompt_ids, max_new_tokens=64)     # greedy

model_dir is the directory written by bench/prepare_qwen35_text.py (tensors named model.*).
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from load_ext import load_qwen35_ext, load_qwen35_prefill_ext

EPS = 1e-6
EXPECTED = {
    "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 24, "num_experts": 32,
    "num_experts_per_tok": 12, "moe_intermediate_size": 192, "shared_expert_intermediate_size": 32,
    "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_attention_heads": 8,
    "num_key_value_heads": 2, "head_dim": 256,
}


def rms_norm(x, scale):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * scale


def rope(x, positions):
    """x: [heads, T, 256]; rotates the first 64 values of each position."""
    inv = 1e7 ** (-torch.arange(0, 64, 2, device=x.device, dtype=torch.float32) / 64)
    angle = positions[:, None].float() * inv
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 64:]], dim=-1)


class Qwen35Runner:
    def __init__(self, model_dir, max_context=16384):
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text())
        wrong = {k: config.get(k) for k, v in EXPECTED.items() if config.get(k) != v}
        if wrong:
            raise ValueError(f"the kernel is built for another shape; config differs in {wrong}")
        self.max_context = max_context
        self.ext = load_qwen35_ext()
        self.kernels = load_qwen35_prefill_ext()
        weights = load_file(model_dir / "model.safetensors", device="cuda")
        self.embed = weights.pop("model.embed_tokens.weight").contiguous()
        self.norm = 1 + weights.pop("model.norm.weight").float()
        self.layers = [self._layer(weights, n, kind) for n, kind in enumerate(config["layer_types"])]
        if weights:
            raise ValueError(f"unused tensors in the checkpoint, such as {next(iter(weights))}")
        self.decoder = self.ext.Decoder(self.layers, self.embed, self.norm, max_context)
        self.length = 0

    def _layer(self, weights, n, kind):
        def take(name):
            return weights.pop(f"model.layers.{n}.{name}").contiguous()

        def experts(name):
            return torch.stack([take(f"mlp.experts.{e}.{name}.weight") for e in range(32)])

        def joined(prefix, *names):
            # One tensor "inputs" for prefill's single matrix product; the decode kernel gets row ranges of it.
            parts = [take(f"{prefix}.{name}.weight") for _, name in names]
            layer["inputs"] = torch.cat(parts)
            rows = layer["inputs"].split([p.shape[0] for p in parts])
            layer.update({key: row for (key, _), row in zip(names, rows)})

        layer = {
            "ln1": 1 + take("input_layernorm.weight").float(),
            "ln2": 1 + take("post_attention_layernorm.weight").float(),
            "router": take("mlp.gate.weight"),
            "gate_up": torch.cat([experts("gate_proj"), experts("up_proj")], dim=1),
            "down": experts("down_proj"),
            "shared_gate_up": torch.cat([take("mlp.shared_expert.gate_proj.weight"),
                                         take("mlp.shared_expert.up_proj.weight")]),
            "shared_down": take("mlp.shared_expert.down_proj.weight"),
            "shared_gate": take("mlp.shared_expert_gate.weight"),
        }
        if kind == "full_attention":
            joined("self_attn", ("qg", "q_proj"), ("kp", "k_proj"), ("vp", "v_proj"))
            layer["op"] = take("self_attn.o_proj.weight")
            layer["qn"] = 1 + take("self_attn.q_norm.weight").float()
            layer["kn"] = 1 + take("self_attn.k_norm.weight").float()
            layer["key_cache"] = torch.zeros(2, self.max_context, 256, dtype=torch.bfloat16, device="cuda")
            layer["value_cache"] = torch.zeros(2, 256, self.max_context, dtype=torch.bfloat16, device="cuda")
        else:
            joined("linear_attn", ("qkv", "in_proj_qkv"), ("z", "in_proj_z"), ("beta", "in_proj_b"),
                   ("a", "in_proj_a"))
            layer["out"] = take("linear_attn.out_proj.weight")
            layer["conv"] = take("linear_attn.conv1d.weight").float().reshape(6144, 4).contiguous()
            layer["dt"] = take("linear_attn.dt_bias").float()
            layer["neg_a"] = -take("linear_attn.A_log").float().exp()
            layer["gnorm"] = take("linear_attn.norm.weight").float()
            layer["conv_state"] = torch.zeros(6144, 3, device="cuda")
            layer["state"] = torch.zeros(16, 128, 128, device="cuda")
        return layer

    def reset(self):
        """Forget the sequence. Attention caches need no clearing: positions below length are always rewritten."""
        self.length = 0
        for layer in self.layers:
            if "state" in layer:
                layer["state"].zero_()
                layer["conv_state"].zero_()

    @torch.inference_mode()
    def decode(self, token):
        """Feed one token. Returns (next greedy token int32 [1], logits fp32 [V]), valid until the next call."""
        result = self.decoder.step(int(token), self.length)
        self.length += 1
        return result

    @torch.inference_mode()
    def prefill(self, ids, chunk=8192):
        """Feed a 1-D tensor of tokens in chunks. Returns the logits fp32 [V] after the last one."""
        ids = ids.to("cuda").long().reshape(-1)
        if ids.numel() == 0 or self.length + ids.numel() > self.max_context:
            raise ValueError(f"need 1 to {self.max_context - self.length} tokens, got {ids.numel()}")
        try:
            for part in ids.split(chunk):
                h = self.embed[part].float()
                for layer in self.layers:
                    x = self.kernels.norm(h, layer["ln1"])
                    mix = self._attention if "qg" in layer else self._delta
                    h = h + mix(layer, x).float()
                    x = self.kernels.norm(h, layer["ln2"])
                    h = h + self._moe(layer, x).float()
                self.length += part.numel()
        except BaseException:
            self.reset()  # some layers have advanced and others not; that state cannot be continued
            raise
        return F.linear(rms_norm(h[-1:], self.norm).bfloat16(), self.embed)[0].float()

    def _delta(self, layer, x):
        qkv, z, beta, a = F.linear(x, layer["inputs"]).split([6144, 2048, 16, 16], dim=1)
        mixed = self.kernels.delta(
            qkv.contiguous(), z.contiguous(), a.float().contiguous(), beta.float().contiguous(), layer["conv"],
            layer["dt"], layer["neg_a"], layer["gnorm"], layer["conv_state"], layer["state"])
        return F.linear(mixed, layer["out"])

    def _attention(self, layer, x):
        T, past = x.shape[0], self.length
        total = past + T
        qg, k, v = F.linear(x, layer["inputs"]).split([4096, 512, 512], dim=1)
        q, gate = qg.reshape(T, 8, 512).split(256, dim=-1)
        k, v = k.reshape(T, 2, 256), v.reshape(T, 2, 256)
        positions = torch.arange(past, total, device="cuda")
        q = rope(rms_norm(q, layer["qn"]).transpose(0, 1), positions).bfloat16()
        k = rope(rms_norm(k, layer["kn"]).transpose(0, 1), positions).bfloat16()
        layer["key_cache"][:, past:total] = k
        layer["value_cache"][:, :, past:total] = v.permute(1, 2, 0)
        if past == 0:
            # contiguous copies keep SDPA on its flash backend
            keys, values = (t[None].repeat_interleave(4, dim=1) for t in (k, v.transpose(0, 1)))
            out = F.scaled_dot_product_attention(q[None], keys, values, is_causal=True)[0]
        else:
            keys = layer["key_cache"][:, :total].repeat_interleave(4, dim=0)
            values = layer["value_cache"][:, :, :total].transpose(1, 2).repeat_interleave(4, dim=0)
            # query i sits at position past + i and sees positions 0..past+i
            mask = torch.ones(T, total, dtype=torch.bool, device="cuda").tril(past)
            out = F.scaled_dot_product_attention(q[None], keys[None], values[None], attn_mask=mask)[0]
        out = out.transpose(0, 1).float() * torch.sigmoid(gate.float())
        return F.linear(out.reshape(T, 2048).bfloat16(), layer["op"])

    def _moe(self, layer, x):
        probs = torch.softmax(F.linear(x, layer["router"]).float(), dim=-1)
        top, ids = probs.topk(12, dim=-1)
        weights = top / top.sum(-1, keepdim=True)
        gate, up = F.linear(x, layer["shared_gate_up"]).chunk(2, dim=-1)
        shared = F.linear(F.silu(gate) * up, layer["shared_down"])
        out = shared.float() * torch.sigmoid(F.linear(x, layer["shared_gate"]).float())
        return out + self.kernels.grouped_moe(x, layer["gate_up"], layer["down"], ids.contiguous(),
                                              weights.contiguous())

    def generate(self, prompt_ids, max_new_tokens):
        """Greedy continuation of a new sequence. Returns a list of token ids."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        self.reset()
        token = int(self.prefill(prompt_ids).argmax())
        out = [token]
        for _ in range(max_new_tokens - 1):
            token = int(self.decode(token)[0])
            if token >= self.embed.shape[0]:
                raise RuntimeError("no logit is a number; the model state is corrupt")
            out.append(token)
        return out
