"""Qwen3.5 text MoE in SGLang with single-token decode of the routed experts on the krata kernel.

Router, shared expert, attention and every batch of more than one token stay on stock SGLang.
"""
import logging

from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.models import qwen3_5_text as stock

from load_ext import load_ext

logger = logging.getLogger(__name__)


def kernel_experts(ext, stock_func):
    """A SGLang fused MoE func for one layer: the kernel for one token, stock_func for anything larger."""
    banks = {}

    def run(dispatch_output, quant_info, runner_config):
        x = dispatch_output.hidden_states
        if x.shape[0] != 1:
            return stock_func(dispatch_output, quant_info, runner_config)
        w13, w2 = quant_info.w13_weight, quant_info.w2_weight
        key = (w13.data_ptr(), w2.data_ptr())
        if key not in banks:
            if quant_info.fuse_swiglu_interleaved:
                raise RuntimeError("the krata kernel needs gate rows before up rows, not interleaved")
            _, rows, hidden = w13.shape
            gate, up = ext.Bank(w13.data, ext.BF16, rows, hidden).split_rows(rows // 2)
            banks[key] = (gate, up, ext.Bank(w2.data, ext.BF16, hidden, rows // 2))
            logger.info("krata kernel bound to a MoE layer, experts %s", tuple(w13.shape))
        weights, ids, _ = dispatch_output.topk_output
        y = ext.forward_routed(x[0].float(), banks[key], ids[0].contiguous(), weights[0].float().contiguous())
        return StandardCombineInput(hidden_states=y.to(x.dtype).unsqueeze(0))

    return run


class Qwen3_5MoeForCausalLM(stock.Qwen3_5MoeForCausalLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        runners = [m.quant_method.runner for m in self.modules() if hasattr(getattr(m, "quant_method", None), "runner")]
        runners = [r for r in runners if r is not None and r.fused_func is not None]
        # A partial or empty swap would benchmark stock code under the kernel's name.
        if len(runners) != self.config.num_hidden_layers:
            raise RuntimeError(f"found {len(runners)} MoE runners for {self.config.num_hidden_layers} layers")
        ext = load_ext()  # built here, in the process that runs the model
        for runner in runners:
            runner.fused_func = kernel_experts(ext, runner.fused_func)


EntryClass = Qwen3_5MoeForCausalLM
