"""The standalone runner against transformers in fp32 on the real checkpoint.

QWEN35_DIR=/path/to/converted/model pytest test_qwen35_runner.py   (skipped without CUDA or QWEN35_DIR)
The reference runs on the CPU and needs about 10 GB of RAM.
"""
import os

import pytest
import torch

PROMPT = ("The history of computing spans many centuries. Early machines were mechanical, and later ones used "
          "vacuum tubes before transistors arrived. Today a single graphics card performs trillions of")


@pytest.fixture(scope="module")
def case(cuda):
    path = os.environ.get("QWEN35_DIR")
    if not path:
        pytest.skip("set QWEN35_DIR to the converted model directory")
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

    from qwen35_runner import Qwen35Runner

    ids = AutoTokenizer.from_pretrained(path)(PROMPT, return_tensors="pt").input_ids[0]
    # the converted names match the transformers text model, so it loads them directly
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(path, dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    long_ids = ids.repeat(10)
    with torch.inference_mode():
        reference = model(ids[None], use_cache=False).logits[0]
        long_reference = model(long_ids[None], use_cache=False, logits_to_keep=8).logits[0]
    del model
    return Qwen35Runner(path, max_context=len(long_ids)), ids, reference, long_ids, long_reference


# Decode keeps fp32 activations and stays close to fp32. Prefill runs in bf16: over every prefix of the short
# prompt, transformers in bf16 scores a cosine of 0.9837 at worst against fp32, so the bound is looser.
DECODE, PREFILL = 0.999, 0.98


def _close(logits, reference, cosine):
    logits, reference = logits.float().cpu(), reference.float()
    assert torch.nn.functional.cosine_similarity(logits, reference, dim=0) > cosine
    first, second = reference.topk(2).values.tolist()
    if first - second > 0.05:  # closer than this is a tie that rounding may flip
        assert int(logits.argmax()) == int(reference.argmax())


def test_decode_kernel_matches_reference(case):
    runner, ids, reference = case[:3]
    runner.reset()
    for position, token in enumerate(ids.tolist()):
        next_token, logits = runner.decode(token)
        _close(logits, reference[position], DECODE)
        assert int(next_token) == int(logits.argmax())


@pytest.mark.parametrize("chunk", [2048, 7, 2, 1])
def test_prefill_matches_reference(case, chunk):
    runner, ids, reference = case[:3]
    runner.reset()
    _close(runner.prefill(ids, chunk=chunk), reference[-1], PREFILL)


def test_decode_continues_from_prefill(case):
    runner, ids, reference = case[:3]
    split = len(ids) // 2
    runner.reset()
    _close(runner.prefill(ids[:split]), reference[split - 1], PREFILL)
    for position in range(split, len(ids)):
        _close(runner.decode(int(ids[position]))[1], reference[position], PREFILL)


def test_long_context_to_the_last_position(case):
    runner, _, _, ids, reference = case          # reference holds the last 8 positions; max_context == len(ids)
    runner.reset()
    split = len(ids) - 8
    runner.prefill(ids[:split], chunk=100)
    for offset, token in enumerate(ids[split:].tolist()):
        _close(runner.decode(token)[1], reference[offset], PREFILL)
    with pytest.raises(RuntimeError, match="outside the context"):
        runner.decode(0)
    with pytest.raises(ValueError, match="tokens"):
        runner.prefill(ids[:1])


def test_bad_requests_rejected(case):
    runner = case[0]
    runner.reset()
    with pytest.raises(RuntimeError, match="outside the vocabulary"):
        runner.decode(10**6)
    with pytest.raises(ValueError, match="at least 1"):
        runner.generate(torch.tensor([1]), 0)
    assert runner.length == 0
