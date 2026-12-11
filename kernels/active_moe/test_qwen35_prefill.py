"""The prefill kernels of qwen35_prefill.cu against plain fp32 torch on random weights. Skipped without CUDA."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def kernels(cuda):
    from load_ext import load_qwen35_prefill_ext

    return load_qwen35_prefill_ext()


def rand(*shape, scale=1.0):
    return torch.randn(*shape, device="cuda") * scale


def relative_error(got, reference):
    return float((got.float() - reference).norm() / reference.norm())


# one token; tiles that are partly filled, exactly full and one over; experts that no token routes to
@pytest.mark.parametrize("tokens,experts", [(1, 32), (5, 32), (64, 12), (65, 12), (700, 32), (300, 14), (4096, 13)])
def test_grouped_moe(kernels, tokens, experts):
    torch.manual_seed(tokens)
    x = rand(tokens, 2048).bfloat16()
    gate_up = rand(32, 384, 2048, scale=2048 ** -0.5).bfloat16()
    down = rand(32, 2048, 192, scale=192 ** -0.5).bfloat16()
    ids = rand(tokens, experts).topk(12).indices
    weights = torch.softmax(rand(tokens, 12), -1)

    got = kernels.grouped_moe(x, gate_up, down, ids, weights)

    reference = torch.zeros(tokens, 2048, device="cuda")
    for e in range(32):
        token, slot = torch.where(ids == e)
        gate, up = F.linear(x[token].float(), gate_up[e].float()).chunk(2, -1)
        y = F.linear(F.silu(gate) * up, down[e].float())
        reference.index_add_(0, token, y * weights[token, slot, None])
    assert relative_error(got, reference) < 1e-2
    assert relative_error(got[-1], reference[-1]) < 2e-2


def test_norm(kernels):
    x, scale = rand(7, 2048, scale=3.0), 1 + rand(2048, scale=0.1)
    reference = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * scale
    assert relative_error(kernels.norm(x, scale), reference) < 1e-2


def delta_reference(raw, z, a, beta, w, conv_state, state):
    """Token by token in fp32. state: [16, 128 value, 128 key]."""
    history = conv_state.clone()
    out = []
    for t in range(raw.shape[0]):
        window = torch.cat([history, raw[t, :, None].float()], 1)
        history = window[:, 1:]
        q, k, v = F.silu((window * w["conv"]).sum(1)).split(2048)
        q = F.normalize(q.reshape(16, 128), dim=-1, eps=1e-6) / 128 ** 0.5
        k = F.normalize(k.reshape(16, 128), dim=-1, eps=1e-6)
        v = v.reshape(16, 128)
        decay = torch.exp(w["neg_a"] * F.softplus(a[t] + w["dt"]))[:, None, None]
        state = state * decay
        error = (v - torch.einsum("hji,hi->hj", state, k)) * torch.sigmoid(beta[t])[:, None]
        state = state + error[:, :, None] * k[:, None, :]
        y = torch.einsum("hji,hi->hj", state, q)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * w["gnorm"]
        out.append((y * F.silu(z[t].float().reshape(16, 128))).flatten())
    return torch.stack(out), history, state


@pytest.mark.parametrize("chunks", [(1,), (2,), (1, 1, 1, 1), (3, 40), (70, 2, 33)])
def test_delta_across_chunks(kernels, chunks):
    torch.manual_seed(sum(chunks))
    w = {"conv": rand(6144, 4, scale=0.5), "dt": rand(16), "neg_a": -torch.rand(16, device="cuda"),
         "gnorm": 1 + rand(128, scale=0.1)}
    conv_state, state = torch.zeros(6144, 3, device="cuda"), torch.zeros(16, 128, 128, device="cuda")
    ref_conv, ref_state = conv_state.clone(), state.clone()
    for tokens in chunks:
        raw, z = rand(tokens, 6144).bfloat16(), rand(tokens, 2048).bfloat16()
        a, beta = rand(tokens, 16), rand(tokens, 16)
        got = kernels.delta(raw, z, a, beta, w["conv"], w["dt"], w["neg_a"], w["gnorm"], conv_state, state)
        reference, ref_conv, ref_state = delta_reference(raw, z, a, beta, w, ref_conv, ref_state)
        assert relative_error(got, reference) < 1e-2
        assert relative_error(conv_state, ref_conv) < 1e-5
        assert relative_error(state, ref_state) < 1e-3
