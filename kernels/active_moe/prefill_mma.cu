// Batched prefill MoE (INT8 tensor cores) as a pybind module: the routing, the counting sort of (token, slot) pairs
// by expert, the three launches and the sum over slots. Kernels are in prefill_mma.cuh. Bank and Mat come from
// moe_common.cuh (its public interface only); batches whose weights are not Q4_K, Q5_K, Q6_K or Q8_0 fall back
// to the per-token kernel of moe_common.cuh.
#include "moe_common.cuh"
#include "prefill_mma.cuh"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {

// Row-tile and token-tile sizes the kernels assume.
constexpr int64_t TILE_ = pm::TILE;

bool mma_format(int t) { return t == pm::F_Q8_0 || t == pm::F_Q4_K || t == pm::F_Q5_K || t == pm::F_Q6_K; }

pm::PMat to_pm(const Mat& m, bool single_expert) {
    return pm::PMat{m.p, single_expert ? 0LL : m.expert_stride, m.row_stride, m.type};
}


int wstride(const Bank& b) { return pm::wstride_of(b.type); }

// Two launches over the same tile list: the routed experts (smem sized for their formats), then the shared expert,
// whose Q8_0 rows are larger. n_routed and n_shared are the pair counts; the tile counts are bounded by pairs / TILE
// plus one per expert.
template <bool GU>
void launch_tiles(pm::Args a, int64_t n_routed, int64_t n_shared, int64_t E, int64_t row_tiles, int ws_routed,
                  int ws_shared, cudaStream_t stream) {
    a.shared_launch = 0;
    a.wstride = ws_routed;
    pm::tile_kernel<GU><<<((n_routed + TILE_ - 1) / TILE_ + E) * row_tiles, pm::NTHREADS, pm::smem_bytes(ws_routed), stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    a.shared_launch = 1;
    a.wstride = ws_shared;
    pm::tile_kernel<GU><<<((n_shared + TILE_ - 1) / TILE_) * row_tiles, pm::NTHREADS, pm::smem_bytes(ws_shared), stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Returns (y fp32 [T, H], ids int32 [T, K], wts fp32 [T, K+1]): the routes used (highest probability first, shared
// expert's weight last). Routing is the same softmax, top-K and renormalization as moe_testlib.route; ties go to
// torch.topk's order.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prefill_forward(
        torch::Tensor x, std::array<Bank, 3> routed, std::array<Bank, 3> shared,
        torch::Tensor router, torch::Tensor shared_gate, int64_t K) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.dim() == 2,
                "x must be a 2-D contiguous fp32 CUDA tensor [T, H]");
    const Bank &gate = routed[0], &up = routed[1], &down = routed[2];
    const int64_t H = gate.cols, I = gate.rows, E = gate.experts, T = x.size(0), S = K + 1;
    TORCH_CHECK(x.size(1) == H, "x must have H = ", H, " columns, got ", x.size(1));
    TORCH_CHECK(up.rows == I && up.cols == H && up.experts == E, "up must match gate");
    TORCH_CHECK(down.rows == H && down.cols == I && down.experts == E, "down must be [E, H, I]");
    for (const Bank& b : shared) TORCH_CHECK(b.experts == 1, "shared banks hold one expert");
    TORCH_CHECK(shared[0].rows == I && shared[0].cols == H && shared[1].rows == I && shared[1].cols == H &&
                shared[2].rows == H && shared[2].cols == I, "shared expert shapes must match the routed ones");
    TORCH_CHECK(K >= 1 && K <= E, "K must be in [1, E], got ", K);
    TORCH_CHECK(router.is_cuda() && router.is_contiguous() && router.scalar_type() == torch::kFloat32 &&
                router.dim() == 2 && router.size(0) == E && router.size(1) == H, "router must be fp32 [E, H]");
    TORCH_CHECK(shared_gate.is_cuda() && shared_gate.is_contiguous() && shared_gate.scalar_type() == torch::kFloat32 &&
                shared_gate.numel() == H, "shared_gate must be fp32 with H entries");

    const auto f32 = x.options();
    const auto i64 = x.options().dtype(torch::kInt64);

    // Router: softmax over E, top-K, renormalized; the shared expert's sigmoid gate last.
    auto probs = at::softmax(at::matmul(x, router.t()), 1);
    auto tk = at::topk(probs, K, 1);
    auto top_w = std::get<0>(tk);
    auto top_i = std::get<1>(tk);
    top_w = top_w / top_w.sum(1, true);
    auto sg = at::sigmoid(at::matmul(x, shared_gate.unsqueeze(1)));
    auto wts = at::cat({top_w, sg}, 1).contiguous();                              // [T, S]
    auto ids = at::cat({top_i, at::full({T, 1}, E, i64)}, 1).contiguous();        // [T, S], shared expert id = E
    auto ids32 = top_i.to(torch::kInt32).contiguous();
    auto y = torch::zeros({T, H}, f32);
    if (T == 0) return {y, ids32, wts};

    bool use_mma = H % 256 == 0 && I % 256 == 0 && I % pm::RT == 0 && H % pm::RT == 0;
    for (const Bank* b : std::array<const Bank*, 6>{&gate, &up, &down, &shared[0], &shared[1], &shared[2]})
        use_mma = use_mma && mma_format(b->type);
    if (!use_mma) {
        // Per-token fallback with the same routes (ids path of moe_common.cuh).
        for (int64_t t = 0; t < T; t++)
            y[t].copy_(moe_forward(x[t], routed, shared, ids32[t].contiguous(), wts[t].contiguous()));
        return {y, ids32, wts};
    }

    // Counting sort of the T*S (token, slot) pairs by expert (stable, so ties keep token order).
    const int64_t P = T * S;
    auto flat = ids.reshape({-1});
    auto perm = std::get<1>(at::sort(flat, /*stable=*/true, /*dim=*/0, /*descending=*/false));
    auto cnt = at::bincount(flat, c10::nullopt, E + 1);                           // [E+1]
    auto zero1 = at::zeros({1}, i64);
    auto pair_off = at::cat({zero1, at::cumsum(cnt, 0)}).to(torch::kInt32).contiguous();   // [E+2]
    auto tiles = (cnt + (TILE_ - 1)) / TILE_;
    auto tile_ptr = at::cat({zero1, at::cumsum(tiles, 0)}).to(torch::kInt32).contiguous(); // [E+2]
    auto perm32 = perm.to(torch::kInt32).contiguous();
    auto wsorted = wts.reshape({-1}).index_select(0, perm).contiguous();          // [P]

    // Quantized activations of the tokens (rows of x) and of the sorted act rows.
    auto xq = torch::empty({T, H}, x.options().dtype(torch::kInt8));
    auto xr = torch::empty({T, H}, x.options().dtype(torch::kInt8));
    auto xsc = torch::empty({T, H / 16 * 2}, f32);
    auto act = torch::empty({P, I}, f32);
    auto aq = torch::empty({P, I}, x.options().dtype(torch::kInt8));
    auto ar = torch::empty({P, I}, x.options().dtype(torch::kInt8));
    auto asc = torch::empty({P, I / 16 * 2}, f32);
    auto out = torch::empty({P, H}, f32);

    auto stream = at::cuda::getCurrentCUDAStream();
    pm::quant_rows<<<T, pm::NTHREADS, 0, stream>>>(x.data_ptr<float>(), (int)H, xq.data_ptr<int8_t>(),
                                                   xr.data_ptr<int8_t>(), reinterpret_cast<float2*>(xsc.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    pm::Args a{};
    a.gr = to_pm(as_mat(gate), false);
    a.ur = to_pm(as_mat(up), false);
    a.dr = to_pm(as_mat(down), false);
    a.gs = to_pm(as_mat(shared[0]), true);
    a.us = to_pm(as_mat(shared[1]), true);
    a.ds = to_pm(as_mat(shared[2]), true);
    a.perm = perm32.data_ptr<int>();
    a.pair_off = pair_off.data_ptr<int>();
    a.tile_ptr = tile_ptr.data_ptr<int>();
    a.E = (int)E;
    a.S = (int)S;

    // Gate and up: act[p][i] = silu(gate_i . x) * (up_i . x) for the tokens of sorted row p.
    a.q1 = xq.data_ptr<int8_t>();
    a.q2 = xr.data_ptr<int8_t>();
    a.qs = reinterpret_cast<const float2*>(xsc.data_ptr<float>());
    a.rowlen = (int)H;
    a.outw = (int)I;
    a.gather = 1;
    a.out = act.data_ptr<float>();
    a.wsorted = nullptr;
    static const bool attr_set = [] {  // more than 48 KB of dynamic shared memory needs the opt-in
        C10_CUDA_CHECK(cudaFuncSetAttribute(pm::tile_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pm::smem_bytes(272)));
        C10_CUDA_CHECK(cudaFuncSetAttribute(pm::tile_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pm::smem_bytes(272)));
        return true;
    }();
    (void)attr_set;
    launch_tiles<true>(a, T * K, T, E, I / pm::RT, std::max(wstride(gate), wstride(up)),
                       std::max(wstride(shared[0]), wstride(shared[1])), stream);

    pm::quant_rows<<<P, pm::NTHREADS, 0, stream>>>(act.data_ptr<float>(), (int)I, aq.data_ptr<int8_t>(),
                                                   ar.data_ptr<int8_t>(), reinterpret_cast<float2*>(asc.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Down: out[orig(p)][j] = w_p * (down_j . act_p). Every original pair is written exactly once.
    a.q1 = aq.data_ptr<int8_t>();
    a.q2 = ar.data_ptr<int8_t>();
    a.qs = reinterpret_cast<const float2*>(asc.data_ptr<float>());
    a.rowlen = (int)I;
    a.outw = (int)H;
    a.gather = 0;
    a.out = out.data_ptr<float>();
    a.wsorted = wsorted.data_ptr<float>();
    launch_tiles<false>(a, T * K, T, E, H / pm::RT, wstride(down), wstride(shared[2]), stream);

    // Sum over the S slots of each token (routed experts, then the shared expert).
    y = out.view({T, S, H}).sum(1);
    return {y, ids32, wts};
}

// Python passes each bank as (tensor, ggml type, rows, cols) and the Bank is built here. Bank is not registered
// with pybind11: moe_common.cuh's active_moe module already registers the same C++ type, and pybind11 allows
// one registration per type per process.
static Bank bank_from_py(const py::handle& h, const char* what) {
    const py::tuple tp = py::reinterpret_borrow<py::tuple>(h);
    TORCH_CHECK(tp.size() == 4, what, " entries are (tensor, type, rows, cols)");
    return Bank(tp[0].cast<torch::Tensor>(), tp[1].cast<int>(), tp[2].cast<int64_t>(), tp[3].cast<int64_t>());
}

static std::array<Bank, 3> banks_from_py(const py::sequence& seq, const char* what) {
    TORCH_CHECK(py::len(seq) == 3, what, " must hold three (tensor, type, rows, cols) tuples");
    return {bank_from_py(seq[0], what), bank_from_py(seq[1], what), bank_from_py(seq[2], what)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("BF16") = (int)T_BF16;
    m.attr("Q8_0") = (int)T_Q8_0;
    m.attr("Q4_K") = (int)T_Q4_K;
    m.attr("Q5_K") = (int)T_Q5_K;
    m.attr("Q6_K") = (int)T_Q6_K;
    m.def("prefill",
          [](torch::Tensor x, py::sequence routed, py::sequence shared, torch::Tensor router,
             torch::Tensor shared_gate, int64_t K) {
              return prefill_forward(x, banks_from_py(routed, "routed"), banks_from_py(shared, "shared"), router,
                                     shared_gate, K);
          },
          py::arg("x"), py::arg("routed"), py::arg("shared"), py::arg("router"), py::arg("shared_gate"), py::arg("K"),
          "batched MoE for T tokens. x: fp32 [T, H]; routed, shared: (gate, up, down), each (uint8 tensor, ggml type, "
          "rows, cols) with the per-expert shape; router: fp32 [E, H]; shared_gate: fp32 [H]. Returns (y fp32 [T, H], "
          "ids int32 [T, K], wts fp32 [T, K+1]).");
}
