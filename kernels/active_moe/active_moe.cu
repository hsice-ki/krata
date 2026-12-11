// The one pybind module: fused active-expert MoE decode step over bf16 or GGUF-quantized experts.
// Kernel, format table and launcher live in moe_common.cuh.
#include "moe_common.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    py::class_<Bank>(m, "Bank")
        .def(py::init<torch::Tensor, int, int64_t, int64_t>(),
             py::arg("data"), py::arg("type"), py::arg("rows"), py::arg("cols"))
        .def("split_rows", &Bank::split_rows, py::arg("n"))
        .def_readonly("type", &Bank::type)
        .def_readonly("rows", &Bank::rows)
        .def_readonly("cols", &Bank::cols)
        .def_readonly("experts", &Bank::experts);
    m.attr("BF16") = (int)T_BF16;
    m.attr("Q8_0") = (int)T_Q8_0;
    m.attr("Q4_K") = (int)T_Q4_K;
    m.attr("Q5_K") = (int)T_Q5_K;
    m.attr("Q6_K") = (int)T_Q6_K;
    m.def("forward", &moe_forward, py::arg("x"), py::arg("routed"), py::arg("shared"),
          py::arg("ids"), py::arg("wts"),
          "fused active-expert MoE decode step. x: fp32 [H]; routed, shared: (gate, up, down) Banks; "
          "ids: int32 [K]; wts: fp32 [K+1]. Returns fp32 [H].");
    m.def("forward_routed", &moe_forward_routed, py::arg("x"), py::arg("routed"), py::arg("ids"), py::arg("wts"),
          "forward without a shared expert. ids: int32 [K]; wts: fp32 [K]; K <= 12. Returns fp32 [H].");
    m.def("forward_router", &moe_forward_router, py::arg("x"), py::arg("routed"), py::arg("shared"),
          py::arg("router"), py::arg("shared_gate"), py::arg("K"),
          "fused active-expert MoE decode step with the router inside the kernel. x: fp32 [H]; routed, shared: "
          "(gate, up, down) Banks; router: fp32 [E, H]; shared_gate: fp32 [H]; K: routed experts per token. "
          "Returns (y fp32 [H], ids int32 [K], wts fp32 [K+1]): the routes the kernel used, highest probability "
          "first, ties to the lower expert index.");
    m.def("moe_error", &moe_error, py::arg("clear") = false,
          "True if a routed id was out of [0, E) in any forward since the last clear (device-side check).");
}
