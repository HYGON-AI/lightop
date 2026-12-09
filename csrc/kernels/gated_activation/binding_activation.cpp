// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Sole binding owner for the activation, gated-activation, and dropout family.

#include <ATen/ATen.h>
#include <torch/extension.h>
#include <c10/macros/Macros.h>
#include <optional>
#include <tuple>
#include <vector>

namespace at::native {
Tensor drop_path_forward_autograd(const Tensor& x, double p, bool training, bool scale_by_keep);
Tensor fuse_add_dropout_forward_autograd(const Tensor& x, const Tensor& y, double rate, bool training);
std::tuple<Tensor, Tensor> fused_relu_dropout_forward(const Tensor& self, const double& p, const bool& use_relu, const bool& training);
Tensor fused_relu_dropout_backward(Tensor& grad, Tensor& mask);
Tensor fused_bias_gelu_forward(const Tensor& x, const Tensor& bias);
std::tuple<Tensor, Tensor> fused_bias_gelu_backward(const Tensor& x, const Tensor& bias, const Tensor& grad);
Tensor FusedBiasSwiGLU_forward_gpu(Tensor in, Tensor bias);
std::vector<Tensor> FusedBiasSwiGLU_backward_gpu(Tensor out_grad, Tensor in, Tensor bias);
std::tuple<Tensor, Tensor> fuse_bias_dropout_add_forward(const Tensor& x, const Tensor& bias, const Tensor& residual, double droprate, bool training);
std::tuple<Tensor, Tensor> fuse_bias_dropout_add_backward(const Tensor& grad, const Tensor& mask, double droprate);

void fuse_silu_mul_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, torch::optional<torch::Tensor>& num_local_tokens_tensor, int topK, int expert_m, torch::optional<torch::Tensor>& expert_ids);
void fuse_silu_mul_clamp_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, double limit, bool use_gelu, const c10::optional<torch::Tensor>& smooth_scale, const c10::optional<torch::Tensor>& num_local_tokens_tensor = c10::nullopt, int expect_m = -1, bool round_silu = true);
void fuse_silu_mul_clamp_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, double limit, const torch::Tensor& mask_m, int expect_m, bool use_gelu, const c10::optional<torch::Tensor>& smooth_scale, bool round_silu);
void fuse_silu_mul_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, torch::optional<torch::Tensor>& tokens_per_expert, torch::optional<torch::Tensor>& num_local_tokens_tensor, int topK, int expert_m);
void fuse_situ_mul_quant_contiguous(torch::Tensor& input, torch::Tensor& out, torch::Tensor& scales, double situ_beta, double situ_linear_beta);
void fuse_situ_mul_quant_ep(torch::Tensor& input, torch::Tensor& out, torch::Tensor& scales, torch::Tensor& masked_m, double situ_beta, double situ_linear_beta, int64_t expect_m);
void fuse_silu_mul_fp8_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, const int fp8type, torch::optional<torch::Tensor>& num_local_tokens_tensor, int topK, int expert_m, torch::optional<torch::Tensor>& expert_ids, float limit = -1.0f, bool per_token_scale = false);
void swiglu_oai_fp8_quant_masked(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, int64_t, int64_t);
void swiglu_oai_fp8_quant_masked_flat(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, int64_t, int64_t);
void fuse_silu_mul_fp8_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, const int fp8type, torch::optional<torch::Tensor>& tokens_per_expert, torch::optional<torch::Tensor>& num_local_tokens_tensor, int topK, int expert_m, float limit);
void fuse_silu_and_mul(torch::Tensor& input, torch::Tensor& out);
void fuse_silu_and_mul_ep(torch::Tensor& input, torch::Tensor& out, const torch::Tensor& mask_m, int expect_m);

void silu_and_mul_opt(torch::Tensor& out, torch::Tensor& input);
void gelu_and_mul_opt(torch::Tensor& out, torch::Tensor& input);
void gelu_tanh_and_mul_opt(torch::Tensor& out, torch::Tensor& input);
void relu2_opt(torch::Tensor& out, torch::Tensor& input);
// Elementwise activations: gelu/silu reuse the functors in
// kernels/activation_kernels_opt.cu; log is a natural-log operator.
Tensor gelu_opt(const Tensor& input, c10::string_view approximate);
Tensor gelu_opt_out(const Tensor& input, Tensor& output, c10::string_view approximate);
Tensor silu_opt(const Tensor& input);
Tensor silu_opt_out(const Tensor& input, Tensor& output);
Tensor log_opt(const Tensor& input);
Tensor log_opt_out(const Tensor& input, Tensor& output);
Tensor activation_silu(const Tensor& input, const std::optional<Tensor>& out);
Tensor activation_gelu(const Tensor& input, c10::string_view approximate, const std::optional<Tensor>& out);

void swiglu_oai_build_gate_table(torch::Tensor&, double, double);
void swiglu_oai_build_int8_quant_table(torch::Tensor&);
void swiglu_oai_int8_quant_contiguous_tables(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, double, double, double);
void swiglu_oai_int8_quant_contiguous_block_tables(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, double, double, double, int64_t, int64_t);
void swiglu_oai_int8_quant_contiguous_direct(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, double, double, double, int64_t, int64_t);
void swiglu_oai_int8_quant_masked_flat_tables(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, double, double, double, int64_t, int64_t);
void swiglu_oai_int8_quant_contiguous(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double);
void swiglu_oai_int8_quant_vllm_contiguous(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double, const std::optional<torch::Tensor>&, int64_t);
void swiglu_oai_int8_quant_vllm_transposed(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double, const torch::Tensor&, int64_t);
void swiglu_oai_int8_quant_masked(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, double);
std::vector<torch::Tensor> swiglu_oai_fp8_quant_contiguous(const torch::Tensor& input, double alpha, double beta, double limit);
}  // namespace at::native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("droppath_forward_autograd", &at::native::drop_path_forward_autograd, "droppath forward");
  m.def("add_dropout_forward_autograd", &at::native::fuse_add_dropout_forward_autograd, "fused_dropout forward");
  m.def("relu_dropout_forward", &at::native::fused_relu_dropout_forward, "fused_relu_dropout forward");
  m.def("relu_dropout_backward", &at::native::fused_relu_dropout_backward, "fused_relu_dropout backward");
  m.def("bias_gelu_forward", &at::native::fused_bias_gelu_forward, "fused_bias_gelu forward");
  m.def("bias_gelu_backward", &at::native::fused_bias_gelu_backward, "fused_bias_gelu backward");
  m.def("FusedBiasSwiGLU_forward", &at::native::FusedBiasSwiGLU_forward_gpu, "fused bias SwiGLU forward for gpu");
  m.def("FusedBiasSwiGLU_backward", &at::native::FusedBiasSwiGLU_backward_gpu, "fused bias SwiGLU backward for gpu");
  m.def("bias_dropout_add_forward", &at::native::fuse_bias_dropout_add_forward, "fuse_bias_dropout_add forward");
  m.def("bias_dropout_add_backward", &at::native::fuse_bias_dropout_add_backward, "fuse_bias_dropout_add backward");

  m.def("fuse_silu_mul_quant", &at::native::fuse_silu_mul_quant, "fuse_silu_mul_quant");
  m.attr("SILU_CLAMP_QUANT_ROUNDING_VERSION") = 2;
  m.def(
      "fuse_silu_mul_clamp_quant",
      &at::native::fuse_silu_mul_clamp_quant,
      "fuse_silu_mul_clamp_quant",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("limit"),
      py::arg("use_gelu") = false,
      py::arg("smooth_scale") = py::none(),
      py::arg("num_local_tokens_tensor") = py::none(),
      py::arg("expect_m") = -1,
      py::arg("round_silu") = true);
  m.def(
      "fuse_silu_mul_clamp_quant_ep",
      &at::native::fuse_silu_mul_clamp_quant_ep,
      "fuse_silu_mul_clamp_quant_ep",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("limit"),
      py::arg("mask_m"),
      py::arg("expect_m") = -1,
      py::arg("use_gelu") = false,
      py::arg("smooth_scale") = py::none(),
      py::arg("round_silu") = true);
  m.def("fuse_silu_mul_quant_ep", &at::native::fuse_silu_mul_quant_ep, "fuse_silu_mul_quant_ep");
  m.def(
      "fuse_situ_mul_quant_contiguous",
      &at::native::fuse_situ_mul_quant_contiguous,
      "fuse_situ_mul_quant_contiguous (kimi k3 softcap-glu + per-token int8 quant, contiguous)");
  m.def(
      "fuse_situ_mul_quant_ep",
      (void (*)(torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, int64_t))&at::native::fuse_situ_mul_quant_ep,
      "fuse_situ_mul_quant_ep (kimi k3 softcap-glu + per-token int8 quant, ep-masked; expect_m grid clamp)",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("masked_m"),
      py::arg("situ_beta"),
      py::arg("situ_linear_beta"),
      py::arg("expect_m") = -1);
  m.def(
      "fuse_silu_mul_fp8_quant",
      &at::native::fuse_silu_mul_fp8_quant,
      "fuse_silu_mul_fp8_quant",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("fp8type"),
      py::arg("num_local_tokens_tensor"),
      py::arg("topK"),
      py::arg("expert_m"),
      py::arg("expert_ids"),
      py::arg("limit") = -1.0f,
      py::arg("per_token_scale") = false);
  m.def("swiglu_oai_fp8_quant_masked", &at::native::swiglu_oai_fp8_quant_masked, "Masked OAI SwiGLU with FP32 row-FP8 quantization");
  m.def("swiglu_oai_fp8_quant_masked_flat", &at::native::swiglu_oai_fp8_quant_masked_flat, "OAI row-FP8 quantization using live rows of 16 experts");
  m.def("fuse_silu_mul_fp8_quant_ep", &at::native::fuse_silu_mul_fp8_quant_ep, "fuse_silu_mul_fp8_quant_ep");
  m.def("fuse_silu_and_mul", &at::native::fuse_silu_and_mul, "fuse_silu_and_mul");
  m.def("fuse_silu_and_mul_ep", &at::native::fuse_silu_and_mul_ep, "fuse_silu_and_mul_ep");

  m.def("silu_and_mul_opt", &at::native::silu_and_mul_opt, "silu_and_mul_opt");
  m.def("gelu_and_mul_opt", &at::native::gelu_and_mul_opt, "gelu_and_mul_opt");
  m.def("gelu_tanh_and_mul_opt", &at::native::gelu_tanh_and_mul_opt, "gelu_tanh_and_mul_opt");
  m.def("relu2_opt", &at::native::relu2_opt, "relu2_opt");
  m.def("gelu_opt", &at::native::gelu_opt, "gelu_opt", py::arg("input"), py::arg("approximate") = "none");
  m.def("gelu_opt_out", &at::native::gelu_opt_out, "gelu_opt_out",
        py::arg("input"), py::arg("output"), py::arg("approximate") = "none");
  m.def("silu_opt", &at::native::silu_opt, "silu_opt");
  m.def("silu_opt_out", &at::native::silu_opt_out, "silu_opt_out");
  m.def("log_opt", &at::native::log_opt, "log_opt");
  m.def("log_opt_out", &at::native::log_opt_out, "log_opt_out");
  m.def("activation_silu", &at::native::activation_silu, "Elementwise SiLU");
  m.def("activation_gelu", &at::native::activation_gelu, "Elementwise GELU");

  m.def("swiglu_oai_build_gate_table", &at::native::swiglu_oai_build_gate_table);
  m.def("swiglu_oai_build_int8_quant_table", &at::native::swiglu_oai_build_int8_quant_table);
  m.def("swiglu_oai_int8_quant_contiguous_tables", &at::native::swiglu_oai_int8_quant_contiguous_tables);
  m.def("swiglu_oai_int8_quant_contiguous_block_tables", &at::native::swiglu_oai_int8_quant_contiguous_block_tables);
  m.def("swiglu_oai_int8_quant_contiguous_direct", &at::native::swiglu_oai_int8_quant_contiguous_direct);
  m.def("swiglu_oai_int8_quant_masked_flat_tables", &at::native::swiglu_oai_int8_quant_masked_flat_tables);
  m.def("swiglu_oai_int8_quant_contiguous", &at::native::swiglu_oai_int8_quant_contiguous, "BF16-rounded OAI row INT8 quantization");
  m.def("swiglu_oai_int8_quant_vllm_contiguous", &at::native::swiglu_oai_int8_quant_vllm_contiguous,
        "BF16-rounded OAI row INT8 quantization using the vLLM scale contract",
        py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("alpha"),
        py::arg("beta"), py::arg("limit"), py::arg("gate_table"), py::arg("block_threads") = 384);
  m.def("swiglu_oai_int8_quant_vllm_transposed", &at::native::swiglu_oai_int8_quant_vllm_transposed);
  m.def("swiglu_oai_int8_quant_masked", &at::native::swiglu_oai_int8_quant_masked, "Masked BF16-rounded OAI row INT8 quantization with zero/unit padding");
  m.def(
      "swiglu_oai_fp8_quant_contiguous",
      &at::native::swiglu_oai_fp8_quant_contiguous,
      "Contiguous BF16 OAI activation and per-token E4M3FN quantization",
      pybind11::arg("input"),
      pybind11::arg("alpha") = 1.702,
      pybind11::arg("beta") = 1.0,
      pybind11::arg("limit") = 7.0);
}
