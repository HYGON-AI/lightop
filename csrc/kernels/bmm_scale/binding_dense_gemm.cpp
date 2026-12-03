// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Sole binding owner for the native dense/low-bit GEMM, BMM, and HC mix family.

#include <ATen/ATen.h>
#include <torch/extension.h>
#include <c10/macros/Macros.h>
#include <optional>
#include <tuple>
#include <vector>

namespace at::native {
std::vector<Tensor> hc_cast_mean_square(const Tensor& x);
std::optional<Tensor> hc_mix_stats(const Tensor& x, const Tensor& w, double eps);
std::tuple<Tensor, Tensor, Tensor> hc_mix_stats_sinkhorn_bf16x3(const Tensor&, const std::vector<Tensor>&, const Tensor&, const Tensor&, int64_t, double, double, int64_t);
std::tuple<Tensor, Tensor, Tensor> hc_mix_stats_sinkhorn_deepgemm(const Tensor&, const std::vector<Tensor>&, const Tensor&, const Tensor&, int64_t, double, double, int64_t);
Tensor fused_linear_bias_forward_autograd(const Tensor& input, const Tensor& weight, const Tensor& bias);
Tensor fused_bmm(torch::Tensor x, torch::Tensor w, torch::Tensor output, torch::Tensor x_scale, torch::Tensor w_scale, std::optional<torch::Tensor> bias, torch::Dtype dtype, bool transpose_bm, bool transpose_bm_in, int mode);
Tensor gemm_opt(const Tensor& x, const Tensor& y, c10::optional<at::ScalarType> out_dtype);
Tensor gemm_w4_a16(const Tensor& x, const Tensor& y, const Tensor& scale_m, const Tensor& zero_m);
Tensor w4_to_w16(const Tensor& x, const Tensor& scale_m, const Tensor& zero_m);
Tensor gemm_w8_a16_fp8_colmajor(const Tensor& x, const Tensor& y, const Tensor& scale, int warps, int n_per_block, int splitk);
void fp8to16(Tensor& ret, const Tensor& x, const Tensor& scale);
Tensor gemm_w8_a8_smooth_colmajor(const Tensor& x, const Tensor& y, const Tensor& scale_a, const Tensor& scale_b, const std::optional<Tensor> bias, at::ScalarType out_dtype, int warps, int n_per_block, int n_per_warp, int splitk, bool use_n_warps);
void create_gemmbias_handle();
void destroy_gemmbias_handle();
void create_gemmdbias_handle();
void destroy_gemmdbias_handle();
torch::Tensor dpskv4_hc_head_fused(torch::Tensor mixes, torch::Tensor x, torch::Tensor hc_scale, torch::Tensor hc_base, double hc_eps);
}  // namespace at::native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_linear_bias_forward_autograd", &at::native::fused_linear_bias_forward_autograd, "fused_linearbias forward autograd");
  m.def("create_gemmbias_handle", &at::native::create_gemmbias_handle, "create_gemmbias_handle");
  m.def("destroy_gemmbias_handle", &at::native::destroy_gemmbias_handle, "destroy_gemmbias_handle");
  m.def("create_gemmdbias_handle", &at::native::create_gemmdbias_handle, "create_gemmdbias_handle");
  m.def("destroy_gemmdbias_handle", &at::native::destroy_gemmdbias_handle, "destroy_gemmdbias_handle");
  m.def("fused_bmm", &at::native::fused_bmm, "fused transepose bmm transpose");
  m.def(
      "gemm_opt",
      &at::native::gemm_opt,
      "gemm_opt",
      pybind11::arg("x"),
      pybind11::arg("weight"),
      pybind11::arg("out_dtype") = pybind11::none());
  m.def("gemm_w4_a16", &at::native::gemm_w4_a16, "gemm_w4_a16");
  m.def("w4_to_w16", &at::native::w4_to_w16, "w4_to_w16");
  m.def("gemm_w8_a16_fp8_colmajor", &at::native::gemm_w8_a16_fp8_colmajor, "gemm_w8_a16_fp8_colmajor");
  m.def("fp8to16", &at::native::fp8to16, "fp8to16");
  m.def("gemm_w8_a8_smooth_colmajor", &at::native::gemm_w8_a8_smooth_colmajor, "gemm_w8_a8_smooth_colmajor");
  m.def(
      "hc_mix_stats_sinkhorn_bf16x3",
      &at::native::hc_mix_stats_sinkhorn_bf16x3,
      py::arg("x"),
      py::arg("weight_parts"),
      py::arg("scale"),
      py::arg("base"),
      py::arg("sinkhorn_iters"),
      py::arg("rms_eps"),
      py::arg("hc_eps"),
      py::arg("hc_mult") = 4);
  m.def(
      "hc_mix_stats_sinkhorn_deepgemm",
      &at::native::hc_mix_stats_sinkhorn_deepgemm,
      py::arg("x_flat"),
      py::arg("weight_parts"),
      py::arg("hc_scale"),
      py::arg("hc_base"),
      py::arg("sinkhorn_iters"),
      py::arg("rms_eps"),
      py::arg("hc_eps"),
      py::arg("hc_mult") = 4);
  m.def("hc_cast_mean_square", &at::native::hc_cast_mean_square);
  m.def(
      "hc_mix_stats",
      &at::native::hc_mix_stats,
      "RMS-normalized projection, or None when unsupported",
      py::arg("x"),
      py::arg("weight"),
      py::arg("eps") = 1e-6);
  m.def("dpskv4_hc_head_fused", &at::native::dpskv4_hc_head_fused, "dpskv4_hc_head_fused");
}
