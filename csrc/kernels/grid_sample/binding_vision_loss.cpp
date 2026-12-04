// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <array>
#include <tuple>
#include <vector>

namespace at {
namespace native {

Tensor grid_sample_forward_autograd(const Tensor& input, const Tensor& grid,
                                    int64_t interpolation_mode,
                                    int64_t padding_mode, bool align_corners);
Tensor grid_sample_forward(const Tensor& input, const Tensor& grid,
                           int64_t interpolation_mode, int64_t padding_mode,
                           bool align_corners);
std::tuple<Tensor, Tensor> grid_sample_backward(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid,
    int64_t interpolation_mode, int64_t padding_mode, bool align_corners,
    std::array<bool, 2> output_mask);
Tensor accelerate_rnnt_loss(Tensor& logits, const Tensor& targets,
                            const Tensor& logit_lengths,
                            const Tensor& target_lengths, int blank,
                            double clamp, bool compute_sum, bool compute_mean,
                            bool check_lengths);
Tensor accelerate_ctc_loss(Tensor& logits, const Tensor& targets,
                           const Tensor& logit_lengths,
                           const Tensor& target_lengths, int blank,
                           double clamp, bool logits_time_major,
                           bool compute_sum, bool compute_mean,
                           bool check_lengths);
torch::Tensor bilinear_upsample(const torch::Tensor& x,
                                const std::vector<int64_t>& output_size);
torch::Tensor bilinear_upsample_backward(
    const torch::Tensor& grad_output,
    const std::vector<int64_t>& input_size);
Tensor ms_deform_attn_cuda_forward(const Tensor& value,
                                   const Tensor& spatial_shapes,
                                   const Tensor& level_start_index,
                                   const Tensor& sampling_loc,
                                   const Tensor& attn_weight,
                                   const int im2col_step);
void ms_deform_attn_cuda_backward(
    const Tensor& value, const Tensor& spatial_shapes,
    const Tensor& level_start_index, const Tensor& sampling_loc,
    const Tensor& attn_weight, const Tensor& grad_output, Tensor& grad_value,
    Tensor& grad_sampling_loc, Tensor& grad_attn_weight,
    const int im2col_step);
torch::Tensor box_cost(const torch::Tensor& pred, const torch::Tensor& target,
                       const torch::Tensor& inst_weights,
                       const torch::Tensor& dim_weights,
                       const float cost_weight);
torch::Tensor encode_reg_t(const torch::Tensor& input,
                           const torch::Tensor& lengths);
torch::Tensor backward_polyfill_cuda(
    torch::Tensor vertices, torch::Tensor output,
    torch::Tensor nearest_edge_map, torch::Tensor grad_output,
    torch::Tensor grad_vertices, int width, int height, float inv_smoothness,
    int mode);
std::vector<torch::Tensor> forward_polyfill_cuda(
    torch::Tensor vertices, torch::Tensor output,
    torch::Tensor nearest_edge_map, int width, int height, float inv_smoothness,
    int mode);
torch::Tensor backward_polyfill_lightop(
    torch::Tensor vertices, torch::Tensor output,
    torch::Tensor nearest_edge_map, torch::Tensor grad_output,
    torch::Tensor grad_vertices, int width, int height, float inv_smoothness,
    int mode);
std::vector<torch::Tensor> forward_polyfill_lightop(
    torch::Tensor vertices, torch::Tensor output,
    torch::Tensor nearest_edge_map, int width, int height, float inv_smoothness,
    int mode);

}  // namespace native
}  // namespace at

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("grid_sample_forward_autograd",
        &at::native::grid_sample_forward_autograd,
        "grid_sample forward autograd");
  m.def("grid_sample_forward", &at::native::grid_sample_forward,
        "grid_sample forward");
  m.def("grid_sample_backward", &at::native::grid_sample_backward,
        "grid_sample backward");
  m.def("accelerate_rnnt_loss", &at::native::accelerate_rnnt_loss,
        "accelerated rnntloss");
  m.def("accelerate_ctc_loss", &at::native::accelerate_ctc_loss,
        "accelerated ctcloss");
  m.def("bilinear_upsample", &at::native::bilinear_upsample,
        "bilinear_upsample");
  m.def("bilinear_upsample_backward", &at::native::bilinear_upsample_backward,
        "bilinear_upsample_backward");
  m.def("ms_deform_attn_forward", &at::native::ms_deform_attn_cuda_forward,
        "ms_deform_attn_forward");
  m.def("ms_deform_attn_backward", &at::native::ms_deform_attn_cuda_backward,
        "ms_deform_attn_backward");
  m.def("box_cost", &at::native::box_cost, "box_cost");
  m.def("encode_reg_t", &at::native::encode_reg_t, "encode_reg_t");
  m.def("backward_polyfill_cuda", &at::native::backward_polyfill_cuda,
        "backward_polyfill_cuda");
  m.def("forward_polyfill_cuda", &at::native::forward_polyfill_cuda,
        "forward_polyfill_cuda");
  m.def("forward_polyfill_lightop", &at::native::forward_polyfill_lightop,
        "forward_polyfill_lightop");
  m.def("backward_polyfill_lightop", &at::native::backward_polyfill_lightop,
        "backward_polyfill_lightop");
}
