// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

namespace at::native {
std::vector<torch::Tensor> minimax_qk_norm_rope(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,int64_t,bool,int64_t);
}

#if (defined(LIGHTOP_MHC_REPEAT_CP_ONLY) + defined(LIGHTOP_CP_OUTPUT_ONLY) + \
     defined(LIGHTOP_TOPK_WORKSPACE_ONLY) + defined(LIGHTOP_SPARSE_MQA_ONLY) + \
     defined(LIGHTOP_PREFILL_FUSION_ONLY)) > 1
#error "Select only one focused LightOp extension"
#endif

#if defined(LIGHTOP_MHC_REPEAT_CP_ONLY)
namespace at::native {
bool supports_mhc_repeat_cp_sglang(const torch::Tensor&, int64_t, int64_t,
                                   int64_t);
torch::Tensor mhc_repeat_cp_sglang(const torch::Tensor&, int64_t, int64_t,
                                   int64_t);
torch::Tensor& mhc_repeat_cp_sglang_out(const torch::Tensor&, int64_t, int64_t,
                                        int64_t, torch::Tensor&);
}  // namespace at::native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("supports_mhc_repeat_cp_sglang",
             &at::native::supports_mhc_repeat_cp_sglang,
             py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"),
             py::arg("cp_rank"));
  module.def("mhc_repeat_cp_sglang", &at::native::mhc_repeat_cp_sglang,
             py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"),
             py::arg("cp_rank"));
  module.def("mhc_repeat_cp_sglang_out", &at::native::mhc_repeat_cp_sglang_out,
             py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"),
             py::arg("cp_rank"), py::arg("out"));
}

#elif defined(LIGHTOP_CP_OUTPUT_ONLY)
namespace lightop::cp_output {
void interleave_rows_(at::Tensor, int64_t, const at::Tensor&);
void make_interleave_plan_(at::Tensor, int64_t, int64_t);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("interleave_rows_", &lightop::cp_output::interleave_rows_,
             py::arg("gathered"), py::arg("cp_size"), py::arg("cycle_leaders"));
  module.def("make_interleave_plan_", &lightop::cp_output::make_interleave_plan_,
             py::arg("cycle_leaders"), py::arg("rows"), py::arg("cp_size"));
}

#elif defined(LIGHTOP_TOPK_WORKSPACE_ONLY)
namespace at::native {
void dequantize_k_cache_paged_hcu(const torch::Tensor&, const torch::Tensor&, torch::Tensor&, int64_t, bool);
void dequantize_k_cache_paged_hcu_selected(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, torch::Tensor&, int64_t, bool);
torch::Tensor dsv4_dequantize_sparse_topk_out(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, torch::Tensor&, int64_t, int64_t, bool);
void dequantize_k_cache_paged_hcu_counted(
    const torch::Tensor&, const torch::Tensor&, torch::Tensor&,
    int64_t, bool, const torch::Tensor&);
std::vector<torch::Tensor> dsv4_pack_sparse_topk_workspace(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t, int64_t);
std::vector<torch::Tensor> dsv4_pack_c4_topk_workspace(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t);
}  // namespace at::native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("dequantize_k_cache_paged_hcu", &at::native::dequantize_k_cache_paged_hcu);
  module.def("dequantize_k_cache_paged_hcu_selected", &at::native::dequantize_k_cache_paged_hcu_selected,
      py::arg("cache"), py::arg("token_ids"), py::arg("selected_rows"), py::arg("valid_count"),
      py::arg("out"), py::arg("page_size"), py::arg("fp8_fnuz"));
  module.def("dsv4_dequantize_sparse_topk_out", &at::native::dsv4_dequantize_sparse_topk_out,
      py::arg("cache"), py::arg("full_ids"), py::arg("indices"), py::arg("lengths"),
      py::arg("out"), py::arg("topk"), py::arg("page_size"), py::arg("fp8_fnuz"));
  module.def("dequantize_k_cache_paged_hcu_counted",
             &at::native::dequantize_k_cache_paged_hcu_counted,
             py::arg("cache"), py::arg("token_ids"), py::arg("out"),
             py::arg("page_size"), py::arg("fp8_fnuz"), py::arg("valid_count"));
  module.def("dsv4_pack_sparse_topk_workspace",
             &at::native::dsv4_pack_sparse_topk_workspace,
             py::arg("full_ids"), py::arg("combined_indices"),
             py::arg("combined_lens"), py::arg("topk"),
             py::arg("capacity"), py::arg("swa_rows") = -1);
  module.def("dsv4_pack_c4_topk_workspace",
             &at::native::dsv4_pack_c4_topk_workspace,
             py::arg("full_ids"), py::arg("combined_indices"),
             py::arg("combined_lens"), py::arg("topk"), py::arg("capacity"));
}

#else
#if defined(LIGHTOP_SPARSE_MQA_ONLY) && defined(LIGHTOP_PREFILL_FUSION_ONLY)
#error "Select only one focused LightOp extension"
#endif

// Local correctness/performance builds use the same shared sparse MQA bindings.
#if defined(LIGHTOP_SPARSE_MQA_ONLY) || defined(LIGHTOP_PREFILL_FUSION_ONLY)
#include "../mqa_logits/sparse/bind_sparse_mqa.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if defined(LIGHTOP_SPARSE_MQA_ONLY)
  lightop::mqa_bindings::bind_paged_sparse_mqa(m);
#else
  lightop::mqa_bindings::bind_prefill_sparse_fusion(m);
#endif
}
#else
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/macros/Macros.h>
#include <vector>
#include <optional>

namespace lightop::cp_output {
void interleave_rows_(at::Tensor, int64_t, const at::Tensor&);
void make_interleave_plan_(at::Tensor, int64_t, int64_t);
}

namespace at {  namespace native {
Tensor grid_sample_forward_autograd(const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners);
Tensor grid_sample_forward(const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners);
std::tuple<Tensor,Tensor> grid_sample_backward(const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners, std::array<bool, 2> output_mask);
Tensor accelerate_rnnt_loss(Tensor &logits, const Tensor &targets, const Tensor &logit_lengths, const Tensor &target_lengths, int blank, double clamp, bool compute_sum, bool compute_mean, bool check_lengths);
Tensor accelerate_ctc_loss(Tensor &logits, const Tensor &targets, const Tensor &logit_lengths, const Tensor &target_lengths, int blank, double clamp, bool logits_time_major, bool compute_sum, bool compute_mean, bool check_lengths);
Tensor sum_opt(const Tensor& x,int dim);
Tensor mean_opt(const Tensor& x,int dim);
Tensor tensor_embedding(Tensor& dst, const Tensor& index, const Tensor& weight);
Tensor tensor_gather_rows_out(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_index_select(const Tensor& input, int64_t dim, const Tensor& index,
                           const std::optional<Tensor>& out, bool assume_valid);
bool try_index_add_unique_gfx936(Tensor& dst, const Tensor& index, const Tensor& src);
std::tuple<Tensor, Tensor> try_reduce_minmax_gfx936(const Tensor& input, bool max,
    const std::optional<Tensor>& values_out, const std::optional<Tensor>& indices_out);
Tensor tensor_scatter_rows(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_log(const Tensor& input, const std::optional<Tensor>& out);
Tensor ds_concat(torch::Tensor input_A, torch::Tensor input_B, torch::Tensor output, int32_t mode);
Tensor ms_deform_attn_cuda_forward(const Tensor &value, const Tensor &spatial_shapes, const Tensor &level_start_index, const Tensor &sampling_loc, const Tensor &attn_weight, const int im2col_step);
void ms_deform_attn_cuda_backward(const Tensor &value, const Tensor &spatial_shapes, const Tensor &level_start_index, const Tensor &sampling_loc, const Tensor &attn_weight, const Tensor &grad_output, Tensor &grad_value, Tensor &grad_sampling_loc, Tensor &grad_attn_weight, const int im2col_step);
torch::Tensor box_cost(const torch::Tensor &pred, const torch::Tensor &target, const torch::Tensor &inst_weights, const torch::Tensor &dim_weights, const float cost_weight);
torch::Tensor encode_reg_t(const torch::Tensor &input, const torch::Tensor &lengths);
std::vector<torch::Tensor> batch_linear_assignment(torch::Tensor cost);
void fill_zeros(Tensor &out, int bs, int hidden_size);
torch::Tensor backward_polyfill_cuda(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,torch::Tensor grad_output,torch::Tensor grad_vertices,int width,int height,float inv_smoothness,int mode);
std::vector<torch::Tensor> forward_polyfill_cuda(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,int width,int height,float inv_smoothness,int mode);
torch::Tensor backward_polyfill_lightop(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,torch::Tensor grad_output,torch::Tensor grad_vertices,int width,int height,float inv_smoothness,int mode);
std::vector<torch::Tensor> forward_polyfill_lightop(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,int width,int height,float inv_smoothness,int mode);
torch::Tensor reshape_to_float(torch::Tensor input, int64_t vocab_size);
torch::Tensor add_int8(const torch::Tensor& a, const torch::Tensor& b, bool saturate=true);
torch::Tensor sub_int8(const torch::Tensor& a, const torch::Tensor& b, bool saturate=true);
std::tuple<torch::Tensor, torch::Tensor> pack_padded_sequence_custom(
    const torch::Tensor& input,
    const torch::Tensor& lengths,
    bool batch_first);
//------------------------------------------------- bilinear_upsample ---------------------------------------//
torch::Tensor bilinear_upsample(const torch::Tensor& x, const std::vector<int64_t>& output_size);
torch::Tensor bilinear_upsample_backward(const torch::Tensor& grad_output, const std::vector<int64_t>& input_size);
//------------------------------------------------- bilinear_upsample ---------------------------------------//
Tensor engram_gated_residual(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
Tensor engram_check_columns(const Tensor&, int64_t);
Tensor engram_unpack_columns(const Tensor&, const Tensor&, int64_t);
Tensor engram_gather_owned_fp8(const Tensor& ids, int64_t weight_address,
                               int64_t scale_address, int64_t row_lo, int64_t row_hi);
std::vector<Tensor> engram_hash_ids_hcu(
    const Tensor&, const Tensor&, const Tensor&,
    const std::optional<Tensor>&, const std::optional<Tensor>&,
    const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

  m.def("grid_sample_forward_autograd", &at::native::grid_sample_forward_autograd, "grid_sample forward autograd");
  m.def("grid_sample_forward", &at::native::grid_sample_forward, "grid_sample forward");
  m.def("grid_sample_backward", &at::native::grid_sample_backward, "grid_sample backward");

  m.def("accelerate_rnnt_loss", &at::native::accelerate_rnnt_loss, "accelerated rnntloss");
  m.def("accelerate_ctc_loss", &at::native::accelerate_ctc_loss, "accelerated ctcloss");
  m.def("sum_opt", &at::native::sum_opt, "sum_opt");
  m.def("mean_opt", &at::native::mean_opt, "mean_opt");
  m.def("tensor_embedding", &at::native::tensor_embedding, "Look up preallocated embedding rows");
  m.def("tensor_gather_rows_out", &at::native::tensor_gather_rows_out, "Gather into preallocated rows");
  m.def("tensor_index_select", &at::native::tensor_index_select, "Index select with a gfx936 row path");
  m.def("try_index_add_unique_gfx936", &at::native::try_index_add_unique_gfx936, "Try in-place unique row addition");
  m.def("try_reduce_minmax_gfx936", &at::native::try_reduce_minmax_gfx936, "Try native row extrema on gfx936");
  m.def("tensor_scatter_rows", &at::native::tensor_scatter_rows, "Scatter complete tensor rows in place");
  m.def("tensor_log", &at::native::tensor_log, "Natural logarithm with a BF16 path on gfx936");
  m.def("bilinear_upsample", &at::native::bilinear_upsample, "bilinear_upsample");
  m.def("bilinear_upsample_backward", &at::native::bilinear_upsample_backward, "bilinear_upsample_backward");

  m.def("ds_concat",&at::native::ds_concat,"ds_concat");
  m.def("ms_deform_attn_forward", &at::native::ms_deform_attn_cuda_forward,"ms_deform_attn_forward");
  m.def("ms_deform_attn_backward", &at::native::ms_deform_attn_cuda_backward,"ms_deform_attn_backward");
  m.def("box_cost", &at::native::box_cost, "box_cost");
  m.def("encode_reg_t", &at::native::encode_reg_t, "encode_reg_t");

  m.def("batch_linear_assignment", &at::native::batch_linear_assignment, "batch_linear_assignment");
  m.def("fill_zeros", &at::native::fill_zeros,"fill_zeros");

  m.def("backward_polyfill_cuda", &at::native::backward_polyfill_cuda, "backward_polyfill_cuda");
  m.def("forward_polyfill_cuda", &at::native::forward_polyfill_cuda, "forward_polyfill_cuda");
  m.def("forward_polyfill_lightop", &at::native::forward_polyfill_lightop, "forward_polyfill_lightop");
  m.def("backward_polyfill_lightop", &at::native::backward_polyfill_lightop, "backward_polyfill_lightop");

  m.def("reshape_to_float", &at::native::reshape_to_float, "reshape_to_float");
  m.def("add_int8", &at::native::add_int8, "add_int8", py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("sub_int8", &at::native::sub_int8, "sub_int8", py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("pack_padded_sequence_custom", &at::native::pack_padded_sequence_custom, "pack_padded_sequence_custom");

  m.def("engram_gated_residual", &at::native::engram_gated_residual);
  m.def("engram_check_columns", &at::native::engram_check_columns);
  m.def("engram_unpack_columns", &at::native::engram_unpack_columns);
  m.def("engram_gather_owned_fp8", &at::native::engram_gather_owned_fp8);
  m.def("engram_hash_ids_hcu", &at::native::engram_hash_ids_hcu,
        "HCU Engram EXTEND predecessor lookup and exact INT64 hashing");

  m.def("interleave_rows_", &lightop::cp_output::interleave_rows_,
        py::arg("gathered"), py::arg("cp_size"), py::arg("cycle_leaders"));
  m.def("make_interleave_plan_", &lightop::cp_output::make_interleave_plan_,
        py::arg("cycle_leaders"), py::arg("rows"), py::arg("cp_size"));

}

#endif  // focused extension or complete lightop.op
#endif  // focused mHC/CP extension or existing exports
