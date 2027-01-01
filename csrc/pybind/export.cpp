// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include "../include/fuse_mhc.h"
#include "../kda/kda_ops.h"

namespace at::native {
torch::Tensor minimax_cp_fp8_pack(torch::Tensor,torch::Tensor,torch::Tensor,double,double,bool,bool);
void minimax_cp_cache_scatter(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
std::vector<torch::Tensor> minimax_qk_norm_rope_fp8_cache(
    torch::Tensor, std::vector<torch::Tensor>, torch::Tensor, torch::Tensor, double,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
std::vector<torch::Tensor> minimax_qk_norm_rope(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,int64_t,bool,int64_t);
}

#if (defined(LIGHTOP_MHC_REPEAT_CP_ONLY) + defined(LIGHTOP_CP_OUTPUT_ONLY) + \
     defined(LIGHTOP_TOPK_WORKSPACE_ONLY) + defined(LIGHTOP_SPARSE_MQA_ONLY) + \
     defined(LIGHTOP_PREFILL_FUSION_ONLY) + defined(LIGHTOP_FP8_GEMM_ONLY)) > 1
#error "Select only one focused LightOp extension"
#endif

#if defined(LIGHTOP_FP8_GEMM_ONLY)
#include "../lmslimquant_native/hipblaslt/blaslt_w8a8_gemm_v2.hpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("_lmslimquant_hipblaslt_gemm_per_token_per_tensor",
             &hipblaslt_gemm_v2::hipblaslt_gemm_per_token_per_tensor,
             py::arg("a"), py::arg("weight"), py::arg("activation_scale"),
             py::arg("weight_scale"), py::arg("bias") = py::none());
}

#elif defined(LIGHTOP_MHC_REPEAT_CP_ONLY)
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
#include <optional>
#include "../mqa_logits/sparse/paged_sparse_mqa_logits.h"
#include "../mqa_logits/sparse/paged_sparse_mqa_logits_metadata.h"
#include "../mqa_logits/sparse/prefill_sparse_fusion.h"
#include "../mqa_logits/sparse/prefill_sparse_sort.h"

#if defined(LIGHTOP_SPARSE_MQA_ONLY) && defined(LIGHTOP_PREFILL_FUSION_ONLY)
#error "Select only one focused LightOp extension"
#endif

namespace {
#if !defined(LIGHTOP_PREFILL_FUSION_ONLY)
void bind_paged_sparse_mqa(pybind11::module_& m) {
  namespace py = pybind11;
#ifdef PREFILL_SPARSE_MQA_BUILD_ID
  m.attr("PAGED_SPARSE_MQA_BUILD_ID") = PREFILL_SPARSE_MQA_BUILD_ID;
#endif
#ifdef PREFILL_SPARSE_MQA_CONSUMER_SHA256
  m.attr("PAGED_SPARSE_MQA_CONSUMER_SHA256") = PREFILL_SPARSE_MQA_CONSUMER_SHA256;
#endif
  m.attr("PAGED_SPARSE_MQA_LOGITS_ABI") = 3;
  m.attr("PAGED_SPARSE_MQA_METADATA_FORMAT") = "deepgemm_paged_sparse_v1";
  m.def("fp8_fp4_paged_sparse_mqa_logits",
        &lightop::deep_gemm::fp8_fp4_paged_sparse_mqa_logits,
        "MXFP4/MXFP8 paged sparse logits, FP32 weights/output, Prefill/Decode dispatch",
        py::arg("q"), py::arg("q_scales"), py::arg("fused_kv_cache"),
        py::arg("weights"), py::arg("metadata"), py::arg("num_max_sparse_blocks"),
        py::arg("sparse_block_kv"), py::arg("context_lens") = std::nullopt,
        py::arg("sparse_kv_block_indices") = std::nullopt,
        py::arg("output") = std::nullopt, py::arg("num_sms") = std::nullopt,
        py::arg("is_prefill") = false);
  m.attr("sparse_fp8_fp4_paged_mqa_logits") = m.attr("fp8_fp4_paged_sparse_mqa_logits");
  m.def("get_paged_sparse_mqa_logits_metadata",
        &lightop::deep_gemm::get_paged_sparse_mqa_logits_metadata,
        "DeepGEMM get_paged_sparse_mqa_logits_metadata: merged sparse KV splits and persistent schedule",
        py::arg("context_lens"), py::arg("block_table"), py::arg("indices"), py::arg("page_kv"),
        py::arg("sparse_kv_block_indices"), py::arg("qk_dtype"), py::arg("sparse_block_kv"),
        py::arg("num_sms") = std::nullopt);
  m.def("get_paged_sparse_mqa_logits_metadata_bytes",
        &lightop::deep_gemm::get_paged_sparse_mqa_logits_metadata_bytes,
        "Size of get_paged_sparse_mqa_logits_metadata's output",
        py::arg("num_q_tokens"), py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"),
        py::arg("split_kv"), py::arg("num_sms"));
    m.def("prefill_sparse_fp8_fp4_paged_mqa_logits", &lightop::deep_gemm::prefill_sparse_fp8_fp4_paged_mqa_logits,
          py::arg("q"),py::arg("scales"),py::arg("kv"),py::arg("weights"),py::arg("lens"),py::arg("table"),
          py::arg("indices"),py::arg("candidates"),py::arg("capacity"),py::arg("block"),py::arg("num_sms")=std::nullopt,
          py::arg("paired_rows")=false,py::arg("threads")=0);
}
#endif

#if !defined(LIGHTOP_SPARSE_MQA_ONLY)
void bind_prefill_sparse_fusion(pybind11::module_& m) {
#ifdef PREFILL_FUSION_BUILD_ID
  m.attr("PREFILL_SPARSE_FUSION_BUILD_ID") = PREFILL_FUSION_BUILD_ID;
#endif
  m.attr("PREFILL_SPARSE_SORT_ABI") = 1;
  m.attr("PREFILL_SPARSE_FUSION_ABI")=1;
  m.def("prefill_sparse_native_prepare_query", &prefill_sparse_native_prepare_query,
        py::arg("q"), py::arg("raw"), py::arg("frequencies"), py::arg("positions"),
        py::arg("rope"), py::arg("weight_scale"), py::arg("ratio"), py::arg("width"), py::arg("fast"),
        py::arg("source"), py::arg("request_map"), py::arg("request_id"), py::arg("context"),
        py::arg("page"), py::arg("flags"), py::arg("lanes"), py::arg("native_int8") = false);
  m.def("prefill_sparse_native_prepare_candidates", &prefill_sparse_native_prepare_candidates);
  m.def("prefill_sparse_native_finalize", &prefill_sparse_native_finalize);
  m.def("prefill_sparse_sort_candidates", &prefill_sparse_sort_candidates);
  m.def("prefill_sparse_finalize_indices", &prefill_sparse_finalize_indices);
}
#endif
}  // namespace

// Local correctness/performance builds use the same bindings as lightop.op.
#if defined(LIGHTOP_SPARSE_MQA_ONLY) || defined(LIGHTOP_PREFILL_FUSION_ONLY)
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

#if defined(LIGHTOP_SPARSE_MQA_ONLY)
  bind_paged_sparse_mqa(m);
#else
  bind_prefill_sparse_fusion(m);
#endif
}
#else
#include <torch/extension.h>
#include "../mqa_logits/sparse/prefill_sparse_sort.h"
#include "../mqa_logits/sparse/prefill_sparse_fusion.h"
#include <ATen/ATen.h>
#include <c10/macros/Macros.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#include <variant>
#include <vector>
#include <optional>

#include "../mqa_logits/mqa_logits_api.h"
#include "../mqa_logits/fp8_fp4/fp8_fp4_mqa_logits.h"
#include "../mqa_logits/fp8_fp4/dsv41_mqa_prep.h"
#include "../mqa_logits/paged/paged_mqa_logits.h"
#include "../mqa_logits/paged/paged_mqa_logits_persisten.h"
#include "../mqa_logits/paged/paged_mqa_logits_fp4.h"
#include "../mqa_logits/sparse/sparse_page_mqa.h"
#include "../mqa_logits/sparse/paged_sparse_mqa_logits_metadata.h"
#include "../mqa_logits/sparse/paged_sparse_mqa_logits.h"
#include "../moe_gemm/w4a4/packed_gemm.h"
#include "../kernels/index_k_int8_dequant/index_k_int8_dequant.h"
#include "../kernels/kvcache/dequantize_paged_kv_dedup.h"
#include "../lmslimquant_native/bindings.h"
#include "../lmslimquant_native/hipblaslt/blaslt_w8a8_gemm.hpp"
#include "../lmslimquant_native/hipblaslt/blaslt_w8a8_gemm_v2.hpp"
#include "../kernels/sampling/sampling.h"
#include "../kernels/sampling/markov_gemv_argmax.h"
#include "../kernels/communication/communication.h"
#include "../kernels/moe_gate/router_shared_gateup.h"
#include "../kernels/packed_attention.h"
namespace lightop::cp_output {
void interleave_rows_(at::Tensor, int64_t, const at::Tensor&);
void make_interleave_plan_(at::Tensor, int64_t, int64_t);
}

namespace lightop {
std::vector<at::Tensor> gather_and_update_paged_history(
    const at::Tensor& projected, const at::Tensor& gates, const at::Tensor& positions,
    const at::Tensor& slots, const at::Tensor& requests, const at::Tensor& prefix,
    const at::Tensor& valid, const at::Tensor& last, const at::Tensor& writes,
    const at::Tensor& table, const at::Tensor& state_v, const at::Tensor& state_g,
    const at::Tensor& page_v, const at::Tensor& page_g, int64_t page_size, int64_t padding);
std::vector<at::Tensor> append_paged_index_history(
    const at::Tensor& projected, const at::Tensor& positions, const at::Tensor& requests,
    const at::Tensor& valid, const at::Tensor& slots, const at::Tensor& keys,
    const at::Tensor& state_pos, const at::Tensor& tails, int64_t padding, int64_t page_size);
std::vector<at::Tensor> compact_page_writes(
    const at::Tensor& positions, const at::Tensor& slots, const at::Tensor& requests,
    const at::Tensor& prefix, const at::Tensor& valid, const at::Tensor& last,
    const std::optional<at::Tensor>& writes, int64_t base, int64_t request_count,
    int64_t padding_request, int64_t page_size);
} // namespace lightop

enum GRAD_TYPE {nograd, wgrad, xgrad};
namespace at::native {
}
namespace lightop {
std::vector<at::Tensor> decode_overlap_history(
    const at::Tensor& projected, const at::Tensor& gates, const at::Tensor& positions,
    const at::Tensor& slots, const at::Tensor& requests, const at::Tensor& prefix,
    const at::Tensor& valid, const at::Tensor& last, const at::Tensor& writes,
    const at::Tensor& table, const at::Tensor& state_v, const at::Tensor& state_g,
    const at::Tensor& page_v, const at::Tensor& page_g, int64_t page_size, int64_t padding);
std::vector<at::Tensor> decode_index_state(
    const at::Tensor& projected, const at::Tensor& positions, const at::Tensor& requests,
    const at::Tensor& valid, const at::Tensor& slots, const at::Tensor& keys,
    const at::Tensor& state_pos, const at::Tensor& tails, int64_t padding, int64_t page_size);
} // namespace lightop

namespace lightop::deep_gemm {
std::vector<torch::Tensor> request_paged_mqa_logits_int8(
    const torch::Tensor& q, const torch::Tensor& keys, const torch::Tensor& scales,
    const torch::Tensor& weights, const torch::Tensor& positions, const torch::Tensor& requests,
    const torch::Tensor& valid, const torch::Tensor& table, int64_t width,
    int64_t persistent_group_size = 0, int64_t persistent_blocks = 0);
at::Tensor gather_paged_index_rows(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, int64_t, int64_t);
at::Tensor filter_paged_top256(const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor exact_rms_norm(const at::Tensor&, double);
}
namespace lightop::dsv41 {
torch::Tensor swa_ring_slots(const torch::Tensor& requests, const torch::Tensor& positions, int64_t window);
void fill_swa_ring_mapping(torch::Tensor mapping, const torch::Tensor& requests,
    const torch::Tensor& prefixes, const torch::Tensor& table,
    const c10::optional<torch::Tensor>& positions,
    const c10::optional<torch::Tensor>& locations,
    int64_t window, int64_t ring, int64_t block);
torch::Tensor ordered_top256_logical_ids(const torch::Tensor& selected, int64_t prefix);
void ragged_topk_postprocess(const torch::Tensor& scores, const torch::Tensor& selected,
    const torch::Tensor& offsets, const torch::Tensor& slots, torch::Tensor& pages,
    const c10::optional<torch::Tensor>& raw, bool mask_scores);
torch::Tensor remap_indices_to_staging(const torch::Tensor& indices,
    const torch::Tensor& pages, int64_t page_size, int64_t max_pages, bool static_pages);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cp_sparse_query_bs2(
    const torch::Tensor& starts, const torch::Tensor& lengths, const torch::Tensor& pos,
    int64_t cp_size, int64_t rank);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compact_sparse_pages_bs2(
    const torch::Tensor& table, const torch::Tensor& seq, const torch::Tensor& swa,
    int64_t total, int64_t ratio, int64_t page_size);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> build_swa_token_ids(
    const torch::Tensor& seq, const torch::Tensor& extend, const torch::Tensor& req,
    const torch::Tensor& table, const torch::Tensor& full_to_swa, int64_t window, int64_t total);
std::tuple<torch::Tensor, torch::Tensor> pair_partners(
    const torch::Tensor& kv, const torch::Tensor& score,
    const torch::Tensor& req, const torch::Tensor& pos, const torch::Tensor& pad,
    torch::Tensor& state, int64_t ring);
}
namespace at {  namespace native {
// Spark MLA Q/K RoPE, Q concatenation and FP8 cache write in one kernel.
void spark_mla_rope_cat_store(
    const torch::Tensor& positions, const torch::Tensor& query_nope,
    const torch::Tensor& query_rope, const torch::Tensor& key_nope,
    const torch::Tensor& key_rope, const torch::Tensor& cosine_sine,
    const torch::Tensor& locations, torch::Tensor query_out,
    torch::Tensor key_rope_out, torch::Tensor cache, bool neox,
    double quant_epsilon, int64_t heads_per_block);
// Q-only DSA Indexer preparation; the K/cache path remains independent.
void indexer_k_norm_rope_hadamard_store(
    const torch::Tensor &key, const torch::Tensor &weight,
    const c10::optional<torch::Tensor> &bias, const torch::Tensor &positions,
    const torch::Tensor &cos_sin, const torch::Tensor &locations,
    torch::Tensor remote_cache, torch::Tensor owner_cache, bool neox,
    double norm_epsilon, double hadamard_scale, double quant_epsilon);

std::tuple<torch::Tensor, torch::Tensor> indexer_q_rope_hadamard_quant(
    const torch::Tensor& query, const torch::Tensor& positions,
    const torch::Tensor& cos_sin, const torch::Tensor& raw_gate, bool neox,
    double hadamard_scale, double head_scale, double softmax_scale);

// Native MLA Q-absorb with BF16 Q RoPE and direct Q concatenation.
torch::Tensor mla_q_absorb_rope_concat(
    torch::Tensor x, torch::Tensor weight, torch::Tensor q_rope,
    torch::Tensor positions, torch::Tensor cos_sin, bool is_neox
);

namespace hc_boundary_v3 {
bool hc_boundary_partial_wave4_out(
    const std::optional<Tensor>& x, const Tensor& res,
    const std::optional<Tensor>& post, const std::optional<Tensor>& comb,
    const std::optional<Tensor>& pre, const Tensor& w,
    const std::optional<Tensor>& out, const std::optional<Tensor>& y,
    const Tensor& mix, const Tensor& sq);
}  // namespace hc_boundary_v3

std::vector<Tensor> hc_cast_mean_square(const Tensor& x);
std::optional<Tensor> hc_mix_stats(const Tensor& x, const Tensor& w, double eps);
std::tuple<Tensor, Tensor, Tensor> hc_mix_stats_sinkhorn_bf16x3(const Tensor&, const std::vector<Tensor>&, const Tensor&, const Tensor&, int64_t, double, double, int64_t);
std::tuple<Tensor, Tensor, Tensor> hc_mix_stats_sinkhorn_deepgemm(const Tensor&, const std::vector<Tensor>&, const Tensor&, const Tensor&, int64_t, double, double, int64_t);
namespace rms_int8_sinkhorn {
bool rmsnorm_int8_sinkhorn_out(
    const Tensor& x, const Tensor& weight, const Tensor& part_mix,
    const Tensor& part_sq, const Tensor& hc_scale, const Tensor& hc_base,
    const Tensor& out_norm, const Tensor& out_q, const Tensor& out_scale,
    const Tensor& pre, const Tensor& post, const Tensor& comb,
    double eps, double rms_eps, double hc_eps);
}  // namespace rms_int8_sinkhorn

Tensor fused_clamp_smooth(const Tensor& hidden, const Tensor& smooth, double min_limit, double max_limit);
std::tuple<Tensor, Tensor> fused_deepep_prepare(
    const Tensor& hidden,
    const Tensor& smooth,
    const Tensor& ids,
    double min_limit,
    double max_limit);
void fused_dsa_cp_prefill_metadata_launcher(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const std::vector<torch::Tensor>&,
    int64_t, int64_t, int64_t, int64_t);

void fused_metadata_kernel_general_launcher(
    Tensor seq_lens,
    Tensor req_to_token,
    Tensor req_pool_indices,
    Tensor cache_seqlens_int32,
    Tensor cu_seqlens_k,
    Tensor page_table,
    const c10::optional<Tensor>& swa_page_table,
    const c10::optional<Tensor>& full_to_swa_mapping,
    int64_t B,
    int64_t max_seq_pages,
    int64_t page_size,
    int64_t seq_len_delta,
    bool    use_swa);
Tensor rmsnorm_forward_autograd(const Tensor& x,const Tensor& weight,double eps,bool training);
std::tuple<Tensor,Tensor>rmsnorm_forward(const Tensor& self,const Tensor& weight,c10::optional<Tensor>& output_inplace,double eps,bool training);
std::tuple<Tensor,Tensor>rmsnorm_backward(const Tensor& grad, const Tensor& X,const Tensor& rstd,const Tensor& gamma);
void fused_rms_norm_contiguous(torch::Tensor& out, torch::Tensor& input, torch::Tensor& weight, double epsilon);
void fused_rms_norm_rope_contiguous(torch::Tensor& positions, torch::Tensor& q_pe, torch::Tensor& k_pe, torch::Tensor& kv_c, torch::Tensor& kv_c_normed,torch::Tensor& weight, torch::Tensor& cos_sin_cache, torch::Tensor& slot_mapping, torch::Tensor& kv_cache, std::string& kv_cache_dtype_str, float kv_cache_scale, bool is_neox_style, float epsilon, double limit, bool flashmla_fp8_layout, float kv_quant_epsilon, const c10::optional<torch::Tensor>& kv_smooth_scale);
void fused_rms_norm_rope_contiguous_q_cat(torch::Tensor& positions, torch::Tensor& q_pe, torch::Tensor& k_pe, torch::Tensor& kv_c, torch::Tensor& kv_c_normed, torch::Tensor& weight, torch::Tensor& cos_sin_cache, torch::Tensor& slot_mapping, torch::Tensor& kv_cache, torch::Tensor& q_nope, torch::Tensor& q_cat, std::string& kv_cache_dtype_str, float kv_cache_scale, bool is_neox_style, float epsilon, double limit, bool flashmla_fp8_layout, float kv_quant_epsilon, const c10::optional<torch::Tensor>& kv_smooth_scale);
void fuse_rmsnorm_rope_quant_qkv(torch::Tensor& positions, torch::Tensor& q_c, torch::Tensor& q_pe, torch::Tensor& q_quant, torch::Tensor& q_scale, torch::Tensor& k_pe, torch::Tensor& kv_c, torch::Tensor& kv_c_normed,torch::Tensor& weight, torch::Tensor& cos_sin_cache, torch::Tensor& slot_mapping, torch::Tensor& kv_cache, std::string& kv_cache_dtype_str, float kv_cache_scale, bool is_neox_style, float epsilon, double limit);
Tensor grid_sample_forward_autograd(const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners);
Tensor grid_sample_forward(const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners);
std::tuple<Tensor,Tensor> grid_sample_backward(const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode, int64_t padding_mode, bool align_corners, std::array<bool, 2> output_mask);
void fuse_fill_rms_x2_concat(torch::Tensor& hidden_states_fuse, torch::Tensor& positions, torch::Tensor& inputs_embeds, torch::Tensor& previous_hidden_states, torch::Tensor& weight_inputs_embeds, torch::Tensor& weight_previous_hidden_states, float epsilon);
//void rms_rotary_embedding_fuse_with_kv_store(torch::Tensor& positions, torch::Tensor& query, torch::Tensor& key, torch::Tensor& v, torch::Tensor& cos_sin_cache, int head_dim, int page_size, torch::Tensor& k_buffer, torch::Tensor& v_buffer, Tensor& kv_cache_loc, bool interleave, Tensor& weight_q, Tensor& weight_k, torch::Dtype output_dtype, std::optional<Tensor>& residual_q, std::optional<Tensor>& residual_k, std::optional<float>& k_scale, std::optional<float>& v_scale, std::optional<Tensor>& q_rope_out, std::optional<Tensor>& k_rope_out, std::optional<Tensor>& v_rope_out,  float epsilon);
//void rms_rotary_embedding_fuse_with_kv_store(torch::Tensor& positions, torch::Tensor& query, torch::Tensor& key, torch::Tensor& v, int64_t head_size, torch::Tensor& cos_sin_cache, bool is_neox, torch::Tensor& weight_q, torch::Tensor& weight_k, std::optional<Tensor>& residual_q, std::optional<Tensor>& residual_k, torch::Tensor& k_buffer, torch::Tensor& v_buffer, torch::Tensor& kv_cache_loc, torch::Tensor& q_rope_out, torch::Tensor& k_rope_out, torch::Tensor& v_rope_out, int page_size, double epsilon, bool use_fp8_e4m3);
void rms_rotary_embedding_fuse_with_kv_store(
    Tensor& positions, 
    Tensor& query, 
    Tensor& key,
    //////////////
    Tensor& v,
    //////////////
    int64_t head_size,
    Tensor& cos_sin_cache, 
    bool is_neox, 
    std::optional<Tensor>& weight_q, 
    std::optional<Tensor>& weight_k, 
    std::optional<Tensor>& residual_q,
    std::optional<Tensor>& residual_k,
    ///////////////////////////////////////////////////
    Tensor& k_buffer,
    Tensor& v_buffer,
    Tensor& kv_cache_loc,
    Tensor& q_rope_out,
    Tensor& k_rope_out,
    Tensor& v_rope_out,
    int page_size,
    /////////////////////////////////////////////////
    double epsilon,
    bool use_fp8_e4m3);
void gammarms_rotary_embedding_fuse_with_kv_store(
    Tensor& positions, 
    Tensor& query, 
    Tensor& key,
    //////////////
    Tensor& v,
    //////////////
    int64_t head_size,
    Tensor& cos_sin_cache, 
    bool is_neox, 
    std::optional<Tensor>& weight_q, 
    std::optional<Tensor>& weight_k, 
    std::optional<Tensor>& residual_q,
    std::optional<Tensor>& residual_k,
    ///////////////////////////////////////////////////
    Tensor& k_buffer,
    Tensor& v_buffer,
    Tensor& kv_cache_loc,
    Tensor& q_rope_out,
    Tensor& k_rope_out,
    Tensor& v_rope_out,
    int page_size,
    /////////////////////////////////////////////////
    double epsilon,
    bool use_fp8_e4m3,
    int mrope_section_t,
    int mrope_section_h,
    int mrope_section_w,
    bool is_interleaved);
void split_qkv_rms_rotary_embedding_fuse_with_kv_store_no_quant(
    Tensor& positions,
    Tensor& qkv,
    int64_t q_size,
    int64_t kv_size,
    int64_t head_size,
    Tensor& cos_sin_cache,
    bool is_neox,
    std::optional<Tensor>& weight_q,
    std::optional<Tensor>& weight_k,
    std::optional<Tensor>& residual_q,
    std::optional<Tensor>& residual_k,
    Tensor& k_buffer,
    Tensor& v_buffer,
    std::optional<Tensor>& kv_cache_loc,
    Tensor& q_rope_out,
    Tensor& k_rope_out,
    Tensor& v_rope_out,
    int page_size,
    double epsilon,
    bool use_fp8_e4m3,
    bool use_fp8_cache);
Tensor fuse_rn_dropout_forward_autograd(const Tensor& x,const Tensor& weight,double eps,double rate,bool training);
Tensor fuse_rn_add_dropout_forward_autograd(const Tensor& x,const Tensor& y,const Tensor& weight,double eps,double rate,bool training);
Tensor fuse_rn_add_dropout_bias_forward_autograd(const Tensor& x,const Tensor& y,const Tensor &bias, const Tensor& weight,double eps,double rate,bool training);
Tensor fuse_rn_add_forward_autograd(const Tensor& x,const Tensor& y,const Tensor& weight,double eps,bool training,bool inplace);
Tensor drop_path_forward_autograd(const Tensor& x,double p, bool training,bool scale_by_keep) ;
Tensor fuse_add_dropout_forward_autograd(const Tensor& x,const Tensor& y,double rate,bool training);
Tensor fuse_layernorm_forward_autograd(const Tensor& x,const std::optional<Tensor>& weight,const std::optional<Tensor>& bias,double eps,bool training);
Tensor fuse_layernorm_mixed_fp32_params_autograd(const Tensor& x,const std::optional<Tensor>& weight,const std::optional<Tensor>& bias,double eps,bool training);
Tensor fuse_add_ln_forward_autograd(const Tensor& x,const Tensor& y,const Tensor& weight,const Tensor& bias,double eps,bool training);
Tensor fuse_ln_add_dropout_forward_autograd(const Tensor& x,const Tensor& y,const Tensor& weight,const Tensor& bias,double eps,double rate,bool training);
Tensor fuse_ln_add_dropout_bias_forward_autograd(const Tensor& x,const Tensor& y,const Tensor& attention_bias,const Tensor& weight,const Tensor& bias,double eps,double rate,bool training);
Tensor fuse_ln_dropout_forward_autograd(const Tensor& x,const Tensor& weight,const Tensor& bias,double eps,double rate,bool training);
Tensor fuse_layernorm_droppath_forward_autograd(const Tensor& x,const Tensor& weight,const Tensor& bias,double eps, double keep_prob, bool scale_by_keep, bool training);
Tensor fused_linear_bias_forward_autograd(const Tensor& input, const Tensor& weight, const Tensor& bias);
std::tuple <Tensor, Tensor> fused_relu_dropout_forward(const Tensor &self, const double &p, const bool &use_relu, const bool &training);
Tensor fused_relu_dropout_backward(Tensor &grad, Tensor &mask);
Tensor fuse_softmax_forward_autograd(const Tensor &input, const int64_t dim, const bool half_to_float, const bool training);
Tensor fuse_logsoftmax_forward_autograd(const at::Tensor &input, const int64_t dim, const bool half_to_float, const bool training);
Tensor accelerate_rnnt_loss(Tensor &logits, const Tensor &targets, const Tensor &logit_lengths, const Tensor &target_lengths, int blank, double clamp, bool compute_sum, bool compute_mean, bool check_lengths);
Tensor accelerate_ctc_loss(Tensor &logits, const Tensor &targets, const Tensor &logit_lengths, const Tensor &target_lengths, int blank, double clamp, bool logits_time_major, bool compute_sum, bool compute_mean, bool check_lengths);
Tensor fused_bias_gelu_forward(const Tensor &x, const Tensor &bias);
std::tuple <Tensor, Tensor> fused_bias_gelu_backward(const Tensor  &x, const Tensor &bias,const Tensor &grad);
Tensor fuse_scaled_upper_triang_masked_softmax_forward_autograd(torch::Tensor const& input, float scale_factor);
Tensor fuse_scaled_masked_softmax_forward_autograd(torch::Tensor const& input, torch::Tensor const& mask, float scale_factor);
int get_batch_per_block(int query_seq_len, int key_seq_len, int batches, int attn_heads);
Tensor fuse_scaled_upper_triang_masked_softmax_dropout_forward_autograd(torch::Tensor const& input, float scale_factor, float p);
Tensor fuse_scaled_masked_softmax_dropout_forward_autograd(torch::Tensor const& input, torch::Tensor const& mask, float scale_factor, double p);
Tensor RoPE_forward_gpu(int sq, int b, int np, int hn, Tensor tensor_q,Tensor tensor_cos, Tensor tensor_sin);
Tensor RoPE_backward_gpu(int sq, int b, int np, int hn,Tensor tensor_grad_out, Tensor tensor_cos, Tensor tensor_sin);
Tensor FusedBiasSwiGLU_forward_gpu(Tensor in, Tensor bias);
std::vector<Tensor> FusedBiasSwiGLU_backward_gpu(Tensor out_grad,Tensor in,Tensor bias);
std::tuple <Tensor, Tensor> fuse_bias_dropout_add_forward(const Tensor &x,const Tensor &bias,const Tensor &residual,double droprate,bool training);
std::tuple <Tensor, Tensor> fuse_bias_dropout_add_backward(const Tensor &grad,const Tensor &mask, double droprate);
Tensor fuse_groupnorm_forward_autograd(const Tensor& x,const Tensor& weight,const Tensor& bias,int num_groups,int num_channels,double eps,bool training);
Tensor fuse_celu_gn_forward_autograd(const Tensor& x,const Tensor& weight,const Tensor& bias,int num_groups,int num_channels,double eps,double alpha,bool training);
Tensor fuse_gn_silu_forward_autograd(const Tensor& x,const Tensor& weight,const Tensor& bias,int num_groups,int num_channels,double eps,bool training);
Tensor fused_bmm(torch::Tensor x, torch::Tensor w, torch::Tensor output, torch::Tensor x_scale, torch::Tensor w_scale, std::optional<torch::Tensor> bias, torch::Dtype dtype, bool transpose_bm, bool transpose_bm_in, int mode);
Tensor sum_opt(const Tensor& x,int dim);
Tensor mean_opt(const Tensor& x,int dim);
std::tuple<Tensor,Tensor> topk_opt(const Tensor& x,int k,int dim,bool sorted);
Tensor tensor_embedding(Tensor& dst, const Tensor& index, const Tensor& weight);
Tensor tensor_gather_rows_out(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_index_select(const Tensor& input, int64_t dim, const Tensor& index,
                           const std::optional<Tensor>& out, bool assume_valid);
Tensor activation_silu(const Tensor& input, const std::optional<Tensor>& out);
Tensor activation_gelu(const Tensor& input, c10::string_view approximate, const std::optional<Tensor>& out);
bool try_index_add_unique_gfx936(Tensor& dst, const Tensor& index, const Tensor& src);
std::tuple<Tensor, Tensor> try_reduce_minmax_gfx936(const Tensor& input, bool max,
    const std::optional<Tensor>& values_out, const std::optional<Tensor>& indices_out);
Tensor tensor_scatter_rows(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_log(const Tensor& input, const std::optional<Tensor>& out);
bool try_topk_k16_out(const Tensor& input, Tensor& values, Tensor& indices);
Tensor gemm_opt(const Tensor& x,const Tensor& y, c10::optional<at::ScalarType> out_dtype);
Tensor gemm_w4_a16(const Tensor& x,const Tensor& y,const Tensor& scale_m,const Tensor& zero_m);
void gemm_awq_w4a16(Tensor& ret,const Tensor& x,const Tensor& y,const Tensor& scales_zeros,int num_n_warps, int num_k_warps, int n_per_warp,int k_per_warp,int splitk,bool use_marlin);
void gemm_awq_w4a16_dequant(Tensor& ret,const Tensor& weight,const Tensor& scales_zeros,bool use_marlin);
Tensor w4_to_w16(const Tensor& x,const Tensor& scale_m,const Tensor& zero_m);
Tensor gemm_w8_a16_fp8_colmajor(const Tensor& x,const Tensor& y,const Tensor& scale,int warps,int n_per_block,int splitk);
void fp8to16(Tensor &ret, const Tensor &x,const Tensor& scale);
Tensor moe_gemm_w8a8(torch::Tensor input,Tensor b_qweight,Tensor output,Tensor a_scale,Tensor b_scale,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor moe_gemm_marlin_w8a8(torch::Tensor input,Tensor b_qweight,Tensor output,Tensor a_scale,Tensor b_scale,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor moe_gemm_marlin_w8a8_fp8(torch::Tensor input,Tensor b_qweight,Tensor output,Tensor a_scale,Tensor b_scale,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor moe_gemm_marlin_w8a8_blockwise_fp8(torch::Tensor input,Tensor b_qweight,Tensor output,Tensor a_scale,Tensor b_scale,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor moe_gemm_w4a8(torch::Tensor input,Tensor b_qweight,Tensor output,Tensor a_scale,Tensor b_scale,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor moe_gemm_w16a16(torch::Tensor input,Tensor b_qweight,Tensor output,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int64_t top_k, int mode, int delta);
Tensor gemm_w8_a8_smooth_colmajor(const Tensor& x,const Tensor& y,const Tensor& scale_a,const Tensor& scale_b,  const std::optional<Tensor> bias, at::ScalarType out_dtype,int warps,int n_per_block, int n_per_warp, int splitk, bool use_n_warps);

Tensor gemm_w8a8_smooth_asm(Tensor &A, Tensor &B, Tensor &As, Tensor &Bs, const std::optional<Tensor> bias, torch::Dtype output_dtype, int M, int N, int K, bool isTunning_slide_block, int tunning_slide_block, bool input_scale_first);
Tensor gemm_w8a8_asm(Tensor &A, Tensor &B, Tensor &As, Tensor &Bs, c10::optional<Tensor> &C, c10::optional<Tensor> &D_, c10::optional<Tensor> bias, torch::Dtype output_dtype, int M, int N, int K, int gradType = 0);

std::vector<torch::Tensor> grougemm_w8a8_pertensor_asm(std::vector<torch::Tensor>& A_list, std::vector<torch::Tensor>& B_list, std::vector<torch::Tensor>& D_list, std::vector<torch::Tensor>& As_list, std::vector<torch::Tensor>& Bs_list, 
                                                      std::vector<float>& alphas, c10::optional<std::vector<torch::Tensor>>& C_list, c10::optional<std::vector<float>>& betas, torch::Dtype output_dtype);
std::vector<torch::Tensor> grougemm_bf16_fp16_nt_asm(std::vector<torch::Tensor>& A_list, std::vector<torch::Tensor>& B_list, std::vector<torch::Tensor>& D_list, 
                                                      std::vector<float>& alphas, c10::optional<std::vector<torch::Tensor>>& C_list, c10::optional<std::vector<float>>& betas, torch::Dtype output_dtype);
std::vector<torch::Tensor> grougemm_bf16_fp16_tn_asm(std::vector<torch::Tensor>& A_list, std::vector<torch::Tensor>& B_list, std::vector<torch::Tensor>& D_list, 
                                                      std::vector<float>& alphas, c10::optional<std::vector<torch::Tensor>>& C_list, c10::optional<std::vector<float>>& betas, torch::Dtype output_dtype);
std::vector<torch::Tensor> grougemm_bf16_fp16_nn_asm(std::vector<torch::Tensor>& A_list, std::vector<torch::Tensor>& B_list, std::vector<torch::Tensor>& D_list, 
                                                      std::vector<float>& alphas, c10::optional<std::vector<torch::Tensor>>& C_list, c10::optional<std::vector<float>>& betas, torch::Dtype output_dtype);
Tensor m_grouped_w8a8_gemm_nt_contig_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, int mode);
Tensor m_grouped_w16a16_gemm_nt_contig_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, int mode);
Tensor m_grouped_w8a8_gemm_nt_nopad_contig_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, Tensor token_per_expert);

Tensor moe_w8a8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, std::optional<Tensor> topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_pad, uint32_t top_k, int mode, int delta);
Tensor moe_marlin_w8a8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, std::optional<Tensor> topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_pad, uint32_t top_k, int mode, int delta);
Tensor moe_marlin_w8a8_fp8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, std::optional<Tensor> topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_pad, uint32_t top_k, int mode, int delta);
Tensor moe_w4a8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, std::optional<Tensor> topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_pad, uint32_t top_k, int mode);
Tensor moe_w4a8_marlin_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, std::optional<Tensor> topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_pad, uint32_t top_k, int mode);
Tensor moe_groupgemm_w4a8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor problem_size, Tensor expert_offsets, int mode);
Tensor moe_groupgemm_marlin_w4a8_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor problem_size, Tensor expert_offsets, int mode);
Tensor m_grouped_marlin_w4a8_gemm_nt_masked_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor masked_m, int expected_m_per_group, int mode);
Tensor m_grouped_marlin_w8a8_gemm_nt_masked_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor masked_m, int expected_m_per_group, int mode);
Tensor m_grouped_marlin_fp8_gemm_nt_masked_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor masked_m, int expected_m_per_group, int mode);
Tensor m_grouped_bf16_gemm_nt_masked_asm(Tensor input, Tensor b_qweight, Tensor output, Tensor masked_m, int expected_m_per_group, int mode);
Tensor moe_w16a16_asm(Tensor input,Tensor b_qweight,Tensor output,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int top_k, int mode, int delta);
Tensor moe_marlin_w16a16_asm(Tensor input,Tensor b_qweight,Tensor output,std::optional<Tensor> topk_weights,Tensor sorted_token_ids,Tensor expert_ids,Tensor num_tokens_post_pad, int top_k, int mode, int delta);
Tensor moe_marlin_w4a16(torch::Tensor& a,
                        std::optional<torch::Tensor> const& c_or_none,
                        torch::Tensor& b_q_weight,
                        torch::Tensor& b_scale_zeros,
                        std::optional<torch::Tensor> const& g_idx_or_none,
                        std::optional<torch::Tensor> const& perm_or_none,
                        torch::Tensor& workspace,
                        torch::Tensor& sorted_token_ids,
                        torch::Tensor& expert_ids,
                        torch::Tensor& num_tokens_past_padded,
                        torch::Tensor& topk_weights,
                        int64_t moe_block_size,
                        int64_t top_k,
                        bool mul_topk_weights,
                        bool is_ep,
                        int64_t size_m,
                        int64_t size_n,
                        int64_t size_k,
                        bool is_k_full,
                        bool use_atomic_add,
                        bool use_fp32_reduce,
                        bool is_zp_float,
                        int64_t thread_n=-1, 
                        int64_t thread_k=-1,
                        int64_t blocks_per_cu=1
                        );
Tensor awq_marlin_repack(torch::Tensor& b_q_weight, int64_t size_k, int64_t size_n, int64_t num_bits);
Tensor moe_marlin_w4a8(
                        torch::Tensor& a_q,
                        torch::Tensor& a_scales,
                        torch::Tensor& c,
                        torch::Tensor& b_q_weight,
                        torch::Tensor& b_scales,
                        torch::Tensor& workspace,
                        torch::Tensor& global_reduce_buffer,  // 用于全局规约的缓冲区
                        torch::Tensor& sorted_token_ids,
                        torch::Tensor& expert_ids,
                        torch::Tensor& num_tokens_past_padded,
                        std::optional<torch::Tensor> topk_weights,
                        int64_t moe_block_size,
                        int64_t top_k,
                        bool is_ep,
                        int64_t size_m,
                        int64_t size_n,
                        int64_t size_k,
                        int64_t thread_n,
                        int64_t thread_k,
                        int64_t blocks_per_cu,
                        bool is_reduce
                        );
Tensor moe_marlin_w4fp8(
                        torch::Tensor& a_q, 
                        torch::Tensor& a_scales, 
                        torch::Tensor& c,
                        torch::Tensor& b_q_weight, 
                        torch::Tensor& b_scales,
                        torch::Tensor& workspace, 
                        torch::Tensor& global_reduce_buffer,  // 用于全局规约的缓冲区
                        torch::Tensor& sorted_token_ids, 
                        torch::Tensor& expert_ids,
                        torch::Tensor& num_tokens_past_padded, 
                        std::optional<torch::Tensor> topk_weights,
                        int64_t moe_block_size, 
                        int64_t top_k, 
                        bool is_ep,
                        int64_t size_m, 
                        int64_t size_n,
                        int64_t size_k,
                        int64_t thread_n,
                        int64_t thread_k,
                        int64_t blocks_per_cu,
                        bool is_reduce
                        );
Tensor awq_marlin_repack_w4a8(torch::Tensor& b_q_weight, torch::Tensor& marlin_weight, int64_t size_batch, int64_t size_k, int64_t size_n);
Tensor ds_concat(torch::Tensor input_A, torch::Tensor input_B, torch::Tensor output, int32_t mode);
void blockwise_scaled_cast_transpose(const Tensor& input,std::optional<Tensor> output,std::optional<Tensor> scale_inv,
                                    std::optional<Tensor> output_t,std::optional<Tensor> scale_inv_t,std::optional<Tensor> noop,
                                    const int block_len,const int block_scaling_dim,const bool rowwise,const bool columnwise,
                                    const float epsilon,const bool pow2_scale,const bool all_gather_usage, at::ScalarType out_dtype);

void gemma_rms_norm_per_token_int8_quant_out(
    Tensor& norm, Tensor& quant, Tensor& scales, const Tensor& input,
    const Tensor& weight, double epsilon, std::optional<Tensor> residual,
    std::optional<Tensor> residual_output);
void rms_norm_dynamic_per_token_quant(Tensor &output,Tensor& input,const Tensor& weight,Tensor scales,double epsilon,std::optional<Tensor> residual,bool update_input,double limit);
void rms_norm_dynamic_per_token_quant_sglang(Tensor &output,Tensor& input,const Tensor& weight,Tensor scales,double epsilon,std::optional<Tensor> residual,bool update_input,double limit,std::optional<Tensor> smooth_scale,std::optional<Tensor> norm_output,bool clamp_norm_output,std::optional<Tensor> residual_output,std::optional<Tensor> clamped_output);
void mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang(Tensor& q_out,Tensor& packed_input,const Tensor& q_weight,const Tensor& kv_weight,
                                                       Tensor q_scales,double q_epsilon,double kv_epsilon);
void rms_norm_fp8_quant(Tensor &output,Tensor& input,const Tensor& weight,Tensor scales,double epsilon,std::optional<Tensor> residual,bool update_input, int fp8type, std::optional<Tensor> norm_output);
void create_gemmbias_handle();
void destroy_gemmbias_handle();
void create_gemmdbias_handle();
void destroy_gemmdbias_handle();
void store_kv_cache(torch::Tensor packed_qkv,torch::Tensor& K_cache,torch::Tensor& V_cache,torch::Tensor q_lens,torch::Tensor accum_q_lens,
                              torch::Tensor cache_lens,torch::Tensor cache_slot_ids,torch::Tensor k_scale,torch::Tensor v_scale,const std::string& kv_cache_dtype_str,int q_head_num,int kv_head_num);
void store_kv_cache_paged(const torch::Tensor& key, const torch::Tensor& value,torch::Tensor& K_cache, torch::Tensor& V_cache,const torch::Tensor& q_lens, const torch::Tensor& accum_q_lens,
                          const torch::Tensor& cache_lens, const torch::Tensor& block_table,const torch::Tensor& k_scale, const torch::Tensor& v_scale,const std::string& kv_cache_dtype_str);

void topk_softmax(torch::Tensor& topk_weights, torch::Tensor& topk_indices,torch::optional<torch::Tensor>& token_expert_indices,torch::Tensor& gating_output,  bool Is_renormalize = false);
void rotary_embedding_fuse(torch::Tensor& positions,  torch::Tensor& query, std::optional<torch::Tensor> key,int64_t head_size,torch::Tensor& cos_sin_cache, bool is_neox);    
void rotary_embedding_deepseek_fuse(torch::Tensor& positions,  torch::Tensor& query, std::optional<torch::Tensor> key,int64_t head_size,torch::Tensor& cos_sin_cache, bool is_neox, std::optional<torch::Tensor> offsets, bool round_bf16_products, std::optional<torch::Tensor> query_out, std::optional<torch::Tensor> key_out);
void moe_align_block_size(
    torch::Tensor topk_ids, int64_t num_experts, int64_t block_size,
    torch::Tensor sorted_token_ids, torch::Tensor experts_ids,
    torch::Tensor num_tokens_post_pad,
    const torch::optional<torch::Tensor> &expert_map =  torch::nullopt,
    const torch::optional<torch::Tensor> &expert_mask =  torch::nullopt, // bool
    const torch::optional<torch::Tensor> &num_local_tokens =  torch::nullopt,bool Is_EP = false,bool Is_fuse_fill = true); 

//------------------------------------------------- groupgemm ---------------------------------------//
Tensor groupgemm(Tensor &a, Tensor &b, Tensor &batch_sizes, bool trans_b);
// std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> groupgemm_permute(const Tensor& tokens, const Tensor& routing_map);
// Tensor groupgemm_unpermute(const Tensor& permuted_tokens, const Tensor& sorted_indices, const std::vector<int64_t>& restore_shape, std::optional<torch::Tensor> probs, std::optional<torch::Tensor> routing_map, const Tensor& expert_m_count);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> groupgemm_permute(const torch::Tensor& tokens, const torch::Tensor& routing_map);
torch::Tensor groupgemm_unpermute(const torch::Tensor& permuted_tokens, const torch::Tensor& sorted_indices, const std::vector<int64_t>& restore_shape, std::optional<torch::Tensor> probs, std::optional<torch::Tensor> routing_map, const torch::Tensor& expert_m_count, bool use_fp32);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> fuse_groupgemm_permute_quant(const torch::Tensor& tokens, const torch::Tensor& routing_map, torch::Tensor& scales);
//------------------------------------------------- groupgemm ---------------------------------------//

std::vector<Tensor> moe_fused_gate(torch::Tensor& input, torch::Tensor& bias, int64_t num_expert_group, int64_t topk_group, int64_t topk, int64_t n_share_experts_fusion, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output, bool output_indices_int64);
std::vector<Tensor> moe_fuse_gate_per_gourp_topk(torch::Tensor& input, torch::Tensor& bias, int64_t num_expert_group, int64_t topk_per_group, int64_t num_pad_experts, int64_t num_shared_experts, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output);

void fuse_silu_mul_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, torch::optional<torch::Tensor> &num_local_tokens_tensor, int topK, int expert_m, torch::optional<torch::Tensor> &expert_ids) ;
void fuse_silu_mul_clamp_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, double limit, bool use_gelu, const c10::optional<torch::Tensor>& smooth_scale, const c10::optional<torch::Tensor>& num_local_tokens_tensor = c10::nullopt, int expect_m = -1, bool round_silu = true);
void fuse_silu_mul_clamp_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, double limit, const torch::Tensor& mask_m, int expect_m, bool use_gelu, const c10::optional<torch::Tensor>& smooth_scale, bool round_silu, bool prefill_fast);
void fuse_silu_mul_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, torch::optional<torch::Tensor> &tokens_per_expert, torch::optional<torch::Tensor> &num_local_tokens_tensor,int topK,int expert_m);
void fuse_situ_mul_quant_contiguous(torch::Tensor& input, torch::Tensor& out, torch::Tensor& scales, double situ_beta, double situ_linear_beta);
void fuse_situ_mul_quant_ep(torch::Tensor& input, torch::Tensor& out, torch::Tensor& scales, torch::Tensor& masked_m, double situ_beta, double situ_linear_beta, int64_t expect_m);
void fuse_situ_mul_fp8_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, int64_t fp8type, double situ_beta, double situ_linear_beta, double limit);
void fuse_situ_mul_fp8_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, int64_t fp8type, torch::Tensor& masked_m, double situ_beta, double situ_linear_beta, double limit, int64_t expect_m);
void fuse_silu_mul_fp8_quant(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, const int fp8type, torch::optional<torch::Tensor> &num_local_tokens_tensor, int topK, int expert_m, torch::optional<torch::Tensor> &expert_ids, float limit = -1.0f, bool per_token_scale = false);
void swiglu_oai_fp8_quant_masked(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, int64_t, int64_t);
void swiglu_oai_fp8_quant_masked_flat(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, int64_t, int64_t);
void fuse_silu_mul_fp8_quant_ep(torch::Tensor& input, torch::Tensor& output, torch::Tensor& scales, const int fp8type, torch::optional<torch::Tensor> &tokens_per_expert, torch::optional<torch::Tensor> &num_local_tokens_tensor,int topK,int expert_m, float limit);
void fuse_silu_and_mul(torch::Tensor& input, torch::Tensor& out);
void fuse_silu_and_mul_ep(torch::Tensor& input, torch::Tensor& out, const torch::Tensor& mask_m, int expect_m);
void moe_sum(torch::Tensor &input,
             torch::Tensor &output, 
             const torch::optional<torch::Tensor> &bias = torch::nullopt ,
             const torch::optional<torch::Tensor> &expert_mask = torch::nullopt ,
             const torch::optional<torch::Tensor> &num_local_tokens = torch::nullopt ,
             const float factor = 1.f,const int expect_m = -1);    
Tensor ms_deform_attn_cuda_forward(const Tensor &value, const Tensor &spatial_shapes, const Tensor &level_start_index, const Tensor &sampling_loc, const Tensor &attn_weight, const int im2col_step);
void ms_deform_attn_cuda_backward(const Tensor &value, const Tensor &spatial_shapes, const Tensor &level_start_index, const Tensor &sampling_loc, const Tensor &attn_weight, const Tensor &grad_output, Tensor &grad_value, Tensor &grad_sampling_loc, Tensor &grad_attn_weight, const int im2col_step);
void mha_norm_rope_qkv_inplace_cuda(at::Tensor qkv, c10::optional<at::Tensor> gamma_q, c10::optional<at::Tensor> beta_q, c10::optional<at::Tensor> gamma_k,c10::optional<at::Tensor> beta_k,at::Tensor cos, at::Tensor sin, double eps);
void cross_norm_rope_q_kv_inplace_cuda(at::Tensor q,at::Tensor kv,  c10::optional<at::Tensor> gamma_q, c10::optional<at::Tensor> beta_q,c10::optional<at::Tensor> gamma_k,c10::optional<at::Tensor> beta_k, at::Tensor cos,  at::Tensor sin,  double eps);
torch::Tensor box_cost(const torch::Tensor &pred, const torch::Tensor &target, const torch::Tensor &inst_weights, const torch::Tensor &dim_weights, const float cost_weight); 
torch::Tensor encode_reg_t(const torch::Tensor &input, const torch::Tensor &lengths); 
torch::Tensor mqa_logits(
    torch::Tensor& Q,
    torch::Tensor& K,
    torch::Tensor& Weights,
    torch::Tensor& KS,
    torch::Tensor& KE,
    int q_seq_len,
    int kv_seq_len,
    int num_heads,
    int head_dim,
    const torch::optional<torch::Tensor> &KV_scale =  torch::nullopt,
    bool clean_logits = true,
    const torch::optional<torch::Tensor> &D_out = torch::nullopt);
std::vector<torch::Tensor> batch_linear_assignment(torch::Tensor cost);
void fill_zeros(Tensor &out, int bs, int hidden_size);
void rms_rotary_embedding_fuse(Tensor &positions,Tensor &query,Tensor &key,int64_t head_size,Tensor &cos_sin_cache, bool is_neox,Tensor weight_q,Tensor weight_k,c10::optional<Tensor> residual_q,c10::optional<Tensor> residual_k,double epsilon);
void reshape_and_cache_cuda(torch::Tensor& key,torch::Tensor& value, torch::Tensor& key_cache, torch::Tensor& value_cache, torch::Tensor& slot_mapping, const std::string& kv_cache_dtype, torch::Tensor& k_scale, torch::Tensor& v_scale);
void ep_fused_quant_scatter(torch::Tensor input,torch::Tensor topk_ids,torch::optional<torch::Tensor> expert_map_opt,torch::Tensor expert_num_tokens,torch::Tensor aq_out,torch::Tensor aq_scale_out,torch::Tensor m_indices,torch::Tensor inv_perm, int local_num_experts,int alignment);
void ep_scatter(torch::Tensor aq,torch::Tensor aq_scale,torch::Tensor topk_ids,torch::optional<torch::Tensor> expert_map_opt, torch::Tensor expert_num_tokens,torch::Tensor aq_out,torch::Tensor aq_scale_out,torch::optional<torch::Tensor> m_indices_opt,torch::Tensor inv_perm,int local_num_experts,int alignment);
std::vector<torch::Tensor> ep_permute_int8_small(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, int64_t, int64_t, std::optional<torch::Tensor>);
std::vector<torch::Tensor> shared_gateup_int8_epilogue(
    const torch::Tensor&, std::optional<torch::Tensor>,
    std::optional<torch::Tensor>, int64_t, double,
    std::optional<torch::Tensor>, std::optional<torch::Tensor>);

void destindex_copy_quantize_int8_cuda(const torch::Tensor& input, torch::Tensor& scale_zero, torch::Tensor& output);
void destindex_dequantize_int8_cuda(const torch::Tensor& input, const torch::Tensor& scale_zero, torch::Tensor& output);
void store_paged_index_int8(const torch::Tensor& values, torch::Tensor& dst_q, torch::Tensor& dst_s, const torch::Tensor& slots, const torch::Tensor& valid);
std::vector<at::Tensor> kimi_k2_moe_fused_gate(at::Tensor &input, at::Tensor &bias, int64_t topk,bool renormalize, double routed_scaling_factor,bool apply_routed_scaling_factor_on_output); 
void fuse_rms_mrope_cuda(Tensor &q, Tensor &k, const Tensor &cos, const Tensor &sin, const std::vector<int>& mrope_section, int head_size, int rotary_dim,bool is_interleaved,Tensor weight_q,Tensor weight_k,c10::optional<Tensor> residual_q,c10::optional<Tensor> residual_k,double epsilon);
void ep_gather(torch::Tensor& a,torch::Tensor& topk_ids,torch::Tensor& topk_weights,torch::Tensor& inv_perm,torch::optional<torch::Tensor> expert_map,torch::Tensor& output,bool specialize_k8 = false,bool accumulate = false);
torch::Tensor backward_polyfill_cuda(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,torch::Tensor grad_output,torch::Tensor grad_vertices,int width,int height,float inv_smoothness,int mode);
std::vector<torch::Tensor> forward_polyfill_cuda(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,int width,int height,float inv_smoothness,int mode);
torch::Tensor backward_polyfill_lightop(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,torch::Tensor grad_output,torch::Tensor grad_vertices,int width,int height,float inv_smoothness,int mode);
std::vector<torch::Tensor> forward_polyfill_lightop(torch::Tensor vertices,torch::Tensor output,torch::Tensor nearest_edge_map,int width,int height,float inv_smoothness,int mode);
void ep_fused_smooth_quant_scatter(
    torch::Tensor input, 
    torch::Tensor topk_ids,
    torch::optional<torch::Tensor> expert_map_opt,
    torch::Tensor expert_offsets,
    torch::Tensor smooth_scale,
    torch::Tensor aq_out, 
    torch::Tensor aq_scale_out,
    torch::Tensor m_indices, 
    torch::Tensor inv_perm,
    int local_num_experts, int alignment); 
void per_token_dynamic_quant_int8(torch::Tensor& out, torch::Tensor const& input, torch::Tensor& scales, torch::Tensor const& smoothscale, bool round_after_smooth, double limit);
bool try_stage_moe_int8_out(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&);
void per_token_quant_int8_minimax_out(torch::Tensor&, const torch::Tensor&, torch::Tensor&, int64_t);
void rope_per_token_quant_out(const torch::Tensor &, const torch::Tensor &,
                              const torch::Tensor &, torch::Tensor &,
                              torch::Tensor &, int64_t, int64_t, bool,
                              int64_t, bool);
void scale_per_token_quant_int8_out(
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &,
    std::optional<torch::Tensor>, torch::Tensor &, torch::Tensor &,
    at::ScalarType, bool, int64_t, int64_t);
void per_token_quant_int8_out(torch::Tensor& out, const torch::Tensor& input, torch::Tensor& scales,
    const c10::optional<torch::Tensor>& smooth, const c10::optional<torch::Tensor>& weights,
    const c10::optional<torch::Tensor>& gate_output);
void rms_norm_opt(torch::Tensor& out,torch::Tensor& input,torch::Tensor& weight,double epsilon,double limit);
void rms_norm_no_weight(
    torch::optional<torch::Tensor> out,
    torch::Tensor& input,
    torch::optional<torch::Tensor> weight,
    double epsilon);
void fused_add_rms_norm_opt(torch::Tensor& input,torch::Tensor& residual, torch::Tensor& weight,double epsilon,double limit,bool use_aligned_loads = false);
void layer_norm_opt(torch::Tensor& out,torch::Tensor& input,torch::Tensor& weight,torch::Tensor& bias,double epsilon,double limit);
void fused_add_layer_norm_opt(torch::Tensor& input,torch::Tensor& residual,torch::Tensor& weight,torch::Tensor& bias,double epsilon,double limit);
void silu_and_mul_opt(torch::Tensor& out,torch::Tensor& input);
void gelu_and_mul_opt(torch::Tensor& out,torch::Tensor& input);
void gelu_tanh_and_mul_opt(torch::Tensor& out,torch::Tensor& input); 
void relu2_opt(torch::Tensor& out,torch::Tensor& input); 
std::tuple<Tensor, Tensor> reduce_max_opt(const Tensor& input);
std::tuple<Tensor, Tensor> reduce_max_opt_out(const Tensor& input, Tensor& values, Tensor& indices);
std::tuple<Tensor, Tensor> reduce_min_opt(const Tensor& input);
std::tuple<Tensor, Tensor> reduce_min_opt_out(const Tensor& input, Tensor& values, Tensor& indices);
Tensor index_select_opt(const Tensor& src, int64_t dim, const Tensor& index);
Tensor index_select_opt_out(const Tensor& src, int64_t dim, const Tensor& index, Tensor& out);
Tensor index_add_opt(const Tensor& dst, int64_t dim, const Tensor& index, const Tensor& src, bool assume_unique);
Tensor index_add_opt_out(Tensor& dst, int64_t dim, const Tensor& index, const Tensor& src, bool assume_unique);
Tensor embedding_opt(Tensor& dst, Tensor& index, Tensor& weight);
Tensor gather_opt(Tensor& dst, Tensor& index, Tensor& src, bool special);
Tensor scatter_opt(Tensor& dst, Tensor& index, Tensor& src, bool special);
// Elementwise activations: gelu/silu reuse the functors in
// kernels/activation_kernels_opt.cu; log is a new natural-log operator.
Tensor gelu_opt(const Tensor& input, c10::string_view approximate);
Tensor gelu_opt_out(const Tensor& input, Tensor& output, c10::string_view approximate);
Tensor silu_opt(const Tensor& input);
Tensor silu_opt_out(const Tensor& input, Tensor& output);
Tensor log_opt(const Tensor& input);
Tensor log_opt_out(const Tensor& input, Tensor& output);
std::vector<Tensor> topk_power2_opt(Tensor& value, Tensor& indice, Tensor& src, int64_t k);
Tensor topk_remap_block_candidates(const Tensor& scores, const Tensor& blocks, int64_t topk, int64_t ratio);
Tensor topk_causal_row_indices(const Tensor& scores, const Tensor& lengths, int64_t topk);
torch::Tensor reshape_to_float(torch::Tensor input, int64_t vocab_size);
torch::Tensor add_int8(const torch::Tensor& a, const torch::Tensor& b, bool saturate=true);
torch::Tensor sub_int8(const torch::Tensor& a, const torch::Tensor& b, bool saturate=true);
std::tuple<torch::Tensor, torch::Tensor> pack_padded_sequence_custom(
    const torch::Tensor& input,
    const torch::Tensor& lengths,
    bool batch_first);
torch::Tensor fake_quantize_per_tensor_affine_custom(
    const torch::Tensor& input,
    float scale,
    int64_t zero_point,
    int64_t quant_min,
    int64_t quant_max);
torch::Tensor fake_quantize_per_channel_affine_custom(
    const torch::Tensor& input,
    const torch::Tensor& scale,
    const torch::Tensor& zero_point,
    int64_t axis,
    int64_t quant_min,
    int64_t quant_max);
torch::Tensor awq_w4a16_dequant_trans(
    torch::Tensor _weight, 
    torch::Tensor _scaling_factors, 
    torch::Tensor _zeros, 
    int IC, 
    int OC, 
    int group_size);
//------------------------------------------------- bilinear_upsample ---------------------------------------//
torch::Tensor bilinear_upsample(const torch::Tensor& x, const std::vector<int64_t>& output_size);
torch::Tensor bilinear_upsample_backward(const torch::Tensor& grad_output, const std::vector<int64_t>& input_size);
//------------------------------------------------- bilinear_upsample ---------------------------------------//
std::vector<torch::Tensor> ds_fused_qkv_cast_fp8(
  torch::Tensor q,
  torch::Tensor kv_nope, 
  torch::Tensor k_pe,   
  int64_t qk_nope_head_dim, 
  int64_t v_head_dim
);
void gather_convert_fp8_cache(
    torch::Tensor const& src_cache,    
    torch::Tensor const& dst,          
    torch::Tensor const& block_table,  
    torch::Tensor const& cu_seq_lens,  
    int64_t batch_size,
    double scale,                      
    const std::string& kv_cache_dtype, 
std::optional<torch::Tensor> seq_starts = std::nullopt);
void gather_and_maybe_dequant_cache(
    const torch::Tensor& src_cache,
    const torch::Tensor& dst,
    const torch::Tensor& block_table,
    const torch::Tensor& cu_seq_lens,
    const torch::Tensor& token_to_seq,
    int64_t num_tokens,
    const std::string& kv_cache_dtype,
    const torch::Tensor& scale,
    std::optional<torch::Tensor> seq_starts);
void fused_rms_norm_rope_int8quant_contiguous(
    torch::Tensor& positions, 
    torch::Tensor& q_pe, 
    torch::Tensor& k_pe, 
    torch::Tensor& kv_c, 
    torch::Tensor& kv_c_normed,      
    torch::Tensor& kv_c_normed_int8, 
    torch::Tensor& kv_c_normed_scale, 
    torch::Tensor& weight, 
    torch::Tensor& cos_sin_cache, 
    torch::Tensor& slot_mapping, 
    torch::Tensor& kv_cache, 
    std::string& kv_cache_dtype_str, 
    float kv_cache_scale, 
    bool is_neox_style, 
    float epsilon);
void per_token_quant_fp8(
    torch::Tensor& out,          // [..., hidden_size]
    torch::Tensor const& input,  // [..., hidden_size]
    torch::Tensor& scales, int64_t quant_ndim, int64_t threads);
void rms_norm_smooth_per_token_dynamic_quant(
  Tensor &out,            
  Tensor& input,                
  std::optional<Tensor> weight,  
  const Tensor& smooth_scale,    
  Tensor scales,                
  double epsilon,
  std::optional<Tensor> residual,
  std::optional<Tensor> after_norm,    
  std::optional<Tensor> after_residual,
  bool update_input,               
  bool update_res                   
);
void swiglu_oai_build_gate_table(torch::Tensor&,double,double);
void swiglu_oai_build_int8_quant_table(torch::Tensor&);
void swiglu_oai_int8_quant_contiguous_tables(const torch::Tensor&,torch::Tensor&,torch::Tensor&,const torch::Tensor&,const torch::Tensor&,double,double,double);
void swiglu_oai_int8_quant_contiguous_block_tables(const torch::Tensor&,torch::Tensor&,torch::Tensor&,const torch::Tensor&,const torch::Tensor&,double,double,double,int64_t,int64_t);
void swiglu_oai_int8_quant_contiguous_direct(const torch::Tensor&,torch::Tensor&,torch::Tensor&,const torch::Tensor&,const torch::Tensor&,double,double,double,int64_t,int64_t);
void swiglu_oai_int8_quant_masked_flat_tables(const torch::Tensor&,torch::Tensor&,torch::Tensor&,const torch::Tensor&,const torch::Tensor&,const torch::Tensor&,double,double,double,int64_t,int64_t);
void swiglu_oai_int8_quant_contiguous(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double);
void swiglu_oai_int8_quant_vllm_contiguous(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double, const std::optional<torch::Tensor>&, int64_t);
void swiglu_oai_int8_quant_vllm_transposed(const torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, double, const torch::Tensor&, int64_t);
void swiglu_oai_int8_quant_masked(const torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&, double, double, double);
std::vector<torch::Tensor> swiglu_oai_fp8_quant_contiguous(const torch::Tensor& input, double alpha, double beta, double limit);

std::vector<torch::Tensor> add_rms_norm_dynamic_quant(
  torch::Tensor& hidden_states,
  torch::Tensor& norm_weight,
  torch::Tensor& smooth_scale,
  torch::Tensor& residual,
  torch::Tensor& quant_tokens,
  torch::Tensor& per_token_scale,
  torch::Tensor& after_res,
  torch::Tensor& after_norm,
  int64_t output_mode,
  double eps);
void moe_swiglu_dynamic_quant(torch::Tensor& scatter_tokens, torch::Tensor& smooth, torch::Tensor& experts_tokens_count, torch::Tensor& experts_tokens_start, torch::Tensor& output, torch::Tensor& scales, float beta);
void per_token_group_quant_fp8(
    torch::Tensor& out,        
    torch::Tensor  input, 
    torch::Tensor& scales,
    int group_size,            
    float eps = 1e-5f,         
    bool use_ue8m0 = false);    
void top_k_per_row_prefill(const torch::Tensor& logits,
        const torch::Tensor& rowStarts,
        const torch::Tensor& rowEnds, torch::Tensor& indices,
        int64_t numRows, int64_t stride0, int64_t stride1,
        int64_t topK);
void top_k_per_row_decode(const torch::Tensor& logits, int64_t next_n,
        const torch::Tensor& seqLens, torch::Tensor& indices,
        int64_t numRows, int64_t stride0, int64_t stride1,
        int64_t topK); 
torch::Tensor convert_req_index_to_global_index(
    torch::Tensor req_id,
    torch::Tensor block_table,
    torch::Tensor token_indices,
    int BLOCK_SIZE,
    int NUM_TOPK_TOKENS,
    bool HAS_PREFILL_WORKSPACE,
    std::optional<torch::Tensor> prefill_workspace_request_ids,
    std::optional<torch::Tensor> prefill_workspace_starts);
void fuse_qkv_head_rms_norm(
    torch::Tensor& token_data,   
    torch::Tensor& q_weight,     
    torch::Tensor& k_weight,    
    int q_head_num,
    int kv_head_num,
    int qk_head_dim,
    double epsilon); 
void gemma_fused_add_rmsnorm(torch::Tensor& input, torch::Tensor& residual, torch::Tensor& weight, double epsilon);
void gemma_rmsnorm(torch::Tensor& out, torch::Tensor& input, torch::Tensor& weight, double epsilon);
void gemma_rms_norm_fp8_quant(
  Tensor &out, Tensor& input, const Tensor& weight, Tensor scales, 
  double epsilon, std::optional<Tensor> residual, bool update_input, int fp8type
);  
void cp_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,         // [NUM_BLOCKS, BLOCK_SIZE, 656]
    torch::Tensor const& dst,               // [TOT_TOKENS, 576]
    torch::Tensor const& block_table,       // [BATCH, BLOCK_INDICES]
    torch::Tensor const& seq_lens,          // [BATCH]
    torch::Tensor const& workspace_starts,  // [BATCH]
    int64_t batch_size); 
void prefill_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,
    torch::Tensor const& page_table_flat,
    torch::Tensor const& kv_dst);
void decode_gather_and_up_convert(
    torch::Tensor const& src_cache,
    torch::Tensor const& token_ids,
    torch::Tensor const& dst,
    torch::Tensor const& valid_lengths);
void decode_gather_and_up_convert_with_indices(
    torch::Tensor const& src_cache,
    torch::Tensor const& token_ids,
    torch::Tensor const& dst,
    torch::Tensor const& valid_lengths,
    torch::Tensor const& compact_indices,
    int64_t tokens_per_request,
    std::optional<torch::Tensor> dedup_table,
    bool reuse_compact_indices);
void dequantize_k_cache_paged_hcu(
    const Tensor& cache, const Tensor& token_ids, Tensor& output,
    int64_t page_size, bool fp8_fnuz);
void dsv41_rope_fake_quant_store(
    const Tensor& input, const Tensor& freqs, Tensor& cache,
    const Tensor& indices, int64_t page_size);
Tensor index_max4_norm(const Tensor&, const Tensor&, double);
Tensor dsv41_pool_adjacent_rows(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
Tensor dsv41_pool_pairs_norm(
    const Tensor& previous, const Tensor& current,
    const Tensor& previous_score, const Tensor& score, const Tensor& weight, double eps);
Tensor engram_gated_residual(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
Tensor engram_check_columns(const Tensor&, int64_t);
Tensor engram_unpack_columns(const Tensor&, const Tensor&, int64_t);
Tensor strided_kv_rmsnorm_rope(const Tensor& kv, const Tensor& weight, const Tensor& freqs,
                       const Tensor& positions, double epsilon, bool preserve_neg_zero = false);
std::tuple<torch::Tensor, torch::Tensor> inverse_rope_tail_quant_int8(
    const torch::Tensor& x, const torch::Tensor& freqs, const torch::Tensor& positions,
    bool group_major = false);
Tensor inverse_rope_copy_bf16_64(const Tensor&, const Tensor&, const Tensor&);
Tensor engram_gather_owned_fp8(const Tensor& ids, int64_t weight_address,
                               int64_t scale_address, int64_t row_lo, int64_t row_hi);
std::vector<Tensor> engram_hash_ids_hcu(
    const Tensor&, const Tensor&, const Tensor&,
    const std::optional<Tensor>&, const std::optional<Tensor>&,
    const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t);
at::Tensor build_interleaved_prefill_indices(
    const at::Tensor& selection, const at::Tensor& positions, const at::Tensor& request,
    const at::Tensor& prefix, const at::Tensor& valid, const at::Tensor& floor,
    const at::Tensor& table, const std::optional<at::Tensor>& saved,
    int64_t main_base, int64_t swa_base, int64_t scratch_base, int64_t cp_rank, int64_t cp_size);
void combine_topk_swa_indices_hcu(
    const Tensor& topk_indices, const Tensor& query_start_loc,
    const Tensor& query_pos, const Tensor& seq_lens, const Tensor& gather_lens,
    const Tensor& compressed_base, const Tensor& swa_base,
    Tensor& out_indices, Tensor& out_lens,
    int64_t window_size, int64_t compress_ratio, int64_t topk,
    const std::optional<Tensor>& swa_indices, const std::optional<Tensor>& swa_lengths);
std::vector<torch::Tensor> dsv4_pack_c4_topk_workspace(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t);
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

void dsv4_store_masked_fp8_rows(const Tensor&, const Tensor&, const Tensor&, const Tensor&);
void dsv4_pack_cp_kv_out(const Tensor&, const Tensor&);
void dsv4_commit_cp_kv_out(const Tensor&, const Tensor&, int64_t, const Tensor&, const c10::optional<Tensor>&);
void dsv4_scatter_cp_kv_out(const Tensor&, const Tensor&, const Tensor&, const Tensor&);
std::tuple<Tensor, Tensor> dequantize_selected_attention_rows(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const std::optional<Tensor>&, const std::optional<Tensor>&, const Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t);
Tensor dsv4_dequantize_k_cache_paged_indices_out(const Tensor&, const Tensor&, const Tensor&, int64_t);
void dsv4_dequantize_k_cache_window_out(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int32_t, int32_t);
void dsv4_dequantize_k_cache_paged_out(
    torch::Tensor const& cache_u8,
    torch::Tensor const& page_table,
    torch::Tensor const& out,
    int64_t page_size,
    std::optional<torch::Tensor> valid_count);
void dsv4_gather_upconvert_combined_k_cache_paged(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const Tensor&, const Tensor&, const Tensor&, int64_t);
void dsv4_gather_upconvert_query_reuse_k_cache_paged(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t);
void dsv4_refresh_compact_swa_k_cache_paged(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const Tensor&, const Tensor&, const Tensor&, int64_t);
void dsv4_gather_upconvert_k_cache_paged(
    torch::Tensor const& cache,
    torch::Tensor const& indices,
    torch::Tensor const& lengths,
    torch::Tensor const& dst,
    torch::Tensor const& compact,
    int64_t page_size);
void dsv4_gather_upconvert_dual_k_cache_paged(
    torch::Tensor const& swa_cache,
    torch::Tensor const& swa_indices,
    torch::Tensor const& swa_lengths,
    torch::Tensor const& swa_dst,
    torch::Tensor const& swa_compact,
    int64_t swa_page_size,
    torch::Tensor const& extra_cache,
    torch::Tensor const& extra_indices,
    torch::Tensor const& extra_lengths,
    torch::Tensor const& extra_dst,
    torch::Tensor const& extra_compact,
    int64_t extra_page_size);
void dsv4_gather_upconvert_dedup_k_cache_paged(
    torch::Tensor const& cache,
    torch::Tensor const& indices,
    torch::Tensor const& lengths,
    torch::Tensor const& dst,
    torch::Tensor const& compact,
    int64_t page_size,
    torch::Tensor const& owner_map,
    torch::Tensor const& epoch);
void dsv4_gather_upconvert_dual_dedup_k_cache_paged(
    torch::Tensor const& swa_cache,
    torch::Tensor const& swa_indices,
    torch::Tensor const& swa_lengths,
    torch::Tensor const& swa_dst,
    torch::Tensor const& swa_compact,
    int64_t swa_page_size,
    torch::Tensor const& swa_owner_map,
    torch::Tensor const& swa_epoch,
    torch::Tensor const& extra_cache,
    torch::Tensor const& extra_indices,
    torch::Tensor const& extra_lengths,
    torch::Tensor const& extra_dst,
    torch::Tensor const& extra_compact,
    int64_t extra_page_size,
    torch::Tensor const& extra_owner_map,
    torch::Tensor const& extra_epoch);
void fast_topk_transform_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& dst_page_table,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q,
    std::optional<at::Tensor> row_starts_opt,
    bool parallel_candidates,
    bool long_parallel_candidates);
void fast_topk_transform_sparse_mask_interface(
    const at::Tensor& score,
    const at::Tensor& nonzero_mask,
    const at::Tensor& lengths,
    at::Tensor& dst_page_table,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q);
void fast_topk_transform_ragged_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& topk_indices_ragged,
    const at::Tensor& topk_indices_offset,
    std::optional<at::Tensor> row_starts_opt);
at::Tensor adaptive_top256_logical_ids(const at::Tensor& scores, const at::Tensor& lengths, bool sort_indices);
#ifdef USE_ROCM
int64_t topk2048_workspace_size(int64_t rows, int64_t width);
void topk_transform_v2_interface(
    const at::Tensor &scores, const at::Tensor &lengths, const at::Tensor &out,
    std::optional<at::Tensor> starts, std::optional<at::Tensor> offsets,
    std::optional<at::Tensor> pages, int64_t page_size,
    std::optional<at::Tensor> requests, std::optional<at::Tensor> cu,
    std::optional<at::Tensor> raw, std::optional<at::Tensor> workspace,
    std::optional<at::Tensor> counts, bool ordered);
#endif
void topk_transform_ragged_v2_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    const at::Tensor& offsets,
    std::optional<at::Tensor> row_starts_opt);
void fast_kpool_topk_transform_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    int64_t pool_size,
    const at::Tensor& seq_lens,
    std::optional<at::Tensor> page_table_opt,
    std::optional<at::Tensor> topk_indices_offset_opt,
    std::optional<at::Tensor> row_starts_opt,
    std::optional<at::Tensor> page_table_row_index_opt);
void fuse_act_quant_and_store_index_k_cache(
    torch::Tensor input,      
    torch::Tensor buf,     
    torch::Tensor loc,    
    int page_size,
    float eps = 1e-5f,         
    bool use_ue8m0 = false,
    bool is_e4m3 = true);   
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fuse_qk_quant_and_store_index_k_cache(
    torch::Tensor q_input,        // [num_tokens, q_hidden_size]
    torch::Tensor k_input,        // [num_tokens, k_hidden_size]
    torch::Tensor k_buf,          // The destination Paged Cache Buffer (uint8)
    torch::Tensor k_loc,          // [num_tokens] the cache block indices (int64)
    int page_size,
    c10::optional<torch::Tensor> weights_in_opt = c10::nullopt,
    float q_scale_factor = 1.0f,  
    float k_scale_factor = 1.0f,  
    float eps = 1e-5f,        
    bool use_ue8m0 = false,
    bool is_e4m3 = true);
void fuse_layernorm_rotary_embedding(
    at::Tensor& positions, 
    at::Tensor& query, 
    at::Tensor& key,
    int64_t head_size, 
    at::Tensor& cos_sin_cache, 
    bool is_neox, 
    std::optional<at::Tensor> weight_q, 
    std::optional<at::Tensor> bias_q,   
    std::optional<at::Tensor> weight_k, 
    std::optional<at::Tensor> bias_k,   
    std::optional<at::Tensor> residual_q,
    std::optional<at::Tensor> residual_k,
    double epsilon);   
std::vector<at::Tensor> fuse_norm_rope_quant_fp8(
    at::Tensor positions, 
    at::Tensor query, 
    at::Tensor key,
    int64_t head_size, 
    at::Tensor cos_sin_cache, 
    bool is_neox, 
    bool is_rmsnorm,
    std::optional<at::Tensor> weight_k, 
    std::optional<at::Tensor> bias_k,   
    double epsilon);      
void fused_quantize_and_store_mla_kv_cache(
    torch::Tensor k_nope,  
    torch::Tensor k_rope,    
    torch::Tensor kv_buffer, 
    torch::Tensor loc,        
    const std::string& fp8_dtype = "fp8_e4m3",
    float eps = 1e-5f
);
void fused_quantize_and_store_mla_kv_cache_dual(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, float);
torch::Tensor main_kv_loc_to_compact(torch::Tensor, torch::Tensor, int64_t);
void fused_concat_and_store_mla_kv_cache(
    torch::Tensor k_nope,
    torch::Tensor k_rope,
    torch::Tensor kv_buffer,
    torch::Tensor loc,
    const std::string& fp8_dtype = "fp8_e4m3"
);
std::tuple<Tensor, Tensor, Tensor> qkv_split_rms_rotary_embedding_fuse(
    Tensor& positions, 
    Tensor& qkv, 
    int64_t q_size,
    int64_t kv_size,
    int64_t head_size,
    Tensor& cos_sin_cache, 
    bool is_neox, 
    Tensor weight_q, 
    Tensor weight_k, 
    std::optional<Tensor> residual_q,
    std::optional<Tensor> residual_k,
    double epsilon); 
std::tuple<Tensor, Tensor, Tensor> gemma_qkv_split_rms_rotary_embedding_fuse(
    Tensor& positions, Tensor& qkv, int64_t q_size, int64_t kv_size,
    int64_t head_size, Tensor& cos_sin_cache, bool is_neox, Tensor weight_q,
    Tensor weight_k, std::optional<Tensor> residual_q,
    std::optional<Tensor> residual_k, double epsilon); 
void layer_norm_fwd_1pass_opt(
    torch::Tensor& X,
    torch::Tensor& Y,
    torch::Tensor& W,
    std::optional<torch::Tensor> B,
    std::optional<torch::Tensor> Z,
    std::optional<torch::Tensor> Mean,
    torch::Tensor& Rstd,
    int64_t stride_x_row,
    int64_t stride_y_row,
    int64_t stride_z_row,
    int64_t M,
    int64_t N,
    double eps,
    int64_t BLOCK_N,
    int64_t ROWS_PER_BLOCK,
    bool HAS_BIAS,
    bool HAS_Z,
    bool NORM_BEFORE_GATE,
    bool IS_RMS_NORM,
    const std::string& ACTIVATION);
void fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    Tensor& q,
    const Tensor& kv,
    Tensor& k_cache,
    const Tensor& slot_mapping,
    const Tensor& position_ids,
    const Tensor& cos_sin_cache,
    double eps,
    int64_t cache_block_size);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_nope_fp8_rope_bf16_pack(
    torch::Tensor k_bf16,
    float eps
); 
void quantize_nope_fp8_rope_bf16_pack_store(
    torch::Tensor k_bf16,
    torch::Tensor buf,
    torch::Tensor loc,
    int page_size,
    float eps
);   
bool supports_mhc_repeat_cp_sglang(
    const torch::Tensor& hidden_states, int64_t hc_mult,
    int64_t cp_size, int64_t cp_rank);
torch::Tensor mhc_repeat_cp_sglang(
    const torch::Tensor& hidden_states, int64_t hc_mult,
    int64_t cp_size, int64_t cp_rank);
torch::Tensor& mhc_repeat_cp_sglang_out(
    const torch::Tensor& hidden_states, int64_t hc_mult,
    int64_t cp_size, int64_t cp_rank, torch::Tensor& out);
void fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_int32(
    Tensor& q,
    const Tensor& kv,
    Tensor& k_cache,
    const Tensor& slot_mapping,
    const Tensor& position_ids,
    const Tensor& cos_sin_cache,
    double eps,
    int64_t cache_block_size);
void fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32(
    Tensor& q,
    const Tensor& kv,
    const Tensor& kv_norm_weight,
    Tensor& k_cache,
    const Tensor& slot_mapping,
    const Tensor& position_ids,
    const Tensor& cos_sin_cache,
    double eps,
    int64_t cache_block_size);
void fused_deepseek_v4_qnorm_rope_kv_rope(
    Tensor& q,
    Tensor& kv,
    const Tensor& position_ids,
    const Tensor& cos_sin_cache,
    double eps);
void fused_deepseek_v4_qnorm_rope_kvnorm_rope(
    Tensor& q,
    Tensor& kv,
    const Tensor& kv_norm_weight,
    const Tensor& position_ids,
    const Tensor& cos_sin_cache,
    double eps);
void fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp(
    Tensor& q,
    const Tensor& kv,
    Tensor& k_cache,
    const Tensor& slot_mapping,
    const Tensor& q_position_ids,
    const Tensor& kv_position_ids,
    const Tensor& cos_sin_cache,
    double eps,
    int64_t cache_block_size);
void fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp_int32(
    Tensor& q,
    const Tensor& kv,
    Tensor& k_cache,
    const Tensor& slot_mapping,
    const Tensor& q_position_ids,
    const Tensor& kv_position_ids,
    const Tensor& cos_sin_cache,
    double eps,
    int64_t cache_block_size);
void ep_build_m_indices(torch::Tensor topk_ids,torch::Tensor m_indices,int local_num_experts,int alignment);
void topk_ids_postprocess(torch::Tensor topk_ids, torch::optional<torch::Tensor> logical_to_physical_map, torch::optional<torch::Tensor> num_token_non_padded);
torch::Tensor dpskv4_hc_head_fused(torch::Tensor mixes, torch::Tensor x, torch::Tensor hc_scale, torch::Tensor hc_base, double hc_eps);
void ep_fused_fp8_quant_scatter(torch::Tensor input,torch::Tensor topk_ids,torch::optional<torch::Tensor> expert_map_opt,torch::Tensor expert_num_tokens,torch::Tensor aq_out,torch::Tensor aq_scale_out,torch::Tensor m_indices,torch::Tensor inv_perm, int local_num_experts,int alignment,int fp8type,bool fill_padded_m_indices);
std::vector<Tensor> moe_fused_gate_sqrtsoftplus(torch::Tensor& input, torch::Tensor& bias, int64_t topk, int64_t num_fused_shared_experts, bool renormalize, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output);
std::vector<Tensor> bf16_mega_gate_hcu_impl(
    const Tensor& x, const Tensor& weight, const torch::optional<Tensor>& optional_bias, int64_t topk,
    bool renormalize, double routed_scaling_factor, bool apply_scale,
    const torch::optional<std::vector<Tensor>>& out,
    const torch::optional<Tensor>& optional_mask,
    const torch::optional<Tensor>& optional_physical_map, bool round_logits_to_bf16);
std::tuple<Tensor, Tensor> bf16_mega_gate_hcu(
    const Tensor& x, const Tensor& weight, int64_t num_topk,
    bool use_shared_as_routed, int64_t num_shared_experts,
    double routed_scaling_factor, int64_t ep_rank, const std::string& scoring_func,
    const torch::optional<Tensor>& mask, const torch::optional<Tensor>& bias,
    const torch::optional<Tensor>& image_bias,
    const torch::optional<Tensor>& image_token_mask,
    const torch::optional<Tensor>& fix_routing_mask,
    const torch::optional<Tensor>& to_physical_map,
    const torch::optional<Tensor>& logical_count,
    const torch::optional<Tensor>& unmapped_topk_idx,
    const torch::optional<Tensor>& force_random,
    const torch::optional<std::tuple<Tensor, Tensor>>& out);
std::vector<Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu(torch::Tensor& input, torch::Tensor& bias, int64_t topk, int64_t num_fused_shared_experts, bool renormalize, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output);
std::vector<Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu_fused(torch::Tensor& input, torch::Tensor& bias, int64_t topk, int64_t num_fused_shared_experts, bool renormalize, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output, torch::optional<torch::Tensor> num_token_non_padded, bool int32_ids, torch::optional<torch::Tensor> logical_to_physical_map, int64_t padding_id);
std::vector<Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu_deepep(torch::Tensor& input, torch::Tensor& bias, int64_t topk, int64_t num_fused_shared_experts, bool renormalize, double routed_scaling_factor, bool apply_routed_scaling_factor_on_output, torch::optional<torch::Tensor> num_token_non_padded);
void topk_transform_512(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt);
void topk_transform_1024(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt);
void lightop_hcu_alloc_decode_kernel(
    const Tensor seq_lens_ptr,
    const Tensor last_loc_ptr,
    const Tensor free_page_ptr,
    Tensor out_indices,
    int64_t bs,
    int64_t page_size);
void lightop_hcu_alloc_extend_kernel(
    const Tensor pre_lens_ptr,
    const Tensor seq_lens_ptr,
    const Tensor last_loc_ptr,
    const Tensor free_page_ptr,
    Tensor out_indices,
    int64_t bs,
    int64_t page_size);
void mimo_v2_split_rope_vscale_kv_store(
    Tensor& positions,
    Tensor& qkv,
    int64_t q_size,
    int64_t k_size,
    int64_t v_size,
    int64_t head_size,
    int64_t v_head_size,
    Tensor& cos_sin_cache,
    bool is_neox,
    Tensor& k_buffer,
    Tensor& v_buffer,
    std::optional<Tensor>& kv_cache_loc,
    Tensor& q_out,
    Tensor& k_out,
    Tensor& v_out,
    double value_scale,
    std::optional<Tensor>& k_cache_scale,
    std::optional<Tensor>& v_cache_scale,
    bool use_fp8_e4m3,
    bool use_fp8_cache);
}
}


namespace lightop_int8_blaslt {
std::optional<torch::Tensor> scaled_mm(
    const torch::Tensor& input, const torch::Tensor& weight,
    const torch::Tensor& scale_input, const torch::Tensor& scale_weight,
    int solution);
}

namespace {
namespace hip_bindings {
using T = const at::Tensor&;
using Optional = const std::optional<at::Tensor>&;

hipStream_t stream(T t) {
    TORCH_CHECK(t.is_cuda() && t.get_device() == c10::cuda::current_device(),
                "Expected tensors on the current HIP device");
    return c10::cuda::getCurrentCUDAStream(t.get_device()).stream();
}

void check(int status) {
    TORCH_CHECK(!status, "HIP launch: ", hipGetErrorString(static_cast<hipError_t>(status)));
}

template <typename U>
U* ptr(T t) {
    TORCH_CHECK(t.is_cuda() && t.get_device() == c10::cuda::current_device() && t.numel(),
                "Expected nonempty tensors on the current HIP device");
    return static_cast<U*>(t.data_ptr());
}

void buffer(T t, T ref, at::ScalarType dtype, int64_t size) {
    TORCH_CHECK(t.device() == ref.device() && t.scalar_type() == dtype &&
                t.is_contiguous() && t.numel() == size && uintptr_t(t.data_ptr()) % 16 == 0,
                "Invalid TP communication tensor");
}

struct FabricContext {
    lightop::communication::tp::PeerGroup group;
    int device, rank;
};
using Transport = std::variant<at::Tensor, FabricContext>;

lightop::communication::tp::PeerGroup addresses(const Transport& transport, T ref, int rank, int required = 0) {
    if (const auto* fabric = std::get_if<FabricContext>(&transport)) {
        TORCH_CHECK(fabric->rank == rank && fabric->device == ref.get_device() &&
                    (!required || required == fabric->group.world), "Mismatched TP Fabric context");
        return fabric->group;
    }
    T peers = std::get<at::Tensor>(transport);
    auto world = peers.numel();
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                (!required || required == world), "Invalid TP rank");
    buffer(peers, ref, at::kLong, world);
    return {ptr<uintptr_t>(peers), 0, 0, int(world)};
}

int norm_args(T residual, T weight, T summed, T q, T scales, int ranks) {
    TORCH_CHECK(residual.dim() == 2 && residual.size(1) == 4096 &&
                residual.scalar_type() == at::kFloat && residual.stride(1) == 1 &&
                residual.stride(0) >= 4096 && residual.stride(0) <= INT_MAX &&
                residual.stride(0) % 4 == 0 && uintptr_t(residual.data_ptr()) % 16 == 0 &&
                residual.size(0) > 0 && residual.size(0) <= INT_MAX / residual.stride(0),
                "Invalid TP residual");
    buffer(weight, residual, at::kFloat, 4096);
    buffer(summed, residual, at::kFloat, residual.numel());
    buffer(q, residual, at::kChar, residual.numel() * ranks);
    buffer(scales, residual, at::kFloat, residual.size(0) * ranks);
    return residual.size(0);
}

void* add_rmsnorm_args(T x, T routed, T residual, Optional counters) {
    buffer(x, residual, at::kBFloat16, residual.numel());
    buffer(routed, residual, at::kBFloat16, residual.numel());
    if (!counters) return nullptr;
    buffer(*counters, residual, at::kInt, 2);
    return counters->data_ptr();
}

void tp_reduce_scatter_rmsnorm_quant(const Transport& peers, int rank, T residual, T weight,
                                      T summed, T norm, T q, T scales, float eps, int offset,
                                      bool defer_end) {
    auto s = stream(residual);
    int rows = norm_args(residual, weight, summed, q, scales, 1);
    buffer(norm, residual, at::kBFloat16, residual.numel());
    lightop::communication::tp::reduce_scatter_rmsnorm_quant_out(
        s, addresses(peers, residual, rank, 4), rank, residual.data_ptr(), weight.data_ptr(),
        summed.data_ptr(), norm.data_ptr(), q.data_ptr(), scales.data_ptr(), rows,
        residual.stride(0), eps, offset, defer_end);
    check(hipGetLastError());
}

void tp_int8_all_gather(const Transport& peers, int rank, T out, T scales, int rows) {
    auto s = stream(out);
    TORCH_CHECK(out.dim() == 2 && out.size(0) > 0 && out.size(1) > 0 &&
                out.numel() <= INT_MAX && rows > 0 && rows <= (4 << 20) / (out.size(1) + 16),
                "Invalid TP INT8 all-gather shape");
    buffer(out, out, at::kChar, out.numel());
    buffer(scales, out, at::kFloat, out.size(0));
    const auto group = addresses(peers, out, rank);
    lightop::communication::tp::int8_all_gather_out(
        s, group, rank, group.world, out.data_ptr(), scales.data_ptr(), rows, out.size(1), out.size(0));
    check(hipGetLastError());
}

void add_rmsnorm_int8_quant(T x, T routed, T residual, T weight, T summed, T q, T scales,
                            Optional counters, float eps) {
    auto s = stream(residual);
    int rows = norm_args(residual, weight, summed, q, scales, 1);
    lightop::communication::tp::add_rmsnorm_int8_quant_out(
        s, x.data_ptr(), routed.data_ptr(), residual.data_ptr(), weight.data_ptr(),
        summed.data_ptr(), q.data_ptr(), scales.data_ptr(),
        add_rmsnorm_args(x, routed, residual, counters), rows, residual.stride(0), eps);
    check(hipGetLastError());
}

void tp_add_rmsnorm_quant_all_gather(const Transport& peers, int rank, T x, T routed, T residual,
                                      T weight, T summed, T q, T scales, Optional counters,
                                      float eps, int offset, bool defer_end, int replicas) {
    auto s = stream(residual);
    TORCH_CHECK(replicas == 1 || replicas == 2, "Invalid TP replicas");
    int rows = norm_args(residual, weight, summed, q, scales, 4);
    lightop::communication::tp::add_rmsnorm_quant_all_gather_out(
        s, addresses(peers, residual, rank, 4), rank, x.data_ptr(), routed.data_ptr(),
        residual.data_ptr(), weight.data_ptr(), summed.data_ptr(), q.data_ptr(), scales.data_ptr(),
        add_rmsnorm_args(x, routed, residual, counters), rows, residual.stride(0), eps, offset,
        defer_end, replicas);
    check(hipGetLastError());
}

void bind_tp_collectives(pybind11::module_& m) {
    using namespace lightop::communication::tp;
    pybind11::class_<FabricContext>(m, "_TpFabricContext", pybind11::module_local());
    m.def("tp_fabric_available", &fabric_available);
    m.def("tp_fabric_context", [](pybind11::object ar) {
        auto buffer = ar.attr("_pool")["input"];
        const int world = ar.attr("world_size").cast<int>();
        const int rank = ar.attr("rank").cast<int>();
        const auto handle = ar.attr("_ptr").cast<uintptr_t>();
        const auto data = buffer.attr("data_ptr").cast<uintptr_t>();
        const auto device = ar.attr("device").attr("index").cast<int>();
        TORCH_CHECK(fabric_available() && ar.attr("transport").cast<std::string>() == "fabric" &&
                    world == 4 && rank >= 0 && rank < world && data && handle &&
                    buffer.attr("uncached").cast<bool>() && buffer.attr("max_size").cast<size_t>() >= (32 << 20) &&
                    device == c10::cuda::current_device(), "Invalid TP Fabric transport");
        return FabricContext{{nullptr, handle, data, world}, device, rank};
    }, pybind11::keep_alive<0, 1>());
    m.def("tp_reduce_scatter_rmsnorm_quant", &tp_reduce_scatter_rmsnorm_quant);
    m.def("add_rmsnorm_int8_quant", &add_rmsnorm_int8_quant);
    m.def("tp_int8_all_gather", &tp_int8_all_gather);
    m.def("tp_add_rmsnorm_quant_all_gather", &tp_add_rmsnorm_quant_all_gather);
}
}  // namespace hip_bindings
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  hip_bindings::bind_tp_collectives(m);
  m.def("fill_swa_ring_mapping", &lightop::dsv41::fill_swa_ring_mapping,
        py::arg("mapping"), py::arg("requests"), py::arg("prefixes"),
        py::arg("table"), py::arg("positions") = py::none(),
        py::arg("locations") = py::none(), py::arg("window") = 512,
        py::arg("ring") = 1024, py::arg("block") = 8);
  m.attr("PREFILL_GATHER_TRITON_NAN_COMPAT_VERSION") = 1;
  m.def("spark_mla_rope_cat_store", &at::native::spark_mla_rope_cat_store,
        "Spark MLA block-specialized BF16 RoPE, concat and FP8 KV store",
        py::arg("positions"), py::arg("query_nope"), py::arg("query_rope"),
        py::arg("key_nope"), py::arg("key_rope"), py::arg("cosine_sine"),
        py::arg("locations"), py::arg("query_out"), py::arg("key_rope_out"),
        py::arg("cache"), py::arg("neox"), py::arg("quant_epsilon") = 1e-6,
        py::arg("heads_per_block") = 4);
    m.def("indexer_k_norm_rope_hadamard_store", &at::native::indexer_k_norm_rope_hadamard_store,
          "Indexer K LayerNorm, BF16 RoPE, Hadamard and mirrored INT8 cache store");
    m.def("indexer_q_rope_hadamard_quant", &at::native::indexer_q_rope_hadamard_quant,
          "Indexer Q RoPE/Hadamard/INT8 preparation with FP32 head gates");
    m.def("mla_q_absorb_rope_concat", &at::native::mla_q_absorb_rope_concat,
          "BF16 MLA Q-absorb, Q RoPE and Q concat for BS2/3/4");

  // Source-migrated LMSlimQuant entry points.  The leading underscore keeps
  // them private to LightOp's Python compatibility layer.
  m.def("_lmslimquant_rocblas_gemm_int8",
        &lightop::lmslimquant_native::rocblas_gemm_int8);
  m.def("_lmslimquant_rocblas_gemm_fp16",
        &lightop::lmslimquant_native::rocblas_gemm_fp16);
  m.def("_lmslimquant_gemm_w4a16_v2",
        &lightop::lmslimquant_native::gemm_w4a16_v2);
  m.def("_lmslimquant_awq_input_padding",
        &lightop::lmslimquant_native::awq_input_padding);
  m.def("_lmslimquant_convert_s4_k_m8",
        &lightop::lmslimquant_native::convert_s4_k_m8);
  m.def("_lmslimquant_permute_trans",
        &lightop::lmslimquant_native::permute_trans);
  m.def("_lmslimquant_awq_dequant_colmajor",
        &lightop::lmslimquant_native::awq_dequant_colmajor);
  m.def("_lmslimquant_dequant_w4_gemm_colmajor",
        &lightop::lmslimquant_native::dequant_w4_gemm_colmajor);
  m.def("_lmslimquant_gptq_gemm",
        &lightop::lmslimquant_native::gptq_gemm_native);
  m.def("_lmslimquant_gptq_shuffle",
        &lightop::lmslimquant_native::gptq_shuffle_native);
  m.def("_lmslimquant_hipblaslt_gemm_per_token_per_tensor",
        &hipblaslt_gemm_v2::hipblaslt_gemm_per_token_per_tensor,
        py::arg("a"), py::arg("weight"), py::arg("activation_scale"),
        py::arg("weight_scale"), py::arg("bias") = py::none());
  m.def("_lmslimquant_hipblaslt_gemm_channelwise",
        &hipblaslt_gemm_v2::hipblaslt_gemm_channelwise);
  m.def("_lmslimquant_hipblaslt_gemm_channelwise_kme",
        &hipblaslt_gemm_v2::hipblaslt_gemm_channelwise_kme);
  m.def("_lmslimquant_hipblaslt_gemm_blockwise",
        &hipblaslt_gemm_v2::hipblaslt_gemm_blockwise);
  m.def("_lmslimquant_blaslt_w8a8_fp16_gemm",
        &hipblaslt_gemm::w8a8_fp16_gemm,
        py::arg("mat_a"), py::arg("mat_b"), py::arg("scale_a"),
        py::arg("scale_b"), py::arg("output"), py::arg("m"), py::arg("n"),
        py::arg("k"), py::arg("batch"), py::arg("transpose_flag"),
        py::arg("alpha"), py::arg("beta"), py::arg("bias") = py::none());
  m.def("_lmslimquant_blaslt_w8a8_bf16_gemm",
        &hipblaslt_gemm::w8a8_bf16_gemm,
        py::arg("mat_a"), py::arg("mat_b"), py::arg("scale_a"),
        py::arg("scale_b"), py::arg("output"), py::arg("m"), py::arg("n"),
        py::arg("k"), py::arg("batch"), py::arg("transpose_flag"),
        py::arg("alpha"), py::arg("beta"), py::arg("bias") = py::none());
  m.def("_lmslimquant_blaslt_w8a8_bf16_gemm_cached",
        &lightop_int8_blaslt::scaled_mm,
        py::arg("input"), py::arg("weight"), py::arg("scale_input"),
        py::arg("scale_weight"), py::arg("solution"));
  m.def("layernorm_forward_autograd", &at::native::fuse_layernorm_forward_autograd, "layernorm forward");
  m.def("layernorm_mixed_fp32_params_forward_autograd", &at::native::fuse_layernorm_mixed_fp32_params_autograd,
        "layernorm forward, activations half/bf16 and weight/bias float32");
  m.def("add_ln_forward_autograd", &at::native::fuse_add_ln_forward_autograd, "layernorm forward");
  m.def("ln_dropout_forward_autograd", &at::native::fuse_ln_dropout_forward_autograd, "fused_ln_dropout forward");
  m.def("ln_add_dropout_forward_autograd", &at::native::fuse_ln_add_dropout_forward_autograd, "fused_ln_add_dropout forward");
  m.def("ln_add_dropout_bias_forward_autograd", &at::native::fuse_ln_add_dropout_bias_forward_autograd, "fused_ln_add_dropout_bias forward");
  m.def("layernorm_droppath_forward_autograd", &at::native::fuse_layernorm_droppath_forward_autograd, "layernorm then droppath forward");
  m.def("rmsnorm_forward_autograd", &at::native::rmsnorm_forward_autograd, "rmsnorm forward autograd");
  m.def("rmsnorm_forward", &at::native::rmsnorm_forward, "rmsnorm forward");
  m.def("rmsnorm_backward", &at::native::rmsnorm_backward, "rmsnorm backward");
  m.def("fused_rms_norm_contiguous", &at::native::fused_rms_norm_contiguous, "fused_rms_norm_contiguous");
  m.attr("MLA_ROPE_SUPPORTED_Q_HEAD_STRIDES") = py::make_tuple(192, 256);
  m.def(
      "fused_rms_norm_rope_contiguous",
      &at::native::fused_rms_norm_rope_contiguous,
      "fused_rms_norm_rope_contiguous",
      py::arg("positions"),
      py::arg("q_pe"),
      py::arg("k_pe"),
      py::arg("kv_c"),
      py::arg("kv_c_normed"),
      py::arg("weight"),
      py::arg("cos_sin_cache"),
      py::arg("slot_mapping"),
      py::arg("kv_cache"),
      py::arg("kv_cache_dtype_str"),
      py::arg("kv_cache_scale"),
      py::arg("is_neox_style"),
      py::arg("epsilon"),
      py::arg("limit") = -1.0,
      py::arg("flashmla_fp8_layout") = false,
      py::arg("kv_quant_epsilon") = 1e-6f,
      py::arg("kv_smooth_scale") = py::none());
  m.def(
      "fused_rms_norm_rope_contiguous_q_cat",
      &at::native::fused_rms_norm_rope_contiguous_q_cat,
      "fused_rms_norm_rope_contiguous_q_cat",
      py::arg("positions"),
      py::arg("q_pe"),
      py::arg("k_pe"),
      py::arg("kv_c"),
      py::arg("kv_c_normed"),
      py::arg("weight"),
      py::arg("cos_sin_cache"),
      py::arg("slot_mapping"),
      py::arg("kv_cache"),
      py::arg("q_nope"),
      py::arg("q_cat"),
      py::arg("kv_cache_dtype_str"),
      py::arg("kv_cache_scale"),
      py::arg("is_neox_style"),
      py::arg("epsilon"),
      py::arg("limit") = -1.0,
      py::arg("flashmla_fp8_layout") = false,
      py::arg("kv_quant_epsilon") = 1e-6f,
      py::arg("kv_smooth_scale") = py::none());
  m.def(
      "fuse_rmsnorm_rope_quant_qkv",
      &at::native::fuse_rmsnorm_rope_quant_qkv,
      "fuse_rmsnorm_rope_quant_qkv",
      py::arg("positions"),
      py::arg("q_c"),
      py::arg("q_pe"),
      py::arg("q_quant"),
      py::arg("q_scale"),
      py::arg("k_pe"),
      py::arg("kv_c"),
      py::arg("kv_c_normed"),
      py::arg("weight"),
      py::arg("cos_sin_cache"),
      py::arg("slot_mapping"),
      py::arg("kv_cache"),
      py::arg("kv_cache_dtype_str"),
      py::arg("kv_cache_scale"),
      py::arg("is_neox_style"),
      py::arg("epsilon"),
      py::arg("limit") = -1.0);
  m.def("grid_sample_forward_autograd", &at::native::grid_sample_forward_autograd, "grid_sample forward autograd");
  m.def("grid_sample_forward", &at::native::grid_sample_forward, "grid_sample forward");
  m.def("grid_sample_backward", &at::native::grid_sample_backward, "grid_sample backward");
  m.def("gammarms_rotary_embedding_fuse_with_kv_store", &at::native::gammarms_rotary_embedding_fuse_with_kv_store, "gammarms_rotary_embedding_fuse_with_kv_store");
  m.def("rms_rotary_embedding_fuse_with_kv_store", &at::native::rms_rotary_embedding_fuse_with_kv_store, "rms_rotary_embedding_fuse_with_kv_store");
  m.def("split_qkv_rms_rotary_embedding_fuse_with_kv_store_no_quant", &at::native::split_qkv_rms_rotary_embedding_fuse_with_kv_store_no_quant, "split_qkv_rms_rotary_embedding_fuse_with_kv_store_no_quant");
  m.def("fuse_fill_rms_x2_concat", &at::native::fuse_fill_rms_x2_concat, "fuse_fill_rms_x2_concat");
  m.def("rn_dropout_forward_autograd", &at::native::fuse_rn_dropout_forward_autograd, "fused_rn_dropout forward");
  m.def("rn_add_forward_autograd", &at::native::fuse_rn_add_forward_autograd, "fused_rn_add forward");
  m.def("rn_add_dropout_forward_autograd", &at::native::fuse_rn_add_dropout_forward_autograd, "fused_rn_add_dropout forward");
  m.def("rn_add_dropout_bias_forward_autograd", &at::native::fuse_rn_add_dropout_bias_forward_autograd, "fused_rn_add_dropout_bias forward");
  m.def("droppath_forward_autograd",&at::native::drop_path_forward_autograd,"droppath forward") ;
  m.def("add_dropout_forward_autograd", &at::native::fuse_add_dropout_forward_autograd, "fused_dropout forward");
  m.def("fused_linear_bias_forward_autograd", &at::native::fused_linear_bias_forward_autograd, "fused_linearbias forward autograd");
  m.def("relu_dropout_forward", &at::native::fused_relu_dropout_forward, "fused_relu_dropout forward");
  m.def("relu_dropout_backward", &at::native::fused_relu_dropout_backward, "fused_relu_dropout backward");
  m.def("softmax_forward_autograd", &at::native::fuse_softmax_forward_autograd, "softmax autograd of forward");
  m.def("logsoftmax_forward_autograd", &at::native::fuse_logsoftmax_forward_autograd, "logsoftmax autograd of forward");
  m.def("accelerate_rnnt_loss", &at::native::accelerate_rnnt_loss, "accelerated rnntloss");
  m.def("accelerate_ctc_loss", &at::native::accelerate_ctc_loss, "accelerated ctcloss");
  m.def("create_gemmbias_handle", &at::native::create_gemmbias_handle, "create_gemmbias_handle");
  m.def("destroy_gemmbias_handle", &at::native::destroy_gemmbias_handle, "destroy_gemmbias_handle");
  m.def("create_gemmdbias_handle", &at::native::create_gemmdbias_handle, "create_gemmdbias_handle");
  m.def("destroy_gemmdbias_handle", &at::native::destroy_gemmdbias_handle, "destroy_gemmdbias_handle");
  m.def("scaled_upper_triang_masked_softmax_forward_autograd", &at::native::fuse_scaled_upper_triang_masked_softmax_forward_autograd, "scaled_upper_masked_softmax forward");
  m.def("scaled_masked_softmax_forward_autograd", &at::native::fuse_scaled_masked_softmax_forward_autograd, "masked_softmax_forward  forward");
  m.def("scaled_upper_triang_masked_softmax_dropout_forward_autograd", &at::native::fuse_scaled_upper_triang_masked_softmax_dropout_forward_autograd, "scaled_upper_triang_masked_softmax_dropout forward");
  m.def("scaled_masked_softmax_dropout_forward_autograd", &at::native::fuse_scaled_masked_softmax_dropout_forward_autograd, "scaled_masked_softmax_dropout forward");
  m.def("get_batch_per_block",&at::native::get_batch_per_block, "get_batch_per_block");
  m.def("bias_gelu_forward", &at::native::fused_bias_gelu_forward, "fused_bias_gelu forward");
  m.def("bias_gelu_backward", &at::native::fused_bias_gelu_backward, "fused_bias_gelu backward");
  m.def("rotary_positional_embedding_forward", &at::native::RoPE_forward_gpu, "rotary positional embedding forward for gpu");
  m.def("rotary_positional_embedding_backward", &at::native::RoPE_backward_gpu, "rotary positional embedding backward for gpu");
  m.def("FusedBiasSwiGLU_forward", &at::native::FusedBiasSwiGLU_forward_gpu, "fused bias SwiGLU forward for gpu");
  m.def("FusedBiasSwiGLU_backward", &at::native::FusedBiasSwiGLU_backward_gpu, "fused bias SwiGLU backward for gpu");
  m.def("fused_bmm", &at::native::fused_bmm, "fused transepose bmm transpose");
  m.def("bias_dropout_add_forward", &at::native::fuse_bias_dropout_add_forward, "fuse_bias_dropout_add forward");
  m.def("bias_dropout_add_backward", &at::native::fuse_bias_dropout_add_backward, "fuse_bias_dropout_add backward");
  m.def("groupnorm_forward_autograd", &at::native::fuse_groupnorm_forward_autograd, "groupnorm forward");
  m.def("celu_gn_forward_autograd", &at::native::fuse_celu_gn_forward_autograd, "celu_gn forward");
  m.def("gn_silu_forward_autograd", &at::native::fuse_gn_silu_forward_autograd, "gn_silu forward");
  m.def("sum_opt", &at::native::sum_opt, "sum_opt");
  m.def("mean_opt", &at::native::mean_opt, "mean_opt");
  m.def("topk_opt", &at::native::topk_opt, "topk_opt");
  m.def("tensor_embedding", &at::native::tensor_embedding, "Look up preallocated embedding rows");
  m.def("tensor_gather_rows_out", &at::native::tensor_gather_rows_out, "Gather into preallocated rows");
  m.def("tensor_index_select", &at::native::tensor_index_select, "Index select with a gfx936 row path");
  m.def("activation_silu", &at::native::activation_silu, "Elementwise SiLU");
  m.def("activation_gelu", &at::native::activation_gelu, "Elementwise GELU");
  m.def("try_index_add_unique_gfx936", &at::native::try_index_add_unique_gfx936, "Try in-place unique row addition");
  m.def("try_reduce_minmax_gfx936", &at::native::try_reduce_minmax_gfx936, "Try native row extrema on gfx936");
  m.def("tensor_scatter_rows", &at::native::tensor_scatter_rows, "Scatter complete tensor rows in place");
  m.def("tensor_log", &at::native::tensor_log, "Natural logarithm with a BF16 path on gfx936");
  m.def("try_topk_k16_out", &at::native::try_topk_k16_out, "Try native Top-K into preallocated outputs");
  m.def("gemm_opt", &at::native::gemm_opt, "gemm_opt",
        pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("out_dtype") = pybind11::none());
  m.def("gemm_w4_a16", &at::native::gemm_w4_a16, "gemm_w4_a16");
  m.def("gemm_awq_w4a16", &at::native::gemm_awq_w4a16, "gemm_awq_w4a16");
  m.def("gemm_awq_w4a16_dequant", &at::native::gemm_awq_w4a16_dequant, "gemm_awq_w4a16_dequant");
  m.def("w4_to_w16", &at::native::w4_to_w16, "w4_to_w16");
  m.def("gemm_w8_a16_fp8_colmajor", &at::native::gemm_w8_a16_fp8_colmajor, "gemm_w8_a16_fp8_colmajor");
  m.def("fp8to16", &at::native::fp8to16, "fp8to16");
  m.def("grougemm_w8a8_pertensor_asm", &at::native::grougemm_w8a8_pertensor_asm, "grougemm_w8a8_pertensor_asm");
  m.def("grougemm_bf16_fp16_nt_asm", &at::native::grougemm_bf16_fp16_nt_asm, "grougemm_bf16_fp16_nt_asm");
  m.def("grougemm_bf16_fp16_tn_asm", &at::native::grougemm_bf16_fp16_tn_asm, "grougemm_bf16_fp16_tn_asm");
  m.def("grougemm_bf16_fp16_nn_asm", &at::native::grougemm_bf16_fp16_nn_asm, "grougemm_bf16_fp16_nn_asm");
  m.def("m_grouped_w8a8_gemm_nt_contig_asm", &at::native::m_grouped_w8a8_gemm_nt_contig_asm, "m_grouped_w8a8_gemm_nt_contig_asm");
  m.def("m_grouped_w16a16_gemm_nt_contig_asm",&at::native::m_grouped_w16a16_gemm_nt_contig_asm,"m_grouped_w16a16_gemm_nt_contig_asm");
  m.def("m_grouped_w8a8_gemm_nt_nopad_contig_asm",&at::native::m_grouped_w8a8_gemm_nt_nopad_contig_asm,"m_grouped_w8a8_gemm_nt_nopad_contig_asm");
  m.def("moe_gemm_w8a8", &at::native::moe_gemm_w8a8, "moe_gemm_w8a8");
  m.def("moe_gemm_marlin_w8a8", &at::native::moe_gemm_marlin_w8a8, "moe_gemm_marlin_w8a8");
  m.def("moe_gemm_marlin_w8a8_fp8", &at::native::moe_gemm_marlin_w8a8_fp8, "moe_gemm_marlin_w8a8_fp8");
  m.def("moe_gemm_marlin_w8a8_blockwise_fp8", &at::native::moe_gemm_marlin_w8a8_blockwise_fp8, "moe_gemm_marlin_w8a8_blockwise_fp8");
  m.def("_group_matmul_w4a4", &lightop::moe::group_matmul_w4a4);
  m.def("moe_gemm_w4a8", &at::native::moe_gemm_w4a8, "moe_gemm_w4a8");
  m.def("gemm_w8_a8_smooth_colmajor", &at::native::gemm_w8_a8_smooth_colmajor, "gemm_w8_a8_smooth_colmajor");
  m.def("gemm_w8a8_smooth_asm", &at::native::gemm_w8a8_smooth_asm, "gemm_w8a8_smooth_asm",
        py::arg("A"), py::arg("B"), py::arg("As"), py::arg("Bs"), py::arg("bias"),
        py::arg("output_dtype"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("isTunning_slide_block"), py::arg("tunning_slide_block"),
        py::arg("input_scale_first") = false);
  m.def("moe_w16a16_asm", &at::native::moe_w16a16_asm, "moe_w16a16_asm");
  m.def("moe_marlin_w16a16_asm", &at::native::moe_marlin_w16a16_asm, "moe_marlin_w16a16_asm");
  m.def("bilinear_upsample", &at::native::bilinear_upsample, "bilinear_upsample");
  m.def("bilinear_upsample_backward", &at::native::bilinear_upsample_backward, "bilinear_upsample_backward");
  m.def("store_kv_cache", &at::native::store_kv_cache, "store_kv_cache");
  m.def("store_kv_cache_paged", &at::native::store_kv_cache_paged, "store_kv_cache_paged");
  m.def("topk_softmax", &at::native::topk_softmax, "topk_softmax");
  m.def("gemm_w8a8_asm", &at::native::gemm_w8a8_asm, "gemm_w8a8_block_asm");
  m.def("moe_w8a8_asm", &at::native::moe_w8a8_asm, "moe_w8a8_asm");
  m.def("moe_marlin_w8a8_asm", &at::native::moe_marlin_w8a8_asm, "moe_marlin_w8a8_asm");
  m.def("moe_marlin_w8a8_fp8_asm", &at::native::moe_marlin_w8a8_fp8_asm, "moe_marlin_w8a8_fp8_asm");
  m.def("moe_w4a8_asm", &at::native::moe_w4a8_asm, "moe_w4a8_asm");
  m.def("moe_w4a8_marlin_asm", &at::native::moe_w4a8_marlin_asm, "moe_w4a8_marlin_asm");
  m.def("moe_gemm_w16a16", &at::native::moe_gemm_w16a16, "moe_gemm_w16a16");
  m.def("moe_groupgemm_w4a8_asm", &at::native::moe_groupgemm_w4a8_asm, "moe_groupgemm_w4a8_asm");
  m.def("moe_groupgemm_marlin_w4a8_asm", &at::native::moe_groupgemm_marlin_w4a8_asm, "moe_groupgemm_marlin_w4a8_asm");
  m.def("m_grouped_marlin_w4a8_gemm_nt_masked_asm", &at::native::m_grouped_marlin_w4a8_gemm_nt_masked_asm, "m_grouped_marlin_w4a8_gemm_nt_masked_asm");
  m.def("m_grouped_marlin_w8a8_gemm_nt_masked_asm", &at::native::m_grouped_marlin_w8a8_gemm_nt_masked_asm, "m_grouped_marlin_w8a8_gemm_nt_masked_asm");
  m.def("m_grouped_marlin_fp8_gemm_nt_masked_asm", &at::native::m_grouped_marlin_fp8_gemm_nt_masked_asm, "m_grouped_marlin_fp8_gemm_nt_masked_asm");
  m.def("m_grouped_bf16_gemm_nt_masked_asm", &at::native::m_grouped_bf16_gemm_nt_masked_asm, "m_grouped_bf16_gemm_nt_masked_asm");
  m.def("moe_marlin_w4a16", &at::native::moe_marlin_w4a16, "moe_marlin_w4a16");
  m.def("moe_marlin_w4a8", &at::native::moe_marlin_w4a8, "moe_marlin_w4a8");
  m.def("moe_marlin_w4fp8", &at::native::moe_marlin_w4fp8, "moe_marlin_w4fp8");
  m.def("awq_marlin_repack", &at::native::awq_marlin_repack, "awq_marlin_repack");
  m.def("awq_marlin_repack_w4a8", &at::native::awq_marlin_repack_w4a8, "awq_marlin_repack_w4a8");
  m.def("blockwise_scaled_cast_transpose", &at::native::blockwise_scaled_cast_transpose, "blockwise_scaled_cast_transpose");
  m.def("gemma_rms_norm_per_token_int8_quant_out",
        &at::native::gemma_rms_norm_per_token_int8_quant_out,
        "Gemma residual/RMSNorm with BF16-rounded per-token INT8 quantization",
        py::arg("norm"), py::arg("quant"), py::arg("scales"),
        py::arg("input"), py::arg("weight"), py::arg("epsilon"),
        py::arg("residual") = py::none(), py::arg("residual_output") = py::none());

  m.def(
      "rms_norm_dynamic_per_token_quant",
      &at::native::rms_norm_dynamic_per_token_quant,
      "rms_norm_dynamic_per_token_quant",
      py::arg("output"),
      py::arg("input"),
      py::arg("weight"),
      py::arg("scales"),
      py::arg("epsilon"),
      py::arg("residual"),
      py::arg("update_input"),
      py::arg("limit") = -1.0);
  m.def("strided_kv_rmsnorm_rope", &at::native::strided_kv_rmsnorm_rope,
        "Strided BF16 KV RMSNorm and final 64-column complex rotary embedding",
        py::arg("kv"), py::arg("weight"), py::arg("freqs"), py::arg("positions"),
        py::arg("epsilon"), py::arg("preserve_neg_zero") = false);
  m.attr("INVERSE_ROPE_TAIL_QUANT_LAYOUT_ABI") = 1;
  m.def("inverse_rope_tail_quant_int8", &at::native::inverse_rope_tail_quant_int8,
        "Fused inverse tail RoPE and per-head-group dynamic INT8 quantization",
        py::arg("x"), py::arg("freqs"), py::arg("positions"),
        py::arg("group_major") = false);
  m.def(
      "rms_norm_dynamic_per_token_quant_sglang",
      &at::native::rms_norm_dynamic_per_token_quant_sglang,
      "rms_norm_dynamic_per_token_quant_sglang",
      py::arg("output"),
      py::arg("input"),
      py::arg("weight"),
      py::arg("scales"),
      py::arg("epsilon"),
      py::arg("residual") = py::none(),
      py::arg("update_input") = true,
      py::arg("limit") = -1.0,
      py::arg("smooth_scale") = py::none(),
      py::arg("norm_output") = py::none(),
      py::arg("clamp_norm_output") = true,
      py::arg("residual_output") = py::none(),
      py::arg("clamped_output") = py::none());
  m.def("mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang",&at::native::mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang,
        "mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang");
  m.def("rms_norm_fp8_quant", &at::native::rms_norm_fp8_quant,
        py::arg("out"), py::arg("input"), py::arg("weight"), py::arg("scales"),
        py::arg("epsilon"), py::arg("residual"), py::arg("update_input"),
        py::arg("fp8type"), py::arg("norm_output") = py::none());
  m.attr("RMS_NORM_FP8_QUANT_VERSION") = 2;
  m.def("rotary_embedding_fuse", &at::native::rotary_embedding_fuse, "rotary_embedding_fuse",py::arg("positions"),py::arg("query"),py::arg("key"),py::arg("head_size"),py::arg("cos_sin_cache"),py::arg("is_neox"));
  m.attr("ROTARY_EMBEDDING_BF16_ROUNDED_OUT_ABI") = 2;
  m.def("rotary_embedding_deepseek_fuse",
        &at::native::rotary_embedding_deepseek_fuse,
        "RoPE: legacy in-place, or explicit outputs with rounded BF16 products",
        py::arg("positions"), py::arg("query"), py::arg("key"),
        py::arg("head_size"), py::arg("cos_sin_cache"), py::arg("is_neox"),
        py::arg("offsets") = py::none(), py::kw_only(),
        py::arg("round_bf16_products") = false,
        py::arg("query_out") = py::none(), py::arg("key_out") = py::none());
  m.def("groupgemm",&at::native::groupgemm,"groupgemm");
  m.def("groupgemm_permute",&at::native::groupgemm_permute,"groupgemm_permute");
  m.def("groupgemm_unpermute",&at::native::groupgemm_unpermute,"groupgemm_unpermute");
  m.def("fuse_groupgemm_permute_quant",&at::native::fuse_groupgemm_permute_quant,"fuse_groupgemm_permute_quant");
  m.def(
      "moe_fused_gate",
      &at::native::moe_fused_gate,
      "moe_fused_gate",
      py::arg("input"),
      py::arg("bias"),
      py::arg("num_expert_group"),
      py::arg("topk_group"),
      py::arg("topk"),
      py::arg("n_share_experts_fusion"),
      py::arg("routed_scaling_factor"),
      py::arg("apply_routed_scaling_factor_on_output") = true,
      py::arg("output_indices_int64") = false);
  m.def(
      "moe_fuse_gate_per_gourp_topk",
      &at::native::moe_fuse_gate_per_gourp_topk,
      "SparkV1 per-group top-k fused MoE gate",
      py::arg("input"),
      py::arg("bias"),
      py::arg("num_expert_group"),
      py::arg("topk_per_group"),
      py::arg("num_pad_experts"),
      py::arg("num_shared_experts"),
      py::arg("routed_scaling_factor"),
      py::arg("apply_routed_scaling_factor_on_output") = true);
  m.def("fuse_silu_mul_quant",&at::native::fuse_silu_mul_quant,"fuse_silu_mul_quant");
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
      py::arg("round_silu") = true,
      py::arg("prefill_fast") = false);
  m.def("fuse_silu_mul_quant_ep",&at::native::fuse_silu_mul_quant_ep,"fuse_silu_mul_quant_ep");
  m.def("fuse_situ_mul_quant_contiguous",&at::native::fuse_situ_mul_quant_contiguous,"fuse_situ_mul_quant_contiguous (kimi k3 softcap-glu + per-token int8 quant, contiguous)");
  m.def("fuse_situ_mul_quant_ep",(void (*)(torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, double, double, int64_t))&at::native::fuse_situ_mul_quant_ep,"fuse_situ_mul_quant_ep (kimi k3 softcap-glu + per-token int8 quant, ep-masked; expect_m grid clamp)",py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("masked_m"),py::arg("situ_beta"), py::arg("situ_linear_beta"),py::arg("expect_m") = -1);
  m.def(
      "fuse_situ_mul_fp8_quant",
      &at::native::fuse_situ_mul_fp8_quant,
      "fuse_situ_mul_fp8_quant (kimi k3 softcap-glu + per-token fp8 quant, contiguous)",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("fp8type"),
      py::arg("situ_beta"),
      py::arg("situ_linear_beta"),
      py::arg("limit") = -1.0);
  m.def(
      "fuse_situ_mul_fp8_quant_ep",
      &at::native::fuse_situ_mul_fp8_quant_ep,
      "fuse_situ_mul_fp8_quant_ep (kimi k3 softcap-glu + per-token fp8 quant, ep-masked; masked_m valid rows only)",
      py::arg("input"),
      py::arg("output"),
      py::arg("scales"),
      py::arg("fp8type"),
      py::arg("masked_m"),
      py::arg("situ_beta"),
      py::arg("situ_linear_beta"),
      py::arg("limit") = -1.0,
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
  m.def("fuse_silu_mul_fp8_quant_ep",&at::native::fuse_silu_mul_fp8_quant_ep,"fuse_silu_mul_fp8_quant_ep");
  m.def("fuse_silu_and_mul",&at::native::fuse_silu_and_mul,"fuse_silu_and_mul");
  m.def("ds_concat",&at::native::ds_concat,"ds_concat");
  m.def("ms_deform_attn_forward", &at::native::ms_deform_attn_cuda_forward,"ms_deform_attn_forward");
  m.def("ms_deform_attn_backward", &at::native::ms_deform_attn_cuda_backward,"ms_deform_attn_backward");
  m.def("moe_sum", &at::native::moe_sum, "moe_sum",
      py::arg("input"),
      py::arg("output"),
      py::arg("bias")  =   torch::nullopt ,
      py::arg("expert_mask") =   torch::nullopt,
      py::arg("num_local_tokens") =   torch::nullopt,
      py::arg("factor") = 1.0f,
      py::arg("expect_m") = -1
  );
  m.def("moe_align_block_size", &at::native::moe_align_block_size, "moe_align_block_size",
      py::arg("topk_ids"),
      py::arg("num_experts"),
      py::arg("block_size"),
      py::arg("sorted_token_ids"),
      py::arg("experts_ids"),
      py::arg("num_tokens_post_pad"),
      py::arg("expert_map") =   torch::nullopt,
      py::arg("expert_mask") =   torch::nullopt,
      py::arg("num_local_tokens") =   torch::nullopt,
      py::arg("Is_EP") = false,
      py::arg("Is_fuse_fill") = true
  );
  m.def("mha_norm_rope_qkv_inplace_cuda", &at::native::mha_norm_rope_qkv_inplace_cuda,"mha_norm_rope_qkv_inplace_cuda");
  m.def("cross_norm_rope_q_kv_inplace_cuda", &at::native::cross_norm_rope_q_kv_inplace_cuda,"cross_norm_rope_q_kv_inplace_cuda");
  m.def("box_cost", &at::native::box_cost, "box_cost");
  m.def("encode_reg_t", &at::native::encode_reg_t, "encode_reg_t");
  m.def("pack_ordered_mqa_keys", &lightop::mqa_bf16::pack_ordered_mqa_keys);
  m.def("decode_request_paged_mqa_logits", &lightop::mqa_bf16::decode_request_paged_mqa_logits);
  m.attr("supports_ordered_mqa_int8_rows") = true;
  m.def("ordered_mqa_logits_bf16", &lightop::mqa_bf16::ordered_mqa_logits,
        py::arg("q"), py::arg("k"), py::arg("weights"), py::arg("lengths"), py::arg("width"),
        py::arg("slots") = std::nullopt, py::arg("blocks") = std::nullopt,
        py::arg("packed_keys") = std::nullopt);
  m.def("mqa_logits", [](torch::Tensor q, torch::Tensor k,
      torch::Tensor weights, torch::Tensor ks, torch::Tensor ke,
      int m, int n, int h, int d, const torch::optional<torch::Tensor>& kv_scale,
      bool clean_logits, const torch::optional<torch::Tensor>& out, bool native_int8) {
        if (native_int8) {
          TORCH_CHECK(q.scalar_type() == torch::kInt8, "native_int8 requires INT8 Q");
          return lightop::mqa_int8::mqa_logits_int8(
              q, k, weights, ks, ke, m, n, h, d, kv_scale, clean_logits, out);
        }
        return at::native::mqa_logits(q, k, weights, ks, ke, m, n, h, d,
                                      kv_scale, clean_logits, out);
      }, "mqa_logits",
      py::arg("Q"),
      py::arg("K"),
      py::arg("Weights"),
      py::arg("KS"),
      py::arg("KE"),
      py::arg("seq_len"),
      py::arg("kv_seq_len"),
      py::arg("num_heads"),
      py::arg("head_dim"),
      py::arg("KV_scale") = torch::nullopt, 
      py::arg("clean_logits") = true,
      py::arg("D_out") = torch::nullopt,
      py::arg("native_int8") = false);
  m.def("mqa_logits_topk_sampled_int8", &lightop::mqa_int8::mqa_logits_topk_sampled_int8,
      py::arg("q"),
      py::arg("k"),
      py::arg("weights"),
      py::arg("kv_scale"),
      py::arg("starts"),
      py::arg("ends"),
      py::arg("offsets"),
      py::arg("sorted_values") = py::none(),
      py::arg("next_thresholds") = py::none(),
      py::arg("stats") = py::none(),
      py::arg("parallel_histogram") = true,
      py::arg("fallback_workspace_rows") = 0,
      py::arg("reuse_full_window") = true,
      py::arg("sort_topk") = true,
      py::arg("min_sample_k") = 131072,
      py::arg("direct_candidate_emit") = false);
  m.def("sampled_mqa_logits_top512_int8", &lightop::mqa_int8::sampled_mqa_logits_top512_int8,
      "Sampled causal Top-512 INT8 MQA logits selection with per-row retry reporting",
      py::arg("q"),
      py::arg("k"),
      py::arg("weights"),
      py::arg("kv_scale"),
      py::arg("ends"),
      py::arg("target"),
      py::arg("capacity") = 0);
  m.def("get_paged_mqa_logits_metadata", &lightop::deep_gemm::get_paged_mqa_logits_metadata,"get_paged_mqa_logits_metadata");
  m.def("dsv41_mqa_query_lens", &lightop::fp4_mqa::dsv41_mqa_query_lens,
        py::arg("extend_start_loc"), py::arg("extend_seq_lens"),
        py::arg("cp_size"), py::arg("cp_rank"));
  m.def("dsv41_mqa_prefill_metadata", &lightop::fp4_mqa::dsv41_mqa_prefill_metadata,
        py::arg("seq_lens"), py::arg("q_lens"), py::arg("positions"),
        py::arg("req_pool_indices"), py::arg("req_to_token"), py::arg("ratio"),
        py::arg("num_k_slots"), py::arg("max_request_work"));
  m.def("dsv41_gather_index_k_fp4", &lightop::fp4_mqa::dsv41_gather_index_k_fp4,
        py::arg("cache"), py::arg("slots"), py::arg("page_size"));
  m.def("dsv41_indexer_rope_int8", &lightop::fp4_mqa::dsv41_indexer_rope_int8,
        py::arg("input"), py::arg("frequencies"), py::arg("positions"),
        py::arg("raw_weights") = std::nullopt, py::arg("weight_scale") = 1.0,
        py::arg("cache") = std::nullopt, py::arg("locations") = std::nullopt,
        py::arg("page_size") = 64, py::arg("ratio") = 1,
        py::arg("norm_weight") = std::nullopt, py::arg("epsilon") = 1e-6);
  m.def("dsv41_gather_index_k_int8", &lightop::fp4_mqa::dsv41_gather_index_k_int8,
        py::arg("cache"), py::arg("slots"), py::arg("page_size") = 64);
  m.def("fp4_mqa_emit_top512", &lightop::fp4_mqa::fp4_mqa_emit_top512,
        py::arg("q"), py::arg("k"), py::arg("k_scale"), py::arg("weights"),
        py::arg("starts"), py::arg("ends"), py::arg("threshold"), py::arg("width"),
        py::arg("retry_mask") = std::nullopt);
  m.def("fp8_fp4_mqa_logits", &lightop::fp4_mqa::fp8_fp4_mqa_logits,
        py::arg("q"), py::arg("kv"), py::arg("weights"),
        py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
        py::arg("clean_logits"), py::arg("max_seqlen_k"),
        py::arg("candidate_blocks") = std::nullopt,
        py::arg("candidate_query_lens") = std::nullopt);
  m.attr("_fp8_fp4_mqa_logits_supports_candidates") = true;
  m.def("paged_mqa_logits", &lightop::deep_gemm::paged_mqa_logits,"paged_mqa_logits");
  m.attr("PAGED_MQA_GROUPED_INT8_VERSION") = 3;
  m.def("paged_mqa_logits_grouped_int8",
        &lightop::deep_gemm::paged_mqa_logits_grouped_int8,
        "Request-grouped INT8 paged MQA logits on gfx936/80CU",
        py::arg("q"), py::arg("kv"), py::arg("weights"),
        py::arg("context_lens"), py::arg("block_table"),
        py::arg("max_context_len"), py::arg("persistent_ctas"),
        py::arg("waves"), py::arg("tiles"), py::arg("rows_per_request"));
  m.def("paged_mqa_logits_grouped_int8_fused_tail",
        &lightop::deep_gemm::paged_mqa_logits_grouped_int8_fused_tail,
        "Request-grouped INT8 MQA with fused suffix initialization",
        py::arg("q"), py::arg("kv"), py::arg("weights"),
        py::arg("context_lens"), py::arg("block_table"),
        py::arg("max_context_len"), py::arg("persistent_ctas"),
        py::arg("waves"), py::arg("tiles"), py::arg("rows_per_request"));
  m.def("_indexer_logits_paged_int8", &lightop::deep_gemm::indexer_logits_paged_int8,
        py::arg("q"), py::arg("cache"), py::arg("weights"), py::arg("context_lens"),
        py::arg("block_table"), py::arg("max_context_len"), py::arg("table_block_size") = 64,
        py::arg("candidate_blocks") = std::nullopt, py::arg("candidate_block_size") = 8,
        py::arg("clean_logits") = true,
        py::arg("cache_scales") = std::nullopt,
        py::arg("request_indices") = std::nullopt,
        py::arg("cand_lens") = std::nullopt);
  m.attr("_indexer_logits_paged_int8_abi") = 2;

  m.def("dsa_sparse_attention", &lightop::attention::dsa_sparse_attention,
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("ids"), py::arg("counts"), py::arg("lens"),
        py::arg("parts"), py::arg("scores"), py::arg("out"), py::arg("lse"), py::arg("scale"));
  m.def("swa_window_ranges", &lightop::attention::swa_window_ranges,
        py::arg("cu"), py::arg("lens"), py::arg("table"), py::arg("plan"));
  m.def("swa_attention_gate_quant", &lightop::attention::swa_attention_gate_quant,
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("cu"), py::arg("lens"), py::arg("table"),
        py::arg("gate"), py::arg("out"), py::arg("scales"), py::arg("plan"), py::arg("scale"));
  m.def("swa_qk_norm_rope_cache", &lightop::attention::swa_qk_norm_rope_cache,
        py::arg("qkv"), py::arg("pos"), py::arg("qw"), py::arg("kw"), py::arg("cs"), py::arg("eps"),
        py::arg("slots"), py::arg("q"), py::arg("k"), py::arg("v"));
  m.def("spec_indexer_logits", &lightop::deep_gemm::spec_indexer_logits,
        py::arg("q"), py::arg("summary"), py::arg("block_table"), py::arg("weights"),
        py::arg("nscore"), py::arg("query_start_loc"), py::arg("out"),
        py::arg("weight_scale") = 1.0);
  m.def("paged_mqa_logits_persisten", &lightop::deep_gemm::paged_mqa_logits_persisten,
        "dense persistent paged MQA logits with per-request KV reuse",
        py::arg("q"), py::arg("fused_kv_cache"), py::arg("weights"),
        py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"),
        py::arg("max_context_len"), py::arg("clean_logits") = true,
        py::arg("num_warps") = 4, py::arg("persistent_ctas") = 0,
        py::arg("group_size") = 1);
  m.def("paged_mqa_topk_sampled_int8", &lightop::deep_gemm::paged_mqa_topk_sampled_int8,
        py::arg("q"), py::arg("fused_kv_cache"), py::arg("weights"),
        py::arg("context_lens"), py::arg("block_table"), py::arg("page_table_1"),
        py::arg("cu_seqlens_q"), py::arg("max_context_len"));
  m.def("paged_mqa_logits_fp4", &lightop::deep_gemm::paged_mqa_logits_fp4,
        "DeepGEMM fp8_fp4_paged_mqa_logits (clean_logits=False) on the fused FP4 index-K pool",
        py::arg("q"), py::arg("q_sf"), py::arg("kv_cache"), py::arg("weights"),
        py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"),
        py::arg("max_context_len"), py::arg("table_block_size") = 64,
        py::arg("out") = std::nullopt, py::arg("rows_per_request") = 1);
  m.attr("PAGED_MQA_LOGITS_FP4_PAIR_MIN_REQUESTS") = lightop::deep_gemm::kPagedMqaLogitsFp4PairMinRequests;
  m.attr("PAGED_MQA_LOGITS_FP4_MAX_SCHEDULE_ROWS") = lightop::deep_gemm::kPagedMqaLogitsFp4MaxScheduleRows;
  m.def("get_paged_mqa_logits_fp4_metadata",
        &lightop::deep_gemm::get_paged_mqa_logits_fp4_metadata,
        "FP4 paged MQA split-KV schedule planner",
        py::arg("context_lens"), py::arg("block_kv"), py::arg("num_sms"),
        py::arg("rows_per_request") = 1);
  bind_paged_sparse_mqa(m);
  m.def("dsv41_candidate_block_table", &lightop::deep_gemm::dsv41_candidate_block_table,
        "DSV4.1 candidate indexer level one: top blocks of 8 by block max as pool slots / 8",
        py::arg("logits"), py::arg("seq_lens"), py::arg("page_table"), py::arg("page_size"),
        py::arg("block_size"), py::arg("out_phys_blocks"), py::arg("out_valid_lens"));
  m.def("dsv41_select_candidate_blocks", &lightop::deep_gemm::dsv41_select_candidate_blocks,
        "DSV4.1 candidate block selection and dense mask expansion",
        py::arg("logits"), py::arg("seq_lens"), py::arg("block_size"),
        py::arg("out_mask"), py::arg("out_block_ids"));
  m.def("gather_and_update_paged_history", &lightop::gather_and_update_paged_history,
        "Gather adjacent rows and update request and page history",
        py::arg("projected"), py::arg("gates"), py::arg("positions"), py::arg("slots"),
        py::arg("requests"), py::arg("prefix"), py::arg("valid"), py::arg("last"), py::arg("writes"),
        py::arg("table"), py::arg("state_values"), py::arg("state_gates"), py::arg("page_values"),
        py::arg("page_gates"), py::arg("page_size"), py::arg("padding_request"));
  m.def("append_paged_index_history", &lightop::append_paged_index_history,
        "Append a projected index row and return its grouped history",
        py::arg("projected"), py::arg("positions"), py::arg("requests"), py::arg("valid"),
        py::arg("slots"), py::arg("keys"), py::arg("state_positions"), py::arg("tails"),
        py::arg("padding_request"), py::arg("page_size"));
  m.def("compact_page_writes", &lightop::compact_page_writes, py::arg("positions"),
        py::arg("slots"), py::arg("requests"), py::arg("prefix"), py::arg("valid"),
        py::arg("last"), py::arg("writes"), py::arg("base"), py::arg("request_count"),
        py::arg("padding_request"), py::arg("page_size"));
  m.def("request_paged_mqa_logits_int8", &lightop::deep_gemm::request_paged_mqa_logits_int8,
        py::arg("query"), py::arg("keys"), py::arg("scales"), py::arg("weights"),
        py::arg("positions"), py::arg("requests"), py::arg("valid"), py::arg("table"),
        py::arg("width"), py::arg("persistent_group_size") = 0, py::arg("persistent_blocks") = 0);
  m.def("gather_paged_index_rows", &lightop::deep_gemm::gather_paged_index_rows,
        py::arg("keys"), py::arg("scales"), py::arg("table"), py::arg("requests"),
        py::arg("lengths"), py::arg("first"), py::arg("count"));
  m.def("dsv41_cp_sparse_query_bs2", &lightop::dsv41::cp_sparse_query_bs2);
  m.def("dsv41_compact_sparse_pages_bs2", &lightop::dsv41::compact_sparse_pages_bs2);
  m.def("decode_overlap_history", &lightop::decode_overlap_history);
  m.def("decode_index_state", &lightop::decode_index_state);
  m.def("filter_paged_top256", &lightop::deep_gemm::filter_paged_top256);
  m.def("exact_rms_norm", &lightop::deep_gemm::exact_rms_norm);
  m.def("swa_ring_slots", &lightop::dsv41::swa_ring_slots,
        py::arg("requests"), py::arg("positions"), py::arg("window"));
  m.def("dsv41_build_swa_token_ids", &lightop::dsv41::build_swa_token_ids,
        "SWA metadata prefix and physical token gather");
  m.def("dsv41_remap_indices_to_staging", &lightop::dsv41::remap_indices_to_staging,
        "Inverse page map and fused staging token remap");
  m.def("ordered_top256_logical_ids", &lightop::dsv41::ordered_top256_logical_ids, py::arg("selected"), py::arg("prefix") = 0);
  m.def("dsv41_ragged_topk_postprocess", &lightop::dsv41::ragged_topk_postprocess,
        "Score masking, ascending index sort and ragged physical/raw outputs");
  m.def("dsv41_pair_partners", &lightop::dsv41::pair_partners,
        "DSV4.1 pair-partner gather and ordered ring-state update",
        py::arg("kv"), py::arg("score"), py::arg("req"), py::arg("pos"),
        py::arg("pad"), py::arg("state"), py::arg("ring_size"));
  m.def(
      "dequantize_index_k_int8_paged",
      &lightop::deep_gemm::dequantize_index_k_int8_paged,
      "dequantize_index_k_int8_paged",
      py::arg("packed_cache"),
      py::arg("block_tables"),
      py::arg("context_lens"),
      py::arg("workspace"),
      py::arg("page_claims"),
      py::arg("waves_per_page") = 1);
  m.def(
      "page_mqa_logits_sparse_mask",
      &lightop::deep_gemm::page_mqa_logits_sparse_mask,
      "page_mqa_logits_sparse_mask",
      py::arg("q"),
      py::arg("fused_kv_cache"),
      py::arg("weights"),
      py::arg("context_lens"),
      py::arg("block_table"),
      py::arg("schedule_meta"),
      py::arg("max_context_len"),
      py::arg("clean_logits") = true,
      py::arg("num_warps") = 4,
      py::arg("persistent_ctas") = 0);
  m.def(
      "page_mqa_logits_sparse_mask_grouped",
      &lightop::deep_gemm::page_mqa_logits_sparse_mask_grouped,
      "page_mqa_logits_sparse_mask_grouped",
      py::arg("q"),
      py::arg("fused_kv_cache"),
      py::arg("weights"),
      py::arg("context_lens"),
      py::arg("block_table"),
      py::arg("schedule_meta"),
      py::arg("max_context_len"),
      py::arg("clean_logits") = true,
      py::arg("num_warps") = 4,
      py::arg("persistent_ctas") = 0,
      py::arg("group_size") = 5);
  m.def(
      "page_mqa_logits_sparse_mask_grouped_int8",
      &lightop::deep_gemm::page_mqa_logits_sparse_mask_grouped_int8,
      "page_mqa_logits_sparse_mask_grouped_int8",
      py::arg("q"),
      py::arg("packed_kv_cache"),
      py::arg("weights"),
      py::arg("context_lens"),
      py::arg("block_table"),
      py::arg("schedule_meta"),
      py::arg("max_context_len"),
      py::arg("clean_logits") = true,
      py::arg("num_warps") = 4,
      py::arg("persistent_ctas") = 0,
      py::arg("group_size") = 5);
  m.def("batch_linear_assignment", &at::native::batch_linear_assignment, "batch_linear_assignment");
  m.def("fill_zeros", &at::native::fill_zeros,"fill_zeros");
  m.def("rms_rotary_embedding_fuse", &at::native::rms_rotary_embedding_fuse,"rms_rotary_embedding_fuse");
  m.def("reshape_and_cache_cuda", &at::native::reshape_and_cache_cuda,"reshape_and_cache_cuda");
  m.def("ep_fused_quant_scatter", &at::native::ep_fused_quant_scatter,"ep_fused_quant_scatter");
  m.def("ep_scatter", &at::native::ep_scatter,"ep_scatter");
  m.def("ep_permute_int8_small", &at::native::ep_permute_int8_small,
        py::arg("input"), py::arg("scales"), py::arg("topk_ids"), py::arg("expert_map"),
        py::arg("local_experts"), py::arg("alignment") = 128,
        py::arg("output") = std::nullopt);
  m.def("shared_gateup_int8_epilogue", &at::native::shared_gateup_int8_epilogue,
        py::arg("partials"), py::arg("xscale") = std::nullopt,
        py::arg("wscale") = std::nullopt, py::arg("router_columns") = 352,
        py::arg("limit") = 7.0, py::arg("output") = std::nullopt,
        py::arg("output_scales") = std::nullopt);
  m.def("destindex_copy_quantize_int8_cuda", &at::native::destindex_copy_quantize_int8_cuda, "destindex_copy_quantize_int8_cuda");
  m.def("destindex_dequantize_int8_cuda", &at::native::destindex_dequantize_int8_cuda, "destindex_dequantize_int8_cuda");
  m.def("store_paged_index_int8", &at::native::store_paged_index_int8, "Vectorized paged int8 index row store");
  m.def("kimi_k2_moe_fused_gate", &at::native::kimi_k2_moe_fused_gate, "kimi_k2_moe_fused_gate");
  m.def("fuse_rms_mrope_cuda", &at::native::fuse_rms_mrope_cuda,"fuse_rms_mrope_cuda");
  m.def("ep_gather", &at::native::ep_gather, "ep_gather",
        py::arg("a"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("inv_perm"), py::arg("expert_map"), py::arg("output"),
        py::arg("specialize_k8") = false, py::arg("accumulate") = false);
  m.def("backward_polyfill_cuda", &at::native::backward_polyfill_cuda, "backward_polyfill_cuda");
  m.def("forward_polyfill_cuda", &at::native::forward_polyfill_cuda, "forward_polyfill_cuda");
  m.def("forward_polyfill_lightop", &at::native::forward_polyfill_lightop, "forward_polyfill_lightop");
  m.def("backward_polyfill_lightop", &at::native::backward_polyfill_lightop, "backward_polyfill_lightop");
  m.def("ep_fused_smooth_quant_scatter", &at::native::ep_fused_smooth_quant_scatter, "ep_fused_smooth_quant_scatter");
  m.def(
      "per_token_dynamic_quant_int8",
      &at::native::per_token_dynamic_quant_int8,
      "per_token_dynamic_quant_int8",
      py::arg("out"),
      py::arg("input"),
      py::arg("scales"),
      py::arg("smoothscale"),
      py::arg("round_after_smooth") = false,
      py::arg("limit") = -1.0);
  m.def("rope_per_token_quant_out", &at::native::rope_per_token_quant_out);
  m.def("scale_per_token_quant_int8_out",
        &at::native::scale_per_token_quant_int8_out);
  m.def("try_stage_moe_int8_out", &at::native::try_stage_moe_int8_out);
  m.def("per_token_quant_int8_minimax_out", &at::native::per_token_quant_int8_minimax_out);
  m.def(
      "per_token_quant_int8_out",
      &at::native::per_token_quant_int8_out,
      "Per-token symmetric INT8 quantization (out variant)",
      py::arg("out"),
      py::arg("input"),
      py::arg("scales"), py::arg("smooth") = py::none(),
      py::arg("weights") = py::none(), py::arg("gate_output") = py::none());
  m.attr("per_token_quant_int8_out_supports_gate") = true;
#ifdef USE_ROCM
  m.attr("per_token_quant_int8_out_supports_wide_bf16") = true;
#endif
  m.def("markov_gemv_add_argmax", &lightop::sampling::markov_gemv_add_argmax,
        py::arg("latent"), py::arg("weight"), py::arg("base_logits"),
        "BF16 rank-256 Markov GEMV + BF16/FP32 logits add + greedy argmax (BS1-4)");
  m.def("dsv41_markov_fp8_partials",
        static_cast<void (*)(const torch::Tensor&, const torch::Tensor&,
            const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
            const torch::Tensor&, int64_t, int64_t, torch::Tensor, int64_t, bool, int64_t)>(
                &lightop::sampling::dsv41_markov_fp8_partials),
        py::arg("base"), py::arg("prev"), py::arg("embedding"), py::arg("embedding_scale"),
        py::arg("weight"), py::arg("weight_scale"), py::arg("vocab_start"),
        py::arg("vocab_size"), py::arg("out"), py::arg("tile_rows") = 128,
        py::arg("packed_argmax") = false, py::arg("k_stage") = 256);
  m.def("dsv41_markov_compact_partials", &lightop::sampling::dsv41_markov_compact_partials,
        py::arg("partials"), py::arg("out"));
  m.def("dsv41_markov_merge_partials",
        static_cast<void (*)(const torch::Tensor&, int64_t, int64_t, torch::Tensor, bool)>(
            &lightop::sampling::dsv41_markov_merge_partials),
        py::arg("partials"), py::arg("rows"), py::arg("world_size"), py::arg("out"),
        py::arg("packed_argmax") = false);
  m.def("top_k_sampling_from_probs", &lightop::sampling::top_k_sampling_from_probs, "top_k_sampling_from_probs");
  m.def("top_p_sampling_from_probs", &lightop::sampling::top_p_sampling_from_probs, "top_p_sampling_from_probs");
  m.def("top_k_top_p_sampling_from_probs", &lightop::sampling::top_k_top_p_sampling_from_probs, "top_k_top_p_sampling_from_probs");
  m.def("top_k_first_top_p_sampling_from_probs", &lightop::sampling::top_k_first_top_p_sampling_from_probs, "top_k_first_top_p_sampling_from_probs");
  m.def(
      "rms_norm_opt",
      &at::native::rms_norm_opt,
      "rms_norm_opt",
      py::arg("out"),
      py::arg("input"),
      py::arg("weight"),
      py::arg("epsilon"),
      py::arg("limit") = -1.0);
  m.def("rms_norm_no_weight", &at::native::rms_norm_no_weight, "rms_norm_no_weight");
  m.def(
      "fused_add_rms_norm_opt",
      &at::native::fused_add_rms_norm_opt,
      "fused_add_rms_norm_opt",
      py::arg("input"),
      py::arg("residual"),
      py::arg("weight"),
      py::arg("epsilon"),
      py::arg("limit") = -1.0,
      py::arg("use_aligned_loads") = false);
  m.def(
      "layer_norm_opt", &at::native::layer_norm_opt, "layer_norm_opt",
      py::arg("out"), py::arg("input"), py::arg("weight"), py::arg("bias"),
      py::arg("epsilon"), py::arg("limit") = -1.0);
  m.def(
      "fused_add_layer_norm_opt", &at::native::fused_add_layer_norm_opt,
      "fused_add_layer_norm_opt", py::arg("input"), py::arg("residual"),
      py::arg("weight"), py::arg("bias"), py::arg("epsilon"),
      py::arg("limit") = -1.0);
  m.def("silu_and_mul_opt", &at::native::silu_and_mul_opt, "silu_and_mul_opt");
  m.def("gelu_and_mul_opt", &at::native::gelu_and_mul_opt, "gelu_and_mul_opt");
  m.def("gelu_tanh_and_mul_opt", &at::native::gelu_tanh_and_mul_opt, "gelu_tanh_and_mul_opt");
  m.def("relu2_opt", &at::native::relu2_opt, "relu2_opt");
  m.def("reduce_max_opt", &at::native::reduce_max_opt, "reduce_max_opt");
  m.def("reduce_max_opt_out", &at::native::reduce_max_opt_out, "reduce_max_opt_out");
  m.def("reduce_min_opt", &at::native::reduce_min_opt, "reduce_min_opt");
  m.def("reduce_min_opt_out", &at::native::reduce_min_opt_out, "reduce_min_opt_out");
  m.def("index_select_opt", &at::native::index_select_opt, "index_select_opt");
  m.def("index_select_opt_out", &at::native::index_select_opt_out, "index_select_opt_out");
  m.def("index_add_opt", &at::native::index_add_opt, "index_add_opt",
        py::arg("dst"), py::arg("dim"), py::arg("index"), py::arg("src"),
        py::arg("assume_unique") = false);
  m.def("index_add_opt_out", &at::native::index_add_opt_out, "index_add_opt_out",
        py::arg("dst"), py::arg("dim"), py::arg("index"), py::arg("src"),
        py::arg("assume_unique") = false);
  m.def("embedding_opt", &at::native::embedding_opt, "embedding_opt");
  m.def("gather_opt", &at::native::gather_opt, "gather_opt",
        py::arg("dst"), py::arg("index"), py::arg("src"), py::arg("special") = false);
  m.def("scatter_opt", &at::native::scatter_opt, "scatter_opt",
        py::arg("dst"), py::arg("index"), py::arg("src"), py::arg("special") = false);
  m.def("gelu_opt", &at::native::gelu_opt, "gelu_opt", py::arg("input"), py::arg("approximate") = "none");
  m.def("gelu_opt_out", &at::native::gelu_opt_out, "gelu_opt_out",
        py::arg("input"), py::arg("output"), py::arg("approximate") = "none");
  m.def("silu_opt", &at::native::silu_opt, "silu_opt");
  m.def("silu_opt_out", &at::native::silu_opt_out, "silu_opt_out");
  m.def("log_opt", &at::native::log_opt, "log_opt");
  m.def("log_opt_out", &at::native::log_opt_out, "log_opt_out");
  m.def("topk_power2_opt", &at::native::topk_power2_opt, "topk_power2_opt");
  m.def("topk_remap_block_candidates", &at::native::topk_remap_block_candidates, "Fused top-k and block-to-token candidate remap");
  m.def("topk_causal_row_indices", &at::native::topk_causal_row_indices, "Causal row-wise top-k indices");
  m.def("reshape_to_float", &at::native::reshape_to_float, "reshape_to_float");
  m.def("add_int8", &at::native::add_int8, "add_int8", py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("sub_int8", &at::native::sub_int8, "sub_int8", py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("pack_padded_sequence_custom", &at::native::pack_padded_sequence_custom, "pack_padded_sequence_custom");
  m.def("fake_quantize_per_tensor_affine_custom", &at::native::fake_quantize_per_tensor_affine_custom, "fake_quantize_per_tensor_affine_custom");
  m.def("fake_quantize_per_channel_affine_custom", &at::native::fake_quantize_per_channel_affine_custom, "fake_quantize_per_channel_affine_custom");
  m.def("awq_w4a16_dequant_trans",
          &at::native::awq_w4a16_dequant_trans, 
          py::arg("_weight"), 
          py::arg("_scaling_factors"), 
          py::arg("_zeros"), 
          py::arg("IC"), 
          py::arg("OC"), 
          py::arg("group_size")); 
 m.def("ds_fused_qkv_cast_fp8", &at::native::ds_fused_qkv_cast_fp8, "ds_fused_qkv_cast_fp8");    
 m.def("gather_convert_fp8_cache", &at::native::gather_convert_fp8_cache, "gather_convert_fp8_cache");    
 m.def(
     "gather_and_maybe_dequant_cache",
     &at::native::gather_and_maybe_dequant_cache,
     "Gather paged KV cache. Supported kv_cache_dtype values are auto, "
     "fp8/fp8_e4m3, fp8_ds_mla, and fp8_e5m2. FP8 inputs are "
     "dequantized as decode(cache) * scale to the FP32, FP16, or BF16 "
     "dtype selected by dst.",
     py::arg("src_cache"),
     py::arg("dst"),
     py::arg("block_table"),
     py::arg("cu_seq_lens"),
     py::arg("token_to_seq"),
     py::arg("num_tokens"),
     py::arg("kv_cache_dtype"),
     py::arg("scale"),
     py::arg("seq_starts") = py::none());
 m.def("fused_rms_norm_rope_int8quant_contiguous", &at::native::fused_rms_norm_rope_int8quant_contiguous, "fused_rms_norm_rope_int8quant_contiguous");    
 m.def("per_token_quant_fp8", &at::native::per_token_quant_fp8,
       py::arg("out"), py::arg("input"), py::arg("scales"),
       py::arg("quant_ndim") = 1, py::arg("threads") = 256);
 m.attr("PER_TOKEN_QUANT_FP8_VERSION") = 2;
 m.def("rms_norm_smooth_per_token_dynamic_quant", &at::native::rms_norm_smooth_per_token_dynamic_quant, "rms_norm_smooth_per_token_dynamic_quant");   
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
 m.def("swiglu_oai_fp8_quant_contiguous", &at::native::swiglu_oai_fp8_quant_contiguous, "Contiguous BF16 OAI activation and per-token E4M3FN quantization", pybind11::arg("input"), pybind11::arg("alpha") = 1.702, pybind11::arg("beta") = 1.0, pybind11::arg("limit") = 7.0);
 m.def("add_rms_norm_dynamic_quant", &at::native::add_rms_norm_dynamic_quant, "add_rms_norm_dynamic_quant",
       py::arg("hidden_states"),
       py::arg("norm_weight"),
       py::arg("smooth_scale"),
       py::arg("residual"),
       py::arg("quant_tokens"),
       py::arg("per_token_scale"),
       py::arg("after_res"),
       py::arg("after_norm"),
       py::arg("output_mode") = 0,
       py::arg("eps") = 1e-5);
 m.def("moe_swiglu_dynamic_quant", &at::native::moe_swiglu_dynamic_quant, "moe_swiglu_dynamic_quant");  
 m.def("per_token_group_quant_fp8", &at::native::per_token_group_quant_fp8, "per_token_group_quant_fp8");  
 m.def("top_k_per_row_prefill", &at::native::top_k_per_row_prefill, "top_k_per_row_prefill");  
 m.def("top_k_per_row_decode", &at::native::top_k_per_row_decode, "top_k_per_row_decode");  
 m.def("convert_req_index_to_global_index", &at::native::convert_req_index_to_global_index, "convert_req_index_to_global_index");
 m.def("fuse_qkv_head_rms_norm", &at::native::fuse_qkv_head_rms_norm, "fuse_qkv_head_rms_norm");
 m.def("gemma_fused_add_rmsnorm", &at::native::gemma_fused_add_rmsnorm, "gemma_fused_add_rmsnorm");
 m.def("gemma_rmsnorm", &at::native::gemma_rmsnorm, "gemma_rmsnorm");
 m.def("gemma_rms_norm_fp8_quant", &at::native::gemma_rms_norm_fp8_quant, "gemma_rms_norm_fp8_quant");
  m.def("fast_topk_transform_interface", &at::native::fast_topk_transform_interface,
        "transform length TopK indices into paged KVCache",
        py::arg("score"), py::arg("lengths"), py::arg("dst_page_table"),
        py::arg("src_page_table"), py::arg("cu_seqlens_q"),
        py::arg("row_starts_opt"), py::arg("parallel_candidates") = false,
        py::arg("long_parallel_candidates") = false);
 m.def(
     "fast_topk_transform_sparse_mask_interface",
     &at::native::fast_topk_transform_sparse_mask_interface,
     "fast_topk_transform_sparse_mask_interface");
 m.def("fast_topk_transform_ragged_interface", &at::native::fast_topk_transform_ragged_interface, "fast_topk_transform_ragged_interface");   
 m.attr("supports_ragged_top256") = true;
 m.def("adaptive_top256_logical_ids", &at::native::adaptive_top256_logical_ids,
       py::arg("scores"), py::arg("lengths"), py::arg("sort_indices") = false);
#ifdef USE_ROCM
 m.def("topk2048_workspace_size", &at::native::topk2048_workspace_size);
 m.def("topk_transform_v2_interface", &at::native::topk_transform_v2_interface,
       py::arg("scores"), py::arg("lengths"), py::arg("out"),
       py::arg("starts") = std::nullopt, py::arg("offsets") = std::nullopt,
       py::arg("pages") = std::nullopt, py::arg("page_size") = 1,
       py::arg("requests") = std::nullopt, py::arg("cu") = std::nullopt,
       py::arg("raw") = std::nullopt, py::arg("workspace") = std::nullopt,
       py::arg("counts") = std::nullopt, py::arg("ordered") = false);
#endif
 m.def("topk_transform_ragged_v2_interface", &at::native::topk_transform_ragged_v2_interface, "Fused HIP ragged TopK and additive index transform");
 m.def(
     "fast_kpool_topk_transform_interface",
     &at::native::fast_kpool_topk_transform_interface,
     "Fused kpool topk, token expansion, index transform, and tail append",
     py::arg("score"),
     py::arg("lengths"),
     py::arg("output"),
     py::arg("pool_size"),
     py::arg("seq_lens"),
     py::arg("page_table") = py::none(),
     py::arg("topk_indices_offset") = py::none(),
     py::arg("row_starts") = py::none(),
     py::arg("page_table_row_index") = py::none());
 m.def("cp_gather_and_upconvert_fp8_kv_cache", &at::native::cp_gather_and_upconvert_fp8_kv_cache, "cp_gather_and_upconvert_fp8_kv_cache");   
 m.def("prefill_gather_and_upconvert_fp8_kv_cache", &at::native::prefill_gather_and_upconvert_fp8_kv_cache, "prefill_gather_and_upconvert_fp8_kv_cache");
 m.def("decode_gather_and_up_convert", &at::native::decode_gather_and_up_convert, "decode_gather_and_up_convert");
 m.attr("DECODE_GATHER_NO_ROPE_DEDUP_VERSION") = 1;
 m.def(
     "decode_gather_and_up_convert_with_indices",
     &at::native::decode_gather_and_up_convert_with_indices,
     "Decode gather/up-convert with optional request-local KV deduplication",
     py::arg("src_cache"),
     py::arg("token_ids"),
     py::arg("dst"),
     py::arg("valid_lengths"),
     py::arg("compact_indices"),
     py::arg("tokens_per_request") = 1,
     py::arg("dedup_table") = py::none(),
     py::arg("reuse_compact_indices") = false);
 m.def("dequantize_k_cache_paged_hcu", &at::native::dequantize_k_cache_paged_hcu,
       "V4 packed paged KV dequantization into preallocated BF16 output");
 m.def("engram_gated_residual", &at::native::engram_gated_residual);
 m.def("engram_check_columns", &at::native::engram_check_columns);
 m.def("engram_unpack_columns", &at::native::engram_unpack_columns);
 m.def("inverse_rope_copy_bf16_64", &at::native::inverse_rope_copy_bf16_64);
 m.def("engram_gather_owned_fp8", &at::native::engram_gather_owned_fp8);
 m.def("engram_hash_ids_hcu", &at::native::engram_hash_ids_hcu,
       "HCU Engram EXTEND predecessor lookup and exact INT64 hashing");
 m.def("dsv41_rope_fake_quant_store", &at::native::dsv41_rope_fake_quant_store,
       "DSV41 BF16 RoPE, compressed-KV fake quantization and V4 paged store");
 m.def("index_max4_norm", &at::native::index_max4_norm);
 m.def("dsv41_pool_adjacent_rows", &at::native::dsv41_pool_adjacent_rows,
       py::arg("values"), py::arg("gates"), py::arg("previous_value"),
       py::arg("previous_gate"), py::arg("positions"), py::arg("valid"));
 m.def("dsv41_pool_pairs_norm", &at::native::dsv41_pool_pairs_norm,
       "DSV41 CP pair softmax pooling, BF16 round-trip and RMS normalization");
 m.def("dequantize_k_cache_paged_hcu_selected", &at::native::dequantize_k_cache_paged_hcu_selected,
      py::arg("cache"), py::arg("token_ids"), py::arg("selected_rows"), py::arg("valid_count"),
      py::arg("out"), py::arg("page_size"), py::arg("fp8_fnuz"));
  m.def("dsv4_dequantize_sparse_topk_out", &at::native::dsv4_dequantize_sparse_topk_out,
      py::arg("cache"), py::arg("full_ids"), py::arg("indices"), py::arg("lengths"),
      py::arg("out"), py::arg("topk"), py::arg("page_size"), py::arg("fp8_fnuz"));
 m.def("dequantize_k_cache_paged_hcu_counted",
       &at::native::dequantize_k_cache_paged_hcu_counted,
       "Dequantize the GPU-counted valid KV prefix into preallocated BF16 output",
       py::arg("cache"), py::arg("token_ids"), py::arg("out"),
       py::arg("page_size"), py::arg("fp8_fnuz"), py::arg("valid_count"));
 m.attr("COMBINE_TOPK_SWA_INDICES_ABI") = py::int_(2);
 m.def("build_interleaved_prefill_indices", &at::native::build_interleaved_prefill_indices);
 m.def("combine_topk_swa_indices_hcu", &at::native::combine_topk_swa_indices_hcu,
       "Combine compressed TopK and positional or explicit SWA into a flat workspace",
       py::arg("topk_indices"), py::arg("query_start_loc"), py::arg("query_pos"),
       py::arg("seq_lens"), py::arg("gather_lens"), py::arg("compressed_base"),
       py::arg("swa_base"), py::arg("out_indices"), py::arg("out_lens"),
       py::arg("window_size"), py::arg("compress_ratio"), py::arg("topk"),
       py::arg("swa_indices") = py::none(), py::arg("swa_lengths") = py::none());
 m.def("dsv4_pack_c4_topk_workspace",
      &at::native::dsv4_pack_c4_topk_workspace,
      "Pack a DSV4 C4 TopK union and remap query indices on GPU",
      py::arg("full_ids"), py::arg("combined_indices"),
      py::arg("combined_lens"), py::arg("topk"), py::arg("capacity"));
 m.def("dsv4_pack_sparse_topk_workspace",
      &at::native::dsv4_pack_sparse_topk_workspace,
      "Pack a C1/C2/C4 TopK union and rebase compressed/SWA indices on GPU",
      py::arg("full_ids"), py::arg("combined_indices"),
      py::arg("combined_lens"), py::arg("topk"), py::arg("capacity"),
      py::arg("swa_rows") = -1);
 m.def("dsv4_store_masked_fp8_rows", &at::native::dsv4_store_masked_fp8_rows);
 m.def("dsv4_pack_cp_kv_out", &at::native::dsv4_pack_cp_kv_out);
 m.def("dsv4_commit_cp_kv_out", &at::native::dsv4_commit_cp_kv_out);
 m.def("dsv4_scatter_cp_kv_out", &at::native::dsv4_scatter_cp_kv_out);
 m.attr("DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI") = 1;
 m.def("dequantize_paged_kv_dedup_out", &at::native::dequantize_paged_kv_dedup_out,
       "Dequantize each selected physical KV slot once and remap masked indices",
       py::arg("pages"), py::arg("indices"), py::arg("owners"),
       py::arg("out"), py::arg("compact"), py::arg("variant") = 0);
 m.def("dequantize_selected_attention_rows", &at::native::dequantize_selected_attention_rows,
       py::arg("buffer"), py::arg("positions"), py::arg("requests"), py::arg("prefixes"),
       py::arg("valid"), py::arg("floors"), py::arg("selection"), py::arg("table"),
       py::arg("ratio"), py::arg("window"), py::arg("ring"), py::arg("swa_offset"),
       py::arg("main_offset"), py::arg("scratch_offset"), py::arg("direct_ring"),
       py::arg("alignment") = 64);
 m.def("dsv4_dequantize_k_cache_paged_indices_out", &at::native::dsv4_dequantize_k_cache_paged_indices_out);
 m.def(
     "dsv4_dequantize_k_cache_window_out", &at::native::dsv4_dequantize_k_cache_window_out,
     py::arg("cache_u8"), py::arg("ring"), py::arg("out"), py::arg("page_size"),
     py::arg("ring_offset"), py::arg("scratch_start"));
m.def(
     "dsv4_dequantize_k_cache_paged_out",
     &at::native::dsv4_dequantize_k_cache_paged_out,
     "DSV4 flat E4M3FN/UE8M0 paged dequantization into preallocated BF16 output",
     py::arg("cache_u8"), py::arg("page_table"), py::arg("out"), py::arg("page_size"),
     py::arg("valid_count") = py::none());
 m.def("dsv4_gather_upconvert_combined_k_cache_paged",
       &at::native::dsv4_gather_upconvert_combined_k_cache_paged);
 m.def("dsv4_gather_upconvert_query_reuse_k_cache_paged",
       &at::native::dsv4_gather_upconvert_query_reuse_k_cache_paged);
 m.def("dsv4_refresh_compact_swa_k_cache_paged",
       &at::native::dsv4_refresh_compact_swa_k_cache_paged,
       "Refresh only SWA rows in the outputs of a group-6 compact gather. "
       "The extra cache, extra indices and both lengths must be unchanged "
       "since the full gather on the same stream.");
 m.def(
     "dsv4_gather_upconvert_k_cache_paged",
     &at::native::dsv4_gather_upconvert_k_cache_paged,
     "DPSKV4 single-cache paged FP8/UE8M0 gather, BF16 upconvert, and compact indices");
 m.def(
     "dsv4_gather_upconvert_dual_k_cache_paged",
     &at::native::dsv4_gather_upconvert_dual_k_cache_paged,
     "DPSKV4 fused dual-cache paged gather, BF16 upconvert, and compact indices");
 m.def(
     "dsv4_gather_upconvert_dedup_k_cache_paged",
     &at::native::dsv4_gather_upconvert_dedup_k_cache_paged,
     "DPSKV4 single-cache gather/upconvert that converts each location once "
     "and points duplicate rows' compact indices at the owner row",
     py::arg("cache"), py::arg("indices"), py::arg("lengths"), py::arg("dst"),
     py::arg("compact"), py::arg("page_size"), py::arg("owner_map"),
     py::arg("epoch"));
 m.def(
     "dsv4_gather_upconvert_dual_dedup_k_cache_paged",
     &at::native::dsv4_gather_upconvert_dual_dedup_k_cache_paged,
     "DPSKV4 dual-cache deduplicating gather/upconvert",
     py::arg("swa_cache"), py::arg("swa_indices"), py::arg("swa_lengths"),
     py::arg("swa_dst"), py::arg("swa_compact"), py::arg("swa_page_size"),
     py::arg("swa_owner_map"), py::arg("swa_epoch"),
     py::arg("extra_cache"), py::arg("extra_indices"), py::arg("extra_lengths"),
     py::arg("extra_dst"), py::arg("extra_compact"), py::arg("extra_page_size"),
     py::arg("extra_owner_map"), py::arg("extra_epoch"));
 m.def("fuse_act_quant_and_store_index_k_cache", &at::native::fuse_act_quant_and_store_index_k_cache, "fuse_act_quant_and_store_index_k_cache");
 m.def("fuse_qk_quant_and_store_index_k_cache", &at::native::fuse_qk_quant_and_store_index_k_cache, "fuse_qk_quant_and_store_index_k_cache");
 m.def("fuse_layernorm_rotary_embedding", &at::native::fuse_layernorm_rotary_embedding, "fuse_layernorm_rotary_embedding");
 m.def("fuse_norm_rope_quant_fp8", &at::native::fuse_norm_rope_quant_fp8, "fuse_norm_rope_quant_fp8");
 m.def("fused_quantize_and_store_mla_kv_cache", &at::native::fused_quantize_and_store_mla_kv_cache, "fused_quantize_and_store_mla_kv_cache");
m.def("fused_quantize_and_store_mla_kv_cache_dual", &at::native::fused_quantize_and_store_mla_kv_cache_dual, py::arg("k_nope"), py::arg("k_rope"), py::arg("kv_buffer"), py::arg("loc"), py::arg("mirror_buffer") = py::none(), py::arg("mirror_loc") = py::none(), py::arg("concat_out") = py::none(), py::arg("eps") = 1e-6f);
m.def("main_kv_loc_to_compact", &at::native::main_kv_loc_to_compact, py::arg("loc"), py::arg("physical_to_compact"), py::arg("page_size"));
 m.def("fused_concat_and_store_mla_kv_cache", &at::native::fused_concat_and_store_mla_kv_cache, "fused_concat_and_store_mla_kv_cache");
 m.def("qkv_split_rms_rotary_embedding_fuse", &at::native::qkv_split_rms_rotary_embedding_fuse, "qkv_split_rms_rotary_embedding_fuse");
 m.def("gemma_qkv_split_rms_rotary_embedding_fuse", &at::native::gemma_qkv_split_rms_rotary_embedding_fuse, "gemma_qkv_split_rms_rotary_embedding_fuse");
 m.def("layer_norm_fwd_1pass_opt", &at::native::layer_norm_fwd_1pass_opt,
       "layer_norm_fwd_1pass_opt",
       py::arg("X"),
       py::arg("Y"),
       py::arg("W"),
       py::arg("B"),
       py::arg("Z"),
       py::arg("Mean"),
       py::arg("Rstd"),
       py::arg("stride_x_row"),
       py::arg("stride_y_row"),
       py::arg("stride_z_row"),
       py::arg("M"),
       py::arg("N"),
       py::arg("eps"),
       py::arg("BLOCK_N"),
       py::arg("ROWS_PER_BLOCK"),
       py::arg("HAS_BIAS"),
       py::arg("HAS_Z"),
       py::arg("NORM_BEFORE_GATE"),
       py::arg("IS_RMS_NORM"),
       py::arg("ACTIVATION"));
 m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert", &at::native::fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert");
 m.def("quantize_nope_fp8_rope_bf16_pack", &at::native::quantize_nope_fp8_rope_bf16_pack, "quantize_nope_fp8_rope_bf16_pack");
 m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_int32", &at::native::fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_int32, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_int32");
 m.def("fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32", &at::native::fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32, "fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32");
 m.def("fused_deepseek_v4_qnorm_rope_kv_rope", &at::native::fused_deepseek_v4_qnorm_rope_kv_rope, "fused_deepseek_v4_qnorm_rope_kv_rope");
 m.def("fused_deepseek_v4_qnorm_rope_kvnorm_rope", &at::native::fused_deepseek_v4_qnorm_rope_kvnorm_rope, "fused_deepseek_v4_qnorm_rope_kvnorm_rope");
 m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp", &at::native::fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp");
 m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp_int32", &at::native::fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp_int32, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp_int32");
 m.def("ep_build_m_indices", &at::native::ep_build_m_indices,"ep_build_m_indices");
 m.def("ep_fused_fp8_quant_scatter", &at::native::ep_fused_fp8_quant_scatter,"ep_fused_fp8_quant_scatter");
 m.def("quantize_nope_fp8_rope_bf16_pack_store", &at::native::quantize_nope_fp8_rope_bf16_pack_store, "quantize_nope_fp8_rope_bf16_pack_store");
 m.def("fuse_mhc", &lightop::mhc::fuse_mhc,
        py::arg("x"), py::arg("residual"), py::arg("pre"), py::arg("post"), py::arg("comb"),
        py::arg("fn"), py::arg("mix_scales"), py::arg("mix_bases"), py::arg("rmsnorm_weight"),
        py::arg("num_sinkhorn_iters") = 20,
        py::arg("hc_norm_eps") = 1e-6, py::arg("hc_pre_eps") = 1e-6,
        py::arg("hc_post_scale") = 2.0, py::arg("sinkhorn_eps") = 1e-6,
        py::arg("rmsnorm_eps") = 1e-6, py::arg("rmsnorm_scale") = 1.0, py::arg("solution") = -1,
        py::arg("combine_fma") = false, py::arg("return_int8") = false);
 m.def("mhc_combine_rmsnorm", &lightop::mhc::mhc_combine_rmsnorm,
        "Fused 4-stream BF16 mHC combine and RMSNorm(4096)",
        py::arg("x_flat"), py::arg("pre"), py::arg("weight"),
        py::arg("rmsnorm_eps") = 1e-6);
 m.def("supports_mhc_repeat_cp_sglang", &at::native::supports_mhc_repeat_cp_sglang,
       "Metadata-only SGLang mHC repeat+CP preflight",
       py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"), py::arg("cp_rank"));
 m.def("mhc_repeat_cp_sglang", &at::native::mhc_repeat_cp_sglang,
       "SGLang mHC CP-selected row broadcast",
       py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"), py::arg("cp_rank"));
 m.def("mhc_repeat_cp_sglang_out", &at::native::mhc_repeat_cp_sglang_out,
       "SGLang mHC CP-selected row broadcast into a non-overlapping output",
       py::arg("hidden_states"), py::arg("hc_mult"), py::arg("cp_size"),
       py::arg("cp_rank"), py::arg("out"));
 m.def("topk_ids_postprocess",&at::native::topk_ids_postprocess,"topk_ids_postprocess");
 m.def("hc_mix_stats_sinkhorn_bf16x3", &at::native::hc_mix_stats_sinkhorn_bf16x3,
       py::arg("x"), py::arg("weight_parts"), py::arg("scale"), py::arg("base"),
       py::arg("sinkhorn_iters"), py::arg("rms_eps"), py::arg("hc_eps"), py::arg("hc_mult")=4);
 m.def("hc_mix_stats_sinkhorn_deepgemm", &at::native::hc_mix_stats_sinkhorn_deepgemm,
       py::arg("x_flat"), py::arg("weight_parts"), py::arg("hc_scale"), py::arg("hc_base"),
       py::arg("sinkhorn_iters"), py::arg("rms_eps"), py::arg("hc_eps"), py::arg("hc_mult")=4);
 m.def("hc_cast_mean_square", &at::native::hc_cast_mean_square);
 m.def("hc_boundary_partial_wave4_out", &at::native::hc_boundary_v3::hc_boundary_partial_wave4_out,
       "gfx938 mHC 4-wave first stage. False leaves all outputs untouched.",
       py::arg("x"), py::arg("residual"), py::arg("post"), py::arg("comb"),
       py::arg("pre"), py::arg("weight"), py::arg("residual_out"), py::arg("y"),
       py::arg("part_mix"), py::arg("part_sq"));
 m.def("hc_mix_stats", &at::native::hc_mix_stats,
       "RMS-normalized projection, or None when unsupported", py::arg("x"),
       py::arg("weight"), py::arg("eps") = 1e-6);
 m.def("rmsnorm_int8_sinkhorn_out", &at::native::rms_int8_sinkhorn::rmsnorm_int8_sinkhorn_out,
       "gfx938 mHC RMSNorm, token INT8 and Sinkhorn. False means no launch.",
       py::arg("x"), py::arg("weight"), py::arg("part_mix"), py::arg("part_sq"),
       py::arg("hc_scale"), py::arg("hc_base"), py::arg("out_norm"), py::arg("out_q"),
       py::arg("out_scale"), py::arg("pre"), py::arg("post"), py::arg("comb"),
       py::arg("eps"), py::arg("rms_eps"), py::arg("hc_eps"));
 m.def("dpskv4_hc_head_fused", &at::native::dpskv4_hc_head_fused, "dpskv4_hc_head_fused");
  m.def("fused_dsa_cp_prefill_metadata", &at::native::fused_dsa_cp_prefill_metadata_launcher);
 m.def("fused_metadata_kernel_general", &at::native::fused_metadata_kernel_general_launcher,
       "fused_metadata_kernel_general",
       py::arg("seq_lens"),
       py::arg("req_to_token"),
       py::arg("req_pool_indices"),
       py::arg("cache_seqlens_int32"),
       py::arg("cu_seqlens_k"),
       py::arg("page_table"),
       py::arg("swa_page_table") = torch::nullopt,
       py::arg("full_to_swa_mapping") = torch::nullopt,
       py::arg("B"),
       py::arg("max_seq_pages"),
       py::arg("page_size"),
       py::arg("seq_len_delta"),
       py::arg("use_swa"));
m.def("moe_fused_gate_sqrtsoftplus",&at::native::moe_fused_gate_sqrtsoftplus,"moe_fused_gate_sqrtsoftplus");       
  m.def("router_shared_gateup", &lightop::moe::router_shared_gateup,
        py::arg("x"), py::arg("xq"), py::arg("router"), py::arg("shared"), py::arg("partials"));
m.def("bf16_mega_gate_hcu", &at::native::bf16_mega_gate_hcu,
      py::arg("x"), py::arg("weight"), py::arg("num_topk"),
      py::arg("use_shared_as_routed"), py::arg("num_shared_experts"),
      py::arg("routed_scaling_factor"), py::arg("ep_rank"),
      py::arg("scoring_func") = "sqrtsoftplus", py::arg("mask") = py::none(),
      py::arg("bias") = py::none(), py::arg("image_bias") = py::none(),
      py::arg("image_token_mask") = py::none(), py::arg("fix_routing_mask") = py::none(),
      py::arg("to_physical_map") = py::none(), py::arg("logical_count") = py::none(),
      py::arg("unmapped_topk_idx") = py::none(), py::arg("force_random") = py::none(),
      py::arg("out") = py::none());
m.attr("bf16_mega_gate_hcu_api_version") = 4;
m.def("_bf16_mega_gate_hcu", &at::native::bf16_mega_gate_hcu_impl,
      "HCU BF16 fused router with per-stream counters and managed scratch",
      py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("topk") = 6,
      py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
      py::arg("apply_scale") = false, py::arg("out") = py::none(),
      py::arg("mask") = py::none(),
      py::arg("physical_map") = py::none(),
      py::arg("round_logits_to_bf16") = false);
m.def("moe_fused_gate_sqrtsoftplus_v41_hcu",&at::native::moe_fused_gate_sqrtsoftplus_v41_hcu,"moe_fused_gate_sqrtsoftplus_v41_hcu");
m.def("moe_fused_gate_sqrtsoftplus_v41_hcu_fused",
      &at::native::moe_fused_gate_sqrtsoftplus_v41_hcu_fused,
      "moe_fused_gate_sqrtsoftplus_v41_hcu_fused",
      py::arg("input"), py::arg("bias"), py::arg("topk"),
      py::arg("num_fused_shared_experts"), py::arg("renormalize"),
      py::arg("routed_scaling_factor"), py::arg("apply_routed_scaling_factor_on_output"),
      py::arg("num_token_non_padded") = torch::nullopt,
      py::arg("int32_ids") = false,
      py::arg("logical_to_physical_map") = torch::nullopt,
      py::arg("padding_id") = 0);
m.def("moe_fused_gate_sqrtsoftplus_v41_hcu_deepep",
      &at::native::moe_fused_gate_sqrtsoftplus_v41_hcu_deepep,
      py::arg("input"), py::arg("bias"), py::arg("topk"),
      py::arg("num_fused_shared_experts"), py::arg("renormalize"),
      py::arg("routed_scaling_factor"),
      py::arg("apply_routed_scaling_factor_on_output"),
      py::arg("num_token_non_padded") = py::none());
m.def("fused_clamp_smooth", &at::native::fused_clamp_smooth, "fused_clamp_smooth");
m.def("fused_deepep_prepare", &at::native::fused_deepep_prepare,
      "fused_deepep_prepare");
m.def("fuse_silu_and_mul_ep",&at::native::fuse_silu_and_mul_ep,"fuse_silu_and_mul_ep");
m.def(
     "topk_transform_512",
     &at::native::topk_transform_512,
     "DeepSeek V4 fused topk-512 and page-table transform",
     py::arg("scores"),
     py::arg("seq_lens"),
     py::arg("page_tables"),
     py::arg("out_page_indices"),
     py::arg("page_size"),
     py::arg("out_raw_indices") = py::none());       
m.def(
     "topk_transform_1024",
     &at::native::topk_transform_1024,
     "DeepSeek V4 fused topk-1024 and page-table transform",
     py::arg("scores"),
     py::arg("seq_lens"),
     py::arg("page_tables"),
     py::arg("out_page_indices"),
     py::arg("page_size"),
     py::arg("out_raw_indices") = py::none());
m.def("hcu_alloc_decode_kernel", &at::native::lightop_hcu_alloc_decode_kernel,
       "Paged KV allocation for one new token per request",
       py::arg("seq_lens_ptr"), py::arg("last_loc_ptr"),
       py::arg("free_page_ptr"), py::arg("out_indices"),
       py::arg("bs"), py::arg("page_size"));
m.def("hcu_alloc_extend_kernel", &at::native::lightop_hcu_alloc_extend_kernel,
       "Parallel paged KV alloc-extend kernel",
       py::arg("pre_lens_ptr"),
       py::arg("seq_lens_ptr"),
       py::arg("last_loc_ptr"),
       py::arg("free_page_ptr"),
       py::arg("out_indices"),
       py::arg("bs"),
       py::arg("page_size"));
m.def("mimo_v2_split_rope_vscale_kv_store", &at::native::mimo_v2_split_rope_vscale_kv_store, "mimo_v2_split_rope_vscale_kv_store");            
  m.def("ipc_all_gather_stage", &lightop::communication::ipc_all_gather_stage,
        py::arg("input"), py::arg("local_address"), py::arg("slot_words"), py::arg("block"));
  m.def("ipc_all_gather_pull", &lightop::communication::ipc_all_gather_pull,
        py::arg("peers"), py::arg("output"), py::arg("slot_words"), py::arg("words"),
        py::arg("block"), py::arg("local_rank"), py::arg("row_words"), py::arg("expand_bf16"));
  m.def("ipc_pull_rank_major", &lightop::communication::ipc_pull_rank_major,
        py::arg("output"), py::arg("input"), py::arg("local_slot_address"),
        py::arg("peers"), py::arg("signal_address"), py::arg("rank"),
        py::arg("slot_offset"), py::arg("blocks_per_peer") = 8);
  m.def("ipc_copy_local", &lightop::communication::ipc_copy_local,
        py::arg("local_address"), py::arg("output"));
  m.def("vocab_embedding_scatter", &lightop::communication::vocab_embedding_scatter,
        py::arg("ids"), py::arg("weight"), py::arg("peers"), py::arg("vocab_start"),
        py::arg("vocab_end"), py::arg("vocab_size"), py::arg("rank"), py::arg("waves"));
  m.def("moe_int8_dispatch_workspace_bytes",
        &lightop::communication::moe_int8_dispatch_workspace_bytes,
        py::arg("hidden_size") = 4096);
  m.def("moe_int8_dispatch", &lightop::communication::moe_int8_dispatch,
        py::arg("peers"), py::arg("address"), py::arg("rank"), py::arg("x"), py::arg("ids"),
        py::arg("y"), py::arg("scales"), py::arg("counts"), py::arg("src"), py::arg("ranges"),
        py::arg("weights"), py::arg("meta"), py::arg("meta_bytes"),
        py::arg("workspace_bytes"), py::arg("wave_prefix") = false);
  m.def("moe_int8_combine_compact", &lightop::communication::moe_int8_combine_compact,
        py::arg("peer_meta"), py::arg("peer_data"), py::arg("peer_epoch"), py::arg("meta"),
        py::arg("data"), py::arg("epoch"), py::arg("down"), py::arg("src"), py::arg("ranges"),
        py::arg("ids"), py::arg("weights"), py::arg("out"), py::arg("rank"), py::arg("capacity"),
        py::arg("meta_bytes"), py::arg("data_bytes"), py::arg("epoch_bytes"),
        py::arg("published") = false);
  m.def("moe_int8_combine_send", &lightop::communication::moe_int8_combine_send,
        py::arg("peers"), py::arg("inverse"), py::arg("weights"), py::arg("down"),
        py::arg("cap"), py::arg("hidden"), py::arg("rank"), py::arg("topk"),
        py::arg("groups_per_cta"), py::arg("waves"), py::arg("per_token") = false);
  m.def("moe_int8_combine_receive", &lightop::communication::moe_int8_combine_receive,
        py::arg("local_address"), py::arg("ids"), py::arg("output"), py::arg("shared_output"),
        py::arg("routed_scaling_factor"), py::arg("cap"), py::arg("experts_per_rank"),
        py::arg("topk"), py::arg("receive_block"), py::arg("per_token") = false);
  m.def("ipc_barrier", &lightop::communication::ipc_barrier,
        py::arg("peers"), py::arg("local_address"), py::arg("rank"));
#ifdef LIGHTOP_HAS_RCCL
  m.def("multinode_all_gather_unique_id", [] {
    return py::bytes(lightop::communication::multinode_all_gather_unique_id());
  });
  m.def("multinode_all_gather_init", &lightop::communication::multinode_all_gather_init,
        py::arg("encoded_id"), py::arg("node"), py::arg("device"), py::arg("nodes") = 2);
  m.def("multinode_all_gather_destroy", &lightop::communication::multinode_all_gather_destroy,
        py::arg("communicator"));
  m.def("multinode_all_gather", &lightop::communication::multinode_all_gather,
        py::arg("output"), py::arg("shard"), py::arg("peers"), py::arg("flags"),
        py::arg("communicator"), py::arg("staging_address"), py::arg("flag_address"),
        py::arg("slot_bytes"), py::arg("local_rank"), py::arg("interleave") = false,
        py::arg("nodes") = 2);
#endif
  m.def("interleave_rows_", &lightop::cp_output::interleave_rows_,
        py::arg("gathered"), py::arg("cp_size"), py::arg("cycle_leaders"));
  m.def("make_interleave_plan_", &lightop::cp_output::make_interleave_plan_,
        py::arg("cycle_leaders"), py::arg("rows"), py::arg("cp_size"));
  m.def("minimax_qk_norm_rope", &at::native::minimax_qk_norm_rope);
  m.def("minimax_qk_norm_rope_fp8_cache", &at::native::minimax_qk_norm_rope_fp8_cache,
        py::arg("qkv"), py::arg("weights"), py::arg("positions"), py::arg("cos_sin_cache"),
        py::arg("eps"), py::arg("locations"), py::arg("main_mapping"),
        py::arg("key_cache"), py::arg("value_cache"), py::arg("index_cache"),
        py::arg("heads_per_block") = 16);
  m.def("minimax_cp_fp8_pack", &at::native::minimax_cp_fp8_pack);
  m.def("minimax_cp_cache_scatter", &at::native::minimax_cp_cache_scatter);
  bind_prefill_sparse_fusion(m);
  m.def("kda_causal_conv1d_varlen_fwd", &lightop::kda::kda_causal_conv1d_varlen_fwd,
        py::arg("x"), py::arg("weight"), py::arg("bias") = py::none(),
        py::arg("conv_state") = py::none(), py::arg("cu_seqlens"),
        py::arg("cache_indices") = py::none(), py::arg("has_initial_state") = py::none(),
        py::arg("max_seq_len") = 0, py::arg("silu") = true,
        py::arg("split_qkv") = false, py::arg("update_conv_state") = true,
        py::arg("skip_zero_slot") = true,
        py::arg("track_conv_indices") = py::none(),
        py::arg("track_conv_slots") = py::none());
  m.def("kda_prefill_workspace_bytes_fwd", &lightop::kda::kda_prefill_workspace_bytes_fwd,
        py::arg("total_tokens"), py::arg("num_seqs"), py::arg("heads"),
        py::arg("mode") = 0, py::arg("cp_seg_chunks") = 0);
  m.def("kda_prefill_build_plan_fwd", &lightop::kda::kda_prefill_build_plan_fwd,
        py::arg("cu_seqlens_cpu"), py::arg("state_ids_cpu") = py::none(),
        py::arg("total_tokens"), py::arg("heads"), py::arg("workspace") = py::none(),
        py::arg("mode") = 0, py::arg("num_cus") = 0, py::arg("cp_seg_chunks") = 0);
  m.def("kda_prefill_fwd", &lightop::kda::kda_prefill_fwd,
        py::arg("q") = py::none(), py::arg("k") = py::none(), py::arg("v") = py::none(),
        py::arg("mixed_qkv") = py::none(), py::arg("conv_weights") = py::none(),
        py::arg("conv_bias") = py::none(), py::arg("conv_state") = py::none(),
        py::arg("has_initial_conv_state") = py::none(),
        py::arg("a"), py::arg("b"), py::arg("A_log"), py::arg("dt_bias"),
        py::arg("initial_state") = py::none(), py::arg("final_state") = py::none(),
        py::arg("track_state") = py::none(), py::arg("cu_seqlens") = py::none(),
        py::arg("state_ids") = py::none(), py::arg("out") = py::none(),
        py::arg("workspace") = py::none(), py::arg("q_scale") = 0.0,
        py::arg("lower_bound") = -5.0, py::arg("beta_scale") = 1.0,
        py::arg("safe_gate") = true, py::arg("beta_sigmoid") = true,
        py::arg("silu_conv") = true, py::arg("update_conv_state") = true,
        py::arg("skip_zero_slot") = true, py::arg("mode") = 0,
        py::arg("num_cus") = 0, py::arg("cp_seg_chunks") = 0,
        py::arg("track_chunk_to_slot") = py::none(),
        py::arg("cu_seqlens_cpu") = py::none(),
        py::arg("state_ids_cpu") = py::none(),
        py::arg("plan_summary") = py::none());
  m.def("kda_decode_verify_fwd", &lightop::kda::kda_decode_verify_fwd,
        py::arg("q") = py::none(), py::arg("k") = py::none(), py::arg("v") = py::none(),
        py::arg("mixed_qkv") = py::none(), py::arg("conv_weights") = py::none(),
        py::arg("conv_bias") = py::none(), py::arg("conv_state") = py::none(),
        py::arg("conv_scratch") = py::none(), py::arg("scratch_ids") = py::none(),
        py::arg("a"), py::arg("b"), py::arg("A_log"), py::arg("dt_bias"),
        py::arg("state"), py::arg("cache_indices"),
        py::arg("cursor") = py::none(), py::arg("update") = py::none(),
        py::arg("rawk") = py::none(), py::arg("decay") = py::none(),
        py::arg("inv_norm") = py::none(), py::arg("out") = py::none(),
        py::arg("batch_size"), py::arg("steps"), py::arg("banks") = 0,
        py::arg("layer") = 0, py::arg("window") = 0,
        py::arg("q_scale") = 0.0, py::arg("lower_bound") = -5.0,
        py::arg("beta_scale") = 1.0, py::arg("safe_gate") = true,
        py::arg("silu_conv") = true, py::arg("update_conv_state") = true,
        py::arg("skip_zero_slot") = true, py::arg("is_decode") = false,
        py::arg("forced_bv") = 0, py::arg("num_cus") = 0,
        py::arg("track_dst_slots") = py::none(),
        py::arg("flush_threshold") = 1,
        py::arg("compact_conv_scratch") = false,
        py::arg("use_wy_mmac") = false);
  m.def("kda_rms_norm_gated_fwd", &lightop::kda::kda_rms_norm_gated_fwd,
        py::arg("x"), py::arg("gate"), py::arg("weight"),
        py::arg("out") = py::none(), py::arg("out_scale") = py::none(),
        py::arg("eps") = 1e-6, py::arg("scale_floor") = 1e-6,
        py::arg("quant_int8") = false, py::arg("use_silu") = false,
        py::arg("round_away") = false);
  m.def("kda_rms_norm_gated_mxfp8_fwd", &lightop::kda::kda_rms_norm_gated_mxfp8_fwd,
        py::arg("x"), py::arg("gate"), py::arg("weight"),
        py::arg("out") = py::none(), py::arg("out_scale") = py::none(),
        py::arg("eps") = 1e-6, py::arg("use_silu") = false,
        py::arg("scale_k_major") = false);


}

#endif  // focused extension or complete lightop.op
#endif  // focused mHC/CP extension or existing exports
