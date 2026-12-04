// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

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
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // All native operators have been migrated to lightop._ext.module_* extensions.
  // lightop._C is retained as a minimal compatibility shell and fallback entry point.
  (void)m;
}

#endif  // focused extension or complete lightop.op
#endif  // focused mHC/CP extension or existing exports
