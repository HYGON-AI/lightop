// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <optional>
#include <tuple>
#include <vector>

namespace lightop::cp_output {
void interleave_rows_(at::Tensor, int64_t, const at::Tensor&);
void make_interleave_plan_(at::Tensor, int64_t, int64_t);
}  // namespace lightop::cp_output

namespace at {
namespace native {

Tensor sum_opt(const Tensor& x, int dim);
Tensor mean_opt(const Tensor& x, int dim);
Tensor tensor_embedding(Tensor& dst, const Tensor& index, const Tensor& weight);
Tensor tensor_gather_rows_out(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_index_select(const Tensor& input, int64_t dim, const Tensor& index,
                           const std::optional<Tensor>& out, bool assume_valid);
bool try_index_add_unique_gfx936(Tensor& dst, const Tensor& index, const Tensor& src);
std::tuple<Tensor, Tensor> try_reduce_minmax_gfx936(const Tensor& input, bool max,
    const std::optional<Tensor>& values_out, const std::optional<Tensor>& indices_out);
Tensor tensor_scatter_rows(Tensor& dst, const Tensor& index, const Tensor& src);
Tensor tensor_log(const Tensor& input, const std::optional<Tensor>& out);
Tensor ds_concat(torch::Tensor input_A, torch::Tensor input_B,
                 torch::Tensor output, int32_t mode);
std::vector<torch::Tensor> batch_linear_assignment(torch::Tensor cost);
void fill_zeros(Tensor& out, int bs, int hidden_size);
torch::Tensor reshape_to_float(torch::Tensor input, int64_t vocab_size);
torch::Tensor add_int8(const torch::Tensor& a, const torch::Tensor& b,
                       bool saturate = true);
torch::Tensor sub_int8(const torch::Tensor& a, const torch::Tensor& b,
                       bool saturate = true);
std::tuple<torch::Tensor, torch::Tensor> pack_padded_sequence_custom(
    const torch::Tensor& input,
    const torch::Tensor& lengths,
    bool batch_first);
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

}  // namespace native
}  // namespace at

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sum_opt", &at::native::sum_opt, "sum_opt");
  m.def("mean_opt", &at::native::mean_opt, "mean_opt");
  m.def("tensor_embedding", &at::native::tensor_embedding, "Look up preallocated embedding rows");
  m.def("tensor_gather_rows_out", &at::native::tensor_gather_rows_out, "Gather into preallocated rows");
  m.def("tensor_index_select", &at::native::tensor_index_select, "Index select with a gfx936 row path");
  m.def("try_index_add_unique_gfx936", &at::native::try_index_add_unique_gfx936, "Try in-place unique row addition");
  m.def("try_reduce_minmax_gfx936", &at::native::try_reduce_minmax_gfx936, "Try native row extrema on gfx936");
  m.def("tensor_scatter_rows", &at::native::tensor_scatter_rows, "Scatter complete tensor rows in place");
  m.def("tensor_log", &at::native::tensor_log, "Natural logarithm with a BF16 path on gfx936");
  m.def("ds_concat", &at::native::ds_concat, "ds_concat");
  m.def("batch_linear_assignment", &at::native::batch_linear_assignment,
        "batch_linear_assignment");
  m.def("fill_zeros", &at::native::fill_zeros, "fill_zeros");
  m.def("reshape_to_float", &at::native::reshape_to_float, "reshape_to_float");
  m.def("add_int8", &at::native::add_int8, "add_int8",
        py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("sub_int8", &at::native::sub_int8, "sub_int8",
        py::arg("a"), py::arg("b"), py::arg("saturate") = true);
  m.def("pack_padded_sequence_custom", &at::native::pack_padded_sequence_custom,
        "pack_padded_sequence_custom");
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
