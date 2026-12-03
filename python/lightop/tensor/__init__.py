# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""General tensor transformation and reduction APIs."""

from ..batch_linear_assignment import batch_linear_assignment
from ..ds_cat import ds_cat
from ..fill_zeros import fill_zeros
from ..reduce import mean, sum
from .row_read import embedding, gather_rows, index_select
from .index_add import index_add_
from .extrema import reduce_max, reduce_min
from .indexing import scatter_rows
from .elementwise import log
from .. import op as lightop_native

_LAZY_OP_ALIASES = ("reshape_to_float",)


def __getattr__(name):
    if name in _LAZY_OP_ALIASES:
        return getattr(lightop_native, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "batch_linear_assignment",
    "ds_cat",
    "fill_zeros",
    "log",
    "reduce_max",
    "reduce_min",
    "index_add_",
    "embedding",
    "gather_rows",
    "index_select",
    "mean",
    "reshape_to_float",
    "scatter_rows",
    "sum",
]
