# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from .. import op


def gated_residual(x, kv, qw, kw, gw):
    return op.engram_gated_residual(x, kv, qw, kw, gw)


def columns_supported(ids, total):
    return not bool(op.engram_check_columns(ids, total).any())


def gather_owned_columns(ids, received, total):
    return op.engram_unpack_columns(ids, received, total)
