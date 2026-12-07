# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Measured overrides and generic grouped INT8 schedules for gfx936/80CU.

Keys are (query rows per request, requests per rank). Missing measurements
use an occupancy-based launch heuristic without changing request boundaries.
"""

import functools
from typing import NamedTuple, Optional


class GroupedInt8Schedule(NamedTuple):
    waves: int
    tiles: int
    persistent_ctas: int


GROUPED_INT8_PAGED_MQA_GFX936 = {
    (5, 2): GroupedInt8Schedule(4, 1, 160),
    (5, 3): GroupedInt8Schedule(4, 2, 107),
    (5, 4): GroupedInt8Schedule(4, 1, 80),
    (5, 5): GroupedInt8Schedule(4, 2, 64),
    (5, 6): GroupedInt8Schedule(4, 1, 64),
    (5, 7): GroupedInt8Schedule(2, 2, 128),
    (5, 8): GroupedInt8Schedule(4, 2, 40),
    (5, 9): GroupedInt8Schedule(2, 2, 128),
    (5, 10): GroupedInt8Schedule(4, 2, 32),
}

# Bound per-thread query state for wider verify groups. The HIP launcher uses
# exact specializations up to this size and splits longer requests internally.
GROUPED_INT8_MAX_ROWS_PER_GROUP = 6


@functools.lru_cache(maxsize=256)
def select_grouped_int8_paged_mqa_schedule(
        rows_per_request: int,
        requests_per_rank: int,
        cu_count: int = 80) -> Optional[GroupedInt8Schedule]:
    if rows_per_request <= 1 or requests_per_rank <= 0:
        return None
    groups_per_request = (
        rows_per_request + GROUPED_INT8_MAX_ROWS_PER_GROUP - 1
    ) // GROUPED_INT8_MAX_ROWS_PER_GROUP
    groups = requests_per_rank * groups_per_request
    # The launcher uses grid.y for independent request groups.
    if groups > 65535:
        return None
    measured = GROUPED_INT8_PAGED_MQA_GFX936.get(
        (rows_per_request, requests_per_rank))
    if measured is not None:
        return measured
    # Four CTAs per CU is a launch heuristic, not a benchmark result. The HIP
    # launcher caps the x dimension by the number of actual context chunks.
    persistent_ctas = min(1024, max(1, (4 * cu_count + groups - 1) // groups))
    return GroupedInt8Schedule(4, 1, persistent_ctas)
