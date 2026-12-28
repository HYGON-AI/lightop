# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU collectives and communication kernels for model inference."""

from .ipc_peer_buffer import IpcPeerBuffer, ipc_pull_rank_major
from .moe_int8_combine import MoeInt8Combine
from .moe_int8_exchange import MoeInt8Exchange
from .multinode_all_gather import MultinodeAllGather, TwoNodeAllGather
from .vocab_embedding_exchange import VocabEmbeddingExchange

__all__ = [
    "IpcPeerBuffer",
    "ipc_pull_rank_major",
    "MoeInt8Combine",
    "MoeInt8Exchange",
    "MultinodeAllGather",
    "VocabEmbeddingExchange",
]

# Preserve explicit imports used by earlier SGLang deployments.
PrefillPeerBuffer = IpcPeerBuffer
Int8RankPartials = MoeInt8Combine
MultinodePrefillGather = MultinodeAllGather
PrefillVocabExchange = VocabEmbeddingExchange
TwoNodePrefillGather = TwoNodeAllGather
