# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU collectives and communication kernels for model inference."""

from .ipc_peer_buffer import IpcPeerBuffer
from .moe_int8_combine import MoeInt8Combine
from .multinode_all_gather import MultinodeAllGather, TwoNodePrefillGather
from .vocab_embedding_exchange import VocabEmbeddingExchange

# Existing SGLang deployments import these names from lightop.communication.
PrefillPeerBuffer = IpcPeerBuffer
Int8RankPartials = MoeInt8Combine
MultinodePrefillGather = MultinodeAllGather
PrefillVocabExchange = VocabEmbeddingExchange

__all__ = [
    "Int8RankPartials",
    "IpcPeerBuffer",
    "MoeInt8Combine",
    "MultinodeAllGather",
    "MultinodePrefillGather",
    "PrefillPeerBuffer",
    "PrefillVocabExchange",
    "TwoNodePrefillGather",
    "VocabEmbeddingExchange",
]
