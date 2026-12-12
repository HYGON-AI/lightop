# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU collectives and communication kernels for model inference."""

from .ipc_peer_buffer import IpcPeerBuffer

# Existing SGLang deployments import these names from lightop.communication.
PrefillPeerBuffer = IpcPeerBuffer

__all__ = [
    "IpcPeerBuffer",
    "PrefillPeerBuffer",
]
