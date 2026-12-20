# SPDX-License-Identifier: Apache-2.0
"""Compile the gate operator without writing recurrent state."""

from ..attention.kda_conv_fg import (
    _module,
    kda_conv_fg_,
    supports_kda_conv_fg,
)


def prepare():
    _module()
    return supports_kda_conv_fg, kda_conv_fg_
