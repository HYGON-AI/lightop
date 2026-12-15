# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
#from lightop import op
from . import op

def mean(x, dim=-1):
    assert dim < x.dim() and dim >=-1
    x = x.contiguous()
    if dim == -1 :
        dim = x.dim()-1
    if x.size()[-1]%8 == 0:
      return op.mean_opt(x,dim)
    else :
      return torch.mean(x,dim)

def sum(x, dim=-1,keepdim=False):
    assert dim < x.dim() and dim >=-1
    x = x.contiguous()
    if dim == -1 :
        dim = x.dim()-1
    if x.size()[-1]%8 == 0:
      ret = op.sum_opt(x,dim)
      if(keepdim==True and x.dim()>ret.dim()):
         ret=ret.unsqueeze(dim)
      return ret
    else :
      return torch.sum(x,dim)

def _topk_legacy_index_dtype(x, k, dim):
    """Return the indices dtype the pre-fast-path dispatch would have used.

    ``op.topk_opt`` returns int32; ``torch.topk`` returns int64.  The fast path
    must not silently change the public ``lightop.topk`` output contract for
    inputs that used to take the int32 branch.
    """
    if k <= 100 and x.size(dim) <= 32768 and x.is_cuda:
        return torch.int32
    return torch.int64


def topk(x, k, dim=-1, largest=True, sorted=True, *, out=None):
    """Select top-k values and indices, optionally into caller-provided tensors.

    ``out`` is a pair of tensors with the input value dtype and int64 indices.
    On gfx936, aligned contiguous FP32, FP16, or BF16 inputs can use the
    native out path for widths 256, 512, 1024, and 2048 when selecting the
    largest 16 values over the last dimension with ``sorted=False``.
    Provide contiguous outputs on the input device with last dimension
    size 16. Other out calls use :func:`torch.topk`. Omitting ``out``
    preserves the original behavior.
    """
    if out is not None:
        values, indices = out
        if k == 16 and largest and not sorted and dim in (-1, x.ndim - 1):
            try_native = getattr(op, "try_topk_k16_out", None)
            if try_native is not None and try_native(x, values, indices):
                return values, indices
        return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted, out=out)

    assert dim < x.dim() and dim >=-1
    x = x.contiguous()
    if dim == -1 :
        dim = x.dim()-1
    # Let torch.topk raise the canonical error instead of launching a kernel
    # that cannot fill k slots (which would return the -1 empty-slot sentinel).
    if k < 0 or k > x.size(dim):
        return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
    # Keep the NaN-aware kernel within the legacy GPU path's size range.
    # Above that range torch.topk is faster for k=8 and already returns int64.
    use_power2 = k in (2, 4) or (k == 8 and x.size(dim) <= 32768)
    if (
        use_power2
        and largest
        and (not sorted)
        and x.is_cuda
        and dim == x.dim() - 1
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        value = torch.empty(*x.shape[:-1], k, device=x.device, dtype=x.dtype)
        indice = torch.empty(
            *x.shape[:-1], k, device=x.device, dtype=_topk_legacy_index_dtype(x, k, dim)
        )
        op.topk_power2_opt(value, indice, x, k)
        return value, indice
    if k <= 100 and x.size()[dim]<=32768 and largest and x.is_cuda:
      return op.topk_opt(x,k,dim,sorted)
    else :
      return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
