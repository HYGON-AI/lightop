# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import warnings
from enum import IntEnum
from typing import Optional, List

import torch
import torch.nn.functional as F
from ..layers.gemm.int8_utils import matmul_int8
from lightop import envs as lsenvs
# from vllm.utils.torch_utils import direct_register_custom_op
from ..vllm_compat.direct_register_custom_op import direct_register_custom_op

from torch.library import Library
lmslim_lib = Library("lmslim", "FRAGMENT")
from .utils.awq_gemm_get_best_template import AWQ_W4A16_config_cuda
use_lightop = lsenvs.LMSLIM_USE_LIGHTOP
device_name = lsenvs.LMSLIM_GPU_NAME

if use_lightop:
    from ...gemmopt import gemm_w8a8_smooth

# from lightop import op as lightop_op
from ...op import rms_norm_dynamic_per_token_quant
from ... import op as lightop_native
from ...fuse_silu_mul_quant import fuse_silu_mul_quant


def awq_gemm(input: torch.Tensor, weight: torch.Tensor,
             zeros_and_scale:torch.Tensor,
             m:int,n:int,k:int,
             group_size:int,padding_group:int,splikspace:torch.Tensor,
            splikspacesize:int, config=None) -> torch.Tensor:

    input_tersor = input
    #初始化padding_spacesize
    padding_spacesize = 0
    pad_k = k
    #判断是否有pad
    if padding_group > 0:
        pad = group_size * padding_group
        pad_k += pad

    if m <= 512:
        if not config:
            cur_config = AWQ_W4A16_config_cuda(m, n, k, group_size)
        else:
            cur_config = config


        if padding_group > 0:
            padding_spacesize = m * pad_k * 2

            #最多给1/2用于加pad
            if splikspacesize > 2 * padding_spacesize:
                input_padded = splikspace[-m * pad_k:]
                lightop_native._lmslimquant_awq_input_padding(input,m,k,pad_k,input_padded,padding_spacesize)
                input_padded = input_padded.view(m,pad_k)
            else:
                padding_spacesize = 0
                input_padded = torch.cat(
                    (input, torch.zeros((m, pad), dtype=input.dtype, device=input.device)),
                    dim=1).contiguous()
            input_tersor = input_padded

        output = lightop_native._lmslimquant_gemm_w4a16_v2(input_tersor,
                        weight,
                        zeros_and_scale,
                        #output,
                        m,
                        n,
                        k,
                        pad_k,          #StrideA
                        pad_k,          #StrideB
                        pad_k,          #StrideB_padded
                        n,              #StrideC
                        group_size,
                        splikspace,
                        int(splikspacesize-padding_spacesize),
                        cur_config
                        )

    else:
        if n >= 38400:
            chunk_size = 512
            outputs = []
            for i in range(0, m, chunk_size):
                chunk_m = min(chunk_size, m - i)
                input_chunk = input_tersor[i:i+chunk_m]
                # 递归调用 awq_gemm，每个块的 m <= 512，会走第一个分支
                output_chunk = awq_gemm(input_chunk, weight, zeros_and_scale,
                                       chunk_m, n, k, group_size, padding_group,
                                       splikspace, splikspacesize, config)
                outputs.append(output_chunk)
            output = torch.cat(outputs, dim=0)

        else:
            dequant_weight_size = n * k * 2

            if dequant_weight_size > splikspacesize-padding_spacesize:
                dqweight = torch.empty((n, k), dtype=torch.float16).cuda()
            else:
                dqweight = splikspace[:n * k]
            lightop_native._lmslimquant_awq_dequant_colmajor(dqweight,
                                            weight,
                                            zeros_and_scale,
                                            k,
                                            pad_k, #StrideB_padded
                                            n,
                                            group_size,
                                            dequant_weight_size)
            output = F.linear(input_tersor,dqweight.view(n,k))
            if dequant_weight_size <= splikspacesize-padding_spacesize:
                dqweight.zero_()

    if padding_group > 0 and padding_spacesize != 0:
        input_padded.zero_()

    return output


def gptq_gemm(a: torch.Tensor, b_q_weight: torch.Tensor,
              b_gptq_qzeros: torch.Tensor, b_gptq_scales: torch.Tensor,
              b_g_idx: torch.Tensor, use_exllama: bool,
              bit: int) -> torch.Tensor:
    return torch.ops.lmslim.gptq_gemm1(a,b_q_weight,b_gptq_qzeros,b_gptq_scales,b_g_idx,use_exllama,bit)

def gptq_gemm1(a: torch.Tensor, b_q_weight: torch.Tensor,
              b_gptq_qzeros: torch.Tensor, b_gptq_scales: torch.Tensor,
              b_g_idx: torch.Tensor, use_exllama: bool,
              bit: int) -> torch.Tensor:
    return lightop_native._lmslimquant_gptq_gemm(a, b_q_weight, b_gptq_qzeros, b_gptq_scales,
                                  b_g_idx, use_exllama, bit)

def gptq_gemm1_fake(a: torch.Tensor, b_q_weight: torch.Tensor,
              b_gptq_qzeros: torch.Tensor, b_gptq_scales: torch.Tensor,
              b_g_idx: torch.Tensor, use_exllama: bool,
              bit: int) -> torch.Tensor:
    M = a.size(0)
    N =b_q_weight.size(1)
    return torch.empty((M, N), dtype=a.dtype, device=a.device)

direct_register_custom_op(
    op_name="gptq_gemm1",
    op_func=gptq_gemm1,
    mutates_args=[],
    target_lib=lmslim_lib,
    fake_impl=gptq_gemm1_fake,
)

def gptq_shuffle(q_weight: torch.Tensor, q_perm: torch.Tensor,
                 bit: int) -> None:
    lightop_native._lmslimquant_gptq_shuffle(q_weight, q_perm, bit)

def convert_s4(qw: torch.Tensor, qz: torch.Tensor, s: torch.Tensor,
               group_size: int):
    assert qw.is_contiguous()
    assert qz.is_contiguous()
    assert s.is_contiguous()
    _qw = torch.zeros_like(qw)
    _sz = torch.zeros_like(s, dtype=torch.int32)  # half2
    _ws = torch.zeros_like(s)
    lightop_native._lmslimquant_convert_s4_k_m8(_qw, _sz, _ws, qw, s, qz,
                        qw.size(-1) * 8, qw.size(0), group_size)
    return _qw, _sz

def sz_permute(sz:torch.Tensor):
    dim0=sz.shape[0]
    n=sz.shape[1]
    _sz=torch.zeros_like(sz)
    lightop_native._lmslimquant_permute_trans(_sz,sz,dim0,n)
    _sz=_sz.reshape(n,-1)
    return _sz

def awq_dequant_colmajor(qweight:torch.Tensor,
                        zeros_and_scale:torch.Tensor,
                        k:int,
                        k_pad:int,
                        n:int,
                        group_size:int,
                        splikspace:torch.Tensor,
                        splikspacesize:int
                        )->torch.Tensor:
    # dqweight= torch.empty((n,k),dtype=torch.float16).cuda()
    lightop_native._lmslimquant_awq_dequant_colmajor(splikspace,
                                         qweight,
                                         zeros_and_scale,
                                         k,
                                         k_pad,
                                         n,
                                         group_size,
                                         int(splikspacesize))
    return splikspace[:n*k].view(n,k)

def dequant_w4_gemm_colmajor(qweight:torch.Tensor,
                                zeros_and_scale:torch.Tensor,
                                k:int,
                                n:int,
                                group_size:int
                             )->torch.Tensor:
    dqweight= torch.zeros((n,k),dtype=torch.float16).cuda()
    lightop_native._lmslimquant_dequant_w4_gemm_colmajor(dqweight,
                                         qweight,
                                         zeros_and_scale,
                                         k,
                                         n,
                                         group_size)
    return dqweight

def GetAWQShareWorkspaceSize()->int:
    return 2<<27

def GetAWQShareWorkspace()->torch.Tensor:
    WorkspaceSize=GetAWQShareWorkspaceSize()
    return torch.zeros(WorkspaceSize // 2 + 1, dtype=torch.float16).cuda()

def rocblas_sgemm_fp16_tn(a: torch.Tensor,
                    b: torch.Tensor,
                    out_dtype: torch.dtype,
                    bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    gemmoutput=lightop_native._lmslimquant_rocblas_gemm_fp16(a,b,True)
    output=gemmoutput.to(out_dtype)
    if bias is not None:
        output = output + bias.to(out_dtype)
    return output

def rocblas_sgemm_fp16_nn(a: torch.Tensor,
                    b: torch.Tensor,
                    out_dtype: torch.dtype,
                    bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    gemmoutput=lightop_native._lmslimquant_rocblas_gemm_fp16(a,b,False)
    output=gemmoutput.to(out_dtype)
    if bias is not None:
        output = output + bias.to(out_dtype)
    return output

def rocblas_sgemm_int8_tn(a: torch.Tensor,
                    b: torch.Tensor,
                    out_dtype: torch.dtype,
                    bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    gemmoutput=lightop_native._lmslimquant_rocblas_gemm_int8(a,b,True)
    output=gemmoutput.to(out_dtype)
    if bias is not None:
        output = output + bias
    return output

def rocblas_sgemm_int8_nn(a: torch.Tensor,
                    b: torch.Tensor,
                    out_dtype: torch.dtype,
                    bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    gemmoutput=lightop_native._lmslimquant_rocblas_gemm_int8(a,b,False)
    output=gemmoutput.to(out_dtype)
    if bias is not None:
        output = output + bias
    return output




def _rocblas_scaled_mm_tn(a: torch.Tensor,   #input
                            b: torch.Tensor,  #weight
                            scale_a: torch.Tensor,
                            scale_b: torch.Tensor,
                            out_dtype: torch.dtype,
                            bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    #scale_a.shape=[m,1]
    #scale_a.shape=[n,1]
    #a.shape=[m,k]
    #b.shape=[k,n]
    scales= scale_a * scale_b.T
    try:
        # The public scaled-mm contract supplies b as [K, N].  LMSlim's TN
        # rocBLAS branch interprets the same storage as transposed and produces
        # incorrect results for that shape, while the NN branch computes A @ B.
        gemmoutput = lightop_native._lmslimquant_rocblas_gemm_int8(a, b, False)
    except (AttributeError, RuntimeError):
        try:
            gemmoutput = torch._int_mm(a, b)
        except RuntimeError:
            gemmoutput = torch.matmul(a.to(torch.float32), b.to(torch.float32))
    output=(scales*gemmoutput.to(dtype=torch.float32)).to(out_dtype)

    if bias is not None:
        output = output + bias

    return output


def _rocblas_scaled_mm_nn(a: torch.Tensor,   #input
                            b: torch.Tensor,  #weight
                            scale_a: torch.Tensor,
                            scale_b: torch.Tensor,
                            out_dtype: torch.dtype,
                            bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    #scale_a.shape=[m,1]
    #scale_a.shape=[n,1]
    #a.shape=[m,k]
    #b.shape=[k,n]
    scales= scale_a * scale_b.T
    try:
        gemmoutput = lightop_native._lmslimquant_rocblas_gemm_int8(a, b, False)
    except (AttributeError, RuntimeError):
        try:
            gemmoutput = torch._int_mm(a, b)
        except RuntimeError:
            gemmoutput = torch.matmul(a.to(torch.float32), b.to(torch.float32))
    output=(scales*gemmoutput.to(dtype=torch.float32)).to(out_dtype)

    if bias is not None:
        output = output + bias

    return output

def rocblas_scaled_mm_tn_fake(a: torch.Tensor,
                         b: torch.Tensor,
                         scale_a: torch.Tensor,
                         scale_b: torch.Tensor,
                         out_dtype: torch.dtype,
                         bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    M = a.size(0)
    N = b.size(1)
    return torch.empty((M, N), dtype=out_dtype, device=a.device)

direct_register_custom_op(
    op_name="_rocblas_scaled_mm_tn",
    op_func=_rocblas_scaled_mm_tn,
    mutates_args=[],
    target_lib=lmslim_lib,
    fake_impl=rocblas_scaled_mm_tn_fake,
)

def rocblas_scaled_mm_nn_fake(a: torch.Tensor,   #input
                         b: torch.Tensor,  #weight
                         scale_a: torch.Tensor,
                         scale_b: torch.Tensor,
                         out_dtype: torch.dtype,
                         bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    M = a.size(0)
    N = b.size(1)
    return torch.empty((M, N), dtype=out_dtype, device=a.device)

direct_register_custom_op(
    op_name="_rocblas_scaled_mm_nn",
    op_func=_rocblas_scaled_mm_nn,
    mutates_args=[],
    target_lib=lmslim_lib,
    fake_impl=rocblas_scaled_mm_nn_fake,
)

if use_lightop:
    def lightop_channel_int8_mm(a: torch.Tensor,
                            b: torch.Tensor,
                            scale_a: torch.Tensor,
                            scale_b: torch.Tensor,
                            out_dtype: torch.dtype,
                            bias: Optional[torch.Tensor] = None) -> tuple[bool, torch.Tensor]:
            return gemm_w8a8_smooth(a, b,scale_a,scale_b,bias,out_dtype)

    def lightop_channel_int8_mm_fake(a: torch.Tensor,
                                 b: torch.Tensor,
                                 scale_a: torch.Tensor,
                                 scale_b: torch.Tensor,
                                 out_dtype: torch.dtype,
                                 bias: Optional[torch.Tensor] = None) -> tuple[bool, torch.Tensor]:
        M = a.size(0)
        N = b.size(1)
        return True, torch.empty((M, N), dtype=out_dtype, device=a.device)


    direct_register_custom_op(
        op_name="lightop_channel_int8_mm",
        op_func=lightop_channel_int8_mm,
        mutates_args=[],
        target_lib=lmslim_lib,
        fake_impl=lightop_channel_int8_mm_fake,
    )


def rocblas_scaled_mm_tn(a: torch.Tensor,   #input
                         b: torch.Tensor,  #weight
                         scale_a: torch.Tensor,
                         scale_b: torch.Tensor,
                         out_dtype: torch.dtype,
                         bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    return torch.ops.lmslim._rocblas_scaled_mm_tn(a,b,scale_a,scale_b,out_dtype,bias)

def rocblas_scaled_mm_nn(a: torch.Tensor,   #input
                         b: torch.Tensor,  #weight
                         scale_a: torch.Tensor,
                         scale_b: torch.Tensor,
                         out_dtype: torch.dtype,
                         bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    return torch.ops.lmslim._rocblas_scaled_mm_nn(a,b,scale_a,scale_b,out_dtype,bias)

def triton_scaled_mm(a: torch.Tensor,   #input
                            b: torch.Tensor,  #weight
                            scale_a: torch.Tensor,
                            scale_b: torch.Tensor,
                            out_dtype: torch.dtype,
                            bias: Optional[torch.Tensor] = None,
                            best_config:Optional[list] = None) -> torch.Tensor:
    output=None #初始输出
    status=False #初始状态
    if use_lightop and hasattr(torch.ops.lmslim, "lightop_channel_int8_mm"):
        status, output = torch.ops.lmslim.lightop_channel_int8_mm(a, b, scale_a, scale_b, out_dtype, bias)
    if not use_lightop or status==False:
        output = matmul_int8(a, scale_a, b, scale_b, out_dtype, best_config)
        if bias is not None:
            output += bias
    return output


@torch.library.custom_op("lightop::hipblaslt_gemm_per_token_per_tensor", mutates_args=())
def _hipblaslt_gemm_per_token_per_tensor(
    a: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return lightop_native._lmslimquant_hipblaslt_gemm_per_token_per_tensor(
        a, weight, activation_scale, weight_scale, bias
    )


@_hipblaslt_gemm_per_token_per_tensor.register_fake
def _hipblaslt_gemm_per_token_per_tensor_fake(a, weight, activation_scale, weight_scale, bias=None):
    return a.new_empty((a.shape[0], weight.shape[1]), dtype=torch.bfloat16)


def hipblaslt_gemm_per_token_per_tensor(
    a: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """gfx938 E4M3 GEMM with per-token A/scalar W scales and a fused BF16 epilogue.

    A is contiguous [M,K], W is column-major [K,N], scales are FP32 [M,1]
    and scalar/[1], and optional BF16 bias is [N]. K/N must be divisible by 16.
    Warm up each shape and bias mode before graph capture. The backend caches
    at most 16 plans per host thread and permits up to 32 MiB workspace per call.
    """
    if out_dtype != torch.bfloat16:
        raise ValueError("hipblaslt_gemm_per_token_per_tensor currently supports BF16 output")
    return _hipblaslt_gemm_per_token_per_tensor(a, weight, activation_scale, weight_scale, bias)


def _hipblaslt_unavailable_error():
    # Older extensions can return unwritten tensors without raising. Check the
    # native contract before launching, without breaking unrelated ops at import.
    error = getattr(lightop_native, "HipBlasLtUnavailableError", None)
    if error is None:
        raise RuntimeError("Incompatible LightOp extension: rebuild Python and hipBLASLt ops together")
    return error


def _warn_hipblaslt_fallback(path, target, m, n, k, exc):
    warnings.warn(
        f"hipBLASLt {path} unavailable (m={m}, n={n}, k={k}): {exc}; falling back to {target}",
        RuntimeWarning, stacklevel=3,
    )


def _channelwise_gemm_torch(a, b, scale_a, scale_b, out_dtype, bias):
    res = torch.matmul(a.float() * scale_a, (b.float() * scale_b).transpose(-1, -2))
    if bias is not None:
        res = res + bias.float().unsqueeze(-2)
    return res.to(out_dtype)


# These host scalars are read-only inputs to hipBLASLt. Keep them private to
# the real custom-op wrappers, outside the traced graph and the per-call path.
_W8A8_INT_SCALARS = (torch.tensor(1, dtype=torch.int32, device="cpu"),
                     torch.tensor(0, dtype=torch.int32, device="cpu"))
_W8A8_FLOAT_SCALARS = (torch.tensor(1.0, dtype=torch.float32, device="cpu"),
                       torch.tensor(0.0, dtype=torch.float32, device="cpu"))


# Catch the typed pybind exception inside the custom op, so compiled graphs
# also get the fallback and other errors (including OOM) propagate unchanged.
def _channelwise_gemm(native, path, a, b, scale_a, scale_b, out_dtype,
                      m, n, k, batch, transpose_flag, bias):
    if a.dtype == torch.int8:
        alpha, beta = _W8A8_INT_SCALARS
    elif a.dtype == torch.float8_e4m3fn:
        alpha, beta = _W8A8_FLOAT_SCALARS
    else:
        raise ValueError("Unsupported input dtype")
    unavailable = _hipblaslt_unavailable_error()
    try:
        return native(a, b, scale_a, scale_b, out_dtype, m, n, k, batch,
                      transpose_flag, alpha, beta, bias)
    except unavailable as exc:
        if transpose_flag != "TN":
            raise
        # Reverse BLAS order and retain the native [batch, rows, columns] shape.
        _warn_hipblaslt_fallback(path, "Torch", n, m, k, exc)
        return _channelwise_gemm_torch(
            b.reshape(batch, n, k), a.reshape(batch, m, k),
            scale_b.reshape(-1, n, 1), scale_a.reshape(-1, m, 1), out_dtype,
            None if bias is None else bias.reshape(-1, m),
        )


# transpose_flag: support NT only now
# input_type: fp8/int8
# output_type: fp16/bf16
def hipblaslt_gemm_channelwise_wrapper(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    return _channelwise_gemm(
        lightop_native._lmslimquant_hipblaslt_gemm_channelwise, "channelwise",
        a, b, scale_a, scale_b, out_dtype, m, n, k, batch, transpose_flag, bias,
    )

def hipblaslt_gemm_channelwise_fake(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    assert a.shape[-2:] == (m, k)
    assert b.shape[-2:] == (n, k)
    assert a.is_contiguous() and b.is_contiguous()
    return torch.empty((batch, n, m), dtype=out_dtype, device=a.device)

direct_register_custom_op(
    op_name = "hipblaslt_gemm_channelwise",
    op_func = hipblaslt_gemm_channelwise_wrapper,
    mutates_args = [],
    target_lib = lmslim_lib,
    fake_impl = hipblaslt_gemm_channelwise_fake,
)

# KME/gfx928 int8_bf16_cw: same signature as channelwise; C/D keep out_dtype, compute=fp32.
# transpose_flag: support NT only now (public API); wrapper accepts swapped TN like channelwise.
# input_type: fp8/int8
# output_type: fp16/bf16
def hipblaslt_gemm_channelwise_kme_wrapper(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    return _channelwise_gemm(
        lightop_native._lmslimquant_hipblaslt_gemm_channelwise_kme, "channelwise KME",
        a, b, scale_a, scale_b, out_dtype, m, n, k, batch, transpose_flag, bias,
    )

def hipblaslt_gemm_channelwise_kme_fake(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    assert a.shape[-2:] == (m, k)
    assert b.shape[-2:] == (n, k)
    assert a.is_contiguous() and b.is_contiguous()
    return torch.empty((batch, n, m), dtype=out_dtype, device=a.device)

direct_register_custom_op(
    op_name = "hipblaslt_gemm_channelwise_kme",
    op_func = hipblaslt_gemm_channelwise_kme_wrapper,
    mutates_args = [],
    target_lib = lmslim_lib,
    fake_impl = hipblaslt_gemm_channelwise_kme_fake,
)


class BlockSize(IntEnum):
    block_128x128 = 1
    block_64x64 = 2


def _blockwise_gemm_torch(a, b, scale_a, scale_b, out_dtype, n, k, block_size, bias):
    width = 128 if BlockSize(block_size) == BlockSize.block_128x128 else 64
    k_blocks = torch.arange(k, device=a.device) // width
    n_blocks = torch.arange(n, device=a.device) // width
    res = (a.float() * scale_a[..., k_blocks]) @ (
        b.float() * scale_b[..., k_blocks, :][..., n_blocks]
    )
    if bias is not None:
        res = res + bias.float().reshape(n)
    return res.to(out_dtype)


# not support batch now
# transpose_flag: support NN only now
# input_type: fp8
# output_type: fp16/bf16
def hipblaslt_gemm_blockwise_wrapper(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        block_size : int,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    alpha = torch.tensor(1, device='cpu', dtype=torch.float32)
    beta = torch.tensor(0, device='cpu', dtype=torch.float32)
    unavailable = _hipblaslt_unavailable_error()
    try:
        return lightop_native._lmslimquant_hipblaslt_gemm_blockwise(
            a, b, scale_a, scale_b, out_dtype, m, n, k, batch, transpose_flag,
            block_size, alpha, beta, bias,
        )
    except unavailable as exc:
        _warn_hipblaslt_fallback("blockwise", "Torch", n, m, k, exc)
        return _blockwise_gemm_torch(
            b, a, scale_b, scale_a, out_dtype, m, k, block_size, bias,
        ).reshape(1, n, m)

def hipblaslt_gemm_blockwise_fake(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        out_dtype : torch.dtype,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        block_size : int,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
    assert a.is_contiguous() and b.is_contiguous()
    return torch.empty((batch, n, m), dtype=out_dtype, device=a.device)

direct_register_custom_op(
    op_name = "hipblaslt_gemm_blockwise",
    op_func = hipblaslt_gemm_blockwise_wrapper,
    mutates_args = [],
    target_lib = lmslim_lib,
    fake_impl = hipblaslt_gemm_blockwise_fake,
)


def _check_w8a8_inputs(a, b, scale_a, scale_b, transpose_flag, expected_flag, out_dtype, bias):
    if transpose_flag != expected_flag:
        raise ValueError(f"hipBLASLt W8A8 requires {expected_flag}")
    if a.dim() not in (2, 3) or b.dim() not in (2, 3) or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("hipBLASLt W8A8 requires contiguous 2D or 3D matrices")
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise ValueError("hipBLASLt W8A8 requires FP32 scales")
    if out_dtype not in (torch.bfloat16, torch.float16) or (bias is not None and bias.dtype != out_dtype):
        raise ValueError("hipBLASLt W8A8 requires FP16 or BF16 output and matching bias dtype")
    if a.shape[-1] != b.shape[-1 if expected_flag == "NT" else -2]:
        raise ValueError("hipBLASLt W8A8 input K dimensions do not match")


def hipblaslt_w8a8_channelwise_gemm(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        m : int,
        n : int,
        k : int,
        transpose_flag : str,
        out_dtype : torch.dtype,
        bias : Optional[torch.Tensor] = None) -> tuple[bool, torch.Tensor]:
    _check_w8a8_inputs(a, b, scale_a, scale_b, transpose_flag, "NT", out_dtype, bias)

    res = torch.ops.lmslim.hipblaslt_gemm_channelwise(
            b, a, scale_b, scale_a, out_dtype, n, m, k, b.shape[0] if b.dim() == 3 else 1, 'TN', bias)
    return True, res

def hipblaslt_w8a8_channelwise_gemm_kme(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        m : int,
        n : int,
        k : int,
        transpose_flag : str,
        out_dtype : torch.dtype,
        bias : Optional[torch.Tensor] = None) -> tuple[bool, torch.Tensor]:
    _check_w8a8_inputs(a, b, scale_a, scale_b, transpose_flag, "NT", out_dtype, bias)

    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":", 1)[0]
    if arch != "gfx928":
        # The migrated KME kernel is specific to gfx928.  The legacy extension
        # returned uninitialized output when hipBLASLt found no algorithm.
        return True, _channelwise_gemm_torch(a, b, scale_a, scale_b, out_dtype, bias)

    res = torch.ops.lmslim.hipblaslt_gemm_channelwise_kme(
            b, a, scale_b, scale_a, out_dtype, n, m, k, b.shape[0] if b.dim() == 3 else 1, 'TN', bias)
    return True, res

def hipblaslt_w8a8_blockwise_gemm(
        a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        m : int,
        n : int,
        k : int,
        transpose_flag : str,
        out_dtype : torch.dtype,
        block_size : BlockSize,
        bias : Optional[torch.Tensor] = None) -> tuple[bool, torch.Tensor]:
    _check_w8a8_inputs(a, b, scale_a, scale_b, transpose_flag, "NN", out_dtype, bias)
    if a.shape not in ((m, k), (1, m, k)) or b.shape not in ((k, n), (1, k, n)):
        raise ValueError("hipBLASLt blockwise requires batch=1 and matching matrix shapes")
    block_size = BlockSize(block_size)

    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":", 1)[0]
    if arch == "gfx936":
        # Preserve the existing 2D result for 2D inputs; native returns [1, M, N].
        return True, _blockwise_gemm_torch(a, b, scale_a, scale_b, out_dtype, n, k, block_size, bias)

    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise ValueError("hipBLASLt blockwise requires FP8 E4M3FN inputs")
    res = torch.ops.lmslim.hipblaslt_gemm_blockwise(
            b, a, scale_b, scale_a,
            out_dtype,
            n, m, k, b.shape[0] if b.dim() == 3 else 1,
            transpose_flag, block_size, bias)
    return True, res


def _legacy_w8a8_gemm(native, a, b, scale_a, scale_b, d, m, n, k, batch, transpose_flag, bias):
    alpha, beta = _W8A8_INT_SCALARS
    unavailable = _hipblaslt_unavailable_error()
    try:
        native(a, b, scale_a, scale_b, d, m, n, k, batch, transpose_flag, alpha, beta, bias)
    except unavailable as exc:
        _warn_hipblaslt_fallback(f"W8A8 {d.dtype}", "channelwise", m, n, k, exc)
        # The legacy op mutates d[M,N]. Only the channelwise op swaps m and n.
        result = hipblaslt_gemm_channelwise_wrapper(
            a, b, scale_a, scale_b, d.dtype, n, m, k, batch, transpose_flag, bias,
        )
        d.copy_(result[0])


def blaslt_w8a8_fp16_gemm_wrapper(a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        d : torch.Tensor,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> None:
    _legacy_w8a8_gemm(
        lightop_native._lmslimquant_blaslt_w8a8_fp16_gemm,
        a, b, scale_a, scale_b, d, m, n, k, batch, transpose_flag, bias,
    )

def blaslt_w8a8_fp16_gemm_fake(a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        d : torch.Tensor,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> None:
    assert d.shape[-2:] == (m, n), f"d shape mismatch: {d.shape} vs ({m}, {n})"
    return

def blaslt_w8a8_bf16_gemm_wrapper(a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        d : torch.Tensor,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> None:
    _legacy_w8a8_gemm(
        lightop_native._lmslimquant_blaslt_w8a8_bf16_gemm,
        a, b, scale_a, scale_b, d, m, n, k, batch, transpose_flag, bias,
    )

def blaslt_w8a8_bf16_gemm_fake(a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        d : torch.Tensor,
        m : int,
        n : int,
        k : int,
        batch : int,
        transpose_flag : str,
        bias: Optional[torch.Tensor] = None
    ) -> None:
    assert d.shape[-2:] == (m, n), f"d shape mismatch: {d.shape} vs ({m}, {n})"
    return

direct_register_custom_op(
    op_name = "blaslt_w8a8_fp16_gemm",
    op_func = blaslt_w8a8_fp16_gemm_wrapper,
    mutates_args = ["d"],  # in-place
    target_lib = lmslim_lib,
    fake_impl = blaslt_w8a8_fp16_gemm_fake,
)

direct_register_custom_op(
    op_name = "blaslt_w8a8_bf16_gemm",
    op_func = blaslt_w8a8_bf16_gemm_wrapper,
    mutates_args = ["d"],  # in-place
    target_lib = lmslim_lib,
    fake_impl = blaslt_w8a8_bf16_gemm_fake,
)

def hipblaslt_w8a8_gemm(a : torch.Tensor,
        b : torch.Tensor,
        scale_a : torch.Tensor,
        scale_b : torch.Tensor,
        m : int,
        n : int,
        k : int,
        transpose_flag : str,
        out_dtype : torch.dtype,
        bias : Optional[torch.Tensor] = None # reserve
    ) -> tuple[bool, torch.Tensor]:
    _check_w8a8_inputs(a, b, scale_a, scale_b, transpose_flag, "NT", out_dtype, bias)

    if a.shape not in ((m, k), (1, m, k)) or b.shape not in ((n, k), (1, n, k)):
        raise ValueError("Legacy W8A8 requires batch=1 and matching matrix shapes")
    d = torch.empty((m, n), dtype=out_dtype, device=a.device)
    op = (torch.ops.lmslim.blaslt_w8a8_fp16_gemm if out_dtype == torch.float16
          else torch.ops.lmslim.blaslt_w8a8_bf16_gemm)
    op(b, a, scale_b, scale_a, d, m, n, k, 1, 'TN', bias)
    return True, d

def lo_rms_norm_dynamic_per_token_quant_real(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    residual: Optional[torch.Tensor] = None,
    update_input: Optional[bool] = True,
    limit: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(input, device=input.device, dtype=quant_dtype)
    scales = torch.empty((input.numel() // input.shape[-1], 1),
                        device=input.device,
                        dtype=torch.float32)
    rms_norm_dynamic_per_token_quant(output, input, weight,
                                               scales, epsilon,
                                               residual, update_input, limit)
    return output, scales

def lo_rms_norm_dynamic_per_token_quant_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    residual: Optional[torch.Tensor] = None,
    update_input: Optional[bool] = True,
    limit: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation for torch.compile"""
    output = torch.zeros_like(input, dtype=quant_dtype)
    scales = torch.ones((input.numel() // input.shape[-1], 1),
                        device=input.device,
                        dtype=torch.float32)
    return output, scales

direct_register_custom_op(
    op_name="lo_rms_norm_dynamic_per_token_quant",
    op_func=lo_rms_norm_dynamic_per_token_quant_real,
    mutates_args=[],
    target_lib=lmslim_lib,
    fake_impl=lo_rms_norm_dynamic_per_token_quant_fake,
)

def lm_faster_rmsquant(input: torch.Tensor,
    rms_weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    residual: Optional[torch.Tensor] = None,
    update_input: Optional[bool] = True,
    limit: float = -1.0):
    i_q, _scales = torch.ops.lmslim.lo_rms_norm_dynamic_per_token_quant(input=input,
                                                                        weight=rms_weight,
                                                                        epsilon=epsilon,
                                                                        quant_dtype=quant_dtype,
                                                                        residual=residual,
                                                                        update_input=update_input,
                                                                        limit=limit)
    return i_q, _scales

def lo_lm_fuse_silu_mul_quant_real(input: torch.Tensor
                                   ) -> tuple[torch.Tensor, torch.Tensor]:
    return fuse_silu_mul_quant(input)

def lo_lm_fuse_silu_mul_quant_fake(input: torch.Tensor
                                   ) -> tuple[torch.Tensor, torch.Tensor]:
    leading, d2 = input.shape
    d = d2 // 2
    output = torch.empty(leading, d, dtype=torch.int8, device=input.device)
    scales = torch.empty((input.numel() // input.shape[-1], 1),
                        device=input.device,
                        dtype=torch.float32)
    return output, scales

direct_register_custom_op(
    op_name="lo_lm_fuse_silu_mul_quant",
    op_func=lo_lm_fuse_silu_mul_quant_real,
    mutates_args=[],
    target_lib=lmslim_lib,
    fake_impl=lo_lm_fuse_silu_mul_quant_fake,
)

def lm_fuse_silu_mul_quant(input: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor]:
    # return fuse_silu_mul_quant(input)
    return torch.ops.lmslim.lo_lm_fuse_silu_mul_quant(input)
