# gfx928 (K100_AI) prebuilt asm for mqa_logits

This directory ships `mqa_logits/test_mqa_logits.co` retargeted to **gfx928**
(Hygon K100_AI, `gcnArchName gfx928:sramecc+:xnack-`, 120 CU), a tree the repo
previously did not have (only `gfx936` and `gfx938` existed). Without it,
`LIGHTOP_ASM_DIR` falls back to `<repo>/third_party/hsa/gfx928/...` and
`hipModuleLoad` fails with `HIP error (file not found)`.

## Why a plain copy of the gfx936 blob is not enough

Copying `hsa/gfx936/mqa_logits/test_mqa_logits.co` verbatim removes the
`file not found` error, but the next call fails with
`hipModuleGetFunction(... "mqa_logits_128x128x32") ---> [HIP error](named symbol not found)`.

Root cause: the code object carries no architecture string in its metadata
(`.note` is plain msgpack); the target is expressed only by the ELF header
`e_flags` mach id. The gfx936 blob declares `e_flags = 0x582` (mach `0x82`),
and ROCR registers kernels only for images whose mach id matches the device,
so `hipModuleLoad` succeeds while no kernel is ever exposed.

## The fix: 4-byte e_flags retarget

| item | value |
|---|---|
| offset | 48 (`u32` little endian, ELF header `e_flags`) |
| before | `0x582` (mach `0x82`, gfx936) |
| after | `0xD83` (mach `0x83`, gfx928); `0x583` also works |
| size | unchanged, 28288 B |
| md5 before | `7e0d94f7d09dfb19a033b0ada3d70e69` |
| md5 after | `5b162199c7867d8a0e8c972ee22baa52` |

The instruction stream is genuinely identical across the three targets:
disassembling the blob and reassembling it with
`llvm-mc -triple=amdgcn -mcpu=gfx936|gfx928|gfx938 -filetype=obj` yields the
same 14460-byte `.text` for all three, byte for byte (the blob's own `.text`
is 18332 B because of trailing padding). The kernel uses only
`v_mmac_f32_16x16x16_f16/bf16`, `v_fma_f32`, `v_max_f32` and `ds_*` - no
gfx938-only or gfx928-missing instruction.

Reproduce:

```python
import struct
p = "test_mqa_logits.co"
b = bytearray(open(p, "rb").read())
struct.pack_into("<I", b, 48, 0xD83)
open(p, "wb").write(b)
```

Verify (must be run after `torch.zeros(1, device="cuda")` so HIP is initialized):

```python
import ctypes
lib = ctypes.CDLL("/opt/dtk/lib/libamdhip64.so")
m, f = ctypes.c_void_p(), ctypes.c_void_p()
print(lib.hipModuleLoad(ctypes.byref(m), p.encode()))                      # 0
print(lib.hipModuleGetFunction(ctypes.byref(f), m, b"mqa_logits_128x128x32"))  # 0
```

## Validation on gfx928 (lightop 0.6.0, torch 2.13.0+dtk2610, K100_AI)

BF16, reference `(relu(einsum('mhd,nd->hmn', q, k)) * w.unsqueeze(-1).transpose(0,1)).sum(0)`
with ks/ke masking:

| M x N x H | maxerr (asm path) | maxerr (source kernel) |
|---|---|---|
| 128 x 256 x 8 | 2.289e-05 | 2.289e-05 |
| 128 x 8192 x 8 | 3.052e-05 | 3.052e-05 |
| 256 x 1024 x 8 | 3.052e-05 | 3.052e-05 |
| 512 x 512 x 64 | 7.629e-05 | 6.104e-05 |
| 1024 x 4096 x 8 | 6.104e-05 | 6.104e-05 |
| 2048 x 2048 x 8 | 4.578e-05 | 4.578e-05 |

Latency (N=8192, H=8, mean of 20 runs): the asm kernel is 2.0x - 3.5x faster
than the source `_mqa_logits_16x128x64_TN_impl` fallback
(0.077 / 0.249 / 0.369 / 0.597 ms vs 0.154 / 0.549 / 1.075 / 2.119 ms for
M = 128 / 512 / 1024 / 2048).

FP8 stays unsupported on gfx928: `builtin_amdgcn_mmac_fp8` is a no-op for
`__gfx936__/__gfx928__`, and the asm dispatch branch itself excludes `is_fp8`.

## Files

- `mqa_logits/test_mqa_logits.co` - the retargeted device blob (`mqa_logits_128x128x32`).

The disassembly listing used for review is not checked in; regenerate it on demand:

```
/opt/dtk/aillvm/bin/llvm-objdump -d test_mqa_logits.co > test_mqa_logits.co.disasm
```

## Porting the remaining trees

The same 4-byte retarget makes the other 115 blobs under `hsa/gfx936`
(12 groups: gemm_w8a8_smooth, gemm_w8a8_block, grougemm_w8a8_tensor, groupgemm,
moe_w16a16/w8a8/w4a8 channel, moe_groupgemm_w4a8_channel, deepgemm_channel/{bf16,w8a8,w4a8})
loadable and resolvable on gfx928 - `hipModuleLoad` and `hipModuleGetFunction`
return 0 for 116/116. Each kernel still needs a real call plus a numeric check
before it is enabled, and FP8/FP4 kernels must not be ported (no such MMA on gfx928).
