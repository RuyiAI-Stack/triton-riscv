# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Ported from FlagOpen/FlagGems 599c5ba05c86, src/flag_gems/ops/adaptive_avg_pool2d.py.

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _adaptive_pool_windows(X, Y, SPEC: tl.constexpr):
    TOTAL: tl.constexpr = SPEC[0]
    IH: tl.constexpr = SPEC[1]
    IW: tl.constexpr = SPEC[2]
    OH: tl.constexpr = SPEC[3]
    OW: tl.constexpr = SPEC[4]
    KH: tl.constexpr = SPEC[5]
    KW: tl.constexpr = SPEC[6]
    BO: tl.constexpr = SPEC[7]
    BR: tl.constexpr = SPEC[8]
    out = tl.program_id(0) * BO + tl.arange(0, BO)
    nc = out // (OH * OW)
    oh = out // OW % OH
    ow = out % OW
    if IH % OH == 0 and IW % OW == 0:
        hs = oh * KH
        he = hs + KH
        ws = ow * KW
        we = ws + KW
    else:
        hs = oh * IH // OH
        he = ((oh + 1) * IH + OH - 1) // OH
        ws = ow * IW // OW
        we = ((ow + 1) * IW + OW - 1) // OW
    acc = tl.zeros((BO, BR), tl.float32)
    for start in range(tl.cdiv(KH * KW, BR)):
        r = start * BR + tl.arange(0, BR)
        h = hs[:, None] + r[None, :] // KW
        w = ws[:, None] + r[None, :] % KW
        if IH % OH == 0 and IW % OW == 0:
            mask = (out[:, None] < TOTAL) & (r[None, :] < KH * KW)
        else:
            mask = (
                (out[:, None] < TOTAL)
                & (h < he[:, None])
                & (w < we[:, None])
                & (r[None, :] < KH * KW)
            )
        v = tl.load(X + nc[:, None] * IH * IW + h * IW + w, mask, other=0).to(
            tl.float32
        )
        acc += v
    if IH % OH == 0 and IW % OW == 0:
        value = tl.sum(acc, 1) / (KH * KW)
    else:
        value = tl.sum(acc, 1) / ((he - hs) * (we - ws)).to(tl.float32)
    tl.store(Y + out, value, out < TOTAL)


def _normalize_output_size_2d(output_size):
    if isinstance(output_size, int):
        return (output_size, output_size)
    oh, ow = output_size
    return (oh, ow)


def _launch_adaptive_pool_windows(input: torch.Tensor, output: torch.Tensor):
    """Launch the pooling kernel for a contiguous ``input``/``output`` pair.

    ``output`` must be contiguous: the kernel addresses it with the flat index
    ``Y + out``, so a strided buffer would be written at the wrong offsets.
    """
    ih, iw = input.shape[-2:]
    oh, ow = output.shape[-2:]
    kh = triton.cdiv(ih, oh) + (ih % oh != 0)
    kw = triton.cdiv(iw, ow) + (iw % ow != 0)
    br = min(triton.next_power_of_2(kh * kw), 1024)
    bo = min(64, max(1, 4096 // br))
    _adaptive_pool_windows[triton.cdiv(output.numel(), bo),](
        input, output, (output.numel(), ih, iw, oh, ow, kh, kw, bo, br), num_warps=4
    )


def adaptive_avg_pool2d(input: torch.Tensor, output_size):
    input = input.contiguous()
    oh, ow = _normalize_output_size_2d(output_size)
    n, c, ih, iw = input.shape
    output = torch.empty((n, c, oh, ow), device=input.device, dtype=input.dtype)
    if output.numel() == 0 or ih == 0 or iw == 0:
        return output
    _launch_adaptive_pool_windows(input, output)
    return output


def bench_adaptive_avg_pool2d(input_shape, output_size):
    x = torch.randn(input_shape, device="cpu", dtype=torch.float32)
    input_label = "x".join(map(str, input_shape))
    output_label = "x".join(map(str, output_size))
    benchmark.compare_providers(
        f"adaptive_avg_pool2d({input_label} -> {output_label})",
        {
            "torch": lambda: F.adaptive_avg_pool2d(x, output_size),
            "triton-riscv": lambda: adaptive_avg_pool2d(x, output_size),
        },
        rtol=2e-4,
        atol=2e-5,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for input_shape, output_size in [
        ((1, 1, 8192, 6144), (4096, 3072)),
        ((1, 1, 3841, 4097), (3071, 4033)),
        ((2, 4, 1536, 1536), (3024, 3024)),
    ]:
        bench_adaptive_avg_pool2d(input_shape, output_size)
