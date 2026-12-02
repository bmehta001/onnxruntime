# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Use the exact ORT kernel bodies in the interleaved CUDA-event benchmark."""

import subprocess

from benchmark_paths import BASELINE, ROOT, SOURCE


def section(text, first, last):
    start = text.index(first)
    return text[start : text.index(last, start)]


base = subprocess.check_output(
    ["git", "-C", str(SOURCE), "show", f"{BASELINE}:onnxruntime/core/providers/cuda/math/cumsum_impl.cu"], text=True
)
cuda = SOURCE / "onnxruntime" / "core" / "providers" / "cuda"
candidate = (cuda / "math" / "cumsum_impl.cu").read_text()
fast_div = (cuda / "shared_inc" / "fast_divmod.h").read_text()
common = (cuda / "cu_inc" / "common.cuh").read_text()
element_index = common[common.index("#define CALCULATE_ELEMENTWISE_INDEX_OR_EXIT") :].splitlines()
end = next(i for i, line in enumerate(element_index) if not line.endswith("\\"))
ROOT.mkdir(parents=True, exist_ok=True)
(ROOT / "extracted_kernels.cuh").write_text(
    "#include <cassert>\n#define ORT_ENFORCE assert\n"
    + section(fast_div, "template <typename T>", "}  // namespace cuda")
    + "\n#define CUDA_LONG int\n"
    + "\n".join(element_index[: end + 1])
    + "\n"
    + section(base, "template <typename T>", "template <int BlockSize>")
    + section(candidate, "template <typename T, int BlockSize>", "template <typename T>\nvoid CumSumImpl(")
)
