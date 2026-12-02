# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Use the built local WebGPU static libraries without rebuilding sibling projects."""

import re
import shutil
import sys

from benchmark_paths import ROOT, TOOL_DIR, WEBGPU_BUILD

build = WEBGPU_BUILD
dest = ROOT / "webgpu-local"
dest.mkdir(parents=True, exist_ok=True)
project = "onnxruntime_perf_test.vcxproj"
text = (build / project).read_text(encoding="utf-8-sig")
text = re.sub(r"<ProjectReference\b.*?</ProjectReference>", "", text, flags=re.DOTALL)
text = re.sub(r"<CustomBuild\b.*?</CustomBuild>", "", text, flags=re.DOTALL)
text = re.sub(
    r"(<AdditionalDependencies>)\s*(.*?)\s*(</AdditionalDependencies>)",
    lambda m: m[1] + ";".join(str(build / p) if "\\" in p and ":" not in p else p for p in m[2].split(";")) + m[3],
    text,
    flags=re.DOTALL,
)
if "--matrix" in sys.argv:
    project = "measure_webgpu.vcxproj"
    text = re.sub(r"<ClCompile Include=.*? />", "", text)
    text = text.replace(
        "</Project>", f'<ItemGroup><ClCompile Include="{TOOL_DIR / "measure_webgpu.cc"}" /></ItemGroup></Project>'
    )
(dest / project).write_text(text, encoding="utf-8")
for name in ("dxcompiler.dll", "dxil.dll", "d3dcompiler_47.dll"):
    candidate = build / "Release" / name
    if candidate.is_file():
        shutil.copy2(candidate, dest / name)
