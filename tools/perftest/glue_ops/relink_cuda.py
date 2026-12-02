# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Recompile only CumSum and relink identical Windows Release CUDA providers."""

import argparse
import ctypes
import re
import shutil
import subprocess
from pathlib import Path

from benchmark_paths import BASELINE, CACHE, CUDA, ROOT, SOURCE

OBJ = CACHE / "onnxruntime_providers_cuda.dir" / "Release"
LOG = OBJ / "onnxrunt.7F65750C.tlog"


def command_log(path, log_dir=LOG):
    return (log_dir / path).read_text(encoding="utf-16").splitlines()


def clear_cl_outputs(flags):
    flags = re.sub(r'(?i) /(?:F[odp]|Y[uc])"[^"]*"', "", flags)
    return re.sub(r'(?i) (?:"[^"]+\.cc"|[A-Z]:[^\s"]+\.cc)(?= |$)', "", flags)


def run(exe, rsp, flags):
    rsp.write_text(flags, encoding="utf-8")
    if Path(exe).name == "nvcc.exe":
        split = ctypes.windll.shell32.CommandLineToArgvW
        split.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
        split.restype = ctypes.POINTER(ctypes.c_wchar_p)
        count = ctypes.c_int()
        argv = split("nvcc " + flags, ctypes.byref(count))
        args = argv[1 : count.value]
        ctypes.windll.kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        ctypes.windll.kernel32.LocalFree(argv)
    else:
        args = [f"@{rsp}"]
    subprocess.run([str(exe), *args], cwd=CACHE, check=True)


def compile_pair(label, reuse_nvcc):
    out = ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    src = SOURCE / "onnxruntime" / "core" / "providers" / "cuda" / "math"
    if label == "cuda-baseline":
        src = out / "source"
        src.mkdir(exist_ok=True)
        for name in ("cumsum.cc", "cumsum_impl.cu", "cumsum.h", "cumsum_impl.h"):
            target = f"{BASELINE}:onnxruntime/core/providers/cuda/math/{name}"
            (src / name).write_bytes(subprocess.check_output(["git", "-C", str(SOURCE), "show", target]))

    cache = dict(line.split("=", 1) for line in (OBJ / "cumsum_impl.cu.cache").read_text().splitlines() if "=" in line)
    defines = " ".join("-D" + val.replace('"', r"\"") for val in dict.fromkeys(cache["Defines"].split(";")) if val)
    includes = " ".join(f'-I"{val}"' for val in cache["Include"].split(";") if val)
    nvcc = CUDA / "bin" / "nvcc.exe"
    if not reuse_nvcc:
        run(
            nvcc,
            out / "nvcc.rsp",
            f'{cache["AdditionalOptions"]} {defines} {includes} -Xcompiler="/MD /O2 /Fd{out / "cuda.pdb"}" '
            f'--compile -o "{out / "cumsum_impl.obj"}" "{src / "cumsum_impl.cu"}"',
        )

    record = command_log("CL.command.1.tlog")
    flags = next(
        record[i + 1]
        for i, line in enumerate(record[:-1])
        if line.startswith("^") and line.endswith(r"\CUDA\MATH\CUMSUM.CC") and not record[i + 1].startswith("^")
    )
    flags = clear_cl_outputs(flags)
    run("cl.exe", out / "cl.rsp", f'{flags} /Fo"{out / "cumsum.obj"}" /Fd"{out / "host.pdb"}" "{src / "cumsum.cc"}"')

    link_flags = "\n".join(command_log("link.command.1.tlog")[1:])
    for opt, name in [
        ("OUT", "onnxruntime_providers_cuda.dll"),
        ("PDB", "onnxruntime_providers_cuda.pdb"),
        ("IMPLIB", "onnxruntime_providers_cuda.lib"),
    ]:
        link_flags, count = re.subn(
            rf'(?i)/{opt}:"[^"]*"', lambda _, opt=opt, name=name: f'/{opt}:"{out / name}"', link_flags
        )
        if count != 1:
            raise RuntimeError(f"Unexpected {opt} count: {count}")
    for name in ("cumsum", "cumsum_impl"):
        link_flags, count = re.subn(
            rf'(?im)^"?ONNXRUNTIME_PROVIDERS_CUDA\.DIR\\RELEASE\\{name}\.OBJ"?$',
            lambda _, name=name: f'"{out / (name + ".obj")}"',
            link_flags,
        )
        if count != 1:
            raise RuntimeError(f"Unexpected {name} object count: {count}")
    run("link.exe", out / "link.rsp", link_flags)
    for name in ("onnxruntime_providers_shared.dll", "onnxruntime_provider_test.exe", "onnxruntime_perf_test.exe"):
        shutil.copy2(CACHE / "Release" / name, out / name)


def compile_test():
    out = ROOT / "cuda-candidate"
    log = CACHE / "onnxruntime_provider_test.dir" / "Release" / "onnxrunt.2C7AB12E.tlog"
    record = command_log("CL.command.1.tlog", log)
    flags = next(
        record[i + 1]
        for i, line in enumerate(record[:-1])
        if line.startswith("^") and line.endswith(r"\CPU\MATH\CUMSUM_TEST.CC") and not record[i + 1].startswith("^")
    )
    flags = clear_cl_outputs(flags)
    src = SOURCE / "onnxruntime" / "test" / "providers" / "cpu" / "math" / "cumsum_test.cc"
    run(
        "cl.exe",
        out / "test-cl.rsp",
        f'{flags} /Fo"{out / "cumsum_test.obj"}" /Fd"{out / "test-compile.pdb"}" "{src}"',
    )
    flags = "\n".join(command_log("link.command.1.tlog", log)[1:])
    for opt, name in [
        ("OUT", "onnxruntime_provider_test_focused.exe"),
        ("PDB", "onnxruntime_provider_test_focused.pdb"),
        ("IMPLIB", "onnxruntime_provider_test_focused.lib"),
    ]:
        flags = re.sub(rf'(?i)/{opt}:"[^"]*"', lambda _, opt=opt, name=name: f'/{opt}:"{out / name}"', flags)
    flags, count = re.subn(
        r'(?im)^"?ONNXRUNTIME_PROVIDER_TEST\.DIR\\RELEASE\\CUMSUM_TEST\.OBJ"?$',
        lambda _: f'"{out / "cumsum_test.obj"}"',
        flags,
    )
    if count != 1:
        raise RuntimeError(f"Unexpected test object count: {count}")
    run("link.exe", out / "test-link.rsp", flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("cuda-baseline", "cuda-candidate", "cuda-test"))
    parser.add_argument("--reuse-nvcc", action="store_true")
    args = parser.parse_args()
    compile_test() if args.label == "cuda-test" else compile_pair(args.label, args.reuse_nvcc)
