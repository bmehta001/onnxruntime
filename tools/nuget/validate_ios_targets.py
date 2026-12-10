#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Check that the NuGet iOS MSBuild targets link every system dependency of the iOS xcframework.

The static xcframework cannot carry its own link dependencies, so the NativeReference in
csharp/src/Microsoft.ML.OnnxRuntime/targets/net9.0-ios/targets.xml must declare them. The build records
them in xcframework_info.json (from APPLE_SYSTEM_LIBRARIES/APPLE_SYSTEM_FRAMEWORKS/APPLE_WEAK_FRAMEWORK in
cmake/onnxruntime.cmake), which also drives the CocoaPods podspec.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_TARGETS_FILE = _REPO_ROOT / "csharp/src/Microsoft.ML.OnnxRuntime/targets/net9.0-ios/targets.xml"

# Only device and simulator slices are referenced by the NuGet iOS targets.
IOS_PLATFORMS = ("iphoneos", "iphonesimulator")

_MSBUILD_NS = "{http://schemas.microsoft.com/developer/msbuild/2003}"


def _quoted_names(value: str) -> set[str]:
    # framework_info.json values are comma-separated quoted names, e.g. "\"z\", \"sqlite3\"".
    return set(re.findall(r'"([^"]+)"', value))


def required_from_framework_info(framework_info: dict, platforms=IOS_PLATFORMS) -> tuple[set, set, set]:
    """Returns the (libraries, frameworks, weak frameworks) required by the given platforms."""
    libraries: set[str] = set()
    frameworks: set[str] = set()
    weak_frameworks: set[str] = set()
    found = False
    for platform in platforms:
        info = framework_info.get(platform)
        if info is None:
            continue
        found = True
        libraries |= _quoted_names(info.get("SYSTEM_LIBRARIES", ""))
        frameworks |= _quoted_names(info.get("SYSTEM_FRAMEWORKS", ""))
        weak_frameworks |= _quoted_names(info.get("WEAK_FRAMEWORK", ""))
    if not found:
        raise ValueError(f"framework info contains none of the iOS platforms {platforms}")
    return libraries, frameworks, weak_frameworks


def declared_in_targets(targets_file: pathlib.Path) -> tuple[set, set, set]:
    """Returns the (libraries, frameworks, weak frameworks) declared by the xcframework NativeReference."""
    root = ET.parse(targets_file).getroot()
    refs = [
        ref
        for ref in root.iter(f"{_MSBUILD_NS}NativeReference")
        if ref.get("Include", "").replace("\\", "/").endswith("onnxruntime.xcframework.zip")
    ]
    if len(refs) != 1:
        raise ValueError(f"expected one onnxruntime.xcframework.zip NativeReference in {targets_file}")

    def text(tag: str) -> str:
        element = refs[0].find(f"{_MSBUILD_NS}{tag}")
        return (element.text or "") if element is not None else ""

    libraries = {flag[2:] for flag in text("LinkerFlags").split() if flag.startswith("-l")}
    return libraries, set(text("Frameworks").split()), set(text("WeakFrameworks").split())


def find_missing(required: tuple[set, set, set], declared: tuple[set, set, set]) -> list[str]:
    req_libs, req_frameworks, req_weak = required
    libs, frameworks, weak = declared
    missing = [f"-l{lib}" for lib in sorted(req_libs - libs)]
    missing += [f"framework {name}" for name in sorted(req_frameworks - frameworks)]
    # A weak framework is also satisfied by a strong reference.
    missing += [f"weak framework {name}" for name in sorted(req_weak - weak - frameworks)]
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--framework_info_file", type=pathlib.Path, required=True, help="xcframework_info.json")
    parser.add_argument("--targets_file", type=pathlib.Path, default=DEFAULT_TARGETS_FILE)
    args = parser.parse_args()

    required = required_from_framework_info(json.loads(args.framework_info_file.read_text()))
    missing = find_missing(required, declared_in_targets(args.targets_file))
    if missing:
        print(f"{args.targets_file} does not link: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"{args.targets_file} declares all iOS system dependencies.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
