# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import pathlib
import re
import tempfile
import unittest

_SCRIPT = pathlib.Path(__file__).resolve().with_name("validate_ios_targets.py")
_spec = importlib.util.spec_from_file_location("validate_ios_targets", _SCRIPT)
validate_ios_targets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_ios_targets)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _cmake_ios_framework_info() -> dict:
    """Builds the iOS framework_info.json values a telemetry-enabled build configures from cmake/onnxruntime.cmake."""
    text = (_REPO_ROOT / "cmake" / "onnxruntime.cmake").read_text()
    telemetry = text[text.index("if(onnxruntime_USE_TELEMETRY)") :]
    libraries = telemetry[telemetry.index("set(APPLE_SYSTEM_LIBRARIES") :].split("\n", 1)[0]
    ios = telemetry[telemetry.index('STREQUAL "iOS"') :]
    frameworks = ios[: ios.index("else()")]

    def as_value(cmake_text: str) -> str:
        # The cmake source escapes each name as \\\"name\\\".
        return ", ".join(f'"{name}"' for name in re.findall(r'\\"(\w+)\\', cmake_text))

    info = {"SYSTEM_LIBRARIES": as_value(libraries), "SYSTEM_FRAMEWORKS": as_value(frameworks)}
    info["WEAK_FRAMEWORK"] = '"CoreML"'  # The NuGet iOS framework is built with --use_coreml.
    return {"iphoneos": info, "iphonesimulator": info}


class ValidateIosTargetsTest(unittest.TestCase):
    def test_targets_link_cmake_ios_dependencies(self):
        framework_info = _cmake_ios_framework_info()
        required = validate_ios_targets.required_from_framework_info(framework_info)
        self.assertIn("sqlite3", required[0])
        self.assertIn("Network", required[1])

        declared = validate_ios_targets.declared_in_targets(validate_ios_targets.DEFAULT_TARGETS_FILE)
        self.assertEqual(validate_ios_targets.find_missing(required, declared), [])

    def test_reports_dependencies_missing_from_targets(self):
        targets = """<?xml version="1.0" encoding="utf-8"?>
<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <ItemGroup>
    <NativeReference Include="..\\runtimes\\ios\\native\\onnxruntime.xcframework.zip">
      <LinkerFlags>-lc++</LinkerFlags>
      <WeakFrameworks>CoreML</WeakFrameworks>
    </NativeReference>
  </ItemGroup>
</Project>
"""
        framework_info = {
            "iphoneos": {
                "SYSTEM_LIBRARIES": '"z", "sqlite3"',
                "SYSTEM_FRAMEWORKS": '"Foundation", "Network"',
                "WEAK_FRAMEWORK": '"CoreML"',
            },
            "macabi": {"SYSTEM_FRAMEWORKS": '"IOKit"'},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            targets_file = pathlib.Path(temp_dir) / "targets.xml"
            targets_file.write_text(targets)
            missing = validate_ios_targets.find_missing(
                validate_ios_targets.required_from_framework_info(framework_info),
                validate_ios_targets.declared_in_targets(targets_file),
            )
        self.assertEqual(missing, ["-lsqlite3", "-lz", "framework Foundation", "framework Network"])

    def test_requires_an_ios_platform(self):
        with self.assertRaises(ValueError):
            validate_ios_targets.required_from_framework_info({"macabi": {}})


if __name__ == "__main__":
    unittest.main()
