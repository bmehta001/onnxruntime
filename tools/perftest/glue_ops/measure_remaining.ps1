# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

$ErrorActionPreference = 'Stop'
$a = $PSScriptRoot

python "$a\measure_ort.py" cpu
if ($LASTEXITCODE) { exit $LASTEXITCODE }
python "$a\profile_cuda.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
python "$a\measure_ort.py" cuda-other
exit $LASTEXITCODE
