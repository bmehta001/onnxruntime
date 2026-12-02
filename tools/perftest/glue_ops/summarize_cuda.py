# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Summarize dispersion and compare each tested CUDA kernel configuration."""

import collections
import csv
import statistics
import sys

from benchmark_paths import ROOT

path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "cuda-device.csv")
data = collections.defaultdict(list)
err = collections.defaultdict(list)
key_fields = ["dtype", "outer", "width", "inner", "exclusive", "reverse"]
with path.open() as file:
    for row in csv.DictReader(file):
        key = tuple(row[k] for k in (*key_fields, "block"))
        data[key].append(float(row["device_us"]))
        err[key].append(float(row["max_abs_error"]))

out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        *key_fields,
        "base_us",
        "base_p10",
        "base_p90",
        "b128_us",
        "b128_p10",
        "b128_p90",
        "b256_us",
        "b256_p10",
        "b256_p90",
        "base_max_abs_err",
        "b128_max_abs_err",
        "b256_max_abs_err",
    ]
)
for shape in dict.fromkeys(k[:-1] for k in data):
    results = [sorted(data[(*shape, v)]) for v in ("0", "128", "256")]
    if not all(results):
        continue
    stats = [v for a in results for v in (statistics.median(a), a[len(a) // 10], a[len(a) * 9 // 10])]
    errors = [max(err[(*shape, v)]) for v in ("0", "128", "256")]
    out.writerow([*shape, *stats, *errors])
