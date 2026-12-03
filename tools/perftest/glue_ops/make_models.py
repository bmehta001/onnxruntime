# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Generate fixed ONNX operator and short-graph fixtures without pip dependencies."""

import argparse
import struct

from benchmark_paths import MODELS

F32, I32, I64, BOOL, F16 = 1, 6, 7, 9, 10


def vint(n):
    n %= 1 << 64
    return (bytes([(n & 127) | 128]) + vint(n >> 7)) if n >= 128 else bytes([n])


def field(k, value):
    if isinstance(value, int):
        return vint(k << 3) + vint(value)
    if isinstance(value, str):
        value = value.encode()
    return vint((k << 3) | 2) + vint(len(value)) + value


def spec(name, dtype, dims):
    shape = b"".join(field(1, field(1, d)) for d in dims)
    return field(1, name) + field(2, field(1, field(1, dtype) + field(2, shape)))


def constant(name, dtype, dims, values):
    fmt = {F32: "f", I32: "i", I64: "q", F16: "e"}[dtype]
    return (
        b"".join(field(1, d) for d in dims)
        + field(2, dtype)
        + field(8, name)
        + field(9, struct.pack(f"<{len(values)}{fmt}", *values))
    )


def node(op, inputs, out, **attrs):
    pb = b"".join(field(1, x) for x in inputs) + field(2, out) + field(3, out + "_" + op) + field(4, op)
    for k, v in attrs.items():
        pb += field(5, field(1, k) + field(3, v) + field(20, 2))
    return pb


def model(name, nodes, inputs, output, consts=()):
    graph = (
        b"".join(field(1, n) for n in nodes)
        + field(2, name)
        + b"".join(field(5, c) for c in consts)
        + b"".join(field(11, spec(*s)) for s in inputs)
        + field(12, spec(*output))
    )
    (MODELS / f"{name}.onnx").write_bytes(field(1, 9) + field(7, graph) + field(8, field(2, 18)))


def cumsum_models(dtype, tag, shape, axis):
    for exclusive, reverse in ((0, 0), (0, 1), (1, 0), (1, 1)):
        model(
            f"cumsum-{dtype}-{tag}-e{exclusive}r{reverse}",
            [node("CumSum", ["x", "axis"], "y", exclusive=exclusive, reverse=reverse)],
            [("x", dtype, shape)],
            ("y", dtype, shape),
            [constant("axis", I64, (), (axis,))],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webgpu-axes", action="store_true", help="Include rank-1 and rank-4 CumSum fixtures")
    args = parser.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    for dtype in (F32, F16):
        x = ("x", dtype, (1, 32, 32))
        y = ("y", dtype, (1, 32, 32))
        model(f"relu-control-{dtype}", [node("Relu", ["x"], "y")], [x], y)
        model(
            f"matmul-control-{dtype}",
            [node("MatMul", ["x", "weights"], "y")],
            [x],
            y,
            [constant("weights", dtype, (32, 32), (0.25,) * (32 * 32))],
        )
    for dtype in (F32, I32):
        for outer, width, inner in (
            (1, 32, 1),
            (1, 127, 1),
            (1, 128, 1),
            (1, 255, 1),
            (1, 256, 1),
            (1, 257, 1),
            (1, 521, 3),
            (1, 8192, 1),
            (32, 513, 1),
            (1024, 257, 1),
            (4, 513, 32),
            (1, 513, 256),
            (128, 257, 4),
        ):
            cumsum_models(dtype, f"{outer}x{width}x{inner}", (outer, width, inner), -2)
        if args.webgpu_axes:
            cumsum_models(dtype, "axis0-rank1", (701,), 0)
            cumsum_models(dtype, "axis0-rank4", (521, 2, 3, 5), 0)
            cumsum_models(dtype, "axisLast-rank4", (2, 3, 1, 257), -1)
    for n, c, h, w in ((1, 8, 8, 8), (4, 64, 64, 64)):
        shape = (n, c, h, w)
        suffix = "x".join(map(str, shape))
        for dtype in (F32, F16):
            x = ("x", dtype, shape)
            y = ("y", dtype, shape)
            gamma = constant("gamma", dtype, (c,), (1,) * c)
            beta = constant("beta", dtype, (c,), (0,) * c)
            mean = constant("mean", dtype, (c,), (0,) * c)
            var = constant("var", dtype, (c,), (1,) * c)
            model(
                f"where-{dtype}-{suffix}",
                [node("Where", ["cond", "x", "other"], "y")],
                [x, ("cond", BOOL, (n, 1, h, 1)), ("other", dtype, (1, c, 1, w))],
                y,
            )
            model(
                f"pad-{dtype}-{suffix}",
                [node("Pad", ["x", "pads"], "y")],
                [x],
                ("y", dtype, (n, c, h + 2, w + 4)),
                [constant("pads", I64, (8,), (0, 0, 1, 2, 0, 0, 1, 2))],
            )
            target = F16 if dtype == F32 else F32
            model(f"cast-{dtype}-{suffix}", [node("Cast", ["x"], "y", to=target)], [x], ("y", target, shape))
            model(
                f"instancenorm-{dtype}-{suffix}",
                [node("InstanceNormalization", ["x", "gamma", "beta"], "y")],
                [x],
                y,
                [gamma, beta],
            )
            model(
                f"batchnorm-{dtype}-{suffix}",
                [node("BatchNormalization", ["x", "gamma", "beta", "mean", "var"], "y")],
                [x],
                y,
                [gamma, beta, mean, var],
            )
            model(
                f"glue-graph-{dtype}-{suffix}",
                [
                    node("Where", ["cond", "x", "other"], "s"),
                    node("BatchNormalization", ["s", "gamma", "beta", "mean", "var"], "t"),
                    node("Pad", ["t", "pads"], "u"),
                    node("Cast", ["u"], "y", to=target),
                ],
                [x, ("cond", BOOL, (n, 1, h, 1)), ("other", dtype, (1, c, 1, w))],
                ("y", target, (n, c, h + 2, w + 4)),
                [gamma, beta, mean, var, constant("pads", I64, (8,), (0, 0, 1, 2, 0, 0, 1, 2))],
            )
