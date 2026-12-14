#!/usr/bin/env python3
"""Generate INT8 vectors for the packed Mixer using its multiplier-scale ONNX and SPU instruction."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from quant_reference import scalar_scale
from replay_cmodel import instruction_fields


def static_softmax(logits, fields):
    """Evaluate the static RHB-Lite Softmax on a logical matrix of integer codes."""
    rows = fields["sm_matrix_y"] + 1
    cols = fields["sm_matrix_x"] + 1
    tile = fields["tile_mode"]
    if fields["spu_op"] != 0 or fields["sm_mode"] != 0 or tile not in (0, 1):
        raise ValueError("expected a static RHB-Lite Softmax instruction")
    if logits.shape != (rows, cols) or logits.dtype != np.int8:
        raise ValueError(f"expected INT8 logits of shape {(rows, cols)}")

    # Padded lanes participate in the denominator. Widen before subtracting the maximum.
    alignment = 16 if tile == 0 else 256
    padded = np.pad(logits.astype(np.int64), ((0, 0), (0, -cols % alignment)), constant_values=-128)
    delta = padded - padded.max(axis=1, keepdims=True)

    # SPU exponential approximation: Q4 breakpoints, Q6 slopes and intercepts.
    input_factor = 1 << fields["sm_shift1"]
    breaks = np.array([-88, -53, -38, -25, -22, -12, -5]) * input_factor // 16
    slope = np.array([0, 1, 4, 9, 15, 23, 38, 55])
    intercept = np.array([0, 5, 15, 27, 37, 47, 58, 64])
    segment = np.searchsorted(breaks, delta, side="right")
    exp_q6 = slope[segment] * delta + intercept[segment] * input_factor
    exponential = np.ldexp(exp_q6.clip(0, 511 * 64).astype(np.float64), fields["sm_shift2"] - 6)
    exp_codes = np.rint(exponential).clip(0, 255).astype(np.int64)

    # The reciprocal and probability truncate at 20 and 12 fractional bits respectively.
    denominator = exp_codes.sum(axis=1, keepdims=True)
    reciprocal_q20 = (1 << 20) // np.maximum(denominator, 1)
    probability_q12 = (exp_codes[:, :cols] * reciprocal_q20) >> 8
    scaled = np.ldexp(probability_q12.astype(np.float64), fields["sm_shift0"] - 12)
    return np.rint(scaled).clip(0, 127).astype(np.int8)


def mixer_output(model_path, inputs, fields):
    """Compute the reference entirely from the packed model, input and instruction."""
    graph = onnx.load(model_path).graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("expected a single-input, single-output Mixer")
    shape = tuple(dim.dim_value for dim in graph.input[0].type.tensor_type.shape.dim)
    if inputs.shape != shape or inputs.dtype != np.int8:
        raise ValueError(f"expected packed INT8 input of shape {shape}")
    tensors = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    tensors[graph.input[0].name] = inputs
    for node in graph.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        x = tensors[node.input[0]]
        op = node.op_type
        if attrs.get("output_bitdepth") != 8:
            raise ValueError(f"expected INT8 output at {node.name}")
        scale = scalar_scale(attrs["output_scale"])
        if op == "Gemm":
            if (attrs.get("transA", 0) or attrs.get("transB", 0)
                    or attrs.get("alpha", 1) != 1 or attrs.get("beta", 1) != 1):
                raise ValueError(f"unsupported Gemm at {node.name}")
            weight = tensors[node.input[1]]
            bias = tensors[node.input[2]]
            value = (x.astype(np.float32) / scalar_scale(attrs["input_scale"])) @ weight + bias
            result = np.rint(value * scale).clip(-128, 127).astype(np.int8)
        elif op == "Add":
            left = x.astype(np.float32) / scalar_scale(attrs["left_scale"])
            right = tensors[node.input[1]].astype(np.float32) / scalar_scale(attrs["right_scale"])
            result = np.rint((left + right) * scale).clip(-128, 127).astype(np.int8)
        elif op == "Relu":
            result = np.maximum(x, 0)
        elif op == "Reshape":
            result = x.reshape(tensors[node.input[1]])
        elif op == "Softmax":
            if node.output[0] != graph.output[0].name or attrs.get("axis", -1) not in (-1, 1):
                raise ValueError("expected final Softmax on the last axis")
            if scale != 2 ** fields["sm_shift0"] or attrs["input_scale"] != 2 ** fields["sm_shift1"]:
                raise ValueError("Softmax instruction and model scales disagree")
            return static_softmax(x, fields)
        else:
            raise ValueError(f"unsupported operation {op} at {node.name}")
        tensors[node.output[0]] = result
    raise ValueError("missing Softmax")


def trace_matrix(path, shape):
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != 1:
            raise ValueError(f"expected a single tensor in {path}")
        tensor = archive[archive.files[0]]
    if tensor.shape != (1, 1, *shape) or tensor.dtype.kind not in "iu":
        raise ValueError(f"unexpected CModel tensor in {path}")
    if tensor.min() < -128 or tensor.max() > 127:
        raise ValueError(f"CModel values exceed INT8 in {path}")
    return tensor[0, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True, help="packed Mixer compile directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input", type=Path, help="packed input, default vectors/input_NNN.npy")
    parser.add_argument("--dst", type=Path, required=True, help="output directory for the new reference")
    parser.add_argument("--verify", action="store_true", help="also compare the corresponding CModel run")
    args = parser.parse_args()
    case = args.case_dir
    tag = f"{args.seed:03d}"
    instructions = list(case.glob("*_sm_0.inst"))
    if len(instructions) != 1:
        parser.error("expected one compiled Softmax instruction")
    source = args.input or case / "vectors" / f"input_{tag}.npy"
    inputs = np.load(source, allow_pickle=False)
    expected = mixer_output(case / "model.onnx", inputs, instruction_fields(instructions[0]))
    outputs = {f"input_{tag}.npy": inputs, f"output_{tag}.npy": expected}

    if args.verify:
        trace = case / f"case_{args.seed}"
        if not np.array_equal(inputs, trace_matrix(trace / "net_csim_input.npz", inputs.shape)):
            parser.error("CModel used a different input")
        actual = trace_matrix(trace / "net_csim_output.npz", expected.shape)
        error = np.abs(actual.astype(np.int64) - expected.astype(np.int64))
        print(f"Different elements: {np.count_nonzero(error)}/{error.size}, max abs: {error.max()}")
        if error.any():
            raise SystemExit(1)
        outputs[f"cmodel_{tag}.npy"] = actual.astype(np.int8)

    args.dst.mkdir(parents=True, exist_ok=True)
    for name, array in outputs.items():
        path = args.dst / name
        if path.exists():
            previous = np.load(path, allow_pickle=False)
            if previous.dtype != array.dtype or not np.array_equal(previous, array):
                parser.error(f"existing vector differs at {path}, use a fresh --dst")
    for name, array in outputs.items():
        path = args.dst / name
        if not path.exists():
            with path.open("xb") as stream:
                np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
    print(f"Wrote {tag} vectors to {args.dst}")


if __name__ == "__main__":
    main()
