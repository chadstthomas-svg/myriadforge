"""Finish a tf2onnx --dequantize export for the FP16-only sticks.

tf2onnx's dequantizer removes the INT8 Q/DQ scheme in one flag but leaves two
things behind at the graph boundary: the input stays int8 behind a Cast, and the
batch dimension stays symbolic. Both pinned Model Optimizer frontends (2020.3.2
and 2022.3.1) reject that boundary (element-type merge error). This makes the
shape static, declares the input float32 and deletes the now no-op Cast.

    tf2onnx --tflite wake_word_detector.tflite --output pollen-deq.onnx --opset 13 --dequantize
    python tools/finalize_tflite_boundary.py pollen-deq.onnx pollen-final.onnx

Verified 2026-12-20: applied to the campaign's pollen-deq.onnx this reproduces
pollen-final-clean3.onnx (38 nodes, identical initializers) — the file behind both
published PASS verdicts' lineage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def finalize(src: Path, dest: Path) -> dict:
    model = onnx.load(str(src))
    graph = model.graph
    if len(graph.input) != 1:
        raise ValueError(f"expected one graph input, found {len(graph.input)}")
    source = graph.input[0]
    removed = 0
    if source.type.tensor_type.elem_type != TensorProto.FLOAT:
        casts = [n for n in graph.node if n.op_type == "Cast" and list(n.input) == [source.name]]
        if len(casts) != 1:
            raise ValueError(f"expected one Cast on the int8 input, found {len(casts)}")
        cast = casts[0]
        to_type = next(a.i for a in cast.attribute if a.name == "to")
        if to_type != TensorProto.FLOAT:
            raise ValueError(f"the input Cast does not produce float32 (to={to_type})")
        for node in graph.node:
            for i, name in enumerate(node.input):
                if name == cast.output[0]:
                    node.input[i] = source.name
        graph.node.remove(cast)
        removed = 1
        source.type.tensor_type.elem_type = TensorProto.FLOAT
    dims = source.type.tensor_type.shape.dim
    symbolic = [d.dim_param for d in dims if d.dim_param]
    for d in dims:
        if d.dim_param:
            d.dim_value = 1  # static shapes only on both generations
    onnx.checker.check_model(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dest), save_as_external_data=False)
    return {"onnx": str(dest), "nodes": len(graph.node), "cast_removed": removed,
            "static_batch_dims": symbolic, "input": [d.dim_value for d in dims]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    print(json.dumps(finalize(a.src, a.dest)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
