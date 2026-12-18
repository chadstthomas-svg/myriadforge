"""Reshape the verified v7 acoustic graph for a 256 ms streaming schedule."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def export(source, target, frames):
    model = onnx.load(source)
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = frames
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = frames
    shapes = {"v7_/head/Constant": (-1, frames), "v7_/Constant": (frames, 1)}
    found = set()
    slices = 0
    for node in model.graph.node:
        if node.name in shapes:
            attribute = node.attribute[0].t
            attribute.CopyFrom(numpy_helper.from_array(np.asarray(shapes[node.name], dtype=np.int64)))
            found.add(node.name)
        if node.op_type == "Slice":
            for attribute in node.attribute:
                if attribute.name == "ends" and list(attribute.ints) == [16]:
                    attribute.ints[0] = frames
                    slices += 1
    if set(shapes) != found or slices != 3:
        raise ValueError("The v7 reshape nodes do not match the verified source graph")
    model.graph.ClearField("value_info")
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    with target.open("xb") as output:
        output.write(model.SerializeToString())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for frames in (8, 24):
        export(args.source, args.output / "clean{}.onnx".format(frames), frames)


if __name__ == "__main__":
    main()
