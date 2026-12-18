"""Rewrite the robust BreakShot head to scan finite waveform context on device."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from local_graphs import digest

HISTORIES = (16, 32, 48)
STEP_FRAMES = 8
WIDTH = 16


def assemble(source, history, part="combined"):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    reference = onnx.load(source)
    current = STEP_FRAMES if part == "encoder" else history + STEP_FRAMES
    proto = reference.graph
    old = {n.name: n for n in proto.node if n.name}
    coef = {n.name: n for n in proto.initializer}
    used = {}
    nodes = []

    def value(name, data):
        used[name] = numpy_helper.from_array(np.ascontiguousarray(data, dtype=np.float32), name)
        return name

    def op(kind, fields, name, **attrs):
        nodes.append(helper.make_node(kind, fields, [name], name=name, **attrs))
        return name

    def reuse(node):
        step = deepcopy(node)
        for key in step.input:
            if key in coef:
                used[key] = coef[key]
        nodes.append(step)
        return step.output[0]

    if part == "scan":
        input_dims = [1, 2 * WIDTH, current, 1]
        selector = np.zeros((WIDTH, 2 * WIDTH, 1, 1), np.float32)
        selector[:, :WIDTH, 0, 0] = np.eye(WIDTH, dtype=np.float32)
        immediate = op("Conv", ["packet", value("select_signal", selector)], "cell_current",
                       kernel_shape=[1, 1])
        selector[:, :WIDTH, 0, 0] = 0
        selector[:, WIDTH:, 0, 0] = np.eye(WIDTH, dtype=np.float32)
        carry = op("Conv", ["packet", value("select_retention", selector)], "cell_gate",
                   kernel_shape=[1, 1])
        forget = op("Sub", [value("one", [1.0]), carry], "cell_forget")
        state = op("Mul", [immediate, forget], "state_seed")
    else:
        input_dims = [1, 130 if part == "combined" else 129, current, 4]
        encoded_at = next(i for i, node in enumerate(proto.node) if list(node.output) == ["encoded"])
        for node in proto.node[:encoded_at + 1]:
            reuse(node)
        acoustic = numpy_helper.to_array(coef["layers.0.weight"])[:, :129]
        if part == "combined":
            acoustic = np.pad(acoustic, ((0, 0), (0, 1), (0, 0), (0, 0)))
        value("layers.0.weight", acoustic)
        projection = deepcopy(old["cell_projected"])
        projection.input[0] = "encoded"
        reuse(projection)
        value("cell_projected_w", numpy_helper.to_array(coef["cell_projected_w"])[:, :128])
        immediate = reuse(old["cell_current"])
        for name in ("cell_gate_raw", "cell_gate_sigmoid", "cell_gate_scaled", "cell_gate"):
            reuse(old[name])
        carry = "cell_gate"
        if part == "encoder":
            features = op("Concat", [immediate, carry], "frame_features", axis=1)
            return finish("breakshot_projected_frames", nodes, used, input_dims, features,
                          [1, 2 * WIDTH, current, 1])
        choose = np.zeros((1, 130, 1, 4), dtype=np.float32)
        choose[0, 129, 0, 0] = 1
        mask = op("Conv", ["packet", value("mask_channel", choose)], "valid_frame", kernel_shape=[1, 4])
        reuse(old["cell_forget"])
        active = op("Mul", [immediate, mask], "valid_signal")
        state = op("Mul", [active, "cell_forget"], "state_seed")

    def shift(a, count, name, fill):
        cut = op("Slice", [a], name + "_trim", axes=[2], starts=[0], ends=[current-count])
        pad = value(name + "_pad", np.full((1, WIDTH, count, 1), fill, dtype=np.float32))
        return op("Concat", [pad, cut], name, axis=2)

    distance = 1
    while distance < current:
        lag = shift(state, distance, "state_shift_{}".format(distance), 0.0)
        earlier = op("Mul", [lag, carry], "contributed_{}".format(distance))
        state = op("Add", [state, earlier], "merged_{}".format(distance))
        if distance * 2 < current:
            gate_lag = shift(carry, distance, "gate_shift_{}".format(distance), 1.0)
            carry = op("Mul", [carry, gate_lag], "retention_{}".format(distance))
        distance *= 2

    op("Concat", [immediate, state], "cell_speech_input", axis=1)
    reuse(old["cell_logits"])
    posterior = reuse(old["cell_probability"])
    return finish("bounded_breakshot", nodes, used, input_dims, posterior, [1, 1, current, 1])


def finish(name, nodes, used, inputs, output, shape):
    import onnx
    from onnx import TensorProto, helper

    port = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, name,
                              [port("packet", TensorProto.FLOAT, inputs)],
                              [port(output, TensorProto.FLOAT, shape)], initializer=list(used.values()))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=4)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cached", type=int, choices=(128, 160, 192))
    a = cli.parse_args()
    if a.cached:
        a.output.mkdir(parents=True, exist_ok=True)
        report = {"history_frames": a.cached, "block_frames": STEP_FRAMES,
                  "source_sha256": digest(a.source), "graph_sha256": {}}
        for stage in ("encoder", "scan"):
            path = a.output / stage
            path.mkdir(exist_ok=True)
            graph = assemble(a.source, a.cached, stage)
            model = path / "model.onnx"
            with model.open("xb") as file:
                file.write(graph.SerializeToString())
            report["graph_sha256"][stage] = digest(model)
        with (a.output / "manifest.json").open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        return
    for bound in HISTORIES:
        location = a.output / str(bound)
        location.mkdir(parents=True, exist_ok=True)
        graph = assemble(a.source, bound)
        model = location / "model.onnx"
        with model.open("xb") as file:
            file.write(graph.SerializeToString())
        meta = {"history_frames": bound, "block_frames": STEP_FRAMES, "source_sha256": digest(a.source),
                "onnx_sha256": digest(model), "learned_state_transport": False}
        with (location / "manifest.json").open("x", encoding="utf-8") as file:
            json.dump(meta, file, indent=2)
            file.write("\n")
        print(bound, "history frames", model.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
