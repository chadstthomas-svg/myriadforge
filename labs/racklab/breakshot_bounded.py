"""Run and verify the bounded 256 ms BreakShot model."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from breakshot import FRAME, Stream
from breakshot_bounded_export import HISTORIES, STEP_FRAMES
from local_graphs import Graphs, digest

THRESHOLD = .75


def open_bounded(root, artifact, backend):
    sys.path.insert(0, str(root))
    from audit_slice_stream import sources  # also selects the pinned frontend modules
    from native import ncs1_paths, windows_usb_identity
    from tiny_frontend import frame, magnitudes

    config = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    history = config["history_frames"]
    model = artifact / "model.onnx"
    if history not in HISTORIES or digest(model) != config["onnx_sha256"] or config["block_frames"] != STEP_FRAMES:
        raise ValueError("The bounded graph differs from its export")

    def prepare():
        identity = windows_usb_identity("ncs1")
        ncs1_paths.setup()
        return identity

    graphs = Graphs(backend, prepare)
    predict = graphs.load(model, artifact / "ir/model", output="cell_probability", packed=True)
    total = history + STEP_FRAMES

    def posterior(pcm, earlier, previous_context):
        features, real = frame(np.concatenate((earlier, pcm)))
        offset = history - len(earlier) // FRAME
        framed = np.zeros((total, 576), np.float32)
        framed[offset:offset + real] = features[:real]
        framed[offset, :64] = previous_context
        spectrum = magnitudes(framed)
        packet = np.zeros((1, 130, total, 4), np.float32)
        packet[:, :129] = spectrum
        packet[0, 129, offset:offset + real, 0] = 1.0
        output = predict({"packet": packet}).reshape(-1)
        if output.shape != (total,) or not np.isfinite(output).all():
            raise RuntimeError("The bounded graph returned an invalid timeline")
        return output[history:(offset + real)]

    return Stream(posterior, onset=THRESHOLD, block=STEP_FRAMES * FRAME, history_samples=history * FRAME), graphs.identity


def timeline(root, artifact, backend, opener=open_bounded):
    stream, identity = opener(root, artifact, backend)
    from audit_slice_stream import sources
    from tiny_frontend import load_wave

    raw, trace, times = [], [], []
    infer = stream.posterior

    def observe(*packet):
        y = infer(*packet)
        raw.extend(y.tolist())
        return y

    stream.posterior = observe
    for label, file, span in sources():
        stream.reset()
        cursor = len(raw)
        pcm = np.around(load_wave(file)[:span] * 32768).astype(np.int16)
        for at in range(0, len(pcm), stream.block):
            start = perf_counter_ns()
            stream.push(pcm[at:at+stream.block])
            if len(pcm)-at >= stream.block:
                times.append((perf_counter_ns()-start)/1e6)
        stream.flush()
        trace.append((label, len(raw) - cursor))
    return np.asarray(raw, dtype=np.float32), trace, float(np.percentile(times, 95)), identity


def compare(candidate, control):
    if candidate.shape != control.shape:
        raise ValueError("The bounded and control timelines differ in shape")
    diff = np.abs(candidate-control)
    decisions = int(np.sum((candidate >= THRESHOLD) == (control >= THRESHOLD)))
    p95 = float(np.percentile(diff, 95))
    return {"frames": len(diff), "same_at_onset": decisions, "posterior_p95": p95,
            "posterior_max": float(diff.max()), "passed": decisions/len(diff) >= .999 and p95 <= .017}


def save(path, report):
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def screen(root, folder, carried):
    with np.load(carried, allow_pickle=False) as data:
        reference = data["timeline"][0]
        meta = json.loads(str(data["meta"]))
    ordered = [(v["id"], v["frames"]) for v in meta]
    reports = {}
    for history in HISTORIES:
        model = folder / str(history)
        data, events, p95, _ = timeline(root, model, "cpu")
        if ordered != events:
            raise ValueError("Carried and finite graphs replayed different recordings")
        check = {**compare(data, reference), "query_p95_ms": p95}
        reports[str(history)] = check
        with (model / "development-cpu.npy").open("xb") as file:
            np.save(file, data)
        print(history, check, flush=True)
    eligible = [h for h in HISTORIES if reports[str(h)]["passed"]]
    best = min(eligible) if eligible else max(HISTORIES, key=lambda h: (
        reports[str(h)]["same_at_onset"], -reports[str(h)]["posterior_p95"]))
    save(folder / "selection.json", {"reports": reports, "history": best,
                                     "passes_approximation": bool(eligible), "recordings": ordered,
                                     "carried_cpu_sha256": digest(carried)})


def verify(root, folder):
    here = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    model = folder / str(here["history"])
    data, events, p95, identity = timeline(root, model, "ncs1")
    if [list(x) for x in events] != here["recordings"]:
        raise ValueError("The CPU and native comparisons replayed different recordings")
    control = np.load(model / "development-cpu.npy", allow_pickle=False)
    record = {**identity, **compare(data, control), "history": here["history"],
              "processing_p95_ms": p95, "selection_sha256": digest(folder / "selection.json"),
              "onnx_sha256": digest(model / "model.onnx"), "ir_bin_sha256": digest(model / "ir/model.bin")}
    save(model / "development-ncs1.json", record)
    print(record, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("cpu", "ncs1"))
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--carried", type=Path)
    a = cli.parse_args()
    if a.mode == "cpu":
        if not a.carried:
            cli.error("CPU selection requires --carried")
        screen(a.root, a.folder, a.carried)
    else:
        verify(a.root, a.folder)


if __name__ == "__main__":
    main()
