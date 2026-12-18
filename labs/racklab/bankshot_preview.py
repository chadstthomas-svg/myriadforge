"""Build and verify the redistributable BankShot research preview."""
import argparse
import json
from pathlib import Path
import shutil

from local_graphs import digest


VERSION = "0.1.0-preview"
RUNTIME = Path(__file__).resolve().parent
RUNTIME_MODULES = ("bankshot.py", "bankshot_device.py", "bankshot_rank.py", "bankshot_tokens.py",
                   "bankshot_vehicle.py", "local_graphs.py", "bankshot_trials.py",
                   "bankshot_field_replay.py", "metrics.py", "acceptance.py", "spec.json")


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def model(source, selected, destination):
    for name in ("model.onnx", "ir/model.xml", "ir/model.bin"):
        copy(source / name, destination / name)
    for name in selected:
        copy(source / name, destination / name)


def build(catalog, runs, field, output):
    output.mkdir()
    for module in RUNTIME_MODULES:
        copy(RUNTIME / module, output / "runtime" / module)
    copy(RUNTIME.parents[1] / "LICENSE", output / "LICENSE")
    for name in ("corpus.jsonl", "freeze.json", "FRIGATE-LICENSE", "context-v2/wordpiece-vocab.json",
                 "context-v2/token-table.npy", "osha-letters-v1/glossary.json",
                 "owner-reports-training-v1/freeze.json", "owner-reports-training-v1/vehicle_prefix.py"):
        copy(catalog / name, output / "catalog" / name)
    section = "context-v2/section-reranker"
    for name in ("lexical_index.py", "sparse_index.py", "pair_features.py", "full-lexical.npz",
                 "full-terms.json", "support-lexical.npz", "support-terms.json"):
        copy(catalog / section / name, output / "catalog" / section / name)
    for relative in (section, "context-v2/student-token-sum", "owner-reports-training-v1"):
        model(catalog / relative, (), output / "catalog" / relative)
    model(runs / "vehicle-residual", ("training.json", "physical-scoped.json"), output / "heads/vehicle")
    for domain in ("manufacturing", "store_security"):
        relative = Path("section-heads") / domain
        model(runs / "bankshot-vnext" / relative, ("training.json", "ir/build.json"),
              output / "heads/sections" / domain)

    evidence = runs / "bankshot-vnext"
    copy(field, output / "examples/cases.json")
    native = evidence / "field-diagnosed-ncs1.json"
    for name, backend in ((native, "ncs1"), (evidence / "field-preview-cpu.json", "cpu")):
        report = json.loads(name.read_bytes())
        if report["case_manifest_sha256"] != digest(field) or report["backend"] != backend:
            raise ValueError("Examples do not match their measured replay")
        copy(name, output / "examples" / (backend + "-results.json"))
    copy(evidence / "comparison-summary.json", output / "measurements/development-comparison.json")
    copy(evidence / "residual-policy-development.json", output / "measurements/abstention-development.json")
    copy(evidence / "intake-reviewed.json", output / "measurements/source-intake.json")


def seal(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix != ".pyc" and not path.name.startswith("."):
            files[path.relative_to(root).as_posix()] = {"sha256": digest(path), "bytes": path.stat().st_size}
    packet = {"version": VERSION, "kind": "research preview",
              "independent_release_acceptance": "pending", "files": files}
    with (root / "release.json").open("x", encoding="utf-8") as stream:
        json.dump(packet, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return files


def verify(root):
    packet = json.loads((root / "release.json").read_bytes())
    if packet["version"] != VERSION or packet["independent_release_acceptance"] != "pending":
        raise ValueError("Unexpected release label")
    for name, file in packet["files"].items():
        path = (root / name).resolve()
        if (root.resolve() not in path.parents or path.stat().st_size != file["bytes"]
                or digest(path) != file["sha256"]):
            raise ValueError("Bundle integrity error: " + name)
    return len(packet["files"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("build")
    for name in ("catalog", "runs", "cases", "output"):
        pack.add_argument(name, type=Path)
    for name in ("seal", "verify"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.command == "build":
        build(args.catalog, args.runs, args.cases, args.output)
    elif args.command == "seal":
        print("Sealed", len(seal(args.output)), "research preview files")
    else:
        print("Verified", verify(args.output), "preview files")
