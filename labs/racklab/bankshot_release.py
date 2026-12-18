"""Replay BankShot release candidates against a verified, frozen case set."""
import argparse
import json
from pathlib import Path
from time import monotonic, perf_counter_ns

from acceptance import SPEC, SPEC_PATH, artifacts_match
from bankshot import DOMAINS, open_search
from bankshot_cohort import validate_holdout
from bankshot_trials import read_rows, write_json
from local_graphs import digest
from metrics import bank


def read(path):
    return json.loads(path.read_bytes())


def in_freeze(folder, frozen, name, *, directory=False):
    path = (folder / name).resolve()
    if folder not in path.parents:
        raise ValueError("A replay path falls outside the evidence directory")
    relative = path.relative_to(folder).as_posix()
    if directory:
        included = any(file.startswith(relative + "/") for file in frozen["files"])
        for member in path.rglob("*"):
            if member.is_file() and member.suffix != ".pyc" and member.relative_to(folder).as_posix() not in frozen["files"]:
                raise ValueError(f"An evidence directory contains an unfrozen input: {member.name}")
    else:
        included = relative in frozen["files"]
    if not included:
        raise ValueError(f"A replay input was not frozen: {relative}")
    return path


def load_frozen(folder):
    folder = folder.resolve()
    frozen_path = folder / "freeze.json"
    frozen = read(frozen_path)
    if (frozen.get("model") != "bankshot" or frozen.get("launch_spec_sha256") != digest(SPEC_PATH)
            or not artifacts_match(frozen, folder, "bankshot")):
        raise ValueError("BankShot release artifacts do not match the freeze")
    config = read(in_freeze(folder, frozen, frozen["roles"]["selection"][0]))
    root = in_freeze(folder, frozen, config["catalog_root"], directory=True)
    corpus = in_freeze(folder, frozen, (root / "corpus.jsonl").relative_to(folder))
    contract = read_rows(in_freeze(folder, frozen, frozen["roles"]["contract"][0]))
    holdout = read_rows(in_freeze(folder, frozen, frozen["roles"]["holdout"][0]))
    prior = read(in_freeze(folder, frozen, config["development"]))["cases"]
    validate_holdout(holdout, prior, read_rows(corpus))
    return folder, frozen_path, frozen, config, root, contract, holdout


def open_lane(folder, frozen, root, config, lane):
    settings = config["lanes"][lane].copy()
    backend = settings.pop("backend")
    if backend != ("cpu" if lane == "cpu" else "ncs1"):
        raise ValueError(f"Unexpected runtime for the {lane} lane")
    for key, directory in (("policy", False), ("expansions", False),
                           ("dealership_ranker", True), ("residuals", True)):
        if settings.get(key) is not None:
            settings[key] = in_freeze(folder, frozen, settings[key], directory=directory)
    if lane == "candidate" and settings.get("policy") is None:
        raise ValueError("A frozen BankShot candidate needs a selected prose policy")
    return open_search(root, backend, **settings)


def case_request(search, row):
    return search.search(row["text"], row["domain"], row.get("vehicle"))


def replay(folder, output, lane, soak_seconds):
    folder, freeze_path, frozen, config, root, contract, holdout = load_frozen(folder)
    if soak_seconds and lane != "candidate":
        raise ValueError("Soak is recorded on the physical candidate lane only")
    search = open_lane(folder, frozen, root, config, lane)
    for row in holdout[:16]:
        case_request(search, row)
    checks = {domain: {"total": 0, "passed": 0} for domain in DOMAINS}
    for row in contract:
        checks[row["domain"]]["total"] += 1
        result = case_request(search, row)
        observed = [hit["id"] for hit in result["hits"]]
        if result["status"] == row["expected_status"] and observed == row["expected_ids"]:
            checks[row["domain"]]["passed"] += 1

    samples = {}
    for row in holdout:
        start = perf_counter_ns()
        result = case_request(search, row)
        elapsed = (perf_counter_ns() - start) / 1e6
        samples[row["id"]] = {"ms": elapsed, "status": result["status"],
                               "top10": [hit["id"] for hit in result["hits"]]}
    start = monotonic()
    complete = failed = 0
    while soak_seconds and monotonic() - start < soak_seconds:
        row = holdout[complete % len(holdout)]
        try:
            result = case_request(search, row)
            expected = samples[row["id"]]
            if result["status"] != expected["status"] or [hit["id"] for hit in result["hits"]] != expected["top10"]:
                failed += 1
        except (RuntimeError, ValueError):
            failed += 1
        complete += 1
        if failed:
            break
    report = {
        **search.rank.graphs.identity, "freeze_sha256": digest(freeze_path), "lane": lane,
        "contracts": checks, "samples": samples, "catalog_sha256": search.catalog.revision,
        "soak": {"seconds": monotonic() - start if soak_seconds else 0,
                 "requests": complete, "failed_requests": failed},
    }
    write_json(output, report)


def score(folder, files, output):
    _, freeze_path, _, _, _, _, holdout = load_frozen(folder)
    reports = [read(file) for file in files]
    if any(row["freeze_sha256"] != digest(freeze_path) for row in reports):
        raise ValueError("A replay used a different freeze")
    by_lane = {row["lane"]: row for row in reports}
    if len(by_lane) != 3 or set(by_lane) != {"candidate", "incumbent", "cpu"}:
        raise ValueError("Must provide exactly one replay from each frozen lane")
    for lane in ("candidate", "incumbent"):
        if (by_lane[lane].get("backend") != "ncs1"
                or by_lane[lane].get("device", {}).get("boot_usb_id") != "03E7:2150"):
            raise ValueError("Native lane does not have physical NCS1 evidence")
    if by_lane["cpu"].get("backend") != "cpu":
        raise ValueError("CPU control was measured on a different backend")
    result = bank(holdout, {lane: row["samples"] for lane, row in by_lane.items()})
    write_json(output, {"scope": "frozen ranking metrics", "freeze_sha256": digest(freeze_path),
                        "verticals": result, "replay_sha256s": {path.name: digest(path) for path in files}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("audit")
    check.add_argument("catalog", type=Path)
    check.add_argument("development", type=Path)
    check.add_argument("holdout", type=Path)
    capture = commands.add_parser("replay")
    capture.add_argument("folder", type=Path)
    capture.add_argument("output", type=Path)
    capture.add_argument("--lane", required=True, choices=("candidate", "incumbent", "cpu"))
    capture.add_argument("--soak-seconds", type=int, default=0)
    measure = commands.add_parser("score")
    measure.add_argument("folder", type=Path)
    measure.add_argument("output", type=Path)
    measure.add_argument("reports", type=Path, nargs=3)
    args = parser.parse_args()
    if args.action == "audit":
        validate_holdout(read_rows(args.holdout), read(args.development)["cases"], read_rows(args.catalog))
        print("BankShot holdout meets cohort counts and query and source-group independence checks")
    elif args.action == "replay":
        if args.soak_seconds < 0:
            parser.error("--soak-seconds must be nonnegative")
        replay(args.folder, args.output, args.lane, args.soak_seconds)
    else:
        score(args.folder, args.reports, args.output)
