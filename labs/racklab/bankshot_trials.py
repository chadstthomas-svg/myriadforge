"""Prepare separate development cases and compare BankShot ranking changes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from bankshot import DOMAINS, normalize, open_search
from bankshot_rank import source_id
from local_graphs import digest
from metrics import paired_lower


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fold(group):
    lane = int.from_bytes(sha256(("bankshot-dev/2/" + group).encode()).digest()[:2], "big") % 10
    return "fit" if lane < 6 else ("select" if lane < 8 else "calibrate")


def prepare(root, output):
    filenames = (
        "queries.jsonl", "osha-letters-v1/queries.jsonl",
        "community-v1/queries.jsonl", "owner-reports-v1/queries.jsonl",
    )
    catalog = {row["id"]: source_id(row) for row in read_rows(root / "corpus.jsonl")}
    cases = []
    known = {}
    for name in filenames:
        for item in read_rows(root / name):
            judged = item.get("relevant") or item.get("standards") or [item["guide"]]
            targets = sorted({catalog.get(target, target) for target in judged})
            text = item["text"]
            domain = item["domain"]
            key = (domain, normalize(text))
            if key in known:
                continue
            known[key] = True
            sources = [domain + ":" + target for target in targets]
            vehicle = item.get("vehicle")
            if vehicle:
                family = domain + ":" + normalize(" ".join(vehicle[1:]))
                sources.append(family)
            cases.append({
                "id": item["id"], "domain": domain, "label": "answerable",
                "text": text, "targets": targets, "sources": sources,
                "source_kind": "legacy" if name != "queries.jsonl" else "authored",
                "vehicle": vehicle if vehicle and int(sha256(item["id"].encode()).hexdigest()[-1], 16) < 8 else None,
            })
    # Keep connected targets and vehicle families on the same side of all splits.
    parents = {}

    def parent(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for case in cases:
        for key in case["sources"][1:]:
            a, b = sorted((parent(case["sources"][0]), parent(key)))
            parents[b] = a
    for case in cases:
        case["group"] = parent(case.pop("sources")[0])
        case["fold"] = fold(case["group"])
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Development manifests contain duplicate IDs")
    write_json(output, {
        "scope": "development only",
        "source_sha256s": {name: digest(root / name) for name in filenames},
        "cases": cases,
    })
    print(Counter((row["domain"], row["fold"]) for row in cases), flush=True)


def expansion_terms(root, manifest, output):
    manifest_data = json.loads(manifest.read_bytes())
    if manifest_data["scope"] != "development only":
        raise ValueError("Document expansion only accepts development cases")
    rows = read_rows(root / "corpus.jsonl")
    by_source = defaultdict(list)
    for index, row in enumerate(rows):
        by_source[source_id(row)].append(index)
    counts = defaultdict(Counter)
    weak_terms = set("about after again also could effect find have help need only please should that their them there these this when where which while will with would".split())
    for case in manifest_data["cases"]:
        if case["fold"] != "fit":
            continue
        tokens = set(normalize(case["text"]).split())
        for target in case["targets"]:
            items = by_source[target]
            if not items:
                continue
            # Expand the representative section with the most title overlap.
            def overlap(index):
                return len(tokens.intersection(normalize(rows[index]["title"]).split()))

            row = rows[max(items, key=overlap)]
            anchors = set(normalize(row.get("page_title", row["title"])).split())
            original = set(normalize(row["title"] + " " + row["text"]).split())
            for anchor in anchors & tokens - weak_terms:
                if len(anchor) >= 4 and anchor.isalpha():
                    for term in tokens - original - weak_terms:
                        if len(term) >= 4 and term.isalpha():
                            counts[(case["domain"], anchor, term)][target] += 1
    aliases = defaultdict(Counter)
    for (domain, anchor, term), sources in counts.items():
        if len(sources) >= 2:
            aliases[(domain, anchor)][term] = len(sources)
    glossary = json.loads((root / "osha-letters-v1/glossary.json").read_bytes())
    verified = defaultdict(list)
    for term, entry in glossary["entries"].items():
        canonical = normalize(term)
        if " " not in canonical:
            verified["cfr/" + entry["standard"]].append(canonical)
    terms = {}
    for row in rows:
        bag = Counter()
        for anchor in sorted(set(normalize(row.get("page_title", row["title"])).split())):
            bag.update(aliases[(row["domain"], anchor)])
        for alias in verified.get(row["id"], ()):
            bag[alias] += 100
        original = set(normalize(row["title"] + " " + row["text"]).split())
        chosen = sorted(bag.keys() - original, key=lambda term: (-bag[term], term))
        if chosen:
            terms[row["id"]] = chosen[:8]
    write_json(output, {"catalog_sha256": digest(root / "corpus.jsonl"),
                        "development_sha256": digest(manifest), "terms": terms})
    print("Expanded documents", len(terms), flush=True)


def get_case_rows(manifest, splits, domain):
    data = json.loads(manifest.read_bytes())
    if data["scope"] != "development only":
        raise ValueError("Development trials require a development-only manifest")
    return [row for row in data["cases"] if row["fold"] in splits and (not domain or row["domain"] == domain)]


def trace_outcome(case, workflow, result, trace):
    expected = set(case["targets"])
    ids = [hit["id"] for hit in result["hits"]]
    rank = next((index for index, hit in enumerate(ids, 1) if hit in expected), None)
    if rank is not None:
        return rank, "hit"
    if not expected & set(workflow.rank.sources):
        return None, "absent_from_catalog"
    vehicle = case.get("vehicle")
    if vehicle:
        year, make, model = vehicle
        scope = workflow.catalog.vehicles.get((str(year), normalize(make), normalize(model)), [])
    else:
        scope = workflow.catalog.domains[case["domain"]]
    if not any(workflow.rank.sources[index] in expected for index in scope):
        return None, "outside_scope"
    if "candidates" not in trace:
        return None, "direct_route_miss"
    if not any(workflow.rank.sources[index] in expected for index in trace["candidates"]):
        return None, "absent_from_candidates"
    if result["status"] != "found":
        return None, "abstained"
    return None, "below_top10"


def peak_host_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        measure = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        measure.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        values = MemoryCounters()
        values.length = ctypes.sizeof(values)
        if not measure(kernel.GetCurrentProcess(), ctypes.byref(values), values.length):
            return None
        return values.peak_working_set
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def footprint(root, graphs, expansions):
    index = root / "context-v2/section-reranker"
    indexes = [index / (scope + suffix) for scope in ("full", "support")
               for suffix in ("-terms.json", "-lexical.npz")]
    if expansions:
        indexes.append(expansions)
    size = {
        "loaded_graphs_bytes": sum(path.stat().st_size for path in graphs.artifact_paths),
        "host_lexical_index_bytes": sum(path.stat().st_size for path in indexes),
        "source_catalog_bytes": (root / "corpus.jsonl").stat().st_size,
    }
    return {**size, "measured_artifacts_bytes": sum(size.values()), "peak_host_bytes": peak_host_bytes()}


def replay(root, manifest, output, args):
    cases = get_case_rows(manifest, args.fold, args.domain)
    if not cases:
        raise ValueError("No matching development cases")
    start = perf_counter_ns()
    workflow = open_search(root, args.backend, ranking=args.ranking,
                           guide_cap=args.guide_cap, expansions=args.expansions,
                           dealership_ranker=args.dealership_ranker, policy=args.policy,
                           residuals=args.residuals)
    startup_ms = (perf_counter_ns() - start) / 1e6
    rows = []
    for case in cases[:16]:
        workflow.search(case["text"], case["domain"], case.get("vehicle"))
    for case in cases:
        trace = {}
        inputs = case["text"], case["domain"], case.get("vehicle")
        timed = []
        for _ in range(args.repeats):
            start = perf_counter_ns()
            result = workflow.search(*inputs)
            timed.append((perf_counter_ns() - start) / 1e6)
        traced_result = workflow.search(*inputs, trace=trace)
        if result != traced_result:
            raise RuntimeError("Tracing changed the result")
        rank, outcome = trace_outcome(case, workflow, result, trace)
        rows.append({"id": case["id"], "group": case["group"], "domain": case["domain"],
                     "source_kind": case["source_kind"], "vehicle": bool(case.get("vehicle")),
                     "rank": rank, "outcome": outcome, "requests_ms": timed,
                     "status": result["status"], "path": result["path"],
                     "top10": [hit["id"] for hit in result["hits"]],
                     "policy_features": trace.get("policy_features"), "stage_ms": trace.get("stage_ms")})
    summary = summarize(rows)
    record = {
        **workflow.rank.graphs.identity, "scope": "development only", "startup_ms": startup_ms,
        "footprint": footprint(root, workflow.rank.graphs, args.expansions),
        "ranking": args.ranking, "guide_cap": args.guide_cap,
        "expansions_sha256": digest(args.expansions) if args.expansions else None,
        "dealership_ranker_sha256": digest(args.dealership_ranker / "model.onnx") if args.dealership_ranker else None,
        "catalog_sha256": workflow.catalog.revision, "manifest_sha256": digest(manifest),
        "summary": summary, "cases": rows,
    }
    write_json(output, record)
    print(json.dumps(summary, indent=2), flush=True)


def summarize(rows):
    output = {}
    for domain in DOMAINS:
        subset = [row for row in rows if row["domain"] == domain]
        if not subset:
            continue
        ranks = [row["rank"] for row in subset]
        output[domain] = {
            "cases": len(subset),
            "hit10": sum(rank is not None for rank in ranks),
            "hit1": ranks.count(1),
            "mrr10": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
            "p95_ms": float(np.percentile([value for row in subset for value in row["requests_ms"]], 95)),
            "outcomes": dict(Counter(row["outcome"] for row in subset)),
        }
        scorer = [row["stage_ms"]["scorer"] for row in subset if row.get("stage_ms") and "scorer" in row["stage_ms"]]
        if scorer:
            output[domain]["traced_scorer_p95_ms"] = float(np.percentile(scorer, 95))
    return output


def compare(control, trial):
    control = json.loads(control.read_bytes())
    trial = json.loads(trial.read_bytes())
    if any(control[key] != trial[key] for key in ("manifest_sha256", "catalog_sha256")):
        raise ValueError("The controls and candidate must use the same data")
    index = {row["id"]: row for row in control["cases"] if row["domain"] in trial["summary"]}
    if set(index) != {row["id"] for row in trial["cases"]}:
        raise ValueError("Controls and trial have different case IDs")
    for domain in trial["summary"]:
        matched = [(index[row["id"]], row) for row in trial["cases"] if row["domain"] == domain]
        gains = [(1 / after["rank"] if after["rank"] else 0.0) -
                 (1 / before["rank"] if before["rank"] else 0.0)
                 for before, after in matched]
        groups = [after["group"] for _, after in matched]
        print(domain, json.dumps({"mrr_delta": float(np.mean(gains)),
                                  "lower95": paired_lower(groups, gains, [1] * len(gains)),
                                  "hit10_delta": trial["summary"][domain]["hit10"] - control["summary"][domain]["hit10"],
                                  "control_p95": control["summary"][domain]["p95_ms"],
                                  "trial_p95": trial["summary"][domain]["p95_ms"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("root", type=Path)
    build.add_argument("output", type=Path)
    for command in ("expand", "replay"):
        sub = commands.add_parser(command)
        sub.add_argument("root", type=Path)
        sub.add_argument("manifest", type=Path)
        sub.add_argument("output", type=Path)
    sub.add_argument("--backend", choices=("cpu", "ncs1"), required=True)
    sub.add_argument("--ranking", choices=("incumbent", "scoped", "fusion", "lexical", "semantic"), required=True)
    sub.add_argument("--fold", nargs="+", default=["select"])
    sub.add_argument("--domain", choices=DOMAINS)
    sub.add_argument("--repeats", type=int, default=3)
    sub.add_argument("--guide-cap", type=int)
    sub.add_argument("--expansions", type=Path)
    sub.add_argument("--dealership-ranker", type=Path)
    sub.add_argument("--policy", type=Path)
    sub.add_argument("--residuals", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("control", type=Path)
    comparison.add_argument("trial", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.output)
    elif args.command == "expand":
        expansion_terms(args.root, args.manifest, args.output)
    elif args.command == "replay":
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        replay(args.root, args.manifest, args.output, args)
    else:
        compare(args.control, args.trial)


if __name__ == "__main__":
    main()
