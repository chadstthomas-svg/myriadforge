"""Replay the fixed BankShot editorial field cases and preserve the returned ranks."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bankshot import open_search
from bankshot_trials import trace_outcome
from local_graphs import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("catalog", type=Path)
    cli.add_argument("scoped_ranker", type=Path)
    cli.add_argument("cases", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", choices=("cpu", "ncs1"), required=True)
    cli.add_argument("--ranking", choices=("incumbent", "scoped"), default="scoped")
    cli.add_argument("--residuals", type=Path)
    args = cli.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Field cases need unique IDs")
    search = open_search(args.catalog, args.backend, dealership_ranker=args.scoped_ranker,
                         ranking=args.ranking, residuals=args.residuals)
    output = []
    for case in cases:
        params = (case["note"], case["domain"], case.get("vehicle"))
        warm = search.search(*params)
        durations = []
        for _ in range(7):
            start = perf_counter_ns()
            run = search.search(*params)
            durations.append((perf_counter_ns() - start) / 1e6)
            if run != warm:
                raise RuntimeError("A warmed replay changed the returned ranking")
        hits = warm["hits"]
        rank = next((i for i, hit in enumerate(hits, 1) if hit["id"] == case["expected"]), None)
        trace = {}
        search.search(*params, trace=trace)
        traced_rank, outcome = trace_outcome(
            {**case, "targets": [case["expected"]]}, search, warm, trace,
        )
        if traced_rank != rank:
            raise RuntimeError("Field replay diagnostics changed the expected rank")
        output.append({
            "id": case["id"],
            "path": warm["path"],
            "status": warm["status"],
            "target_rank": rank,
            "outcome": outcome,
            "hits": hits,
            "median_ms": median(durations),
            "requests": len(durations),
            "request_ms": durations,
        })
        print(case["id"], "rank", rank, "top hit", hits[0]["id"] if hits else None, flush=True)
    report = {
        **search.rank.graphs.identity,
        "case_manifest_sha256": digest(args.cases),
        "catalog_sha256": search.catalog.revision,
        "scope": "editorial examples",
        "ranking": args.ranking,
        "profile_sha256": search.profile_sha256,
        "vehicle_onnx_sha256": digest(args.scoped_ranker / "model.onnx"),
        "results": output,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
