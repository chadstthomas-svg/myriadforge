"""Measure a frozen BankShot scorer on CPU or a physical NCS1."""

from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np

LAB = Path(__file__).resolve().parent
from features import text_features

sys.path.insert(0, str(LAB / "boolean"))
from benchmark_batch_heads import windows_usb_identity


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def p(values):
    return {"p50_ms": float(np.percentile(values,50)), "p95_ms": float(np.percentile(values,95))}


def rank(scores,document_ids,k=10,reference_range=None):
    if scores.shape != (len(document_ids),) or not np.isfinite(scores).all():
        raise ValueError("Invalid score vector")
    if reference_range and reference_range[1] - reference_range[0] > .001 and np.ptp(scores) == 0:
        raise RuntimeError("The device returned a constant score vector for a nonconstant reference")
    return [document_ids[j] for j in np.argsort(-scores,kind="stable")[:k]]


def key(row):
    return json.dumps(row["calls"],sort_keys=True,separators=(",",":"))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",type=Path)
    cli.add_argument("--device",choices=("CPU","MYRIAD"),required=True)
    cli.add_argument("--fixtures", type=Path, required=True, help="Path to the training fixture plan.jsonl")
    cli.add_argument("--index", type=Path, help="Separate candidate plan")
    cli.add_argument("--queries", type=Path, help="Separate held-out query plan")
    cli.add_argument("--out", type=Path, help="Report file (defaults to a new report inside the stage)")
    cli.add_argument("--toolchain", type=Path, default=LAB.parents[1] / "tools" / "ncs1")
    a=cli.parse_args()
    if (a.index is None) != (a.queries is None):
        cli.error("Supply both --index and --queries, or neither")
    index_path = a.index or a.fixtures
    query_path = a.queries or a.fixtures
    s=a.stage
    manifest=read(s/"model.json")
    parity=read(s/"parity.json")
    document_ids=manifest["document_ids"]
    for path, field in [(a.fixtures, "fixtures_sha256"), (index_path, "index_plan_sha256"), (query_path, "query_plan_sha256")]:
        if sha(path) != parity[field]:
            raise ValueError("Unexpected fixture digest: {}".format(path))
    if sha(s / "model.onnx") != manifest["onnx_sha256"]:
        raise ValueError("Unexpected fused ONNX digest")
    def rows(path):
        return {item["id"]: item for item in
                (json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())}
    documents = rows(index_path)
    requests = documents if query_path == index_path else rows(query_path)
    relevant=defaultdict(set)
    for name in document_ids:
        relevant[key(documents[name])].add(name)
    queries = [(case["query_id"], case["reference"]["top_document_ids"], case.get("reference_raw_score_range"))
               for case in parity["cases"]]
    hardware=windows_usb_identity("ncs1") if a.device=="MYRIAD" else {}
    sys.path.insert(0, str(a.toolchain.resolve()))
    import ncs1_paths
    ncs1_paths.setup()
    from openvino.inference_engine import IECore, get_version
    core=IECore()
    xml=s/"ir/model.xml"
    binary=s/"ir/model.bin"
    net=core.read_network(model=str(xml),weights=str(binary))
    name=next(iter(net.input_info if hasattr(net, "input_info") else net.inputs))
    start=time.perf_counter_ns()
    executable=core.load_network(network=net,device_name=a.device,num_requests=1)
    setup_ms=(time.perf_counter_ns()-start)/1e6

    def score(text,reference_range):
        start=time.perf_counter_ns()
        x=text_features(text)[None,:]
        t1=time.perf_counter_ns()
        y=np.asarray(next(iter(executable.infer({name:x}).values()))).reshape(-1)
        t2=time.perf_counter_ns()
        ranking=rank(y,document_ids,reference_range=reference_range)
        end=time.perf_counter_ns()
        return ranking,[(t1-start)/1e6,(t2-t1)/1e6,(end-start)/1e6]

    for q,_,reference_range in queries:
        score(requests[q]["text"],reference_range)
    data={}
    for j in range(7):
        for q, gold, reference_range in queries if not j%2 else reversed(queries):
            actual,timing=score(requests[q]["text"],reference_range)
            true=relevant[key(requests[q])]
            info=data.setdefault(q,{"rank":actual, "reference":gold,
                "relevant_count":len(true), "recall_at_10":len(set(actual)&true)/len(true),
                "samples_ms":[]})
            assert info["rank"]==actual
            info["samples_ms"].append(timing)
    all_samples=np.array([time for x in data.values() for time in x["samples_ms"]])
    findings={
        "device":a.device,"physical_identity":hardware,"runtime":get_version(),
        "fixture_sha256":parity["fixtures_sha256"],"index_plan_sha256":parity["index_plan_sha256"],"query_plan_sha256":parity["query_plan_sha256"],"ir_xml_sha256":sha(xml),"ir_bin_sha256":sha(binary),
        "ir_bin_bytes":binary.stat().st_size,"index_rows":len(document_ids),
        "eligible_queries":len(data),"repeats_per_query":7,"load_ms":setup_ms,
        "metric_boundary":"batch-one text featurization, one fused graph, stable host top-10. No setup included.",
        "text_features":p(all_samples[:,0]),"graph":p(all_samples[:,1]),
        "text_to_top_10":p(all_samples[:,2]),
        "exact_order_top_10":sum(x["rank"]==x["reference"] for x in data.values()),
        "same_set_top_10":sum(set(x["rank"])==set(x["reference"]) for x in data.values()),
        "same_top1":sum(x["rank"][0]==x["reference"][0] for x in data.values()),
        "macro_recall_at_10":float(np.mean([x["recall_at_10"] for x in data.values()])),
        "cases":data,
    }
    report = a.out or s / "fp16-{}.json".format(a.device.lower())
    with report.open("x", encoding="utf-8") as f:
        json.dump(findings, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in findings.items() if k!="cases"}),flush=True)


if __name__=="__main__":
    main()

