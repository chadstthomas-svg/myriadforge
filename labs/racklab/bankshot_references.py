"""Matched CPU search controls and a pinned MiniLM teacher for BankShot."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns

import numpy as np

from bankshot import Catalog, Search, normalize
from bankshot_trials import get_case_rows, read_rows, summarize, write_json
from local_graphs import digest

MINILM = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
BGE = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
RERANK_LIMIT = 40


def pinned_snapshot(repo, revision):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, token=False, local_files_only=True))


class MiniLM:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = pinned_snapshot("cross-encoder/ms-marco-MiniLM-L6-v2", MINILM)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
        self.device = device
        self.torch = torch
        self.bytes = (path / "model.safetensors").stat().st_size

    @staticmethod
    def passage(row):
        title = row.get("page_title", row["title"])
        heading = row.get("heading", "")
        return title + " " + heading + " " + row["text"]

    def score(self, query, rows):
        blocks = []
        with self.torch.inference_mode():
            for first in range(0, len(rows), 16):
                text = [self.passage(row) for row in rows[first:first + 16]]
                encoded = self.tokenizer([query] * len(text), text, return_tensors="pt", padding=True,
                                         truncation=True, max_length=192).to(self.device)
                blocks.append(self.model(**encoded).logits[:, 0].cpu().numpy())
        return np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float32)


class Lexical:
    def __init__(self, rows):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE search_index USING fts5(heading, body, tokenize='unicode61')")
        self.db.executemany(
            "INSERT INTO search_index(rowid,heading,body) VALUES(?,?,?)",
            ((i + 1, row.get("heading", row["title"]), row["text"]) for i, row in enumerate(rows)),
        )
        self.db.commit()
        self.index_bytes = self.db.execute("PRAGMA page_count").fetchone()[0] * self.db.execute("PRAGMA page_size").fetchone()[0]

    def candidates(self, text, scope):
        terms = tuple(dict.fromkeys(normalize(text).split()))[:192]
        if not terms:
            return []
        query = " OR ".join('"' + term + '"' for term in terms)
        statement = ("SELECT rowid FROM search_index WHERE search_index MATCH ? "
                     "ORDER BY bm25(search_index, 2.0, 1.0), rowid")
        allowed = {index + 1 for index in scope}
        ranked = (row[0] - 1 for row in self.db.execute(statement, (query,)) if row[0] in allowed)
        return list(islice(ranked, 100))


class Dense:
    def __init__(self, root):
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = pinned_snapshot("BAAI/bge-small-en-v1.5", BGE)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self.torch = torch
        self.bytes = (path / "model.safetensors").stat().st_size
        with np.load(root / "bge-reference-embeddings.npz", allow_pickle=False) as cache:
            if str(cache["freeze"]) != digest(root / "freeze.json") or str(cache["revision"]) != BGE:
                raise ValueError("BGE document embedding provenance mismatch")
            self.index = cache["docs"]

    def candidates(self, text, scope):
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with self.torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state[:, 0]
            query = self.torch.nn.functional.normalize(hidden, dim=1).numpy().reshape(-1)
        ids = np.asarray(scope, dtype=np.int64)
        ranked = self.index[ids] @ query
        return ids[np.lexsort((ids, -ranked))[:100]].tolist()


def benchmark(root, manifest, output, name, fold):
    import psutil

    catalog = Catalog(read_rows(root / "corpus.jsonl"), digest(root / "corpus.jsonl"))
    if name != "fts5":
        import torch
        torch.set_num_threads(1)
    start = perf_counter_ns()
    model_bytes = 0
    revision = None
    if name == "bge":
        engine = Dense(root)
        index_bytes, model_bytes, revision = engine.index.nbytes, engine.bytes, BGE
        candidates = engine.candidates
    else:
        engine = Lexical(catalog.rows)
        index_bytes = engine.index_bytes
        candidates = engine.candidates
        if name == "minilm":
            teacher = MiniLM("cpu")
            model_bytes, revision = teacher.bytes, MINILM

            def candidates(text, scope):
                ids = np.asarray(engine.candidates(text, scope)[:RERANK_LIMIT], dtype=np.int64)
                scores = teacher.score(text, [catalog.rows[index] for index in ids])
                return ids[np.lexsort((ids, -scores))].tolist()

    workflow = Search(catalog, lambda text, domain, scope, vehicle: (name, candidates(text, scope)))
    startup_ms = (perf_counter_ns() - start) / 1e6
    cases = get_case_rows(manifest, [fold], None)
    for row in cases[:8]:
        workflow.search(row["text"], row["domain"], row.get("vehicle"))
    results = []
    for case in cases:
        start = perf_counter_ns()
        result = workflow.search(case["text"], case["domain"], case.get("vehicle"))
        request_ms = (perf_counter_ns() - start) / 1e6
        hits = [item["id"] for item in result["hits"]]
        rank = next((i for i, hit in enumerate(hits, 1) if hit in case["targets"]), None)
        results.append({"id": case["id"], "domain": case["domain"], "group": case["group"], "rank": rank,
                        "status": result["status"], "path": result["path"], "top10": hits,
                        "outcome": "hit" if rank is not None else "miss", "requests_ms": [request_ms]})
    memory = psutil.Process().memory_info()
    report = {"scope": "development only", "backend": "cpu", "ranking": name, "revision": revision,
              "manifest_sha256": digest(manifest), "catalog_sha256": catalog.revision,
              "startup_ms": startup_ms, "peak_host_bytes": getattr(memory, "peak_wset", None),
              "model_bytes": model_bytes, "index_bytes": index_bytes, "cases": results,
              "summary": summarize(results)}
    write_json(output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=("fts5", "bge", "minilm"))
    parser.add_argument("--fold", default="select", choices=("fit", "select", "calibrate"))
    args = parser.parse_args()
    benchmark(args.root, args.manifest, args.output, args.mode, args.fold)
