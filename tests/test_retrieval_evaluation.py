"""Tests for the independent retrieval evaluation's overlap and ranking rules."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[1] / "labs" / "shave_models"


@pytest.fixture()
def evaluator(monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.syspath_prepend(str(LAB))
    return importlib.import_module("eval_retrieval")


def test_rank_metrics_use_all_relevant_documents_and_stable_id_order(evaluator):
    index = [evaluator.Sample(f"d{i:02}", "text", ("text",), "x", "index") for i in range(15)]
    scores = np.ones(15)
    relevant = {row.id for row in index[2:]}
    result = evaluator.rank_metrics(scores, index, relevant)

    assert result["recall_at_10"] == 8 / 13
    assert result["hit_at_10"] == 1
    assert result["reciprocal_rank_at_10"] == 1 / 3
    assert result["top_document_ids"] == [row.id for row in index[:10]]


def test_evaluation_reports_overlap_and_unanswerable_queries(evaluator, tmp_path):
    bedroom = [{"tool": "lights.off", "room": "bedroom"}]
    kitchen = [{"tool": "lights.off", "room": "kitchen"}]
    fixtures = tmp_path / "plan.jsonl"
    index = tmp_path / "index.jsonl"
    queries = tmp_path / "queries.jsonl"

    def write_plan(path, split, rows):
        records = [
            {"id": sample_id, "text": text, "calls": calls, "split": split}
            for sample_id, text, calls in rows
        ]
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    write_plan(fixtures, "train", [
        ("train-a", "Turn off the lights", bedroom),
        ("train-b", "Good morning", []),
    ])
    write_plan(index, "index", [
        ("doc-a", "Disable the bedroom lamps", bedroom),
        ("doc-b", "Disable the kitchen lamps", kitchen),
    ])
    write_plan(queries, "test", [
        ("query-a", "TURN OFF the lights!", bedroom),
        ("query-b", "disable the bedroom lamps.", bedroom),
        ("query-c", "Cancel the alarm", [{"tool": "alarm.cancel"}]),
        ("query-d", "Lights out in the bedroom", bedroom),
        ("query-e", "Lights out in the bedroom", bedroom),
        ("query-f", "Extinguish the lamps", bedroom),
        ("query-g", "Extinguish the lamps", kitchen),
        ("doc-b", "Do not leave the kitchen lamps on", kitchen),
    ])

    result = evaluator.evaluate(tmp_path, LAB / "bundles" / "retrieval", index, queries)
    assert result["queries"]["excluded_query_ids"] == {
        "doc-b": "train_or_index_id_overlap",
        "query-a": "train_text_overlap",
        "query-b": "index_text_overlap",
        "query-c": "no_relevant_document",
        "query-e": "repeated_text",
        "query-f": "ambiguous_text",
        "query-g": "ambiguous_text",
    }
    assert len(result["cases"]) == 1
    assert result["cases"][0]["relevant_document_ids"] == ["doc-a"]
    assert result["acceptance"]["release_gates_pass"] is False
