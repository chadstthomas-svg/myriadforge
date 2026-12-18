"""CPU retrieval comparison on the pinned official CQADupStack Android catalog."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

LAB=Path(__file__).resolve().parent
from eval_retrieval import load_model
from features import text_features

TOKEN=r"[\w']+"
CANDIDATES=100
RRF_K=40


def clean(text):
    return re.sub(r"\s+"," ",unescape(re.sub(r"<[^<>]*>"," ",text or ""))).strip().casefold()


def reader(path):
    table=pq.read_table(path,columns=["_id","title","text"])
    by_id={}
    for row in table.to_pylist():
        key=str(row["_id"])
        assert key not in by_id
        by_id[key]=(clean(row["title"]),clean(row["text"]))
    return by_id


def bm25(documents,queries):
    base=CountVectorizer(token_pattern=TOKEN,dtype=np.float32)
    d=base.fit_transform(documents).tocsr()
    q=base.transform(queries).tocsr()
    q.data.fill(1)
    length=np.asarray(d.sum(axis=1)).ravel()
    document_frequency=np.asarray((d>0).sum(axis=0)).ravel()
    idf=np.log1p((len(documents)-document_frequency+0.5)/(document_frequency+0.5)).astype(np.float32)
    weighted=d.copy()
    penalties=1.2*(.25+.75*length/length.mean())
    for i,p in enumerate(penalties):
        left,right=weighted.indptr[i:i+2]
        values=weighted.data[left:right]
        values*=2.2*idf[weighted.indices[left:right]]/(values+p)
    return q @ weighted.T


def ranks(matrix,dense=False):
    indices=[]
    for row in matrix:
        row=np.asarray(row).ravel() if dense else row.toarray().ravel()
        ordered=np.argsort(-row,kind="stable")[:CANDIDATES]
        if not dense:
            ordered=ordered[row[ordered]>0]
        indices.append(ordered.tolist())
    return indices


def fuse(*weighted_lists):
    outputs=[]
    for rows in zip(*(rankings for _,rankings in weighted_lists)):
        merged=defaultdict(float)
        for (weight,_), ranking in zip(weighted_lists,rows):
            for i,j in enumerate(ranking,1):
                merged[j]+=weight/(RRF_K+i)
        outputs.append(sorted(merged,key=lambda k:(-merged[k],k))[:CANDIDATES])
    return outputs


def encoder_scores(all_text,asked):
    session,digest=load_model(LAB/"bundles/retrieval")
    def encode(text):
        x=text_features(text)[None,:]
        return session.run(["embedding"],{"features":x})[0][0]
    query=np.stack([encode(s) for s in asked])
    corpus=np.stack([encode(s) for s in all_text])
    return ranks(query @ corpus.T,dense=True),digest


def evaluate(ranked,good):
    cut=ranked[:10]
    hits=[i for i,j in enumerate(cut,1) if j in good]
    return {"hits":len(hits),"relevant":len(good),"hit_at_10":bool(hits),
            "recall_at_10":len(hits)/len(good),"hit_at_1":1 in hits,
            "rr_at_10":1/hits[0] if hits else 0,
            "hit_at_100":bool(set(ranked)&good),
            "recall_at_100":len(set(ranked)&good)/len(good)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    root=a.root
    for name,meta in json.loads((root/"sources.json").read_text()).items():
        assert sha256((root/name).read_bytes()).hexdigest()==meta["sha256"]
    docs=reader(root/"corpus.parquet")
    queries=reader(root/"queries.parquet")
    with (root/"qrels.tsv").open(encoding="utf-8",newline="") as f:
        rel=defaultdict(set)
        for row in csv.DictReader(f,delimiter="\t"):
            if int(row["score"])>0:
                rel[row["query-id"]].add(row["corpus-id"])
    assert set(rel)==set(queries) and all(d in docs for ids in rel.values() for d in ids)
    document_ids=sorted(docs)
    query_ids=sorted(queries)
    idx={key:i for i,key in enumerate(document_ids)}
    targets=[{idx[d] for d in rel[q]} for q in query_ids]
    texts=[" ".join(docs[key]) for key in document_ids]
    titles=[docs[key][0] for key in document_ids]
    questions=[" ".join(queries[q]).strip() for q in query_ids]
    start=perf_counter()
    body=ranks(bm25(texts,questions))
    title=ranks(bm25(titles,questions))
    vector=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,max_features=100000,dtype=np.float32)
    index=vector.fit_transform(texts)
    char=ranks(vector.transform(questions)@index.T)
    combined=fuse((1.,body),(.60,title),(.65,char))
    print("lexical ranks done",round(perf_counter()-start,2),"seconds",flush=True)
    learned,digest=encoder_scores(texts,questions)
    outputs={"learned_v2":learned,"bm25":body,"bm25_title":title,"char_ngram":char,"lexical_fusion":combined}
    cases={}
    for i,q in enumerate(query_ids):
        good=targets[i]
        cases[q]={"judged":[document_ids[j] for j in sorted(good)],
                  "oracle_recall_at_10":min(10,len(good))/len(good),
                  "lanes":{model:{**evaluate(results[i],good),
                                  "top10":[document_ids[j] for j in results[i][:10]],
                                  "top100":[document_ids[j] for j in results[i]]}
                           for model,results in outputs.items()}}
    keys=["hit_at_10","recall_at_10","hit_at_1","rr_at_10","hit_at_100","recall_at_100"]
    summary={}
    for model in outputs:
        summary[model]={k:float(np.mean([case["lanes"][model][k] for case in cases.values()])) for k in keys}
        summary[model]["queries_with_full_recall_at_10"]=sum(case["lanes"][model]["recall_at_10"]==1 for case in cases.values())
    report={"scope":"Official public Android duplicate-question benchmark. Full corpus and all original relevance labels.",
            "queries":len(query_ids),"documents":len(document_ids),"v2_onnx_sha256":digest,
            "macro_oracle_recall_at_10":float(np.mean([c["oracle_recall_at_10"] for c in cases.values()])),
            "queries_with_more_than_10_judged":sum(len(t)>10 for t in targets),
            "summary":summary,"cases":cases}
    with (root/"baseline-results.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!="cases"}),flush=True)


if __name__=="__main__":
    main()
