"""Screen closed Frigate issues for source-backed guide judgments."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://api.github.com"
REPO = "blakeblackshear/frigate"
PII = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+|\b\d+\.\d+\.\d+\.\d+\b|password|credential|exploit|cve-", re.I)
GUIDE = re.compile(r"https://docs\.frigate\.video/[^\s)>\]\"']+")
TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}


def items(file):
    return list(map(json.loads, file.read_bytes().splitlines()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("catalog", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument("--keywords", nargs="+", default=("recording", "motion", "camera"))
    a = cli.parse_args()
    old = {int(r["number"]) for r in items(a.catalog / "community-v1/queries.jsonl")}
    for existing in a.exclude:
        source = json.loads(existing.read_text(encoding="utf-8"))
        old.update(int(r["id"].rsplit("-", 1)[-1]) for r in source["records"])
    known = {r["page"] for r in items(a.catalog / "corpus.jsonl") if r["domain"] == "store_security"}
    session = requests.Session()
    session.headers.update({"User-Agent": "RackLab-source-research/1.0", "Accept": "application/vnd.github+json"})
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504), raise_on_status=False,
    )))

    def request(path, params=None):
        return session.get(API + path, params=params, timeout=(8, 18))

    proposals = {}
    hashes = []
    search_failures = {}
    for keyword in a.keywords:
        reply = request("/search/issues", {"q": "repo:" + REPO + " is:issue is:closed docs.frigate.video " + keyword + " in:comments",
                                           "per_page": 60})
        if reply.status_code >= 500:
            search_failures[keyword] = reply.status_code
            continue
        reply.raise_for_status()
        hashes.append(sha256(reply.content).hexdigest())
        for r in reply.json()["items"]:
            title = r["title"].strip()
            if r["number"] in old or PII.search(title) or not 5 <= len(title.split()) <= 22 or r["comments"] > 30:
                continue
            proposals[r["number"]] = r
    if not hashes:
        raise RuntimeError("No Frigate issue searches completed")
    ordered = sorted(proposals, key=lambda n: sha256(("racklab-frigate-issue-screen/1/" + str(n)).encode()).digest())
    summary = Counter()
    screened = []
    for number in ordered[:54]:
        row = proposals[number]
        result = request("/repos/" + REPO + "/issues/{}/comments".format(number), {"per_page":30})
        if not result.ok:
            summary["source_request_failed"] += 1
            if result.status_code in (403, 429):
                break
            continue
        threads = result.json()
        pages = {}
        for c in threads:
            if c["author_association"] not in TRUSTED or c["created_at"] > row["closed_at"]:
                continue
            for url in GUIDE.findall(c.get("body") or ""):
                guide = urlsplit(url.rstrip(".,")).path.strip("/")
                if guide in known:
                    pages.setdefault(guide, []).append(c["html_url"])
        if len(pages) == 1:
            only = next(iter(pages))
            screened.append({"id": "frg-issue-{}".format(number), "domain": "store_security",
                             "source_kind": "real", "text": row["title"].strip(), "guide_candidate": only,
                             "source": row["html_url"], "response_links": sorted(set(pages[only])),
                             "comments_sha256": sha256(result.content).hexdigest(),
                             "status": "requires independent relevance review"})
            summary["single_catalog_guide"] += 1
        else:
            summary["ambiguous_or_missing_guide"] += 1
        if int(result.headers.get("x-ratelimit-remaining", "100")) < 4:
            summary["rate_limit_stop"] += 1
            break
    report = {"source": REPO, "keywords": a.keywords, "search_response_sha256": hashes,
              "search_failures": search_failures, "eligible_issue_titles": len(ordered),
              "screening": dict(summary), "records": screened}
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
