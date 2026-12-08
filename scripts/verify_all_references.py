#!/usr/bin/env python3
"""P0.1: Audit all manuscript references against live Crossref and arXiv APIs."""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "manuscript" / "src"))
import references  # noqa: E402

OUT_JSON = WS / "results" / "ncs_v2_rebuttal" / "reference_verification_62.json"
TIMEOUT = 15


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "SpinFlow-TS-RefAudit/1.0 (mailto:audit@example.org)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SpinFlow-TS-RefAudit/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read().decode("utf-8")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def verify_one(key: str, entry: str) -> dict[str, Any]:
    doi_m = re.search(r"https?://doi\.org/([^\s)]+)", entry)
    arx_m = re.search(r"https?://arxiv\.org/abs/([0-9]+\.[0-9]+)", entry)
    rec: dict[str, Any] = {"key": key, "entry": entry, "doi": None, "arxiv": None, "verified": False, "checks": []}

    if doi_m:
        doi = doi_m.group(1).rstrip(".,")
        rec["doi"] = doi
        try:
            data = _fetch_json("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe=""))
            msg = data.get("message", {})
            cr_title = (msg.get("title") or [""])[0]
            cr_authors = [a.get("family", "") for a in (msg.get("author") or [])]
            cr_container = (msg.get("container-title") or [""])[0]
            cr_vol = str(msg.get("volume") or "")
            cr_page = str(msg.get("page") or msg.get("article-number") or "")
            cr_year = None
            for k in ("published-print", "published-online", "issued", "created"):
                parts = (msg.get(k) or {}).get("date-parts") or []
                if parts and parts[0]:
                    cr_year = int(parts[0][0])
                    break
            first_author = cr_authors[0] if cr_authors else ""
            title_ok = any(w in _norm(entry) for w in _norm(cr_title).split()[:4] if len(w) > 3)
            author_ok = (not first_author) or (_norm(first_author) in _norm(entry))
            rec["crossref"] = {
                "title": cr_title,
                "first_author": first_author,
                "container": cr_container,
                "volume": cr_vol,
                "page": cr_page,
                "year": cr_year,
                "title_ok": title_ok,
                "author_ok": author_ok,
            }
            rec["checks"].append("crossref_ok" if (title_ok and author_ok) else "crossref_mismatch")
            if title_ok and author_ok:
                rec["verified"] = True
        except Exception as exc:
            rec["crossref_error"] = f"{type(exc).__name__}: {exc}"
            rec["checks"].append("crossref_error")

    if arx_m:
        aid = arx_m.group(1)
        rec["arxiv"] = aid
        try:
            xml_txt = _fetch_text(f"https://export.arxiv.org/api/query?id_list={aid}")
            root = ET.fromstring(xml_txt)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            ent = root.find("a:entry", ns)
            if ent is not None and ent.find("a:title", ns) is not None:
                arx_title = re.sub(r"\s+", " ", ent.find("a:title", ns).text or "").strip()
                arx_authors = [a.findtext("a:name", default="", namespaces=ns) for a in ent.findall("a:author", ns)]
                first_last = arx_authors[0].split()[-1] if arx_authors else ""
                title_ok = any(w in _norm(entry) for w in _norm(arx_title).split()[:4] if len(w) > 3)
                author_ok = (not first_last) or (_norm(first_last) in _norm(entry))
                rec["arxiv_meta"] = {
                    "title": arx_title,
                    "authors": arx_authors,
                    "title_ok": title_ok,
                    "author_ok": author_ok,
                }
                rec["checks"].append("arxiv_ok" if (title_ok and author_ok) else "arxiv_mismatch")
                if title_ok and author_ok:
                    rec["verified"] = True
        except Exception as exc:
            rec["arxiv_error"] = f"{type(exc).__name__}: {exc}"
            rec["checks"].append("arxiv_error")

    if not doi_m and not arx_m:
        # Venue/title Crossref search for conference papers without DOI
        q_title = entry.split(".")[1].strip() if "." in entry else entry
        try:
            data = _fetch_json("https://api.crossref.org/works?rows=1&query.bibliographic=" + urllib.parse.quote(q_title))
            items = data.get("message", {}).get("items", [])
            if items:
                msg = items[0]
                cr_title = (msg.get("title") or [""])[0]
                title_ok = len(set(_norm(cr_title).split()) & set(_norm(entry).split())) >= 4
                rec["crossref_search"] = {"title": cr_title, "doi": msg.get("DOI"), "title_ok": title_ok}
                rec["checks"].append("search_ok" if title_ok else "search_mismatch")
                rec["verified"] = bool(title_ok)
        except Exception as exc:
            rec["search_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def main() -> None:
    results = []
    for i, (k, v) in enumerate(references.REFS.items(), 1):
        rec = verify_one(k, v)
        results.append(rec)
        status = "OK" if rec["verified"] else "FAIL"
        print(f"[{i:02d}/{len(references.REFS)}] {k:<15s} {status} checks={rec['checks']}", flush=True)
        time.sleep(0.12)

    n_ok = sum(r["verified"] for r in results)
    summary = {"total": len(results), "verified": n_ok, "failed": [r["key"] for r in results if not r["verified"]], "records": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SUMMARY: {n_ok}/{len(results)} verified -> {OUT_JSON}")
    if summary["failed"]:
        print("FAILED:", summary["failed"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
