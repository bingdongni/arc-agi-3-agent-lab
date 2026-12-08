"""Bounded, read-only research collection. No upload or submission methods."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
COMPETITION = "arc-prize-2026-arc-agi-3"
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024


def snapshot(name: str, source: str, payload: object) -> Path:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    record = {
        "source_url": source,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "payload_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "payload": payload,
    }
    target = ROOT / "evidence" / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def kaggle_api():
    from kaggle import api

    return api


def limited_retry(call):
    for attempt in range(4):
        try:
            return call()
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 429 or attempt == 3:
                raise
            try:
                delay = int(error.response.headers.get("Retry-After", 10 * 2**attempt))
            except ValueError:
                delay = 10 * 2**attempt
            if delay > 60:
                raise RuntimeError(f"Rate limit requires {delay}s; retry on a later invocation") from None
            print(f"Kaggle rate limit; respecting {delay}s backoff", flush=True)
            time.sleep(max(1, delay))


def topics(pages: int) -> None:
    api = kaggle_api()
    indexed: dict[int, dict] = {}
    total = None
    for page in range(1, pages + 1):
        response = api.competition_list_topics(COMPETITION, sort_by="new", page=page).to_dict()
        entries = response.get("topics", [])
        total = response.get("totalCount", total)
        added = 0
        for entry in entries:
            if entry["id"] not in indexed:
                added += 1
            indexed[entry["id"]] = entry
        if not added or (total is not None and len(indexed) >= total):
            break
    entries = sorted(indexed.values(), key=lambda x: x.get("postDate", ""), reverse=True)
    path = snapshot("topics", f"https://www.kaggle.com/competitions/{COMPETITION}/discussion", {
        "total_count": total, "retrieved_count": len(entries), "topics": entries,
    })
    print(f"topics: {len(entries)}/{total}; {path}")
    for item in entries:
        if item.get("postDate", "") >= "2026-09-11":
            print(f"{item['id']} [{item.get('votes', 0)} votes] {item['title']}")


def message(topic_id: int) -> None:
    api = kaggle_api()
    payload = limited_retry(lambda: api.competition_list_topic_messages(
        COMPETITION, topic_id, sort_by="old", page_size=100
    )).to_dict()
    path = snapshot(f"topic_{topic_id}", f"https://www.kaggle.com/competitions/{COMPETITION}/discussion/{topic_id}", payload)
    print(path)


def print_message(topic_id: int, limit: int) -> None:
    record = json.loads((ROOT / "evidence" / f"topic_{topic_id}.json").read_text(encoding="utf-8"))
    print(record["source_url"])
    def walk(items: list, depth: int = 0) -> None:
        for item in items:
            body = item.get("rawMarkdown") or BeautifulSoup(item.get("content", ""), "html.parser").get_text("\n", strip=True)
            print(f"[{item.get('postDate', '')}] depth={depth} votes={item.get('votes', 0)}\n{body[:limit]}\n")
            walk(item.get("replies", []), depth + 1)
    walk(record["payload"].get("messages", []))


def files() -> None:
    api = kaggle_api()
    entries = []
    seen = set()
    token = None
    for _ in range(20):
        response = api.competition_list_files(COMPETITION, page_token=token, page_size=100).to_dict()
        for item in response.get("files", []):
            if item["name"] not in seen:
                entries.append(item)
                seen.add(item["name"])
        token = response.get("nextPageToken")
        if not token:
            break
    total = sum(x.get("totalBytes", 0) for x in entries)
    snapshot("file_manifest", f"https://www.kaggle.com/competitions/{COMPETITION}/data", {
        "files": entries, "listed_bytes": total, "complete": token is None,
    })
    print(f"metadata only: {len(entries)} files, {total / 1024**2:.2f} MiB listed; complete={token is None}")
    print("largest files:")
    for item in sorted(entries, key=lambda x: x.get("totalBytes", 0), reverse=True)[:8]:
        print(item["name"], item.get("totalBytes", 0))


def leaderboard() -> None:
    api = kaggle_api()
    entries = [x.to_dict() for x in api.competition_leaderboard_view(COMPETITION, page_size=100)]
    snapshot("leaderboard_top100", f"https://www.kaggle.com/competitions/{COMPETITION}/leaderboard", entries)
    for rank, item in enumerate(entries, 1):
        if rank <= 20 or rank % 10 == 0:
            print(rank, item["teamName"], item["score"])


def historical(competition: str) -> None:
    from kagglesdk.competitions.types.competition_api_service import ApiDownloadLeaderboardRequest, ApiGetLeaderboardRequest

    api = kaggle_api()

    with api.build_kaggle_client() as client:
        request = ApiDownloadLeaderboardRequest()
        request.competition_name = competition
        response = limited_retry(lambda: client.competitions.competition_api_client.download_leaderboard(request))
        try:
            data = bytearray()
            for chunk in response.iter_content(64 * 1024):
                data.extend(chunk)
                if len(data) > MAX_DOCUMENT_BYTES:
                    raise ValueError("leaderboard archive exceeds 4 MiB limit")
        finally:
            response.close()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [x for x in archive.namelist() if "publicleaderboard" in x and x.endswith(".csv")]
            if len(names) != 1:
                raise ValueError("expected exactly one public leaderboard CSV")
            info = archive.getinfo(names[0])
            if info.file_size > 12 * 1024**2:
                raise ValueError("expanded leaderboard exceeds 12 MiB limit")
            raw_rows = list(csv.DictReader(io.StringIO(archive.read(names[0]).decode("utf-8-sig"))))
        public = [{"rank": int(x["Rank"]), "teamId": int(x["TeamId"]), "teamName": x["TeamName"], "score": x["Score"]} for x in raw_rows]
        request = ApiGetLeaderboardRequest()
        request.competition_name = competition
        request.override_public = False
        request.page_size = 1000
        batch = limited_retry(lambda: client.competitions.competition_api_client.get_leaderboard(request)).to_dict()
        private = [dict(x, rank=rank) for rank, x in enumerate(batch.get("submissions", []), 1)]
        payload = {"public": public, "private": private, "public_complete": True, "private_complete": not bool(batch.get("nextPageToken")), "scope": f"All public ranks; first {len(private)} final private ranks (server page limit). Supports exact top-k retention when k <= {len(private)}; not whole-board rank correlation."}
        print(f"{competition}: {len(public)} public teams; {len(private)} private ranks", flush=True)
    snapshot(f"history_{competition}", f"https://www.kaggle.com/competitions/{competition}/leaderboard", payload)


def verify_leaderboards(competitions: list[str]) -> None:
    from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest

    api = kaggle_api()
    with api.build_kaggle_client() as client:
        for competition in competitions:
            payload = {}
            for label, override in (("public", True), ("private", False)):
                request = ApiGetLeaderboardRequest()
                request.competition_name = competition
                request.override_public = override
                request.page_size = 200
                batch = limited_retry(lambda: client.competitions.competition_api_client.get_leaderboard(request)).to_dict()
                payload[label] = {
                    "request": {"competition_name": competition, "override_public": override, "page_size": 200},
                    "response": batch,
                }
            path = snapshot(f"verify_{competition}", f"https://www.kaggle.com/competitions/{competition}/leaderboard", payload)
            sizes = {label: len(payload[label]["response"].get("submissions", [])) for label in payload}
            print(f"{competition}: explicit Public/Private requests {sizes}; {path}", flush=True)


def search(name: str, query: str) -> None:
    with requests.get("https://api.openalex.org/works", params={"search": query, "per-page": 10},
                      timeout=(10, 30), stream=True) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(64 * 1024):
            data.extend(chunk)
            if len(data) > MAX_DOCUMENT_BYTES:
                raise ValueError("search response exceeds 4 MiB limit")
        batch = json.loads(data)
        items = []
        for work in batch.get("results", []):
            index = work.get("abstract_inverted_index") or {}
            words = sorted((position, word) for word, positions in index.items() for position in positions)
            items.append({
                "title": work["title"], "doi": work.get("doi"), "id": work["id"],
                "publication_date": work.get("publication_date"), "type": work.get("type"),
                "authors": [a["author"]["display_name"] for a in work.get("authorships", [])],
                "primary_location": work.get("primary_location"), "open_access": work.get("open_access"),
                "abstract": " ".join(word for _, word in words),
            })
        if not items:
            raise ValueError("scholarly index returned no results")
        path = snapshot(f"search_{name}", response.url, {"query": query, "index": "OpenAlex", "meta": batch.get("meta"), "results": items})
    print(path)
    for item in items:
        print(item["title"], item["doi"] or item["id"], sep="\n")


def package_source(path: Path, member: str) -> None:
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise ValueError("package audit is limited to a 4 MiB local wheel")
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo(member).file_size > MAX_DOCUMENT_BYTES:
            raise ValueError("package source member exceeds audit limit")
        source = archive.read(member).decode("utf-8")
    target = snapshot("official_score_source", f"https://www.kaggle.com/competitions/{COMPETITION}/data", {
        "local_archive": str(path.resolve()), "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "member": member, "text": source,
        "scope": "Already-present competition wheel; no package installation or new competition data download.",
    })
    print(target)


def document(name: str, url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.username or parts.password:
        raise ValueError("documents must use HTTPS without URL credentials")
    with requests.get(url, timeout=(10, 40), stream=True) as response:
        response.raise_for_status()
        chunks = []
        size = 0
        for chunk in response.iter_content(64 * 1024):
            size += len(chunk)
            if size > MAX_DOCUMENT_BYTES:
                raise ValueError("document exceeds 4 MiB collection limit")
            chunks.append(chunk)
        data = b"".join(chunks)
        mime = response.headers.get("Content-Type", "")
        pages = None
        if "pdf" in mime or data.startswith(b"%PDF"):
            from pypdf import PdfReader

            pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
            text, links = "\n\n".join(pages), []
        elif "html" in mime:
            raw = data.decode("utf-8", errors="replace")
            soup = BeautifulSoup(raw, "html.parser")
            for element in soup(["script", "style", "nav"]):
                element.decompose()
            text = soup.get_text("\n", strip=True)
            links = [{"text": a.get_text(" ", strip=True), "href": a.get("href")} for a in soup.select("a[href]")]
        else:
            text, links = data.decode("utf-8", errors="replace"), []
        payload = {"final_url": response.url, "content_type": mime, "download_bytes": size, "text": text, "links": links}
        if pages is not None:
            payload["pages"] = pages
        target = snapshot(name, url, payload)
        print(f"{target}; {size} bytes; {len(text)} text characters")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("topics")
    t.add_argument("--pages", type=int, default=20)
    m = sub.add_parser("messages")
    m.add_argument("ids", nargs="+", type=int)
    p = sub.add_parser("show-message")
    p.add_argument("id", type=int)
    p.add_argument("--limit", type=int, default=20000)
    sub.add_parser("files")
    sub.add_parser("leaderboard")
    h = sub.add_parser("historical")
    h.add_argument("competition")
    v = sub.add_parser("verify-leaderboards")
    v.add_argument("competitions", nargs="+")
    s = sub.add_parser("search")
    s.add_argument("name")
    s.add_argument("query")
    a = sub.add_parser("package-source")
    a.add_argument("path", type=Path)
    a.add_argument("member")
    d = sub.add_parser("document")
    d.add_argument("name")
    d.add_argument("url")
    args = parser.parse_args()
    if args.command == "topics":
        topics(args.pages)
    elif args.command == "messages":
        for topic_id in args.ids:
            message(topic_id)
    elif args.command == "show-message":
        print_message(args.id, args.limit)
    elif args.command == "files":
        files()
    elif args.command == "leaderboard":
        leaderboard()
    elif args.command == "historical":
        historical(args.competition)
    elif args.command == "verify-leaderboards":
        verify_leaderboards(args.competitions)
    elif args.command == "search":
        search(args.name, args.query)
    elif args.command == "package-source":
        package_source(args.path, args.member)
    else:
        document(args.name, args.url)


if __name__ == "__main__":
    main()
