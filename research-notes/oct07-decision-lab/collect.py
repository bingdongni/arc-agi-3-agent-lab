"""Read-only, size-bounded collection of public research and Kaggle metadata."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
COMPETITION = "arc-prize-2026-arc-agi-3"
MAX_BYTES = 2 * 1024 * 1024


def snapshot(name: str, source: str, payload: object) -> Path:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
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
    if not os.environ.get("KAGGLE_API_TOKEN"):
        for token_file in (Path("E:/Kaggle/.kaggle/access_token"), Path.home() / ".kaggle/access_token"):
            if token_file.is_file():
                os.environ["KAGGLE_API_TOKEN"] = token_file.read_text(encoding="utf-8").strip()
                break
    from kaggle import api
    return api


def bounded_get(url: str, params: dict | None = None) -> tuple[str, bytes, str]:
    if not url.startswith("https://"):
        raise ValueError("HTTPS source required")
    with requests.get(url, params=params, timeout=(10, 30), stream=True,
                      headers={"User-Agent": "ARC3-public-research/1.0"}) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("Document exceeds the 2 MiB collection limit")
        return response.url, bytes(data), response.headers.get("Content-Type", "")


def document(name: str, url: str) -> None:
    resolved, body, content_type = bounded_get(url)
    if "pdf" in content_type or "octet-stream" in content_type:
        raise ValueError("Binary documents are not collected")
    source = body.decode("utf-8", errors="replace")
    if "html" in content_type:
        soup = BeautifulSoup(source, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        links = [{"text": a.get_text(" ", strip=True), "href": a.get("href")}
                 for a in soup.find_all("a", href=True)]
        for item in soup(["script", "style", "nav", "footer"]):
            item.decompose()
        content = soup.get_text("\n", strip=True)
    else:
        title, links, content = "", [], source
    target = snapshot(name, url, {
        "resolved_url": resolved, "content_type": content_type,
        "downloaded_bytes": len(body), "title": title, "text": content, "links": links,
    })
    print(f"{name}: {len(body)} bytes, {len(content)} text characters -> {target}")
    print(content[:1500])


def topics(pages: int) -> None:
    api = kaggle_api()
    indexed = {}
    total = None
    for page in range(1, pages + 1):
        batch = api.competition_list_topics(COMPETITION, sort_by="new", page=page).to_dict()
        total = batch.get("totalCount", total)
        entries = batch.get("topics", [])
        before = len(indexed)
        indexed.update({x["id"]: x for x in entries})
        if len(indexed) == before or (total is not None and len(indexed) >= total):
            break
    items = sorted(indexed.values(), key=lambda x: str(x.get("postDate", "")), reverse=True)
    snapshot("topics", f"https://www.kaggle.com/competitions/{COMPETITION}/discussion", {
        "total_count": total, "retrieved_count": len(items), "topics": items,
    })
    print(f"topics: {len(items)}/{total}")
    for item in items[:100]:
        print(item["id"], item.get("postDate"), item.get("votes"), item["title"])


def message(topic_id: int, preview: bool = False) -> None:
    payload = kaggle_api().competition_list_topic_messages(
        COMPETITION, topic_id, sort_by="old", page_size=100
    ).to_dict()
    snapshot(f"topic_{topic_id}", f"https://www.kaggle.com/competitions/{COMPETITION}/discussion/{topic_id}", payload)
    count = 0
    def walk(items: list, depth: int = 0) -> None:
        nonlocal count
        for item in items:
            count += 1
            author = item.get("authorName") or item.get("authorDisplayName") or "unknown"
            content = item.get("rawMarkdown") or BeautifulSoup(item.get("content", ""), "html.parser").get_text("\n", strip=True)
            if preview:
                print(f"[{item.get('postDate', '')}] {author} depth={depth}\n{content[:3000]}\n")
            walk(item.get("replies", []), depth + 1)
    walk(payload.get("messages", []))
    print("topic:", topic_id, "messages observed:", count, "response keys:", sorted(payload))


def leaderboard() -> None:
    entries = [x.to_dict() for x in kaggle_api().competition_leaderboard_view(COMPETITION, page_size=100)]
    snapshot("leaderboard_top100", f"https://www.kaggle.com/competitions/{COMPETITION}/leaderboard", entries)
    for rank, item in enumerate(entries[:30], 1):
        print(rank, item.get("teamName"), item.get("score"))


def search(name: str, query: str) -> None:
    resolved, body, _ = bounded_get("https://api.openalex.org/works", {"search": query, "per-page": 8})
    batch = json.loads(body)
    items = []
    for work in batch.get("results", []):
        index = work.get("abstract_inverted_index") or {}
        words = sorted((position, word) for word, positions in index.items() for position in positions)
        items.append({
            "title": work["title"], "doi": work.get("doi"), "id": work.get("id"),
            "publication_date": work.get("publication_date"), "primary_location": work.get("primary_location"),
            "abstract": " ".join(word for _, word in words),
        })
    snapshot(name, resolved, {"query": query, "count": batch.get("meta", {}).get("count"), "items": items})
    for item in items:
        print(item["publication_date"], item["title"], item["doi"])
        print(item["abstract"][:600])


def public_kernels(users: list[str]) -> None:
    api = kaggle_api()
    coverage = []
    for user in users:
        items = [x.to_dict() for x in api.kernels_list(
            user=user, competition=COMPETITION, page_size=100, sort_by="dateRun"
        )]
        coverage.append({"user": user, "page": 1, "page_size": 100, "kernels": items})
        print(user, "public notebooks returned:", len(items))
        for item in items[:8]:
            print(" ", item.get("ref"), item.get("title"), item.get("lastRunTime"))
    snapshot("public_kernels", f"https://www.kaggle.com/competitions/{COMPETITION}/code", coverage)


def public_code(kernel: str) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = kaggle_api()
    owner, slug = kernel.split("/", 1)
    with api.build_kaggle_client() as client:
        request = ApiGetKernelRequest()
        request.user_name, request.kernel_slug = owner, slug
        response = client.kernels.kernels_api_client.get_kernel(request)
    source = response.blob.source
    if len(source.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Public notebook source exceeds the 2 MiB collection limit")
    meta = response.metadata
    snapshot(f"code_{owner}_{slug}", f"https://www.kaggle.com/code/{kernel}", {
        "source": source, "source_bytes": len(source.encode("utf-8")),
        "title": meta.title, "machine_shape": meta.machine_shape,
        "model_sources": meta.model_data_sources,
        "dataset_sources": meta.dataset_data_sources,
        "competition_sources": meta.competition_data_sources,
        "enable_internet": meta.enable_internet,
    })
    print(kernel, "source bytes:", len(source.encode("utf-8")), "machine:", meta.machine_shape)


def atlas() -> None:
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    api = kaggle_api()
    with api.build_kaggle_client() as client:
        request = ApiDownloadDatasetRequest()
        request.owner_slug, request.dataset_slug = "georgymamarin", "kaggle-shakeup-atlas"
        request.dataset_version_number, request.file_name = 9, "competition_shakeup.csv"
        response = client.datasets.dataset_api_client.download_dataset(request)
        signed_url = response.request.url
    _, body, _ = bounded_get(signed_url)
    if zipfile.is_zipfile(io.BytesIO(body)):
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            info = archive.getinfo("competition_shakeup.csv")
            if info.file_size > MAX_BYTES:
                raise ValueError("Atlas table exceeds the 2 MiB uncompressed limit")
            body = archive.read(info)
    content = body.decode("utf-8-sig")
    # Signed download URLs are transient credentials and are not evidence fields.
    snapshot("shakeup_atlas_table", "https://www.kaggle.com/datasets/georgymamarin/kaggle-shakeup-atlas?datasetVersionNumber=9", {
        "version": 9, "file_name": "competition_shakeup.csv", "csv": content,
        "file_bytes": len(body), "file_sha256": hashlib.sha256(body).hexdigest(),
    })
    print("Atlas competition table bytes:", len(body), "; no team-level table downloaded")


def outputs(kernel: str) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = kaggle_api()
    owner, slug = kernel.split("/", 1)
    with api.build_kaggle_client() as client:
        request = ApiListKernelSessionOutputRequest()
        request.user_name = owner
        request.kernel_slug = slug
        request.page_size = 100
        response = client.kernels.kernels_api_client.list_kernel_session_output(request)
    log = response.log or ""
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        log = log.replace(token, "[REDACTED]")
    log = re.sub(r"KGAT_[A-Za-z0-9]+", "[REDACTED]", log)
    if len(log.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Kernel log exceeds the 2 MiB collection limit")
    files = [x.file_name for x in (response.files or [])]
    snapshot(f"output_{slug}", f"https://www.kaggle.com/code/{kernel}", {
        "status": api.kernels_status(kernel).to_dict(), "log": log,
        "file_names_page1": files, "has_next_page": bool(response.next_page_token),
    })
    print(kernel, "log characters:", len(log), "files on page 1:", len(files))
    for name in files:
        if name.endswith((".log", "benchmark.json", "manifest.json", "gpu.json", "fable_layer_log.jsonl")):
            print(name)
    try:
        events = json.loads(log)
        selected = [e for e in events if re.search(r"GPU:|mean score:|READY|Traceback|Error:|Exception encountered", e.get("data", ""))]
        for event in selected[-12:]:
            print(event.get("time"), event.get("data", "").strip()[:400])
    except (ValueError, TypeError):
        print(log[-2000:])


def kernel_benchmark(kernel: str) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = kaggle_api()
    owner, slug = kernel.split("/", 1)
    with api.build_kaggle_client() as client:
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug, request.page_size = owner, slug, 100
        response = client.kernels.kernels_api_client.list_kernel_session_output(request)
    file = next((f for f in (response.files or []) if f.file_name == "benchmark.json"), None)
    if file is None:
        raise ValueError("benchmark.json is not on the first output page; no bulk output download attempted")
    try:
        _, body, _ = bounded_get(file.url)
    except requests.RequestException as exc:
        raise RuntimeError(f"Bounded artifact download failed ({type(exc).__name__})") from None
    data = json.loads(body)
    snapshot(f"run_{slug}", f"https://www.kaggle.com/code/{kernel}", data)
    print(kernel, "benchmark bytes:", len(body), "keys:", sorted(data))


def inspect_record(name: str, patterns: list[str], links: bool) -> None:
    import re
    record = json.loads((ROOT / "evidence" / f"{name}.json").read_text(encoding="utf-8"))
    payload = record["payload"]
    print(record["source_url"])
    if links:
        for link in payload.get("links", []):
            if any(re.search(pattern, link.get("href", ""), re.I) for pattern in patterns):
                print(link.get("text"), link.get("href"))
    else:
        content = payload.get("text", "")
        spans = []
        for pattern in patterns:
            for match in list(re.finditer(pattern, content, re.I))[:12]:
                start, end = max(0, match.start() - 220), min(len(content), match.end() + 650)
                if not any(start < b and end > a for a, b in spans):
                    spans.append((start, end))
                    print(content[start:end], "\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    doc = sub.add_parser("document")
    doc.add_argument("name")
    doc.add_argument("url")
    top = sub.add_parser("topics")
    top.add_argument("--pages", type=int, default=12)
    msg = sub.add_parser("message")
    msg.add_argument("topic_ids", type=int, nargs="+")
    msg.add_argument("--preview", action="store_true")
    sub.add_parser("leaderboard")
    sea = sub.add_parser("search")
    sea.add_argument("name")
    sea.add_argument("query")
    ker = sub.add_parser("public-kernels")
    ker.add_argument("users", nargs="+")
    out = sub.add_parser("outputs")
    out.add_argument("kernel")
    code = sub.add_parser("public-code")
    code.add_argument("kernel")
    bench = sub.add_parser("kernel-benchmark")
    bench.add_argument("kernel")
    sub.add_parser("atlas")
    view = sub.add_parser("inspect")
    view.add_argument("name")
    view.add_argument("patterns", nargs="+")
    view.add_argument("--links", action="store_true")
    args = parser.parse_args()
    if args.command == "document":
        document(args.name, args.url)
    elif args.command == "topics":
        if not 1 <= args.pages <= 20:
            parser.error("pages must be between 1 and 20")
        topics(args.pages)
    elif args.command == "message":
        for tid in args.topic_ids:
            message(tid, args.preview)
    elif args.command == "leaderboard":
        leaderboard()
    elif args.command == "public-kernels":
        public_kernels(args.users)
    elif args.command == "outputs":
        outputs(args.kernel)
    elif args.command == "public-code":
        public_code(args.kernel)
    elif args.command == "atlas":
        atlas()
    elif args.command == "kernel-benchmark":
        kernel_benchmark(args.kernel)
    elif args.command == "inspect":
        inspect_record(args.name, args.patterns, args.links)
    else:
        search(args.name, args.query)


if __name__ == "__main__":
    main()
