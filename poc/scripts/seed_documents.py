"""Seed the policy PDFs through the Ingestion Service API (the same path as the admin UI).

For each PDF: POST /documents/preview (Qwen writes the description) -> accept the
description as-is -> POST /documents/ingest -> poll until done/failed.
An unchanged file is skipped (same content hash as the live version), unless --force is given:
then every file becomes a new version (use it after the ingestion pipeline changed).

Needs the Ingestion Service running (uv run ingestion-svc) and its dependencies.

Run:  uv run python scripts/seed_documents.py [--force]
"""

import argparse
import sys
import time
from pathlib import Path

import httpx

from ingestion import settings

DOCS_DIR = Path(__file__).resolve().parents[1] / "src" / "data" / "docs"
# Who may retrieve each document: "all" includes customers, "staff" is admin + employee.
AUDIENCE = {
    "stripe-shop-terms.pdf": "all",
    "opengov-hr-manual.pdf": "staff",
    "acceptable-use-policy.pdf": "staff",
    "data-classification-standard.pdf": "staff",
}
SEEDED_BY = "seed-script"
POLL_INTERVAL_S = 0.3
JOB_TIMEOUT_S = 600


def seed(client: httpx.Client, path: Path, force: bool) -> None:
    audience = AUDIENCE.get(path.name, "staff")
    print(f"\n== {path.name} (audience={audience})", flush=True)
    with path.open("rb") as f:
        r = client.post(
            "/documents/preview",
            files={"file": (path.name, f, "application/pdf")},
            data={"audience": audience, "uploaded_by": SEEDED_BY, "force": str(force).lower()},
        )
    r.raise_for_status()
    preview = r.json()
    if preview["status"] == "unchanged":
        print(f"   skipped: {preview['message']}")
        return
    print(f"   title: {preview['title']}  pages: {preview['page_count']}  "
          f"headings: {len(preview['outline'])} (from {preview['heading_source']})")
    print(f"   description ({preview['llm_provider']}): {preview['description']}")

    r = client.post("/documents/ingest", json={
        "upload_id": preview["upload_id"],
        "description": preview["description"],  # auto-accepted
        "uploaded_by": SEEDED_BY,
    })
    r.raise_for_status()
    job = r.json()
    deadline = time.monotonic() + JOB_TIMEOUT_S
    stages: list[str] = []
    while True:
        doc = client.get(f"/documents/{job['document_id']}").json()
        stage = f"{doc['stage'] or doc['status']} ({doc['progress']}%)"
        if not stages or stages[-1] != stage:
            stages.append(stage)
        if doc["version"] == job["version"] and doc["status"] in ("done", "failed"):
            print("   stages: " + " -> ".join(stages))
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"{job['document_id']} still {doc['status']}")
        time.sleep(POLL_INTERVAL_S)
    print(f"   v{doc['version']} {doc['status']}: {doc['chunk_count']} chunks"
          + (f"  error: {doc['error']}" if doc["error"] else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-ingest files that haven't changed")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with httpx.Client(base_url=settings.INGESTION_URL, timeout=600) as client:
        health = client.get("/health").json()
        if health["status"] != "ok":
            sys.exit(f"Ingestion Service not healthy: {health['dependencies']}")
        for path in sorted(DOCS_DIR.glob("*.pdf")):
            seed(client, path, args.force)
        print("\nDocuments:")
        for d in client.get("/documents").json():
            print(f"   {d['document_id']:<32} v{d['version']}  {d['status']:<8} "
                  f"{d['audience']:<5} {d['chunk_count']} chunks")


if __name__ == "__main__":
    main()
