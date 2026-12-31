"""
Fetch detector weights declared in config/models.lock.json.

Runs in the Docker `model-fetch` build stage and can also be run locally:

    python backend/scripts/fetch_models.py \
        --manifest config/models.lock.json \
        --out config/models \
        --base-url "$MODEL_ARTIFACT_BASE_URL"

Behaviour:
  * Only entries that have BOTH a resolvable URL (direct 'url' or 'path' joined
    onto --base-url) AND a 'sha256' are fetched. Everything else is skipped with
    a warning, so a build with a partially-filled manifest still succeeds and
    simply has fewer detectors registered at runtime.
  * SHA256 is verified after download; a mismatch is a hard error (fail the
    build rather than bake a corrupt/unverified weight into the image).
  * If an entry lists 'class_names', a class_names.json sidecar is written next
    to the weight so the backend resolves the fine-tuned label space.

Stdlib only — no new runtime dependencies.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request


def _sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _resolve_url(entry: dict, base_url: str):
    if entry.get("url"):
        return entry["url"]
    if base_url and entry.get("path"):
        return base_url.rstrip("/") + "/" + entry["path"].lstrip("/")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="config/models.lock.json")
    parser.add_argument("--out", default="config/models")
    parser.add_argument("--base-url", default=os.environ.get("MODEL_ARTIFACT_BASE_URL", ""))
    args = parser.parse_args()

    if not os.path.isfile(args.manifest):
        print(f"[fetch_models] manifest not found: {args.manifest} — nothing to fetch")
        return 0

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    fetched = 0
    for entry in manifest.get("models", []):
        name = entry.get("name", "?")
        url = _resolve_url(entry, args.base_url)
        expected = entry.get("sha256")

        if not url or not expected:
            print(f"[fetch_models] skip '{name}' — needs a resolvable url + sha256 in the manifest")
            continue

        target_dir = os.path.join(args.out, entry.get("target_dir", name))
        os.makedirs(target_dir, exist_ok=True)
        target = os.path.join(target_dir, entry["file"])

        print(f"[fetch_models] downloading '{name}' <- {url}")
        try:
            with urllib.request.urlopen(url) as resp, open(target, "wb") as out:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
        except Exception as e:  # noqa: BLE001 — report and fail the build
            print(f"[fetch_models] ERROR downloading '{name}': {e}", file=sys.stderr)
            return 1

        actual = _sha256_file(target)
        if actual != expected.lower():
            print(
                f"[fetch_models] ERROR sha256 mismatch for '{name}':\n"
                f"  expected {expected}\n  actual   {actual}",
                file=sys.stderr,
            )
            return 1
        print(f"[fetch_models] '{name}' OK ({actual[:12]}…)")

        if isinstance(entry.get("class_names"), list):
            sidecar = os.path.join(target_dir, entry.get("class_names_file", "class_names.json"))
            with open(sidecar, "w", encoding="utf-8") as f:
                json.dump(entry["class_names"], f, ensure_ascii=False, indent=2)
            print(f"[fetch_models] wrote class sidecar {sidecar}")
        fetched += 1

    print(f"[fetch_models] done — {fetched} model(s) fetched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
