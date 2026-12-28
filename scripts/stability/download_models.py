"""Download candidate models for WP2 model selection using direct HTTP through the local proxy.

huggingface_hub metadata requests failed behind this proxy; direct requests (with streaming and
size verification) work. Skips onnx/*, .gitattributes, README, and other non-inference assets.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROXIES = {} if os.environ.get("SG_NO_PROXY") else {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}
MODELS = {
    "smollm2-1.7b-instruct": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "olmo-2-1b-instruct": "allenai/OLMo-2-0425-1B-Instruct",
    "granite-4.0-micro": "ibm-granite/granite-4.0-micro",
    "stablelm-2-1.6b-chat": "stabilityai/stablelm-2-1_6b-chat",
}
REQUIRED_SUFFIXES = (".json", ".safetensors", ".txt", ".model")


def download_file(repo: str, name: str, size: int, dst: Path) -> None:
    target = dst / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and size and target.stat().st_size == size:
        print(f"[dl] skip {repo}/{name} ({size})", flush=True)
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    for attempt in range(1, 6):
        try:
            pos = target.stat().st_size if target.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            r = requests.get(url, headers=headers, proxies=PROXIES, stream=True, timeout=60)
            r.raise_for_status()
            mode = "ab" if pos and r.status_code == 206 else "wb"
            if mode == "wb":
                pos = 0
            with open(target, mode) as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
            if size and target.stat().st_size != size:
                raise IOError(f"size mismatch {target.stat().st_size} != {size}")
            print(f"[dl] {repo}/{name}: {target.stat().st_size} bytes", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[dl] retry {attempt} {repo}/{name}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed to download {repo}/{name}")


def main():
    root = Path("/home/marktom/models")
    keys = sys.argv[1:] or list(MODELS)
    for key in keys:
        repo = MODELS[key]
        dst = root / key
        meta = requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true",
                            proxies=PROXIES, timeout=30).json()
        files = [(x["rfilename"], int(x.get("size") or 0)) for x in meta.get("siblings", [])]
        todo = [(n, s) for n, s in files
                if not n.startswith("onnx/") and n.endswith(REQUIRED_SUFFIXES)
                and not n.endswith(".lock")]
        print(f"[dl] {repo}: {len(todo)} files, {sum(s for _, s in todo)/1e9:.2f} GB", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda ns: download_file(repo, ns[0], ns[1], dst), todo))
        (dst / "DOWNLOAD_SOURCE.json").write_text(
            __import__("json").dumps({"repo_id": repo, "files": todo}, indent=1), encoding="utf-8")
        print(f"[dl] done {key} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
