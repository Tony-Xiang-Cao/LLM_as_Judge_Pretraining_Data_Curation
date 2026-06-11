#!/usr/bin/env python3
"""Upload the mini-curation-bench dataset to the Hugging Face Hub.

This is *optional* and requires your own Hugging Face account + token — the
repository ships the data locally and does not publish anything on its own.

Prerequisites:
    pip install "judgecurate[hf]"        # huggingface_hub
    huggingface-cli login                # or set HF_TOKEN

Usage:
    python huggingface/upload_to_hub.py --repo <your-username>/mini-curation-bench

It pushes mini_corpus.jsonl, taxonomy.json, and this README (the dataset card).
Run scripts/generate_dataset.py first if the files are missing.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. your-username/mini-curation-bench")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub not installed. Run: pip install 'judgecurate[hf]'", file=sys.stderr)
        return 1

    required = ["mini_corpus.jsonl", "taxonomy.json", "README.md"]
    missing = [f for f in required if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        print(f"missing files: {missing}. Run scripts/generate_dataset.py first.",
              file=sys.stderr)
        return 1

    api = HfApi(token=args.token)
    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=HERE,
        repo_id=args.repo,
        repo_type="dataset",
        ignore_patterns=["upload_to_hub.py", "__pycache__/*"],
    )
    print(f"Uploaded -> https://huggingface.co/datasets/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
