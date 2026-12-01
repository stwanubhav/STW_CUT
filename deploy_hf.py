#!/usr/bin/env python3
"""Deploy PeakCut to a CPU-only Hugging Face Space (Gradio SDK by default, no GPU).

Usage:
  HF_TOKEN=hf_xxx python deploy_hf.py
  # or pass token & space name:
  python deploy_hf.py hf_xxx username/peakcut

Optional env vars:
  HF_SDK=gradio         gradio (default) or docker
  HF_PRIVATE=1          1 = Private Space (default, safe without login), 0 = Public Space
  PEAKCUT_ACCOUNTS=0    0 = No login (private Space), 1 = Sign-in enabled (public Space)
"""
import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent


def main():
    token = os.environ.get("HF_TOKEN") or (sys.argv[1] if len(sys.argv) > 1 else "")
    space_id = os.environ.get("HF_SPACE_ID") or (sys.argv[2] if len(sys.argv) > 2 else "")
    sdk = (os.environ.get("HF_SDK") or "gradio").strip().lower()
    if sdk not in ("gradio", "docker"):
        raise SystemExit("HF_SDK must be 'gradio' or 'docker'")

    if not token:
        print("Missing HF_TOKEN. Get a Write token from https://huggingface.co/settings/tokens", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)
    username = api.whoami()["name"]

    if not space_id:
        space_id = f"{username}/peakcut"
    elif "/" not in space_id:
        space_id = f"{username}/{space_id}"

    private = os.environ.get("HF_PRIVATE", "1") in ("1", "true", "yes")
    accounts = os.environ.get("PEAKCUT_ACCOUNTS", "0" if private else "1")

    print(f"Creating/checking CPU-only Space ({sdk}): {space_id} (private={private})...")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk=sdk,
        space_hardware="cpu-basic",
        private=private,
        exist_ok=True,
    )

    api.add_space_variable(repo_id=space_id, key="PEAKCUT_ACCOUNTS", value=accounts)
    if os.environ.get("PEAKCUT_ADMIN_EMAIL"):
        api.add_space_variable(repo_id=space_id, key="PEAKCUT_ADMIN_EMAIL", value=os.environ["PEAKCUT_ADMIN_EMAIL"])
    if os.environ.get("DATABASE_URL"):
        api.add_space_secret(repo_id=space_id, key="DATABASE_URL", value=os.environ["DATABASE_URL"])
    if os.environ.get("PEAKCUT_YT_WORKER_URL"):
        api.add_space_variable(repo_id=space_id, key="PEAKCUT_YT_WORKER_URL", value=os.environ["PEAKCUT_YT_WORKER_URL"])
    if os.environ.get("PEAKCUT_YT_WORKER_TOKEN"):
        api.add_space_secret(repo_id=space_id, key="PEAKCUT_YT_WORKER_TOKEN", value=os.environ["PEAKCUT_YT_WORKER_TOKEN"])
    if os.environ.get("PEAKCUT_YT_PROXY"):
        api.add_space_secret(repo_id=space_id, key="PEAKCUT_YT_PROXY", value=os.environ["PEAKCUT_YT_PROXY"])

    if sdk == "gradio":
        operations = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "deploy/huggingface-gradio/README.md")),
            CommitOperationAdd(path_in_repo="app.py", path_or_fileobj=str(ROOT / "deploy/huggingface-gradio/app.py")),
            CommitOperationAdd(path_in_repo="packages.txt", path_or_fileobj=str(ROOT / "deploy/huggingface-gradio/packages.txt")),
            CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=str(ROOT / "deploy/huggingface-gradio/requirements.txt")),
        ]
    else:
        operations = [
            CommitOperationAdd(path_in_repo="Dockerfile", path_or_fileobj=str(ROOT / "deploy/huggingface/Dockerfile")),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "deploy/huggingface/README.md")),
            CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=str(ROOT / "requirements.txt")),
        ]

    for folder in ("studio", "web"):
        base = ROOT / folder
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo") or path.name == ".DS_Store":
                continue
            rel = path.relative_to(ROOT).as_posix()
            operations.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(path)))

    print(f"Uploading {len(operations)} files to {space_id} in a single commit...")
    api.create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=operations,
        commit_message=f"Deploy PeakCut CPU edition ({sdk})",
    )

    slug = space_id.replace("/", "-").lower()
    print("\nDeployment triggered on Hugging Face!")
    print(f"  Space page: https://huggingface.co/spaces/{space_id}")
    print(f"  App URL:    https://{slug}.hf.space")
    print("  Hardware:   cpu-basic (CPU only, no GPU)")


if __name__ == "__main__":
    main()
