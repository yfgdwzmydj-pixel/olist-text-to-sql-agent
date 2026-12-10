"""Deploy the app to a Hugging Face Docker Space.

Needs HF_TOKEN (a write token), OPENAI_API_KEY and APP_PASSWORD in the environment or .env.
The API key and password are stored as encrypted Space secrets, never uploaded as files.

Usage:
    python scripts/deploy_space.py                 # Space name: olist-text-to-sql-agent
    python scripts/deploy_space.py --name my-demo
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
GITHUB_URL = "https://github.com/yfgdwzmydj-pixel/olist-text-to-sql-agent"
SECRETS = ("OPENAI_API_KEY", "APP_PASSWORD")

SPACE_README = f"""---
title: Olist Text-to-SQL Agent
emoji: 🛒
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: LangGraph text-to-SQL agent over Olist e-commerce data
---

Ask plain-English questions about ~100k Brazilian e-commerce orders. The agent writes,
validates and runs SQL, and asks a follow-up when a question is ambiguous.

Source code, evals and results: {GITHUB_URL}
"""


def stage_files(target: Path) -> None:
    """Copy only what the Space needs, with the container started in single-port mode."""
    ignore = shutil.ignore_patterns("__pycache__", "target", "logs", "dbt_packages", ".user.yml")
    shutil.copy(ROOT / "pyproject.toml", target)
    shutil.copy(ROOT / ".dockerignore", target)
    for folder in ("src", "dbt", "docker"):
        shutil.copytree(ROOT / folder, target / folder, ignore=ignore)
    dockerfile = (ROOT / "Dockerfile").read_text()
    if 'CMD ["api"]' not in dockerfile:
        raise RuntimeError('Dockerfile no longer ends with CMD ["api"]; update this script')
    (target / "Dockerfile").write_text(dockerfile.replace('CMD ["api"]', 'CMD ["space"]'))
    (target / "README.md").write_text(SPACE_README)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="olist-text-to-sql-agent", help="Space name")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    missing = [name for name in ("HF_TOKEN", *SECRETS) if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Missing in environment/.env: {', '.join(missing)}")

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = f"{api.whoami()['name']}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    for name in SECRETS:
        api.add_space_secret(repo_id, name, os.environ[name])

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as staging:
        stage_files(Path(staging))
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=staging,
            commit_message=f"Deploy {commit or 'local build'}",
            delete_patterns=["*"],  # remove files that no longer exist locally
        )
    print(f"Deployed: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
