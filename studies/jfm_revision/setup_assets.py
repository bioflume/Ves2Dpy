#!/usr/bin/env python3
"""Download the N = 32 VesNet weights and normalisation files, once, on a login node.

    python3 studies/jfm_revision/setup_assets.py [--cache-dir DIR] [--repo ID]
                                                 [--revision REV] [--force] [--check]

The files listed in trained_assets/manifest.json for N = 32 go to the cache
directory: --cache-dir, else $VES2D_CACHE_DIR, else $WORK/ves2d_cache (the default
of jobs/env.sh), else ~/.cache/ves2d. The repository is --repo, else $VES2D_HF_REPO,
else shanzhong48/ves2d-trained (as in the README; the manifest's own default,
ves2d/ves2d-trained, is not used). The download uses
tools.model_hub.ensure_resolution_assets(32); with huggingface_hub versions that no
longer accept its ``local_dir_use_symlinks`` argument, the same files are fetched
one by one instead. The result is checked with common.vesnet_assets, which is what
the drivers call, and the paths are printed. Jobs never download: compute nodes may
have no internet, and jobs/env.sh sets HF_HUB_OFFLINE=1 (this script turns it off
for itself). --check only verifies. Exit code 0 if the assets are complete.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DEFAULT_REPO = "shanzhong48/ves2d-trained"


def default_cache_dir() -> Path:
    if os.environ.get("VES2D_CACHE_DIR"):
        return Path(os.environ["VES2D_CACHE_DIR"]).expanduser()
    if os.environ.get("WORK"):
        return Path(os.environ["WORK"]) / "ves2d_cache"
    return Path.home() / ".cache" / "ves2d"


def download_file_by_file(model_hub, cache: Path, repo: str, revision: str | None,
                          token: str | None, force: bool) -> None:
    """The loop of model_hub.download_resolution_assets without local_dir_use_symlinks."""
    from huggingface_hub import hf_hub_download

    revision = revision or model_hub.default_revision()
    for hub_path in model_hub._hub_files_for_resolution(32):
        dest = cache / hub_path
        if dest.is_file() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"setup_assets: downloading {hub_path}")
        got = Path(hf_hub_download(repo_id=repo, filename=hub_path, repo_type="model",
                                   revision=revision, local_dir=str(cache), token=token))
        if not dest.is_file() and got.is_file():
            got.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", default=None,
                    help="asset cache (default $VES2D_CACHE_DIR, else $WORK/ves2d_cache)")
    ap.add_argument("--repo", default=None,
                    help=f"Hugging Face repo id (default $VES2D_HF_REPO, else {DEFAULT_REPO})")
    ap.add_argument("--revision", default=None, help="repo revision (default: the manifest's)")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    ap.add_argument("--check", action="store_true", help="only check, do not download")
    args = ap.parse_args(argv)

    cache = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_dir()
    repo = args.repo or os.environ.get("VES2D_HF_REPO") or DEFAULT_REPO
    # model_hub reads these from the environment; huggingface_hub reads HF_HUB_OFFLINE
    # when it is imported, which happens below (lazily, inside model_hub).
    os.environ["VES2D_CACHE_DIR"] = str(cache)
    os.environ["VES2D_HF_REPO"] = repo
    os.environ["HF_HUB_OFFLINE"] = "0"

    import common

    common.setup_paths()
    from tools import model_hub

    token = os.environ.get("HF_TOKEN")
    print(f"setup_assets: N = 32 assets, repo {repo}, cache {cache}")
    if not args.check:
        cache.mkdir(parents=True, exist_ok=True)
        try:
            model_hub.ensure_resolution_assets(32, repo_id=repo, revision=args.revision,
                                               cache_dir=cache, token=token,
                                               force_download=args.force)
        except TypeError as exc:
            if "local_dir_use_symlinks" not in str(exc):
                raise
            print("setup_assets: this huggingface_hub no longer takes local_dir_use_symlinks "
                  "(tools/model_hub.py); fetching the files one by one")
            download_file_by_file(model_hub, cache, repo, args.revision, token, args.force)
        except ImportError as exc:
            print(f"setup_assets: {exc}", file=sys.stderr)
            return 1
    try:
        layout = common.vesnet_assets(str(cache))
    except FileNotFoundError as exc:
        print(f"setup_assets: {exc}", file=sys.stderr)
        return 1
    print(f"setup_assets: trained_root    {layout.trained_root}")
    print(f"setup_assets: inner_near_root {layout.inner_near_root}")
    for key, path in sorted(layout.weights.items()):
        print(f"setup_assets: weight {key:10s} {path}")
    print(f"setup_assets: complete. Jobs find them with VES2D_CACHE_DIR={cache}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
