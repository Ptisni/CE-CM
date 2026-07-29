#!/usr/bin/env python3
"""Download and install a release artifact archive into a repo data folder."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


IGNORED_ARCHIVE_ENTRIES = {"__MACOSX", ".DS_Store"}
HF_DATASET_URL = "https://huggingface.co/datasets"
HF_DATASET_API_URL = "https://huggingface.co/api/datasets"


def resolve_hf_dataset_zip(repo_id: str, revision: str = "main") -> str:
    """Return the direct download URL for the ZIP artifact in a Hugging Face dataset."""
    api_url = f"{HF_DATASET_API_URL}/{repo_id}/revision/{revision}"
    with urllib.request.urlopen(api_url) as response:
        data = json.load(response)

    zip_files = sorted(
        sibling["rfilename"]
        for sibling in data.get("siblings", [])
        if sibling.get("rfilename", "").lower().endswith(".zip")
    )

    if not zip_files:
        raise FileNotFoundError(
            f"No ZIP artifact found in Hugging Face dataset {repo_id} at revision {revision}."
        )
    if len(zip_files) > 1:
        raise ValueError(
            f"Expected one ZIP artifact in Hugging Face dataset {repo_id}, found: "
            + ", ".join(zip_files)
        )

    quoted_filename = urllib.parse.quote(zip_files[0], safe="/")
    return f"{HF_DATASET_URL}/{repo_id}/resolve/{revision}/{quoted_filename}"


def download_source(source: str, destination: Path) -> None:
    """Download or copy `source` to `destination`."""
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in {"http", "https"}:
        urllib.request.urlretrieve(source, destination)
        return

    if parsed.scheme == "file":
        source_path = Path(urllib.request.url2pathname(parsed.path))
    else:
        source_path = Path(source).expanduser()

    if not source_path.exists():
        raise FileNotFoundError(
            f"Artifact source not found: {source}. Use a local ZIP path or an HTTP(S) URL."
        )
    shutil.copyfile(source_path, destination)


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Extract a ZIP archive without allowing paths to escape `destination`."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            if not parts or parts[0] in IGNORED_ARCHIVE_ENTRIES:
                continue

            target_path = (destination / member.filename).resolve()
            if not target_path.is_relative_to(destination):
                raise ValueError(f"Unsafe archive path: {member.filename}")

            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target_path.open("wb") as target:
                shutil.copyfileobj(source, target)


def find_payload_root(extracted_root: Path, target_name: str) -> Path:
    """Find the folder inside the archive that should be copied into the target."""
    direct_target = extracted_root / target_name
    if direct_target.is_dir():
        return direct_target

    top_level_entries = [
        entry
        for entry in extracted_root.iterdir()
        if entry.name not in IGNORED_ARCHIVE_ENTRIES
    ]
    if len(top_level_entries) == 1 and top_level_entries[0].is_dir():
        nested_target = top_level_entries[0] / target_name
        if nested_target.is_dir():
            return nested_target
        return top_level_entries[0]

    return extracted_root


def folder_has_content(path: Path) -> bool:
    return path.exists() and any(
        entry.name not in IGNORED_ARCHIVE_ENTRIES for entry in path.iterdir()
    )


def copy_payload(payload_root: Path, target: Path, overwrite: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for item in payload_root.iterdir():
        if item.name in IGNORED_ARCHIVE_ENTRIES:
            continue

        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=overwrite)
        else:
            if destination.exists() and not overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {destination}. "
                    "Re-run with --overwrite if that is intended."
                )
            shutil.copy2(item, destination)


def install_artifact(
    source: str,
    target: Path,
    *,
    overwrite: bool = False,
    required_paths: list[str] | None = None,
) -> Path:
    """Download a ZIP artifact and copy its contents into `target`."""
    required_paths = required_paths or []
    target = target.resolve()

    if folder_has_content(target) and not overwrite:
        raise FileExistsError(
            f"Target folder already has content: {target}. "
            "Re-run with --overwrite to merge the artifact into it."
        )

    with tempfile.TemporaryDirectory(prefix="mcts-capabilities-artifact-") as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / "artifact.zip"
        extracted_root = tmp_dir / "extracted"

        print(f"Fetching artifact from {source}")
        download_source(source, archive_path)

        if not zipfile.is_zipfile(archive_path):
            raise ValueError(f"Expected a ZIP archive, got: {source}")

        safe_extract_zip(archive_path, extracted_root)
        payload_root = find_payload_root(extracted_root, target.name)
        copy_payload(payload_root, target, overwrite=overwrite)

    missing = [rel_path for rel_path in required_paths if not (target / rel_path).exists()]
    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(
            f"Artifact installed into {target}, but required path(s) are missing: {missing_list}"
        )

    return target


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a ZIP artifact and extract it into a repository data folder."
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="HTTP(S), file://, or local path to a ZIP archive.",
    )
    parser.add_argument(
        "--hf-dataset",
        help="Hugging Face dataset repo ID containing exactly one ZIP artifact.",
    )
    parser.add_argument(
        "--hf-revision",
        default="main",
        help="Hugging Face dataset revision to download from.",
    )
    parser.add_argument("--target", required=True, help="Target folder to populate.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Merge into an existing non-empty target folder.",
    )
    parser.add_argument(
        "--required",
        action="append",
        default=[],
        help="Relative path that must exist after extraction. Can be repeated.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if bool(args.source) == bool(args.hf_dataset):
        raise SystemExit("Provide exactly one artifact source: positional source or --hf-dataset.")

    source = args.source
    if args.hf_dataset:
        source = resolve_hf_dataset_zip(args.hf_dataset, revision=args.hf_revision)

    target = install_artifact(
        source,
        Path(args.target),
        overwrite=args.overwrite,
        required_paths=args.required,
    )
    print(f"Installed artifact into {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
