"""Download a public GitHub repository so that it can be indexed without git installed."""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path, PurePosixPath

import requests

from repo_loader import SUPPORTED_SUFFIXES, max_file_bytes

MAX_DOWNLOAD_BYTES = 30_000_000
MAX_EXTRACTED_BYTES = 60_000_000

# Only github.com/owner/name is accepted, so the app can't be used to fetch other addresses.
_GITHUB_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9][A-Za-z0-9-]{0,38})/(?P<name>[A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$"
)


def parse_github_url(url: str) -> tuple[str, str]:
    match = _GITHUB_URL.match(url.strip())
    if not match or match["name"] in {".", ".."}:
        raise ValueError("Enter a public repository link like https://github.com/owner/name")
    return match["owner"], match["name"]


def _download_zip(owner: str, name: str, ref: str) -> bytes:
    url = f"https://github.com/{owner}/{name}/archive/{ref}.zip"
    with requests.get(url, stream=True, timeout=30) as response:
        if response.status_code == 404:
            raise ValueError(f"github.com/{owner}/{name} was not found. It may be private or misspelled.")
        response.raise_for_status()
        data = io.BytesIO()
        for block in response.iter_content(chunk_size=65_536):
            data.write(block)
            if data.tell() > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"This repository is larger than {MAX_DOWNLOAD_BYTES // 1_000_000} MB. Try a smaller one.")
    return data.getvalue()


def extract_text_files(zip_bytes: bytes, target: Path) -> int:
    """Write only the supported text files, and never outside target. Returns how many were written."""
    written = total = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in archive.infolist():
            # GitHub puts everything in one top folder such as RepoSage-main/.
            parts = PurePosixPath(member.filename).parts[1:]
            if member.is_dir() or not parts or ".." in parts or "\\" in member.filename:
                continue
            suffix = PurePosixPath(parts[-1]).suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES or member.file_size > max_file_bytes(suffix):
                continue
            total += member.file_size
            if total > MAX_EXTRACTED_BYTES:
                raise ValueError("This repository has too much text to index here. Try a smaller one.")
            path = target.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))
            written += 1
    return written


def download_github_repo(url: str, target: Path, ref: str = "HEAD") -> str:
    """Download url into target and return its clean address, for links in the answers.

    ref can be a tag or commit, so that a test always reads the same version of a project.
    """
    owner, name = parse_github_url(url)
    extract_text_files(_download_zip(owner, name, ref), target)
    return f"https://github.com/{owner}/{name}"
