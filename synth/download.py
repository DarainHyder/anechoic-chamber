"""Download datasets with mirrors, resume, checksums and safe extraction.

Archives download over several byte-range connections (slow mirrors throttle each
connection), then extract from disk, keeping only the members the pipeline needs.
Every finished step writes a marker file, so a restarted run skips work already done.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from synth.sources import SOURCES

CHUNK = 1 << 20
USER_AGENT = "anechoic-chamber-data-pipeline"
Opener = Callable[..., Any]


class DownloadError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _close(error: BaseException) -> None:
    """HTTP errors hold an open response; close it so sockets are not leaked."""
    if isinstance(error, urllib.error.HTTPError):
        error.close()


def _open(url: str, opener: Opener, start: int = 0, end: int | None = None) -> Any:
    headers = {"User-Agent": USER_AGENT}
    if start or end is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return opener(urllib.request.Request(url, headers=headers), timeout=120)


def download(
    urls: Sequence[str],
    dest: Path,
    sha256: str | None = None,
    expected_size: int | None = None,
    opener: Opener = urllib.request.urlopen,
    log: Callable[[str], None] = print,
) -> Path:
    """Fetch the first mirror that works into dest, resuming a partial .part file."""
    if dest.is_file() and (sha256 is None or sha256_of(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    errors = []
    for url in urls:
        try:
            start = part.stat().st_size if part.is_file() else 0
            with _open(url, opener, start) as response:
                mode = "ab" if start and response.status == 206 else "wb"
                with part.open(mode) as handle:
                    for block in iter(lambda: response.read(CHUNK), b""):
                        handle.write(block)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            _close(error)
            errors.append(f"{url}: {error}")
            log(f"mirror failed, trying next: {url}")
    else:
        raise DownloadError("all mirrors failed: " + "; ".join(errors))

    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        part.unlink()
        raise DownloadError(f"{dest.name}: size {size}, expected {expected_size}")
    if sha256 is not None and sha256_of(part) != sha256:
        part.unlink()
        raise DownloadError(f"{dest.name}: checksum mismatch")
    part.replace(dest)
    return dest


def safe_target(root: Path, member: str) -> Path:
    """Resolve an archive member under root, refusing absolute or escaping paths."""
    pure = PurePosixPath(member)
    if pure.is_absolute() or ".." in pure.parts or ":" in member:
        raise DownloadError(f"unsafe archive member: {member}")
    target = (root / Path(*pure.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise DownloadError(f"unsafe archive member: {member}")
    return target


def _write_member(source: IO[bytes], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        for block in iter(lambda: source.read(CHUNK), b""):
            handle.write(block)


def _marker(dest_dir: Path, name: str) -> Path:
    return dest_dir / f".done-{name}.json"


def _range_total(url: str, opener: Opener) -> int | None:
    """The file size if the server honours byte ranges, else None."""
    with _open(url, opener, 0, 0) as response:
        if response.status != 206:
            return None
        total = str(response.headers.get("Content-Range", "")).rpartition("/")[2]
        return int(total) if total.isdigit() else None


def _fetch_span(url: str, part: Path, start: int, end: int, opener: Opener) -> None:
    """Fill part with bytes start..end (inclusive), resuming what it already holds."""
    have = part.stat().st_size if part.is_file() else 0
    if start + have <= end:
        with _open(url, opener, start + have, end) as response:
            if response.status != 206:
                raise DownloadError(f"{url}: byte range ignored")
            with part.open("ab") as handle:
                for block in iter(lambda: response.read(CHUNK), b""):
                    handle.write(block)
    if part.stat().st_size != end - start + 1:
        got, want = part.stat().st_size, end - start + 1
        raise DownloadError(f"{part.name}: got {got} bytes, expected {want}")


def download_parallel(
    urls: Sequence[str],
    dest: Path,
    connections: int = 8,
    opener: Opener = urllib.request.urlopen,
    log: Callable[[str], None] = print,
    attempts: int = 3,
) -> Path:
    """Fetch dest over several byte-range connections, keeping finished bytes across retries.

    Falls back to one stream (download()) when a mirror ignores byte ranges.
    """
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    plan_file = dest.with_name(dest.name + ".plan")
    errors = []
    for url in [url for _ in range(attempts) for url in urls]:
        try:
            total = _range_total(url, opener)
            if not total:  # ranges unsupported (or an empty file): one plain stream
                return download([url], dest, opener=opener, log=log)
            step = -(-total // connections)
            spans = [(start, min(start + step, total) - 1) for start in range(0, total, step)]
            parts = [dest.with_name(f"{dest.name}.part{i}") for i in range(len(spans))]
            plan = f"{total}/{len(spans)}"
            if not plan_file.is_file() or plan_file.read_text() != plan:
                for stale in dest.parent.glob(f"{dest.name}.part*"):
                    stale.unlink()  # parts of another size or split cannot be reused
                plan_file.write_text(plan)
            log(f"{dest.name}: {total / 1e9:.2f} GB over {len(spans)} connections from {url}")
            t0, had = time.monotonic(), sum(p.stat().st_size for p in parts if p.is_file())
            with ThreadPoolExecutor(len(spans)) as pool:
                jobs = [
                    pool.submit(_fetch_span, url, part, a, b, opener)
                    for part, (a, b) in zip(parts, spans, strict=True)
                ]
                while True:
                    done, pending = wait(jobs, timeout=60, return_when=FIRST_EXCEPTION)
                    got = sum(p.stat().st_size for p in parts if p.is_file())
                    rate = (got - had) / max(time.monotonic() - t0, 1e-9) / 1e6
                    eta = (total - got) / 1e6 / rate if rate > 0 else float("inf")
                    log(f"{dest.name}: {got / total:.0%}, {rate:.2f} MB/s, ETA {eta / 60:.0f} min")
                    if not pending or any(job.exception() for job in done):
                        break
                for job in jobs:
                    job.result()  # re-raise the first failure; finished parts stay for the retry
            with dest.with_name(dest.name + ".part").open("wb") as joined:
                for part in parts:
                    with part.open("rb") as handle:
                        shutil.copyfileobj(handle, joined, CHUNK)
            dest.with_name(dest.name + ".part").replace(dest)
            for part in parts:
                part.unlink()
            plan_file.unlink()
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError, DownloadError) as error:
            _close(error)
            errors.append(f"{url}: {error}")
            log(f"mirror failed, trying next: {url}: {error}")
    raise DownloadError("all mirrors failed: " + "; ".join(errors))


def extract_tar(
    archive: Path,
    dest_dir: Path,
    keep: Callable[[str], bool],
    name: str,
    log: Callable[[str], None] = print,
) -> int:
    """Extract only kept files from a local .tar.gz."""
    marker = _marker(dest_dir, name)
    if marker.is_file():
        return int(json.loads(marker.read_text())["files"])
    count = 0
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not keep(member.name):
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            _write_member(source, safe_target(dest_dir, member.name))
            count += 1
            if count % 2000 == 0:
                log(f"{name}: {count} files")
    marker.write_text(json.dumps({"files": count, "archive": archive.name}))
    return count


def extract_zip(archive: Path, dest_dir: Path, keep: Callable[[str], bool], name: str) -> int:
    marker = _marker(dest_dir, name)
    if marker.is_file():
        return int(json.loads(marker.read_text())["files"])
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir() or not keep(info.filename):
                continue
            with bundle.open(info) as source:
                _write_member(source, safe_target(dest_dir, info.filename))
            count += 1
    marker.write_text(json.dumps({"files": count, "archive": archive.name}))
    return count


@dataclass(frozen=True)
class Dataset:
    name: str
    source: str
    urls: tuple[str, ...]
    kind: str  # "tar" streams; "zip" downloads then extracts
    keep: Callable[[str], bool]


def _librispeech(subset: str) -> Dataset:
    urls = tuple(url for url in SOURCES["librispeech"].urls if url.endswith(f"/{subset}.tar.gz"))
    return Dataset(
        name=f"librispeech-{subset}",
        source="librispeech",
        urls=urls,
        kind="tar",
        keep=lambda member: member.endswith(".flac") or member.endswith("SPEAKERS.TXT"),
    )


DATASETS: dict[str, Dataset] = {
    dataset.name: dataset
    for dataset in (
        Dataset(
            name="esc50",
            source="esc50",
            urls=SOURCES["esc50"].urls,
            kind="zip",
            keep=lambda m: "/audio/" in m and m.endswith(".wav") or m.endswith("meta/esc50.csv"),
        ),
        Dataset(
            name="fsd50k-ground-truth",
            source="fsd50k",
            urls=SOURCES["fsd50k"].urls[:1],
            kind="zip",
            keep=lambda m: m.endswith(".csv"),
        ),
        Dataset(
            name="fsd50k-metadata",
            source="fsd50k",
            urls=SOURCES["fsd50k"].urls[1:],
            kind="zip",
            keep=lambda m: m.endswith(".json") or m.endswith(".csv"),
        ),
        _librispeech("train-clean-100"),
        _librispeech("dev-clean"),
        _librispeech("test-clean"),
        Dataset(
            name="musan",
            source="musan",
            urls=SOURCES["musan"].urls,
            kind="tar",
            keep=lambda m: (
                (m.startswith("musan/music/") or m.startswith("musan/noise/"))
                and m.endswith(".wav")
            ),
        ),
        Dataset(
            name="rirs",
            source="rirs",
            urls=SOURCES["rirs"].urls,
            kind="zip",
            keep=lambda m: (
                m.endswith(".wav")
                and ("real_rirs_isotropic_noises/" in m or "simulated_rirs/" in m)
                and "noise" not in PurePosixPath(m).name.lower()
            ),
        ),
    )
}


def fetch(
    dataset: Dataset,
    root: Path,
    opener: Opener = urllib.request.urlopen,
    log: Callable[[str], None] = print,
    connections: int = 8,
) -> int:
    """Download and extract one dataset under root/<name>/; returns files kept."""
    dest = root / dataset.name
    marker = _marker(dest, dataset.name)
    if marker.is_file():  # extracted already: never fetch the archive again
        return int(json.loads(marker.read_text())["files"])
    dest.mkdir(parents=True, exist_ok=True)
    suffix = ".tar.gz" if dataset.kind == "tar" else ".zip"
    archive = root / "_archives" / f"{dataset.name}{suffix}"
    download_parallel(dataset.urls, archive, connections, opener, log)
    try:
        if dataset.kind == "tar":
            count = extract_tar(archive, dest, dataset.keep, dataset.name, log)
        else:
            count = extract_zip(archive, dest, dataset.keep, dataset.name)
    except (tarfile.TarError, zipfile.BadZipFile, gzip.BadGzipFile, zlib.error, EOFError):
        archive.unlink()  # corrupt download: the next run fetches it again
        raise
    archive.unlink(missing_ok=True)
    return count
