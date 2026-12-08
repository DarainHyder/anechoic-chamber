"""Downloads against a local HTTP server: mirrors, resume, checksums, safe extraction."""

import hashlib
import io
import tarfile
import threading
import zipfile
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from synth import download
from synth.download import DATASETS, DownloadError


class RangeHandler(SimpleHTTPRequestHandler):
    """Serves files with byte ranges, quietly. Files under no-range/ ignore ranges;
    a range starting at an offset listed in FAIL_ONCE fails on its first request."""

    FAIL_ONCE: set[int] = set()
    REQUESTS: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        header = self.headers.get("Range")
        self.REQUESTS.append(header or "")
        if header and header.startswith("bytes=") and "/no-range/" not in self.path:
            first, _, last = header[6:].partition("-")
            start, end = int(first), int(last) if last else len(data) - 1
            if start in self.FAIL_ONCE and start > 0:
                self.FAIL_ONCE.discard(start)
                self.send_error(503)
                return
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    root = tmp_path / "served"
    root.mkdir()

    def handler(*args: Any, **kwargs: Any) -> RangeHandler:
        return RangeHandler(*args, directory=str(root), **kwargs)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", root
    httpd.shutdown()
    httpd.server_close()


def quiet(_: str) -> None:
    pass


def test_download_with_checksum(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "a.bin").write_bytes(b"x" * 5000)
    digest = hashlib.sha256(b"x" * 5000).hexdigest()
    out = download.download([f"{base}/a.bin"], tmp_path / "out" / "a.bin", sha256=digest, log=quiet)
    assert out.read_bytes() == b"x" * 5000


def test_falls_back_to_the_next_mirror(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "a.bin").write_bytes(b"data")
    out = download.download(
        ["http://127.0.0.1:9/a.bin", f"{base}/missing.bin", f"{base}/a.bin"],
        tmp_path / "a.bin",
        log=quiet,
    )
    assert out.read_bytes() == b"data"


def test_resumes_a_partial_download(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    payload = bytes(range(256)) * 40
    (root / "big.bin").write_bytes(payload)
    dest = tmp_path / "big.bin"
    (tmp_path / "big.bin.part").write_bytes(payload[:1000])
    download.download([f"{base}/big.bin"], dest, expected_size=len(payload), log=quiet)
    assert dest.read_bytes() == payload


def test_bad_checksum_is_rejected(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "a.bin").write_bytes(b"data")
    with pytest.raises(DownloadError, match="checksum"):
        download.download([f"{base}/a.bin"], tmp_path / "a.bin", sha256="0" * 64, log=quiet)
    assert not (tmp_path / "a.bin").exists()


def test_all_mirrors_failing_raises(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="all mirrors failed"):
        download.download(["http://127.0.0.1:9/x"], tmp_path / "x", log=quiet)


PAYLOAD = bytes(range(256)) * 41  # 10,496 bytes: 8 spans of 1,312


def test_parallel_download_joins_spans_in_order(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "big.bin").write_bytes(PAYLOAD)
    RangeHandler.REQUESTS.clear()
    out = tmp_path / "out"
    dest = download.download_parallel([f"{base}/big.bin"], out / "big.bin", log=quiet)
    assert dest.read_bytes() == PAYLOAD
    assert sum(r.startswith("bytes=") and r != "bytes=0-0" for r in RangeHandler.REQUESTS) == 8
    assert [p.name for p in out.iterdir()] == ["big.bin"]  # parts and plan cleaned up


def test_parallel_download_resumes_parts_after_a_failed_span(
    server: tuple[str, Path], tmp_path: Path
) -> None:
    base, root = server
    (root / "big.bin").write_bytes(PAYLOAD)
    RangeHandler.FAIL_ONCE = {1312 * 3}
    RangeHandler.REQUESTS.clear()
    dest = download.download_parallel([f"{base}/big.bin"], tmp_path / "big.bin", log=quiet)
    assert dest.read_bytes() == PAYLOAD
    spans = [r for r in RangeHandler.REQUESTS if r != "bytes=0-0"]
    assert len(spans) == 9  # 8 spans, plus only the failed one again
    assert spans.count("bytes=3936-5247") == 2


def test_parallel_download_keeps_bytes_from_an_interrupted_run(
    server: tuple[str, Path], tmp_path: Path
) -> None:
    base, root = server
    (root / "big.bin").write_bytes(PAYLOAD)
    (tmp_path / "big.bin.plan").write_text(f"{len(PAYLOAD)}/8")
    (tmp_path / "big.bin.part0").write_bytes(PAYLOAD[:1000])
    (tmp_path / "big.bin.part1").write_bytes(PAYLOAD[1312:2624])
    RangeHandler.REQUESTS.clear()
    dest = download.download_parallel([f"{base}/big.bin"], tmp_path / "big.bin", log=quiet)
    assert dest.read_bytes() == PAYLOAD
    assert "bytes=1000-1311" in RangeHandler.REQUESTS
    assert not any(r.startswith("bytes=1312-") for r in RangeHandler.REQUESTS)


def test_parallel_download_drops_parts_from_another_file(
    server: tuple[str, Path], tmp_path: Path
) -> None:
    base, root = server
    (root / "big.bin").write_bytes(PAYLOAD)
    (tmp_path / "big.bin.plan").write_text("999/8")
    (tmp_path / "big.bin.part0").write_bytes(b"\xff" * 1312)
    dest = download.download_parallel([f"{base}/big.bin"], tmp_path / "big.bin", log=quiet)
    assert dest.read_bytes() == PAYLOAD


def test_parallel_download_falls_back_when_ranges_are_ignored(
    server: tuple[str, Path], tmp_path: Path
) -> None:
    base, root = server
    (root / "no-range").mkdir()
    (root / "no-range/big.bin").write_bytes(PAYLOAD)
    dest = download.download_parallel([f"{base}/no-range/big.bin"], tmp_path / "big.bin", log=quiet)
    assert dest.read_bytes() == PAYLOAD


def test_parallel_download_tries_the_next_mirror(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "big.bin").write_bytes(PAYLOAD)
    urls = ["http://127.0.0.1:9/big.bin", f"{base}/missing.bin", f"{base}/big.bin"]
    assert download.download_parallel(urls, tmp_path / "b", log=quiet).read_bytes() == PAYLOAD
    with pytest.raises(DownloadError, match="all mirrors failed"):
        download.download_parallel(["http://127.0.0.1:9/x"], tmp_path / "x", log=quiet)


def make_tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_fetch_tar_keeps_only_wanted_members(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "c.tar.gz").write_bytes(
        make_tar({"musan/music/a.wav": b"m", "musan/speech/b.wav": b"s", "musan/noise/c.wav": b"n"})
    )
    musan = download.Dataset("musan", "musan", (f"{base}/c.tar.gz",), "tar", DATASETS["musan"].keep)
    assert download.fetch(musan, tmp_path / "data", log=quiet) == 2
    dest = tmp_path / "data/musan"
    assert (dest / "musan/music/a.wav").read_bytes() == b"m"
    assert not (dest / "musan/speech/b.wav").exists()
    assert not (tmp_path / "data/_archives/musan.tar.gz").exists()
    (root / "c.tar.gz").unlink()  # a rerun trusts the marker and never downloads again
    assert download.fetch(musan, tmp_path / "data", log=quiet) == 2


def test_fetch_deletes_a_corrupt_archive(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    good = make_tar({"musan/music/a.wav": b"m" * 5000})
    (root / "c.tar.gz").write_bytes(good[: len(good) // 2])
    musan = download.Dataset("musan", "musan", (f"{base}/c.tar.gz",), "tar", DATASETS["musan"].keep)
    with pytest.raises((tarfile.TarError, EOFError)):
        download.fetch(musan, tmp_path / "data", log=quiet)
    assert not (tmp_path / "data/_archives/musan.tar.gz").exists()
    (root / "c.tar.gz").write_bytes(good)
    assert download.fetch(musan, tmp_path / "data", log=quiet) == 1


@pytest.mark.parametrize("name", ["../evil.wav", "/abs/evil.wav", "a/../../evil.wav", "C:evil.wav"])
def test_unsafe_members_are_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(DownloadError, match="unsafe"):
        download.safe_target(tmp_path, name)


def test_unsafe_tar_member_stops_extraction(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    (root / "bad.tar.gz").write_bytes(make_tar({"../../evil.wav": b"x"}))
    with pytest.raises(DownloadError, match="unsafe"):
        download.extract_tar(root / "bad.tar.gz", tmp_path / "d", lambda _: True, "bad", log=quiet)
    assert not (tmp_path / "evil.wav").exists()


def test_fetch_zip_dataset(server: tuple[str, Path], tmp_path: Path) -> None:
    base, root = server
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("ESC-50-master/audio/1-100-A-1.wav", b"w")
        bundle.writestr("ESC-50-master/meta/esc50.csv", b"filename,fold")
        bundle.writestr("ESC-50-master/README.md", b"r")
    (root / "esc.zip").write_bytes(buffer.getvalue())
    dataset = download.Dataset(
        "esc50", "esc50", (f"{base}/esc.zip",), "zip", DATASETS["esc50"].keep
    )
    assert download.fetch(dataset, tmp_path / "data", log=quiet) == 2
    assert (tmp_path / "data/esc50/ESC-50-master/meta/esc50.csv").is_file()
    assert not (tmp_path / "data/_archives/esc50.zip").exists()


@pytest.mark.parametrize(
    ("dataset", "member", "kept"),
    [
        ("librispeech-dev-clean", "LibriSpeech/dev-clean/84/121123/84-121123-0000.flac", True),
        ("librispeech-dev-clean", "LibriSpeech/dev-clean/84/121123/84-121123.trans.txt", False),
        ("librispeech-dev-clean", "LibriSpeech/SPEAKERS.TXT", True),
        ("rirs", "RIRS_NOISES/simulated_rirs/smallroom/Room001/Room001-00001.wav", True),
        (
            "rirs",
            "RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_largeroom1_near_angla.wav",
            True,
        ),
        (
            "rirs",
            "RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_noise_largeroom1_1.wav",
            False,
        ),
        ("rirs", "RIRS_NOISES/pointsource_noises/noise-free-sound-0001.wav", False),
        ("esc50", "ESC-50-master/audio/1-100-A-1.wav", True),
    ],
)
def test_member_filters(dataset: str, member: str, kept: bool) -> None:
    assert DATASETS[dataset].keep(member) is kept


def test_every_dataset_has_https_mirrors() -> None:
    for dataset in DATASETS.values():
        assert dataset.urls and all(url.startswith("https://") for url in dataset.urls)
        assert dataset.kind in {"tar", "zip"}
