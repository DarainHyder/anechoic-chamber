"""K1 on the local GPU: trigger bank, locked real-world test set, CLAP embeddings.

    python -m scripts.run_k1_local --smoke     a few minutes; outputs in work/K1/outputs_smoke/
    python -m scripts.run_k1_local             full run; outputs in kaggle_outputs/K1_data_bank/

The same steps as kaggle/notebooks/K1_data_bank.ipynb, without Kaggle: all logic is
synth.k1.run(). The judge is the mean of PANNs and AST (synth.realism.MeanTagger).
Corpora, run state and model caches (Hugging Face, torch, PANNs) live
under work/, so nothing is written outside the project folder. FREESOUND_API_KEY is
read from .env. Every stage saves state, so rerunning the same command resumes.
A full run needs about 35 GB free and refuses uncommitted changes to tracked files,
so the manifest's commit is the code that ran. Check it with python -m scripts.ingest_K1.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
CACHE = WORK / "cache"
FULL_OUT = ROOT / "kaggle_outputs" / "K1_data_bank"
SEED = 1234
CLAP_NAME = "laion/clap-htsat-fused"
PANNS_URLS = ("https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",)
PANNS_MIN_BYTES = 300_000_000  # panns-inference re-downloads anything smaller
NEED_GB = {"smoke": 5, "full": 35}


def read_env(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; blank lines, comments and surrounding quotes are ignored."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def repo_commit(root: Path, full: bool) -> str:
    """HEAD; a full run refuses uncommitted changes to tracked files."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and full:
        raise SystemExit(f"commit or revert these changes before a full run:\n{dirty}")
    return head


def run_paths(mode: str) -> dict[str, Any]:
    k1_dir = WORK / "K1"
    return {
        "data_dir": k1_dir / "data",
        "bank_dir": k1_dir / "trigger_bank",
        "realworld_dir": k1_dir / "realworld" / mode,
        "state_dir": k1_dir / "state" / mode,
        "out_dir": FULL_OUT if mode == "full" else k1_dir / "outputs_smoke",
    }


def use_project_caches(env: Any = os.environ) -> None:
    """Point every model cache into work/cache before torch or transformers load."""
    # panns-inference hard-codes ~/panns_data, so the run gets the cache as its home.
    env["HOME"] = str(CACHE)
    env["HF_HOME"] = str(CACHE / "huggingface")
    env["TORCH_HOME"] = str(CACHE / "torch")
    env["XDG_CACHE_HOME"] = str(CACHE)


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - needs GPU and internet
    parser = argparse.ArgumentParser(description="Run K1 on the local GPU.")
    parser.add_argument("--smoke", action="store_true", help="small run, also allowed on CPU")
    args = parser.parse_args(argv)
    mode = "smoke" if args.smoke else "full"

    key = read_env(ROOT / ".env").get("FREESOUND_API_KEY", "")
    if not key:
        raise SystemExit("FREESOUND_API_KEY is missing from .env")
    commit = repo_commit(ROOT, full=not args.smoke)
    paths = run_paths(mode)
    if free_gb(WORK) < NEED_GB[mode]:
        raise SystemExit(f"need {NEED_GB[mode]} GB free under {WORK}")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required for codec simulation")

    use_project_caches()
    import numpy as np
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() and not args.smoke:
        raise SystemExit("no GPU found (only --smoke may run on CPU)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("mode:", mode, "| commit:", commit, "| device:", device, flush=True)

    from synth import download, k1
    from synth.freesound import FreesoundClient

    checkpoint = CACHE / "panns_data" / "Cnn14_mAP=0.431.pth"
    if checkpoint.is_file() and checkpoint.stat().st_size < PANNS_MIN_BYTES:
        checkpoint.unlink()
    download.download_parallel(PANNS_URLS, checkpoint)

    from synth.realism import AstTagger, MeanTagger, PannsTagger

    tagger = MeanTagger([PannsTagger(device=device), AstTagger(device=device)])
    embed_audio, embed_text, extra_versions = load_clap(device)
    extra_versions["judge"] = f"mean of PANNs Cnn14 and {AstTagger.name}"
    make_cfg = k1.K1Config if args.smoke else k1.K1Config.full
    cfg = make_cfg(**paths, seed=SEED, repo_commit=commit)
    deps = k1.Deps(
        fetch=lambda name, root: download.fetch(download.DATASETS[name], root),
        client=FreesoundClient(key),
        tagger=tagger,
        embed_audio=embed_audio,
        embed_text=embed_text,
        versions=versions(extra_versions),
        require_codec=True,
    )
    k1.run(cfg, deps, clap_model=CLAP_NAME)
    print((paths["out_dir"] / "REPORT.md").read_text(encoding="utf-8"))
    print("outputs:", paths["out_dir"])
    if args.smoke:
        print("SMOKE OK")
    return 0


def load_clap(device: str) -> tuple[Any, Any, dict[str, str]]:  # pragma: no cover - GPU model
    import numpy as np
    import torch
    import transformers
    from transformers import ClapModel, ClapProcessor

    from synth import audio as audio_lib

    clap = ClapModel.from_pretrained(CLAP_NAME).to(device).eval()
    processor = ClapProcessor.from_pretrained(CLAP_NAME)
    rate = processor.feature_extractor.sampling_rate

    def features(output: Any) -> Any:
        """transformers versions differ: some return a tensor, some an output object."""
        if isinstance(output, torch.Tensor):
            return output
        for name in ("audio_embeds", "text_embeds", "pooler_output"):
            value = getattr(output, name, None)
            if value is not None:
                return value
        raise TypeError(f"unexpected CLAP output: {type(output)}")

    def embed_audio(signals: Sequence[Any], batch: int = 8) -> Any:
        rows = []
        for start in range(0, len(signals), batch):
            chunk = [audio_lib.resample(s, 16000, rate) for s in signals[start : start + batch]]
            try:
                inputs = processor(audio=chunk, sampling_rate=rate, return_tensors="pt")
            except TypeError:
                inputs = processor(audios=chunk, sampling_rate=rate, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                rows.append(features(clap.get_audio_features(**inputs)).float().cpu().numpy())
        return np.concatenate(rows)

    def embed_text(texts: Sequence[str], batch: int = 32) -> Any:
        rows = []
        for start in range(0, len(texts), batch):
            chunk = list(texts[start : start + batch])
            inputs = processor(text=chunk, padding=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                rows.append(features(clap.get_text_features(**inputs)).float().cpu().numpy())
        return np.concatenate(rows)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    extra = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu}
    return embed_audio, embed_text, extra


def versions(extra: Mapping[str, str]) -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    def installed(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "not installed"

    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    return {
        "python": sys.version.split()[0],
        **extra,
        **{n: installed(n) for n in ("numpy", "scipy", "pyloudnorm", "soundfile")},
        "panns-inference": installed("panns-inference"),
        "ffmpeg": ffmpeg.stdout.split("\n")[0],
        "runner": "scripts/run_k1_local.py",
    }


if __name__ == "__main__":
    sys.exit(main())
