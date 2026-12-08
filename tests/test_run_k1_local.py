"""The local K1 runner: .env parsing, commit pinning, paths and project-local caches."""

import subprocess
from pathlib import Path

import pytest

from scripts import run_k1_local as runner


def test_read_env_skips_comments_and_quotes(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text('# note\n\nFREESOUND_API_KEY="abc=1"\nHF_TOKEN=\nBROKEN LINE\n X = y \n')
    assert runner.read_env(env) == {"FREESOUND_API_KEY": "abc=1", "HF_TOKEN": "", "X": "y"}


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.invalid")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.py").write_text("x = 1\n")
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_repo_commit_is_the_full_head(repo: Path) -> None:
    commit = runner.repo_commit(repo, full=True)
    assert len(commit) == 40  # what scripts.ingest_K1 requires
    (repo / "untracked.txt").write_text("fine")  # untracked files do not change the code that runs
    assert runner.repo_commit(repo, full=True) == commit


def test_full_run_refuses_uncommitted_changes(repo: Path) -> None:
    (repo / "a.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="a.py"):
        runner.repo_commit(repo, full=True)
    assert len(runner.repo_commit(repo, full=False)) == 40  # a smoke test may run on edits


def test_paths_keep_smoke_and_full_apart() -> None:
    smoke, full = runner.run_paths("smoke"), runner.run_paths("full")
    assert full["out_dir"] == runner.ROOT / "kaggle_outputs" / "K1_data_bank"
    assert smoke["out_dir"] != full["out_dir"]
    assert smoke["state_dir"] != full["state_dir"]
    assert smoke["realworld_dir"] != full["realworld_dir"]
    assert smoke["data_dir"] == full["data_dir"]  # corpora are downloaded once
    for path in (*smoke.values(), *full.values()):
        assert path.is_relative_to(runner.ROOT)


def test_model_caches_stay_inside_the_project() -> None:
    env: dict[str, str] = {"HOME": "/home/someone"}
    runner.use_project_caches(env)
    assert set(env) == {"HOME", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"}
    for value in env.values():
        assert Path(value).is_relative_to(runner.WORK)


def test_work_folder_is_ignored_by_git() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", "work/K1/data/x.flac"], cwd=runner.ROOT
    )
    assert result.returncode == 0


def test_versions_record_the_runner_and_packages() -> None:
    record = runner.versions({"torch": "test"})
    assert record["torch"] == "test"
    assert record["runner"] == "scripts/run_k1_local.py"
    assert {"python", "numpy", "scipy", "pyloudnorm", "soundfile", "ffmpeg"} <= set(record)
