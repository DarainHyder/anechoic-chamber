"""K1: build the trigger bank, the locked real-world test set and CLAP embeddings.

The runner (scripts/run_k1_local.py) only sets up the GPU, secrets and models, then
calls run(). Everything here runs with stand-in models too, which is how the tests
exercise it.
Each stage leaves state behind, so a restarted run continues where it stopped.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eval import judge_calibration, realworld
from eval.realworld import RealWorldClip
from synth import audio, data_card, freesound, realism, splits, vocab
from synth.audio import SAMPLE_RATE, Audio
from synth.freesound import FreesoundClient, Manifest
from synth.licences import normalise, release_allowed
from synth.mix import ClipRef, MixConfig, MixtureSampler, Pools
from synth.realism import Detection, Tagger
from synth.sources import SOURCES
from synth.splits import Assignment

TRIGGERS = realism.TRIGGER_GROUPS
# datetime.UTC needs Python 3.11; Kaggle's Python version is unverified, so stay compatible.
UTC = timezone.utc  # noqa: UP017

TRIGGER_QUERIES: dict[str, tuple[str, ...]] = {
    "chewing_eating": (
        "chewing", "eating crisps", "crunching", "eating apple", "chewing gum",
        "slurping", "munching", "lip smack", "eating chips", "biting",
    ),
    "sniffing_breathing": (
        "sniffing", "sniff", "breathing", "nose blowing", "snort",
        "heavy breathing", "sniffle", "throat clearing",
    ),
    "clicks": (
        "pen click", "mouse click", "clicking", "ballpoint pen", "clock tick",
        "finger tapping", "knuckle crack", "switch click",
    ),
    "typing": (
        "keyboard typing", "typing", "mechanical keyboard", "laptop keyboard",
        "typewriter", "computer keyboard",
    ),
}  # fmt: skip
FSD50K_CLASSES: dict[str, tuple[str, ...]] = {
    "chewing_eating": ("Chewing_and_mastication", "Crunch", "Biting"),
    "sniffing_breathing": ("Breathing", "Sniff", "Snort", "Gasp", "Pant"),
    "clicks": ("Tick", "Clicking", "Tap", "Tick-tock"),
    "typing": ("Typing", "Computer_keyboard", "Typewriter"),
}
ESC50_CLASSES: dict[str, tuple[str, ...]] = {
    "chewing_eating": ("drinking_sipping",),
    "sniffing_breathing": ("breathing", "snoring", "sneezing"),
    "clicks": ("mouse_click", "clock_tick"),
    "typing": ("keyboard_typing",),
}
FULL_DATASETS = (
    "esc50",
    "fsd50k-ground-truth",
    "librispeech-train-clean-100",
    "librispeech-dev-clean",
    "librispeech-test-clean",
    "musan",
    "rirs",
)
SMOKE_DATASETS = ("esc50", "fsd50k-ground-truth", "librispeech-dev-clean")

EmbedAudio = Callable[[Sequence[Audio]], NDArray[np.floating]]
EmbedText = Callable[[Sequence[str]], NDArray[np.floating]]


@dataclass(frozen=True)
class K1Config:
    data_dir: Path
    bank_dir: Path
    realworld_dir: Path
    out_dir: Path
    state_dir: Path
    smoke: bool = True
    seed: int = 1234
    repo_commit: str = ""
    datasets: tuple[str, ...] = SMOKE_DATASETS
    per_trigger: int = 8
    per_query: int = 10
    fsd50k_per_group: int = 4
    realworld_per_query: int = 3
    realworld_queries_per_scene: int | None = 1
    realworld_size: int = realworld.TARGET_SIZE
    realworld_seconds: tuple[float, float] = (5.0, 60.0)
    realworld_min_speech: float = 0.3
    mix_splits: tuple[str, ...] = splits.SPLITS
    mixtures: int = 20
    samples: int = 5
    spectrograms: int = 20
    clap_max_clips: int = 50

    @classmethod
    def full(cls, **paths: Any) -> K1Config:
        return cls(
            **paths,
            smoke=False,
            datasets=FULL_DATASETS,
            per_trigger=400,
            per_query=150,
            fsd50k_per_group=300,
            realworld_per_query=25,
            realworld_queries_per_scene=None,
            mix_splits=(splits.TRAIN,),
            mixtures=600,
            clap_max_clips=300,
        )


@dataclass
class Deps:
    fetch: Callable[[str, Path], int]
    client: FreesoundClient
    tagger: Tagger
    embed_audio: EmbedAudio
    embed_text: EmbedText
    versions: Mapping[str, str] = field(default_factory=dict)
    log: Callable[[str], None] = print
    require_codec: bool = True


class Progress:
    """Prints progress with elapsed time and an ETA."""

    def __init__(self, label: str, total: int, log: Callable[[str], None], every: int = 10) -> None:
        self.label, self.total, self.log, self.every = label, max(total, 1), log, every
        self.start = time.monotonic()
        self.done = 0

    def step(self, count: int = 1) -> None:
        self.done += count
        if self.done % self.every == 0 or self.done >= self.total:
            elapsed = time.monotonic() - self.start
            eta = elapsed / self.done * (self.total - self.done)
            self.log(f"[{self.label}] {self.done}/{self.total} | {elapsed:.0f}s | ETA {eta:.0f}s")


# ---- inventories of downloaded data ----------------------------------------------


def esc50_clips(root: Path) -> list[tuple[str, Path, int]]:
    """(trigger group, path, fold) for ESC-50 classes that match a trigger."""
    metas = list(root.glob("**/meta/esc50.csv"))
    if not metas:
        return []
    meta = metas[0]
    wanted = {cls: group for group, classes in ESC50_CLASSES.items() for cls in classes}
    found = []
    with meta.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["category"] in wanted:
                path = meta.parent.parent / "audio" / row["filename"]
                if path.is_file():
                    found.append((wanted[row["category"]], path, int(row["fold"])))
    return sorted(found, key=lambda item: item[1].name)


def fsd50k_ids(root: Path, per_group: int) -> dict[str, list[int]]:
    """Freesound IDs per trigger group from FSD50K's dev and eval label files.

    FSD50K labels whole clips, so a clip tagged Tick can be a chiming clock. A clip is
    kept only if every label is one of its group's classes or a parent label FSD50K
    always adds with them (for example Clock with Tick-tock)."""
    rows: list[set[str]] = []
    fnames: list[int] = []
    for path in sorted(root.glob("**/*.csv")):
        if path.stem not in {"dev", "eval"}:
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append({label.strip().lower() for label in row.get("labels", "").split(",")})
                fnames.append(int(row["fname"]))

    def parents(cls: str) -> set[str]:
        having = [labels for labels in rows if cls in labels]
        return set.intersection(*having) - {cls} if having else set()

    ids: dict[str, set[int]] = {group: set() for group in FSD50K_CLASSES}
    for group, classes in FSD50K_CLASSES.items():
        own = {cls.lower() for cls in classes}
        allowed = own.union(*(parents(cls) for cls in own))
        for fname, labels in zip(fnames, rows, strict=True):
            if labels & own and labels <= allowed:
                ids[group].add(fname)
    return {group: sorted(found)[:per_group] for group, found in ids.items() if found}


def files(root: Path, pattern: str) -> list[Path]:
    return sorted(root.glob(pattern)) if root.is_dir() else []


def relative_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


# ---- real-world test set -------------------------------------------------------------


def window_scores(tagger: Tagger, signal: Audio, group: str) -> tuple[float, float]:
    """Best speech and trigger scores over 4 s windows (2 s hop, first 60 s)."""
    window, hop = 4 * SAMPLE_RATE, 2 * SAMPLE_RATE
    signal = signal[: 60 * SAMPLE_RATE]
    if len(signal) < window:
        signal = np.pad(signal, (0, window - len(signal)))
    speech = trigger = 0.0
    for start in range(0, len(signal) - window + 1, hop):
        probs = tagger(signal[start : start + window])
        speech = max(speech, realism.group_score(probs, tagger.labels, "speech"))
        trigger = max(trigger, realism.group_score(probs, tagger.labels, group))
    return speech, trigger


def build_realworld(cfg: K1Config, deps: Deps, judge: Detection) -> list[RealWorldClip]:
    state = cfg.state_dir / "realworld_test_set.json"
    if state.is_file():
        deps.log("real-world test set: reusing the locked set from state")
        return realworld.load_lock(state)
    candidates_dir = cfg.realworld_dir / "candidates"
    filters = freesound.build_filter(*cfg.realworld_seconds)
    queries = {
        scene: qs[: cfg.realworld_queries_per_scene] if cfg.realworld_queries_per_scene else qs
        for scene, qs in realworld.SCENES.items()
    }
    total = sum(len(qs) for qs in queries.values()) * cfg.realworld_per_query
    progress = Progress("real-world candidates", total, deps.log)
    found: list[RealWorldClip] = []
    records: list[dict[str, Any]] = []  # every search hit, so thresholds can be revisited
    seen: set[int] = set()
    for scene, scene_queries in queries.items():
        group = realworld.SCENE_TRIGGER[scene]
        threshold = judge.thresholds[group]
        for query in scene_queries:
            for sound in deps.client.iter_search(query, filters, cfg.realworld_per_query):
                progress.step()
                sound_id = int(sound["id"])
                if sound_id in seen:
                    continue
                seen.add(sound_id)
                licence = normalise(str(sound.get("license", "")))
                record: dict[str, Any] = {
                    "freesound_id": sound_id,
                    "username": str(sound.get("username", "")),
                    "licence": licence,
                    "scene": scene,
                    "query": query,
                    "duration": float(sound.get("duration", 0.0)),
                }
                records.append(record)
                if not release_allowed(licence):
                    record["status"] = "licence"
                    continue
                path = candidates_dir / f"{sound_id}.ogg"
                if path.is_file():  # kept from an earlier run: no second download
                    data = path.read_bytes()
                else:
                    try:
                        data = deps.client.fetch_preview(sound)
                    except freesound.FreesoundError as error:
                        deps.log(f"skip {sound_id}: {error}")
                        record["status"] = "fetch_failed"
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                speech, trigger = window_scores(deps.tagger, audio.load(path), group)
                passed = speech >= cfg.realworld_min_speech and trigger >= threshold
                record.update(
                    status="judged",
                    speech_score=round(speech, 4),
                    trigger_score=round(trigger, 4),
                    trigger_threshold=threshold,
                    passed=passed,
                )
                if passed:
                    found.append(
                        RealWorldClip(
                            freesound_id=sound_id,
                            username=str(sound.get("username", "")),
                            licence=licence,
                            source_url=f"https://freesound.org/s/{sound_id}/",
                            scene=scene,
                            sha256=hashlib.sha256(data).hexdigest(),
                            duration=float(sound.get("duration", 0.0)),
                            speech_score=round(speech, 4),
                            trigger_score=round(trigger, 4),
                        )
                    )
    (cfg.state_dir / "realworld_candidates.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    chosen = realworld.select(found, cfg.realworld_size)
    judged = sum(r.get("status") == "judged" for r in records)
    deps.log(
        f"real-world test set: {len(records)} search hits, {judged} judged, "
        f"{len(found)} passed the judge, {len(chosen)} chosen"
    )
    clips_dir = cfg.realworld_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for clip in chosen:
        name = f"{clip.freesound_id}.ogg"
        shutil.copyfile(candidates_dir / name, clips_dir / name)
    if not chosen:
        return []
    created = datetime.now(UTC).date().isoformat()
    realworld.write_lock(chosen, state, created)
    return chosen


# ---- judge calibration (held-out audio only) -----------------------------------------

CALIBRATION_BEDS = 300


def validation_pools(cfg: K1Config) -> Pools:
    """Speech, music, noise and room pools from the validation split only."""
    inv = inventory(replace(cfg, mix_splits=(splits.VAL,)), [], [])
    # The sampler insists on a trigger pool; a bed with no events never draws from it.
    unused = {"none": [ClipRef("none", data=np.zeros(SAMPLE_RATE, dtype=np.float32))]}
    return Pools(
        speech=inv.speech, triggers=unused, music=inv.music, noise=inv.noise, rirs=inv.rirs
    )


def calibration_negatives(cfg: K1Config, require_codec: bool) -> list[Audio]:
    """Trigger-free beds built exactly like the mixtures (voices, music, noise, room, codec)
    from validation-split audio the mixtures never use. Each gives the whole bed, as the
    false-trigger check hears it, and a random 2 s window, as the trigger check hears it."""
    pools = validation_pools(cfg)
    if not pools.speech:
        return []
    config = MixConfig(event_count_probs=(1.0, 0.0, 0.0), require_codec=require_codec)
    sampler = MixtureSampler(pools, config, seed=cfg.seed + 1)  # other draws than the mixtures
    rng = np.random.default_rng(cfg.seed)
    length = realism.EVENT_WINDOW_SECONDS
    windows: list[Audio] = []
    for index in range(CALIBRATION_BEDS):
        bed = sampler.sample(index).mixture
        start = float(rng.uniform(0.0, max(0.0, config.seconds - length)))
        windows += [bed, realism.window(bed, start, length)]
    return windows


def calibration_positives(
    cfg: K1Config, collected: Sequence[freesound.ClipRecord], test_set: Sequence[RealWorldClip]
) -> dict[str, list[Audio]]:
    """Validation-split clips that people labelled (ESC-50 fold 4, FSD50K), loudest 2 s.
    Taken before CLAP curation, so CLAP has no say in how the judge is checked."""
    test_users = realworld.uploaders(test_set)
    paths: dict[str, list[Path]] = {group: [] for group in TRIGGERS}
    for group, path, fold in esc50_clips(cfg.data_dir / "esc50"):
        if splits.esc50(path.name, fold).split == splits.VAL:
            paths[group].append(path)
    for r in collected:
        item = f"fs:{r.freesound_id}"
        if r.origin == "fsd50k" and splits.freesound(item, r.username, test_users).split == "val":
            paths[r.group].append(cfg.bank_dir / r.file)
    window = realism.EVENT_WINDOW_SECONDS
    return {
        group: [judge_calibration.loudest_window(audio.load(p), window) for p in found]
        for group, found in paths.items()
    }


# ---- trigger bank ----------------------------------------------------------------------


def build_bank(
    cfg: K1Config, deps: Deps, test_uploaders: Iterable[str]
) -> list[freesound.ClipRecord]:
    manifest = Manifest(cfg.state_dir / "freesound_bank.jsonl")
    filters = freesound.build_filter(0.5, 30)
    gt_dir = cfg.data_dir / "fsd50k-ground-truth"
    ids = fsd50k_ids(gt_dir, cfg.fsd50k_per_group) if gt_dir.is_dir() else {}
    deps.log(f"FSD50K IDs per group: { {g: len(v) for g, v in ids.items()} }")
    if ids:  # drop clips an earlier, looser label rule collected; collect() then tops up
        records = manifest.load()
        wanted = [
            r for r in records if r.origin != "fsd50k" or r.freesound_id in ids.get(r.group, [])
        ]
        if len(wanted) < len(records):
            deps.log(f"trigger bank: dropped {len(records) - len(wanted)} FSD50K clips")
            manifest.path.write_text(
                "".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in wanted),
                encoding="utf-8",
            )
    queries = {group: TRIGGER_QUERIES[group] for group in TRIGGERS}
    candidates = chain(
        freesound.id_candidates(deps.client, ids, filters),
        freesound.search_candidates(deps.client, queries, filters, cfg.per_query),
    )
    stats = freesound.collect(
        deps.client,
        candidates,
        cfg.bank_dir,
        manifest,
        per_group=cfg.per_trigger,
        exclude_usernames=test_uploaders,
        log=deps.log,
    )
    deps.log(f"trigger bank: {asdict(stats)}")
    return manifest.load()


# ---- bank curation with CLAP (never with the judge) ---------------------------------

NEGATIVE_PROMPTS = (
    "people talking",
    "music",
    "silence",
    "background noise",
    "traffic noise",
    "birds singing",
    "wind noise",
    "electrical hum",
)
CURATION_WINDOWS = 8


def clip_windows(signal: Audio, seconds: float = 4.0, hop: float = 2.0) -> list[Audio]:
    size, step = int(seconds * SAMPLE_RATE), int(hop * SAMPLE_RATE)
    if len(signal) < size:
        signal = np.pad(signal, (0, size - len(signal)))
    starts = range(0, len(signal) - size + 1, step)
    return [signal[s : s + size] for s in starts][:CURATION_WINDOWS]


def curation_classes(deps: Deps) -> tuple[list[str], NDArray[np.float64]]:
    """One CLAP text vector per trigger (mean of its phrases) and per negative prompt."""
    rows = vocab.load()
    names: list[str] = []
    vectors = []
    for group in TRIGGERS:
        phrases = [phrase for g, phrase in rows if g == group]
        vectors.append(_normalise_rows(deps.embed_text(phrases).mean(axis=0)))
        names.append(group)
    for prompt in NEGATIVE_PROMPTS:
        vectors.append(_normalise_rows(deps.embed_text([prompt])[0]))
        names.append(f"negative:{prompt}")
    return names, np.stack(vectors)


def judge_clip(
    window_vectors: NDArray[np.floating],
    names: Sequence[str],
    classes: NDArray[np.floating],
    group: str,
) -> tuple[bool, int]:
    """Keep a clip if, in some window, its own trigger beats every negative prompt and
    ranks first or second among the triggers (clicks and typing overlap acoustically)."""
    sims = _normalise_rows(window_vectors) @ np.asarray(classes).T
    own = names.index(group)
    trigger_idx = [i for i, n in enumerate(names) if not n.startswith("negative:")]
    negative_idx = [i for i, n in enumerate(names) if n.startswith("negative:")]
    for w, row in enumerate(sims):
        beats_negatives = row[own] > row[negative_idx].max()
        rank = sum(row[i] > row[own] for i in trigger_idx)
        if beats_negatives and rank <= 1:
            return True, w
    return False, -1


def curate_bank(
    cfg: K1Config, deps: Deps, bank: Sequence[freesound.ClipRecord]
) -> tuple[list[freesound.ClipRecord], dict[str, Any]]:
    cache_path = cfg.state_dir / "curation.json"
    cache: dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    names, classes = curation_classes(deps)
    todo = [r for r in bank if str(r.freesound_id) not in cache]
    progress = Progress("curation", len(todo), deps.log, every=50)
    for count, record in enumerate(todo, start=1):
        signal = audio.load(cfg.bank_dir / record.file)[: 30 * SAMPLE_RATE]
        vectors = deps.embed_audio(clip_windows(signal))
        keep, best = judge_clip(vectors, names, classes, record.group)
        cache[str(record.freesound_id)] = {"group": record.group, "keep": keep, "window": best}
        progress.step()
        if count % 50 == 0:
            cache_path.write_text(json.dumps(cache))
    cache_path.write_text(json.dumps(cache))
    kept = [r for r in bank if cache[str(r.freesound_id)]["keep"]]
    stats: dict[str, Any] = {"method": "CLAP zero-shot", "negatives": list(NEGATIVE_PROMPTS)}
    for group in TRIGGERS:
        total = sum(1 for r in bank if r.group == group)
        stats[group] = {"total": total, "kept": sum(1 for r in kept if r.group == group)}
    deps.log(f"curation: {stats}")
    return kept, stats


# ---- splits, pools, embeddings, mixtures ----------------------------------------


@dataclass
class Inventory:
    assignments: list[Assignment]
    speech: list[ClipRef]
    music: list[ClipRef]
    noise: list[ClipRef]
    rirs: list[ClipRef]
    triggers: dict[str, list[ClipRef]]
    trigger_splits: dict[str, str]


def inventory(
    cfg: K1Config, bank: Sequence[freesound.ClipRecord], test_set: Sequence[RealWorldClip]
) -> Inventory:
    test_users = realworld.uploaders(test_set)
    assigned: list[Assignment] = []
    clip_refs: dict[str, ClipRef] = {}
    trigger_group: dict[str, str] = {}

    for group, path, fold in esc50_clips(cfg.data_dir / "esc50"):
        a = splits.esc50(path.name, fold)
        assigned.append(a)
        clip_refs[a.item] = ClipRef(f"esc50:{path.name}", path)
        trigger_group[a.item] = group
    for record in bank:
        a = splits.freesound(f"fs:{record.freesound_id}", record.username, test_users)
        assigned.append(a)
        clip_refs[a.item] = ClipRef(a.item, cfg.bank_dir / record.file)
        trigger_group[a.item] = record.group
    for clip in test_set:
        assigned.append(splits.freesound(f"rw:{clip.freesound_id}", clip.username, test_users))

    speech: list[ClipRef] = []
    music: list[ClipRef] = []
    noise: list[ClipRef] = []
    rirs: list[ClipRef] = []
    for path in files(cfg.data_dir, "librispeech-*/**/*.flac"):
        a = splits.librispeech(relative_posix(path, cfg.data_dir))
        assigned.append(a)
        if a.split in cfg.mix_splits:
            speech.append(ClipRef(a.item, path))
    for path in files(cfg.data_dir / "musan", "**/*.wav"):
        a = splits.musan(relative_posix(path, cfg.data_dir))
        assigned.append(a)
        if a.split in cfg.mix_splits:
            (music if "/music/" in a.item else noise).append(ClipRef(a.item, path))
    for path in files(cfg.data_dir / "rirs", "**/*.wav"):
        a = splits.rir(relative_posix(path, cfg.data_dir))
        assigned.append(a)
        if a.split in cfg.mix_splits:
            rirs.append(ClipRef(a.item, path))

    triggers: dict[str, list[ClipRef]] = {group: [] for group in TRIGGERS}
    trigger_splits = {}
    for a in assigned:
        if a.item in trigger_group:
            trigger_splits[a.item] = a.split
            if a.split in cfg.mix_splits:
                triggers[trigger_group[a.item]].append(clip_refs[a.item])
    return Inventory(assigned, speech, music, noise, rirs, triggers, trigger_splits)


def _normalise_rows(matrix: NDArray[np.floating]) -> NDArray[np.float64]:
    data = np.asarray(matrix, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(data, axis=-1, keepdims=True), 1e-12)
    return np.asarray(data / norms, dtype=np.float64)


def embeddings(
    cfg: K1Config, deps: Deps, inv: Inventory, model: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """CLAP centroids for each trigger plus all 300 phrases, and a sanity check."""
    triggers: dict[str, Any] = {}
    for group in TRIGGERS:
        clips = sorted(inv.triggers[group], key=lambda c: c.clip_id)[: cfg.clap_max_clips]
        if not clips:
            continue
        signals = [c.load()[: 10 * SAMPLE_RATE] for c in clips]
        vectors = _normalise_rows(deps.embed_audio(signals))
        centroid = _normalise_rows(vectors.mean(axis=0))
        triggers[group] = {"clips": len(clips), "vector": [round(float(v), 6) for v in centroid]}
    rows = vocab.load()
    text = _normalise_rows(deps.embed_text([phrase for _, phrase in rows]))
    phrases = [
        {"group": group, "phrase": phrase, "vector": [round(float(v), 6) for v in vector]}
        for (group, phrase), vector in zip(rows, text, strict=True)
    ]
    text_centroids = {
        group: _normalise_rows(
            text[[i for i, (g, _) in enumerate(rows) if g == group]].mean(axis=0)
        )
        for group in TRIGGERS
    }
    nearest = {}
    for group, item in triggers.items():
        audio_vec = np.asarray(item["vector"])
        scores = {other: float(audio_vec @ vec) for other, vec in text_centroids.items()}
        nearest[group] = max(scores, key=lambda k: scores[k])
    agreement = {
        "nearest_text_group": nearest,
        "accuracy": sum(nearest[g] == g for g in nearest) / len(nearest) if nearest else None,
    }
    dim = len(phrases[0]["vector"]) if phrases else 0
    payload = {"model": model, "dim": dim, "triggers": triggers, "phrases": phrases}
    return payload, agreement


def mixtures(cfg: K1Config, deps: Deps, inv: Inventory, judge: Detection) -> dict[str, Any]:
    pools = Pools(
        speech=inv.speech, triggers=inv.triggers, music=inv.music, noise=inv.noise, rirs=inv.rirs
    )
    mix_config = MixConfig(require_codec=deps.require_codec)
    sampler = MixtureSampler(pools, mix_config, seed=cfg.seed)
    progress = Progress("mixtures", cfg.mixtures, deps.log, every=20)
    checks = []
    spectrogram_every = max(1, cfg.mixtures // cfg.spectrograms)
    saved = 0
    for index in range(cfg.mixtures):
        m = sampler.sample(index)
        checks.append(realism.check(m, mix_config, deps.tagger, judge))
        if m.spec.events and saved < cfg.samples:
            for part, signal in (("mixture", m.mixture), ("trigger", m.trigger), ("bed", m.bed)):
                audio.save(cfg.out_dir / "samples" / f"{index:03d}_{part}.wav", signal)
            saved += 1
        if index % spectrogram_every == 0 and index // spectrogram_every < cfg.spectrograms:
            events = ", ".join(f"{e.trigger} {e.measured_tbr_db:+.1f} dB" for e in m.spec.events)
            title = f"mixture {index}: {events or 'no trigger'} | codec {m.spec.codec or 'none'}"
            realism.render_spectrogram(m, cfg.out_dir / "spectrograms" / f"{index:03d}.png", title)
        progress.step()
    summary = realism.summarise(checks)
    summary["config"] = asdict(mix_config)
    (cfg.out_dir / "mixture_checks.jsonl").write_text(
        "".join(json.dumps(asdict(c)) + "\n" for c in checks), encoding="utf-8"
    )
    return summary


# ---- outputs ---------------------------------------------------------------------------


def file_list(root: Path, skip: Iterable[str] = ("manifest.json",)) -> list[dict[str, Any]]:
    skipped = set(skip)
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = relative_posix(path, root)
        if rel in skipped:
            continue
        rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": audio_sha(path)})
    return rows


def audio_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def report(metrics: Mapping[str, Any]) -> str:
    realism_gate = metrics["mixtures"]["gate"]
    lines = [
        "# K1 data bank report",
        "",
        f"Smoke test: {metrics['smoke']}. Repo commit: `{metrics['repo_commit'] or 'unknown'}`.",
        "",
        "## Gate checks",
        "",
        "| Check | Target | Actual | Result |",
        "| --- | --- | --- | --- |",
    ]
    leak = metrics["leakage"]
    lines.append(
        f"| Groups in two splits | 0 | {leak['groups_in_two_splits']} | "
        f"{'PASS' if leak['groups_in_two_splits'] == 0 else 'FAIL'} |"
    )
    lines.append(
        f"| Test-set uploaders in train or val | 0 | {leak['test_uploaders_in_train']} | "
        f"{'PASS' if leak['test_uploaders_in_train'] == 0 else 'FAIL'} |"
    )
    for name, result in realism_gate.items():
        actual = result["actual"]
        shown = f"{actual:.3f}" if isinstance(actual, float) else actual
        verdict = {True: "PASS", False: "FAIL", None: "NOT MEASURED"}[result["passed"]]
        lines.append(f"| {name} | {result['target']} | {shown} | {verdict} |")
    rw = metrics["realworld"]
    judge = metrics["judge"]
    lines += [
        "",
        "## Data",
        "",
        f"- Real-world test set: {rw['size']} of {rw['target']} clips "
        f"({rw.get('search_hits')} search hits, {rw.get('judged')} judged, "
        f"{rw.get('passed_judge')} passed the judge).",
        f"- Judge thresholds (false alarms {judge['target_false_alarm_per_trigger']} per "
        f"trigger on {judge['negatives']} trigger-free windows; any trigger "
        f"{judge['any_trigger_false_alarm_rate']}): "
        f"{ {g: round(v['threshold'], 4) for g, v in judge['groups'].items()} }.",
        f"- Judge recall on held-out labelled clips: "
        f"{ {g: (v['recall'], v['clips']) for g, v in judge['recall'].items()} } (recall, clips).",
        f"- Trigger bank (Freesound): {metrics['bank']['clips']} clips, per group "
        f"{metrics['bank']['per_group']}.",
        f"- Mixture trigger pools: {metrics['pools']['triggers']}.",
        f"- CLAP audio-to-text agreement: {metrics['embeddings']['accuracy']} "
        f"(nearest text group per trigger: {metrics['embeddings']['nearest_text_group']}).",
        f"- Trigger heard in the mixture: {metrics['mixtures']['trigger_detect_rate']}, by trigger "
        f"{metrics['mixtures']['trigger_detect_rate_by_trigger']}.",
        f"- Clean trigger alone, same windows (upper bound): "
        f"{metrics['mixtures'].get('clean_trigger_detect_rate')}, by trigger "
        f"{metrics['mixtures'].get('clean_trigger_detect_rate_by_trigger')}.",
        f"- Retention (mixture / alone) by trigger: "
        f"{metrics['mixtures'].get('trigger_retention_rate_by_trigger')}.",
        f"- Bank curation (CLAP): {metrics.get('curation')}.",
        "",
        "Listen to `samples/` and look at `spectrograms/` before accepting these numbers.",
    ]
    return "\n".join(lines) + "\n"


STATE_KEYS = (
    "smoke", "seed", "per_trigger", "per_query", "fsd50k_per_group", "realworld_per_query",
    "realworld_queries_per_scene", "realworld_size", "realworld_seconds",
)  # fmt: skip


def check_state(cfg: K1Config) -> None:
    """Refuse to reuse state written by a different configuration (such as a smoke test)."""
    fingerprint = {key: getattr(cfg, key) for key in STATE_KEYS}
    fingerprint = json.loads(json.dumps(fingerprint))  # tuples become lists, as stored
    path = cfg.state_dir / "config.json"
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored != fingerprint:
            raise RuntimeError(
                f"{cfg.state_dir} was written by a different configuration "
                f"(stored {stored}, now {fingerprint}); use a separate state folder"
            )
    else:
        path.write_text(json.dumps(fingerprint))


def run(cfg: K1Config, deps: Deps, clap_model: str = "laion/clap-htsat-fused") -> dict[str, Any]:
    for folder in (cfg.data_dir, cfg.bank_dir, cfg.realworld_dir, cfg.state_dir):
        folder.mkdir(parents=True, exist_ok=True)
    check_state(cfg)
    # Outputs are rebuilt from state on every run, so nothing from an earlier run can mix in.
    shutil.rmtree(cfg.out_dir, ignore_errors=True)
    cfg.out_dir.mkdir(parents=True)
    started = time.monotonic()
    log = deps.log

    downloads = {}
    for name in cfg.datasets:
        t0 = time.monotonic()
        downloads[name] = deps.fetch(name, cfg.data_dir)
        log(f"download {name}: {downloads[name]} files in {time.monotonic() - t0:.0f}s")

    negatives = calibration_negatives(cfg, deps.require_codec)
    calibration = judge_calibration.calibrate(deps.tagger, negatives)
    judge = judge_calibration.detection(calibration)
    thresholds = {g: round(v["threshold"], 4) for g, v in calibration["groups"].items()}
    log(f"judge thresholds from {calibration['negatives']} trigger-free windows: {thresholds}")

    test_set = build_realworld(cfg, deps, judge)
    if test_set:
        shutil.copy(
            cfg.state_dir / "realworld_test_set.json", cfg.out_dir / "realworld_test_set.json"
        )
    candidates_file = cfg.state_dir / "realworld_candidates.jsonl"
    candidates = (
        [json.loads(line) for line in candidates_file.read_text().splitlines()]
        if (candidates_file.is_file())
        else []
    )
    if candidates:
        shutil.copy(candidates_file, cfg.out_dir / "realworld_candidates.jsonl")
    collected = build_bank(cfg, deps, realworld.uploaders(test_set))
    bank, curation = curate_bank(cfg, deps, collected)
    (cfg.out_dir / "freesound_bank.jsonl").write_text(
        "".join(json.dumps(asdict(r)) + "\n" for r in bank), encoding="utf-8"
    )

    calibration["recall"] = judge_calibration.recall(
        deps.tagger, calibration_positives(cfg, collected, test_set), judge
    )
    (cfg.out_dir / "judge_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

    inv = inventory(cfg, bank, test_set)
    leaks = splits.leaks(inv.assignments)
    uploader_leaks = splits.test_set_uploader_leaks(inv.assignments, realworld.uploaders(test_set))
    log(
        f"leakage: {len(leaks)} groups in two splits, {len(uploader_leaks)} test uploaders in train"
    )

    payload, agreement = embeddings(cfg, deps, inv, clap_model)
    (cfg.out_dir / "embeddings.json").write_text(json.dumps(payload), encoding="utf-8")

    mixture_summary = mixtures(cfg, deps, inv, judge)

    split_counts = splits.counts(inv.assignments)
    generated = datetime.now(UTC).date().isoformat()
    (cfg.out_dir / "DATA_CARD.md").write_text(
        data_card.build(SOURCES, split_counts, bank, test_set, generated), encoding="utf-8"
    )
    (cfg.out_dir / "DATA_ATTRIBUTION.md").write_text(
        data_card.attribution(bank, test_set), encoding="utf-8"
    )

    per_group: dict[str, int] = {}
    for record in bank:
        per_group[record.group] = per_group.get(record.group, 0) + 1
    metrics: dict[str, Any] = {
        "smoke": cfg.smoke,
        "repo_commit": cfg.repo_commit,
        "downloads": downloads,
        "realworld": {
            "size": len(test_set),
            "target": cfg.realworld_size,
            "search_hits": len(candidates),
            "judged": sum(c.get("status") == "judged" for c in candidates),
            "passed_judge": sum(bool(c.get("passed")) for c in candidates),
        },
        "judge": calibration,
        "bank": {"clips": len(bank), "collected": len(collected), "per_group": per_group},
        "curation": curation,
        "pools": {
            "speech": len(inv.speech),
            "music": len(inv.music),
            "noise": len(inv.noise),
            "rirs": len(inv.rirs),
            "triggers": {g: len(v) for g, v in inv.triggers.items()},
        },
        "splits": split_counts,
        "leakage": {
            "groups_in_two_splits": len(leaks),
            "test_uploaders_in_train": len(uploader_leaks),
            "examples": sorted(leaks)[:10],
        },
        "embeddings": agreement,
        "mixtures": mixture_summary,
        "runtime_seconds": round(time.monotonic() - started, 1),
    }
    (cfg.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (cfg.out_dir / "REPORT.md").write_text(report(metrics), encoding="utf-8")
    hyper = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    manifest = {
        "task": "K1_data_bank",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo_commit": cfg.repo_commit,
        "versions": dict(deps.versions),
        "hyperparameters": {
            "k1": hyper,
            "mix": asdict(MixConfig(require_codec=deps.require_codec)),
        },
        "metrics": metrics,
        "files": file_list(cfg.out_dir),
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"K1 finished in {metrics['runtime_seconds']}s")
    return metrics


def with_paths(cfg: K1Config, root: Path) -> K1Config:
    """Return cfg with every folder under root (used by tests and local dry runs)."""
    return replace(
        cfg,
        data_dir=root / "data",
        bank_dir=root / "trigger_bank",
        realworld_dir=root / "realworld",
        out_dir=root / "outputs" / "K1_data_bank",
        state_dir=root / "state",
    )
