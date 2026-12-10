"""Calibrate the judge's trigger thresholds on held-out audio, then measure its recall.

Thresholds come only from audio with no trigger in it (validation-split speech, music
and noise): a trigger counts as heard when its score beats what such audio reaches in
all but TARGET_FALSE_ALARM of windows. Recall is then measured on held-out clips that
people labelled (ESC-50 fold 4 and FSD50K), never on clips the mixtures are built from.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from synth.audio import SAMPLE_RATE, Audio
from synth.realism import TRIGGER_GROUPS, Detection, Tagger, group_score

# Per trigger. Four triggers then keep the any-trigger false alarm rate at or under 0.10,
# the false_trigger_rate gate.
TARGET_FALSE_ALARM = 0.025
FRAME = SAMPLE_RATE // 100  # 10 ms


def _mean(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def threshold_at(scores: Sequence[float], false_alarm: float = TARGET_FALSE_ALARM) -> float:
    """The lowest threshold that at most false_alarm of the scores reach."""
    if not scores:
        raise ValueError("no trigger-free audio to calibrate on")
    ordered = sorted(scores, reverse=True)
    allowed = math.floor(false_alarm * len(ordered))
    return float(np.nextafter(ordered[allowed], np.inf))


def loudest_window(signal: Audio, seconds: float) -> Audio:
    """The window of this length centred on the loudest 10 ms frame, padded if short."""
    size = int(seconds * SAMPLE_RATE)
    if len(signal) <= size:
        return np.pad(signal, (0, size - len(signal)))
    frames = len(signal) // FRAME
    energy = np.square(signal[: frames * FRAME].reshape(frames, FRAME)).sum(axis=1)
    centre = int(np.argmax(energy)) * FRAME + FRAME // 2
    start = min(max(0, centre - size // 2), len(signal) - size)
    return signal[start : start + size]


def calibrate(
    tagger: Tagger, negatives: Sequence[Audio], false_alarm: float = TARGET_FALSE_ALARM
) -> dict[str, Any]:
    """Per-trigger thresholds from trigger-free windows, with the false alarms they give."""
    labels = tagger.labels
    probs = [tagger(signal) for signal in negatives]
    groups: dict[str, dict[str, Any]] = {}
    for group in TRIGGER_GROUPS:
        scores = [group_score(p, labels, group) for p in probs]
        threshold = threshold_at(scores, false_alarm)
        groups[group] = {
            "threshold": threshold,
            "false_alarm_rate": _mean([s >= threshold for s in scores]),
        }
    any_trigger = [
        any(group_score(p, labels, g) >= groups[g]["threshold"] for g in TRIGGER_GROUPS)
        for p in probs
    ]
    return {
        "method": "per-trigger threshold at a fixed false alarm rate on trigger-free audio",
        "target_false_alarm_per_trigger": false_alarm,
        "negatives": len(negatives),
        "any_trigger_false_alarm_rate": _mean(any_trigger),
        "groups": groups,
    }


def detection(calibration: Mapping[str, Any]) -> Detection:
    return Detection(thresholds={g: v["threshold"] for g, v in calibration["groups"].items()})


def recall(
    tagger: Tagger, positives: Mapping[str, Sequence[Audio]], judge: Detection
) -> dict[str, dict[str, Any]]:
    """Share of human-labelled trigger clips the calibrated judge hears, per trigger."""
    found: dict[str, dict[str, Any]] = {}
    for group in TRIGGER_GROUPS:
        clips = positives.get(group, ())
        heard = [judge.hears(tagger(clip), tagger.labels, group) for clip in clips]
        found[group] = {"clips": len(clips), "recall": _mean(heard)}
    return found
