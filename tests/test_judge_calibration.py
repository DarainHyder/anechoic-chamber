"""Judge calibration: thresholds from trigger-free audio, recall on labelled clips."""

from collections.abc import Sequence

import numpy as np
import pytest

from eval import judge_calibration as jc
from synth.audio import SAMPLE_RATE
from synth.realism import TRIGGER_GROUPS, Detection
from tests.test_realism import ALL_LABELS


class LevelTagger:
    """Each trigger label scores the signal's peak level times a per-group factor."""

    labels: Sequence[str] = ALL_LABELS
    LABEL = {
        "chewing_eating": "Chewing, mastication",
        "sniffing_breathing": "Sniff",
        "clicks": "Clicking",
        "typing": "Typing",
    }

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        probs = np.zeros(len(self.labels), dtype=np.float32)
        peak = float(np.max(np.abs(signal)))
        for factor, group in enumerate(TRIGGER_GROUPS, start=1):
            probs[self.labels.index(self.LABEL[group])] = peak * factor / 4
        return probs


def test_threshold_allows_at_most_the_target_share() -> None:
    scores = [i / 100 for i in range(100)]  # 0.00 .. 0.99
    threshold = jc.threshold_at(scores, 0.05)
    assert sum(s >= threshold for s in scores) == 5
    assert 0.94 < threshold <= 0.95
    assert sum(s >= jc.threshold_at(scores, 0.0) for s in scores) == 0


def test_ties_never_let_more_than_the_target_through() -> None:
    scores = [0.5] * 10 + [0.1] * 90
    threshold = jc.threshold_at(scores, 0.05)
    assert sum(s >= threshold for s in scores) == 0  # all ten tied scores sit above 5%


def test_no_negatives_is_an_error() -> None:
    with pytest.raises(ValueError, match="trigger-free"):
        jc.threshold_at([])


def test_loudest_window_is_centred_on_the_peak_and_short_clips_are_padded() -> None:
    signal = np.zeros(10 * SAMPLE_RATE, dtype=np.float32)
    signal[7 * SAMPLE_RATE] = 1.0
    window = jc.loudest_window(signal, 2.0)
    assert len(window) == 2 * SAMPLE_RATE
    assert abs(int(np.argmax(window)) - SAMPLE_RATE) < SAMPLE_RATE // 50
    edge = np.zeros(10 * SAMPLE_RATE, dtype=np.float32)
    edge[-1] = 1.0
    assert jc.loudest_window(edge, 2.0)[-1] == 1.0  # kept inside the signal
    assert len(jc.loudest_window(np.ones(100, dtype=np.float32), 2.0)) == 2 * SAMPLE_RATE


def test_calibrate_sets_thresholds_per_trigger_and_measures_false_alarms() -> None:
    rng = np.random.default_rng(0)
    negatives = [np.full(100, level, dtype=np.float32) for level in rng.uniform(0, 0.4, 400)]
    calibration = jc.calibrate(LevelTagger(), negatives, false_alarm=0.025)
    assert calibration["negatives"] == 400
    thresholds = [calibration["groups"][g]["threshold"] for g in TRIGGER_GROUPS]
    assert thresholds == sorted(thresholds)  # groups scored higher get higher thresholds
    for group in TRIGGER_GROUPS:
        assert calibration["groups"][group]["false_alarm_rate"] <= 0.025
    # One peak level drives every group here, so the same windows trip each one.
    assert calibration["any_trigger_false_alarm_rate"] <= 0.025


def test_recall_counts_labelled_clips_the_judge_hears() -> None:
    judge = Detection(thresholds={g: 0.1 for g in TRIGGER_GROUPS})
    loud, quiet = np.full(10, 0.9, dtype=np.float32), np.full(10, 0.01, dtype=np.float32)
    found = jc.recall(LevelTagger(), {"typing": [loud, quiet, loud, loud]}, judge)
    assert found["typing"] == {"clips": 4, "recall": 0.75}
    assert found["clicks"] == {"clips": 0, "recall": None}


def test_detection_from_calibration_uses_only_the_calibrated_threshold() -> None:
    judge = jc.detection({"groups": {"clicks": {"threshold": 0.5}}})
    probs = np.zeros(len(ALL_LABELS), dtype=np.float32)
    probs[ALL_LABELS.index("Clicking")] = 0.2  # tops the list, yet below the threshold
    assert not judge.hears(probs, ALL_LABELS, "clicks")
    assert Detection().hears(probs, ALL_LABELS, "clicks")  # the old top-k rule would
    probs[ALL_LABELS.index("Clicking")] = 0.5
    assert judge.hears(probs, ALL_LABELS, "clicks")
