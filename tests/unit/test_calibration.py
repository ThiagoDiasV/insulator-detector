"""Confidence calibration: temperature scaling + ECE.

These pin the two numbers an inspector relies on: the softmax probability after temperature
scaling, and the ECE that summarizes whether that probability is trustworthy. Expected values are
hand-derived (bin arithmetic, softmax identities) so the tests catch a *behavior* regression, not
just a crash.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import src.common.calibration as cal


# ======================================================================= TemperatureScaler.transform
def test_default_temperature_is_one():
    """A fresh scaler is the identity: T == 1.0 before any fit."""
    assert cal.TemperatureScaler().temperature == 1.0


def test_transform_rows_sum_to_one_and_keep_shape():
    """transform returns a softmax: each row sums to 1 and shape is preserved (N, C)."""
    logits = np.array([[2.0, 1.0, 0.1], [-1.0, 3.0, 0.5], [0.0, 0.0, 0.0]])
    probs = cal.TemperatureScaler().transform(logits)
    assert probs.shape == (3, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_transform_at_t1_equals_plain_softmax():
    """With the default T=1, transform is exactly torch's softmax over dim=1 (no calibration yet)."""
    logits = np.array([[2.0, 1.0, 0.1], [-1.0, 3.0, 0.5]])
    got = cal.TemperatureScaler().transform(logits)
    expected = F.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()
    assert np.allclose(got, expected)


def test_higher_temperature_softens_confidence():
    """Dividing logits by a larger T must lower the max probability (softer distribution)."""
    logits = np.array([[5.0, 0.0, 0.0]])
    ts = cal.TemperatureScaler()
    sharp = ts.transform(logits).max()       # T = 1.0
    ts.temperature = 4.0
    soft = ts.transform(logits).max()
    assert soft < sharp


def test_transform_single_class_column_is_all_ones():
    """Softmax over a single logit column collapses to 1.0 for every row."""
    probs = cal.TemperatureScaler().transform(np.array([[2.0], [3.0]]))
    assert probs.shape == (2, 1)
    assert np.allclose(probs, 1.0)


# =========================================================================== TemperatureScaler.fit
def test_fit_returns_temperature_above_one_for_overconfident_logits():
    """Over-confident logits (huge margin, only ~60% actually correct) must yield T > 1, and fit
    must both return that value and store it on the instance."""
    rng = np.random.RandomState(0)
    n = 200
    logits = rng.randn(n, 3) * 0.5
    logits[:, 0] += 6.0                       # model screams "class 0" with high confidence...
    labels = np.array([0] * 120 + [1] * 40 + [2] * 40)  # ...but is right only 60% of the time
    ts = cal.TemperatureScaler()
    t = ts.fit(logits, labels)
    assert isinstance(t, float)
    assert t > 1.0                            # scaling must soften the over-confidence
    assert t == ts.temperature                # return value and stored attribute agree


def test_fit_does_not_change_argmax_predictions():
    """Temperature scaling divides every logit by the same scalar, so the predicted class (argmax)
    is invariant — calibration changes confidence, never the decision."""
    rng = np.random.RandomState(2)
    logits = rng.randn(50, 4) * 2.0
    ts = cal.TemperatureScaler()
    ts.fit(logits, rng.randint(0, 4, size=50))
    before = logits.argmax(axis=1)
    after = ts.transform(logits).argmax(axis=1)
    assert np.array_equal(before, after)


# ================================================================== expected_calibration_error
def test_ece_zero_for_perfectly_calibrated_data():
    """Perfect calibration: 10 samples at confidence 0.6 with exactly 6/10 correct -> the single
    populated bin has |accuracy 0.6 - confidence 0.6| = 0, so ECE == 0."""
    probs = np.array([[0.6, 0.4]] * 10)
    labels = np.array([0] * 6 + [1] * 4)
    ece = cal.expected_calibration_error(probs, labels, n_bins=15)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_ece_equals_hand_computed_value_for_miscalibrated_data():
    """Clear miscalibration: 10 samples all at confidence 0.9 but only 5/10 correct.
    They all land in one bin, so ECE = |accuracy 0.5 - confidence 0.9| = 0.4 exactly."""
    probs = np.array([[0.9, 0.1]] * 10)
    labels = np.array([0] * 5 + [1] * 5)
    ece = cal.expected_calibration_error(probs, labels, n_bins=15)
    assert ece == pytest.approx(0.4, abs=1e-9)
    assert ece > 0.0


def test_ece_is_bounded_in_unit_interval():
    """ECE is a weighted average of |accuracy - confidence| terms, each in [0,1], so ECE in [0,1]."""
    rng = np.random.RandomState(3)
    raw = rng.rand(500, 5)
    probs = raw / raw.sum(axis=1, keepdims=True)   # valid probability rows
    labels = rng.randint(0, 5, size=500)
    ece = cal.expected_calibration_error(probs, labels)
    assert 0.0 <= ece <= 1.0


def test_ece_single_correct_sample_is_confidence_gap():
    """One correct prediction at confidence 0.7: accuracy 1.0 vs confidence 0.7 -> ECE = 0.3."""
    probs = np.array([[0.7, 0.3]])
    labels = np.array([0])
    assert cal.expected_calibration_error(probs, labels) == pytest.approx(0.3, abs=1e-9)


def test_ece_single_wrong_sample_is_full_confidence():
    """One wrong prediction at confidence 0.7: accuracy 0.0 vs confidence 0.7 -> ECE = 0.7."""
    probs = np.array([[0.7, 0.3]])
    labels = np.array([1])
    assert cal.expected_calibration_error(probs, labels) == pytest.approx(0.7, abs=1e-9)


def test_ece_with_single_bin_collapses_all_samples():
    """n_bins=1 puts every sample in the lone (0,1] bin: 1/2 correct at confidence 0.9 -> ECE 0.4."""
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])
    labels = np.array([0, 1])
    assert cal.expected_calibration_error(probs, labels, n_bins=1) == pytest.approx(0.4, abs=1e-9)


# ============================================================================= reliability_diagram
def test_reliability_diagram_writes_a_nonempty_png(tmp_path):
    """Smoke test: reliability_diagram renders to the given path and produces a non-empty PNG file."""
    out = tmp_path / "reliability.png"
    probs = np.array([[0.6, 0.4]] * 6 + [[0.95, 0.05]] * 4)
    labels = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    cal.reliability_diagram(probs, labels, out)
    assert out.exists()
    assert out.stat().st_size > 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"   # PNG magic header
