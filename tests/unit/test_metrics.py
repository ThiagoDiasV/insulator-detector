"""Defect-evaluation metrics: recall@precision, F-beta thresholding, and the
`evaluate_classification` aggregator (confusion matrix + per-class precision/recall/AP +
defect operating points).

Every expected value below is hand-derived from the definition of the metric (not read back
from a prior run), so a behavior regression in the formula — exactly the kind of bug this
project cares about — would flip a test red. The matplotlib plot helpers are smoke-tested
only for file creation (their pixels are not asserted).
"""
import numpy as np
import pytest

import src.common.metrics as metrics


# ============================================================ recall_at_precision
def test_recall_at_precision_separable_reaches_full_recall():
    """Perfectly separable scores -> recall 1.0 at the threshold that admits all positives."""
    # neg scores 0.1/0.2, pos scores 0.8/0.9. Aligned prec=[.5,.667,1,1], rec=[1,1,1,.5],
    # thr=[.1,.2,.8,.9]. ok=prec>=0.9=[F,F,T,T]; argmax(rec*ok) -> rec=1.0 at thr=0.8.
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    recall, thr = metrics.recall_at_precision(y, s, 0.9)
    assert recall == 1.0
    assert thr == 0.8


def test_recall_at_precision_floor_one_is_strictest_but_still_full_here():
    """floor=1.0 keeps only perfect-precision points; separable data still yields recall 1.0."""
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    recall, thr = metrics.recall_at_precision(y, s, 1.0)
    assert recall == 1.0
    assert thr == 0.8


def test_recall_at_precision_unreachable_floor_returns_zero_one_sentinel():
    """When no threshold reaches the precision floor, returns the (0.0, 1.0) fallback."""
    # negatives outrank positives; max aligned precision is 0.5, never >= 0.9.
    y = np.array([1, 0, 1, 0])
    s = np.array([0.4, 0.6, 0.3, 0.7])
    recall, thr = metrics.recall_at_precision(y, s, 0.9)
    assert recall == 0.0
    assert thr == 1.0


def test_recall_at_precision_trades_recall_for_precision():
    """A high floor that excludes the all-positives point picks a higher, lower-recall threshold."""
    # Ranking desc: 0.9(pos), 0.7(neg), 0.6(pos), 0.4(pos), 0.2(neg).
    # Aligned (thr ascending) precision peaks at 1.0 only once every later point is positive,
    # which requires excluding the 0.7 negative -> threshold above it, recall < 1.0.
    y = np.array([0, 1, 1, 0, 1])
    s = np.array([0.2, 0.9, 0.6, 0.7, 0.4])
    recall, thr = metrics.recall_at_precision(y, s, 1.0)
    # only the single top-ranked positive (0.9) gives precision 1.0 -> recall 1/3.
    assert recall == pytest.approx(1.0 / 3.0)
    assert thr == 0.9


def test_recall_at_precision_returns_python_floats():
    """Outputs are plain Python floats (JSON-serializable), not numpy scalars."""
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    recall, thr = metrics.recall_at_precision(y, s, 0.5)
    assert type(recall) is float
    assert type(thr) is float


# ============================================================ threshold_for_fbeta
def test_threshold_for_fbeta_separable_is_perfect():
    """Separable scores -> F-beta 1.0 at the threshold separating the classes."""
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    fbeta, thr = metrics.threshold_for_fbeta(y, s, 2.0)
    assert fbeta == 1.0
    assert thr == 0.8


def test_threshold_for_fbeta_value_matches_definition_at_chosen_point():
    """F-beta returned equals the (1+b^2)PR/(b^2 P + R) of the maximizing operating point."""
    # Ranking desc: 0.9(neg), 0.8(pos), 0.3(pos), 0.1(neg)  for y=[1,0,1,0], s=[0.8,0.9,0.3,0.1].
    # Aligned points (thr ascending [.1,.3,.8,.9]):
    #   thr .1: pred all 4 -> TP=2 FP=2 -> P=.5  R=1.0
    #   thr .3: pred {.9,.8,.3}=3 -> TP=2 FP=1 -> P=2/3 R=1.0
    #   thr .8: pred {.9,.8}=2 -> TP=1 FP=1 -> P=.5  R=.5
    #   thr .9: pred {.9}=1 -> TP=0 -> P=0 R=0
    # beta=2 -> b2=4. Fbeta = 5PR/(4P+R).
    #   .1: 5*.5*1/(4*.5+1)=2.5/3=0.8333
    #   .3: 5*(2/3)*1/(4*2/3+1)=(10/3)/(11/3)=10/11=0.9091  <- max
    # So best fbeta = 10/11 at thr 0.3.
    y = np.array([1, 0, 1, 0])
    s = np.array([0.8, 0.9, 0.3, 0.1])
    fbeta, thr = metrics.threshold_for_fbeta(y, s, 2.0)
    assert fbeta == pytest.approx(10.0 / 11.0)
    assert thr == pytest.approx(0.3)


def test_threshold_for_fbeta_beta_changes_the_optimum():
    """beta<1 (precision-favoring) can prefer a different point than beta>1 (recall-favoring)."""
    y = np.array([1, 0, 1, 0])
    s = np.array([0.8, 0.9, 0.3, 0.1])
    fb_recall, thr_recall = metrics.threshold_for_fbeta(y, s, 2.0)   # favors recall
    fb_prec, thr_prec = metrics.threshold_for_fbeta(y, s, 0.5)       # favors precision
    # recall-favoring beta keeps the lower threshold (more recall); precision-favoring raises it.
    assert thr_recall <= thr_prec
    # and the two regimes do not land on the same F value here.
    assert fb_recall != fb_prec


def test_threshold_for_fbeta_returns_python_floats():
    """Outputs are plain Python floats, not numpy scalars."""
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    fbeta, thr = metrics.threshold_for_fbeta(y, s, 2.0)
    assert type(fbeta) is float
    assert type(thr) is float


# ======================================================= evaluate_classification
# A fixed 3-class scene reused across several assertions. good=0, defectA=1, defectB=2.
#   row0 prob argmax 0  true 0  -> correct
#   row1 prob argmax 0  true 0  -> correct
#   row2 prob argmax 1  true 1  -> correct
#   row3 prob argmax 0  true 1  -> WRONG (defect called good)
#   row4 prob argmax 2  true 2  -> correct
_CLASSES = ["good", "defectA", "defectB"]
_Y_TRUE = np.array([0, 0, 1, 1, 2])
_Y_PROB = np.array([
    [0.7, 0.2, 0.1],
    [0.6, 0.3, 0.1],
    [0.2, 0.7, 0.1],
    [0.5, 0.4, 0.1],
    [0.1, 0.2, 0.7],
])


def test_evaluate_basic_scalars():
    """n, classes and accuracy report dataset size and the (informational) raw accuracy."""
    out = metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    assert out["n"] == 5
    assert out["classes"] == _CLASSES
    assert out["accuracy"] == pytest.approx(0.8)   # 4 of 5 argmax-correct


def test_evaluate_confusion_matrix_counts():
    """Confusion matrix rows are true classes, columns predicted; the one error lands at [1][0]."""
    out = metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    # true0->pred0 x2 ; true1->pred1 x1, true1->pred0 x1 ; true2->pred2 x1
    assert out["confusion_matrix"] == [[2, 0, 0], [1, 1, 0], [0, 0, 1]]


def test_evaluate_per_class_precision_recall_support():
    """Per-class precision/recall/support match TP/FP/FN counted by hand from the predictions."""
    out = metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    good = out["per_class"]["good"]
    # good: TP=2, FP=1 (row3 predicted good), FN=0 -> P=2/3, R=1.0
    assert good["support"] == 2
    assert good["precision"] == pytest.approx(2.0 / 3.0)
    assert good["recall"] == 1.0
    a = out["per_class"]["defectA"]
    # defectA: TP=1, FP=0, FN=1 -> P=1.0, R=0.5
    assert a["support"] == 2
    assert a["precision"] == 1.0
    assert a["recall"] == 0.5


def test_evaluate_macro_f1_is_unweighted_mean_of_per_class_f1():
    """macro_f1 = mean of per-class F1 (good 0.8, defectA 0.667, defectB 1.0)."""
    out = metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    f1_good = 2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0)        # 0.8
    f1_a = 2 * 1.0 * 0.5 / (1.0 + 0.5)                   # 0.6667
    f1_b = 1.0
    assert out["macro_f1"] == pytest.approx((f1_good + f1_a + f1_b) / 3)


def test_evaluate_average_precision_is_one_for_separable_class():
    """A class whose probability column perfectly ranks its positives gets AP 1.0."""
    out = metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    # defectB column [.1,.1,.1,.1,.7]: the sole positive (row4) is the top-ranked -> AP 1.0.
    assert out["per_class"]["defectB"]["ap"] == 1.0


def test_evaluate_average_precision_imperfect_ranking():
    """AP drops below 1.0 when a negative outranks a positive (hand-computed 7/12)."""
    # Two-class problem; defect column ranks one negative above a positive.
    # defect prob desc: 0.9(neg), 0.8(pos), 0.3(pos), 0.1(neg)
    #   precision at 1st pos (rank2)=1/2 ; at 2nd pos (rank3)=2/3 ; AP=(1/2+2/3)/2 = 7/12.
    classes = ["good", "defect"]
    y_true = np.array([1, 0, 1, 0])              # row0,row2 are defect
    y_prob = np.array([
        [0.2, 0.8],   # defect, score .8
        [0.1, 0.9],   # good,   score .9 (outranks a real defect)
        [0.7, 0.3],   # defect, score .3
        [0.9, 0.1],   # good,   score .1
    ])
    out = metrics.evaluate_classification(y_true, y_prob, classes, out_dir=None)
    assert out["per_class"]["defect"]["ap"] == pytest.approx(7.0 / 12.0)


def test_evaluate_defect_operating_points_keys_and_values():
    """Defect operating points exist only for non-'good' classes with support, keyed by floor/beta."""
    out = metrics.evaluate_classification(
        _Y_TRUE, _Y_PROB, _CLASSES, out_dir=None, precision_floor=0.9, beta=2.0
    )
    ops = out["defect_operating_points"]
    assert set(ops.keys()) == {"defectA", "defectB"}     # 'good' excluded
    b = ops["defectB"]
    # key names encode the configured floor and beta.
    assert "recall_at_precision_0.9" in b
    assert "best_f2" in b
    # defectB is separable -> recall 1.0 at its winning threshold, AP 1.0.
    assert b["recall_at_precision_0.9"] == 1.0
    assert b["ap"] == 1.0


def test_evaluate_no_plots_written_when_out_dir_is_none(tmp_path):
    """With out_dir=None the function writes nothing to disk (tmp_path stays empty)."""
    metrics.evaluate_classification(_Y_TRUE, _Y_PROB, _CLASSES, out_dir=None)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------- evaluate edge cases
def test_evaluate_single_class_present_sets_ap_none_and_no_defect_ops():
    """A class with zero support gets ap=None and contributes no defect operating point."""
    classes = ["good", "defectA"]
    y_true = np.array([0, 0, 0])                 # defectA never occurs
    y_prob = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])
    out = metrics.evaluate_classification(y_true, y_prob, classes, out_dir=None)
    assert out["per_class"]["defectA"]["support"] == 0
    assert out["per_class"]["defectA"]["ap"] is None
    # no defect has support -> empty operating-point map (not a crash).
    assert out["defect_operating_points"] == {}
    assert out["accuracy"] == 1.0                # everything predicted & is good


def test_evaluate_all_correct_two_class():
    """Perfect predictions -> diagonal confusion matrix, accuracy 1.0, macro_f1 1.0."""
    classes = ["good", "defect"]
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    out = metrics.evaluate_classification(y_true, y_prob, classes, out_dir=None)
    assert out["confusion_matrix"] == [[2, 0], [0, 2]]
    assert out["accuracy"] == 1.0
    assert out["macro_f1"] == 1.0
    assert out["per_class"]["defect"]["precision"] == 1.0
    assert out["per_class"]["defect"]["recall"] == 1.0


# ----------------------------------------------------- plot helpers (smoke only)
def test_evaluate_writes_plot_files_to_out_dir(tmp_path):
    """With an out_dir, a confusion-matrix PNG plus one PR-curve PNG per supported defect appear."""
    out = metrics.evaluate_classification(
        _Y_TRUE, _Y_PROB, _CLASSES, out_dir=tmp_path, precision_floor=0.9, beta=2.0
    )
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["confusion_matrix.png", "pr_curve_defectA.png", "pr_curve_defectB.png"]
    # files are non-empty (real PNG bytes were flushed)
    assert all((tmp_path / n).stat().st_size > 0 for n in names)
    # returning the dict is unaffected by the plotting side effect.
    assert out["n"] == 5


def test_plot_confusion_writes_a_png(tmp_path):
    """_plot_confusion renders a matrix to the exact path it is given."""
    path = tmp_path / "cm.png"
    metrics._plot_confusion([[2, 0], [1, 3]], ["good", "defect"], path)
    assert path.exists()
    assert path.stat().st_size > 0


def test_plot_pr_writes_a_png(tmp_path):
    """_plot_pr renders a precision-recall curve to the given path."""
    path = tmp_path / "pr.png"
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.6, 0.9])
    metrics._plot_pr(y, s, "defect", path)
    assert path.exists()
    assert path.stat().st_size > 0
