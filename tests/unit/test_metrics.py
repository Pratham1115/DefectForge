"""
Unit tests — DetectionMetrics
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_metrics_compute():
    pytest.importorskip("sklearn")
    from src.evaluation.metrics import DetectionMetrics

    y_true   = [0, 0, 1, 1, 1, 0, 1]
    y_pred   = [0, 0, 1, 1, 0, 0, 1]
    y_scores = [0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.85]

    m = DetectionMetrics(y_true, y_pred, y_scores, experiment_name="test")
    m.compute()

    assert 0.0 <= m.accuracy    <= 1.0
    assert 0.0 <= m.precision   <= 1.0
    assert 0.0 <= m.recall      <= 1.0
    assert 0.0 <= m.f1          <= 1.0
    assert 0.0 <= m.image_auroc <= 1.0


def test_compare_experiments():
    pytest.importorskip("sklearn")
    from src.evaluation.metrics import DetectionMetrics, compare_experiments

    def make(f1, auroc):
        m = DetectionMetrics(y_true=[0,1], y_pred=[0,1], y_scores=[0.1, 0.9])
        m.f1 = f1
        m.image_auroc = auroc
        return m

    b = make(0.75, 0.80)
    a = make(0.85, 0.92)
    report = compare_experiments(b, a)

    assert report["delta"]["f1"]          == pytest.approx(0.10, abs=1e-4)
    assert report["delta"]["image_auroc"] == pytest.approx(0.12, abs=1e-4)
    assert report["summary"]["f1_improved"]    is True
    assert report["summary"]["auroc_improved"] is True
