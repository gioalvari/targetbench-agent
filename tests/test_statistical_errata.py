"""Regression tests for the v1.0.1 statistical errata."""

import math
from typing import Any

import pytest

from targetbench import hypotheses as hy
from targetbench.analysis import Run, holm


def test_s3_holm_within_family(monkeypatch: pytest.MonkeyPatch) -> None:
    p_values = iter([0.01, 0.04, 0.03, 0.002])

    def fake(d: object, clusters: object, n_boot: int) -> hy.BootstrapTest:
        return hy.BootstrapTest(
            estimate=0.1, low=0.0, high=0.2, p_one_sided=next(p_values), n_boot=n_boot
        )

    class FakePaired:
        worse = [0, 1]
        better = [1, 1]
        clusters = ["a", "b"]

    monkeypatch.setattr(hy, "cluster_mean_test", fake)
    monkeypatch.setattr(hy, "pair_runs", lambda *a: FakePaired())
    runs: dict[str, Any] = {c: object() for c in ("llm_only", "rag", "agent")}
    tests = hy.cluster_tests({"m1": runs, "m2": runs}, {}, n_boot=10)
    assert len(tests) == 4
    raw = [t.result.p_one_sided for t in tests]
    adjusted = [t.p_holm for t in tests]
    assert adjusted == pytest.approx(holm(raw))  # type: ignore[arg-type]
    assert len(set(adjusted)) > 1
    assert adjusted != raw


def test_tiny_p_uses_scientific_notation() -> None:
    assert hy._p(3.2e-7) == "3.2e-07"
    assert hy._p(0.0) == "0.0000"
    assert hy._p(0.0123) == "0.0123"
    assert hy._p(None) == "-"


def test_brier_residual_can_be_negative() -> None:
    conf = [0.0, 0.09]
    correct = [False, True]
    d = hy.brier_decomposition(conf, correct)
    assert d.residual < 0
    total = d.reliability - d.resolution + d.uncertainty + d.residual
    assert total == pytest.approx(d.brier)
    # weighted mean of Var(p|bin) - 2 Cov(p, y|bin), single bin here
    mp, my = sum(conf) / 2, 0.5
    var = sum((p - mp) ** 2 for p in conf) / 2
    cov = sum((p - mp) * (y - my) for p, y in zip(conf, correct, strict=True)) / 2
    assert d.residual == pytest.approx(var - 2 * cov)
    assert not math.isnan(d.residual)


def test_calibration_table_shows_residual() -> None:
    text = "\n".join(hy._calibration_section([Run(run_id="r", meta={}, records=[])]))
    assert "RESID" in text and "can be negative" in text
