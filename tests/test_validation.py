"""Statistics helpers used for the reported confidence intervals."""
import numpy as np

from voiceguard.validate import _bootstrap, _ci_over_seeds, reliability_svg


def test_ci_over_seeds_matches_t_interval():
    r = _ci_over_seeds([0.90, 0.92, 0.94, 0.91, 0.93])
    assert r["mean"] == 0.92 and r["n_seeds"] == 5
    # sd = 0.0158, t(4)=2.776 -> half width 0.0196
    assert abs((r["ci95"][1] - r["ci95"][0]) / 2 - 0.0196) < 0.001


def test_bootstrap_covers_true_rate():
    outcomes = (np.random.default_rng(1).random(5000) < 0.07).astype(float)
    lo, hi = _bootstrap(outcomes)
    assert lo < outcomes.mean() < hi and hi - lo < 0.02


def test_reliability_svg_is_well_formed():
    import xml.dom.minidom
    calib = {"threat": {"ece": 0.05, "bins": [{"bin": "0.0-0.1", "n": 90, "mean_score": 0.02, "observed_rate": 0.01},
                                              {"bin": "0.9-1.0", "n": 10, "mean_score": 0.95, "observed_rate": 0.9}]}}
    xml.dom.minidom.parseString(reliability_svg(calib))
