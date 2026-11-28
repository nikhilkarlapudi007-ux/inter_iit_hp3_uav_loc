"""v8 MIND pass (docs/V8_EXPERIMENTS.md): the accept rule and the config default (off = v6b)."""
from pathlib import Path

import yaml

from src.geoloc.lg_localizer import LGLocalizer

ROOT = Path(__file__).resolve().parents[1]
SIG = 8.0           # R = max(3 sigma, 25 m) = 25 m


def fit(inl, x, y, ok=True, rank=0, src="mind"):
    return dict(inliers=inl, geom_ok=ok, x=x, y=y, rank=rank, source=src)


def test_accepts_strong_isolated_mind_fit():
    d = LGLocalizer.mind_decide([fit(66, 0, 0)], [(8, True, 3000, 0)], SIG, 30, 2.0)
    assert d["accept"] and d["rival"] == 8 and d["best"]["inliers"] == 66


def test_rejects_below_min_inliers():
    # the v8 Set A wrong answer had 28 inliers vs 11: passes 25 / 1.5x, fails 30 / 2x
    d = LGLocalizer.mind_decide([fit(28, 0, 0)], [(11, True, 1000, 0)], SIG, 30, 2.0)
    assert not d["accept"]
    assert LGLocalizer.mind_decide([fit(28, 0, 0)], [(11, True, 1000, 0)], SIG, 25, 1.5)["accept"]


def test_rival_from_satwarp_pool_and_ratio():
    d = LGLocalizer.mind_decide([fit(40, 0, 0)], [(21, True, 500, 0)], SIG, 30, 2.0)
    assert d["rival"] == 21 and not d["accept"]


def test_nearby_fits_are_not_rivals_and_bad_geometry_ignored():
    pool = [(50, True, 10, 0),          # same place (10 m < 25 m): agreement, not a rival
            (90, False, 800, 0)]        # geometry not OK: ignored
    d = LGLocalizer.mind_decide([fit(35, 0, 0)], pool, SIG, 30, 2.0)
    assert d["rival"] == 0 and d["accept"]


def test_other_mind_fits_count_as_rivals():
    d = LGLocalizer.mind_decide([fit(40, 0, 0), fit(30, 900, 0, rank=1)], [], SIG, 30, 2.0)
    assert d["rival"] == 30 and not d["accept"]


def test_no_geometry_ok_mind_fit():
    assert LGLocalizer.mind_decide([fit(80, 0, 0, ok=False)], [], SIG, 30, 2.0) is None


def test_v6b_config_has_no_mind_pass_and_v8_does():
    v6b = yaml.safe_load((ROOT / "configs/pipeline_config_v6b.yaml").read_text())["online"]["hybrid"]
    v8 = yaml.safe_load((ROOT / "configs/pipeline_config_v8.yaml").read_text())["online"]["hybrid"]
    assert "mind_pass" not in v6b
    assert v8["mind_pass"]["min_inliers"] == 30 and v8["mind_pass"]["min_ratio"] == 2.0
    # v8 = v6b + mind_pass, nothing else
    assert {k: v for k, v in v8.items() if k != "mind_pass"} == v6b
