import pytest

from imdtarget import model


@pytest.mark.parametrize("segment,segment_pre,non_user,expected", [
    ("Advocate", "Advocate", False, "grow"),
    ("Advocate", "Fence Sitter", True, "grow"),
    ("Fence Sitter", "Advocate", True, "convert"),
    ("Holdout", "Advocate", True, "convert"),
    ("Fence Sitter", "Advocate", False, "nurture"),
    ("Holdout", "Holdout", False, "holdout"),
])
def test_priority(segment, segment_pre, non_user, expected):
    assert model.priority(segment, segment_pre, non_user) == expected


def test_fit_recovers_survey_signal(src):
    f = model.fit(model.training_frame(src), src.full_features, "full")
    assert f.r2 > 0.5
    assert f.seg_acc > 0.6
    assert sum(map(sum, f.confusion)) == len(src.survey)


def test_pre_model_excludes_usage(src):
    assert not set(src.pre_features) & {"Ever_Prescribed_IMDELLTRA", "Time_Since_First_IMDELLTRA_Patient"}


def test_score_covers_universe(src):
    scores, fits = model.score(src)
    assert len(scores) == len(src.rx)
    assert scores.FAKE_NPI.is_unique
    assert scores.intent_full.between(0, 100).all()
    assert set(scores.tier) <= set(model.TIERS)


def test_survey_segment_wins(src):
    scores, _ = model.score(src)
    surveyed = scores[scores.segment_source == "survey"].merge(src.survey, on="FAKE_NPI")
    assert len(surveyed) == len(src.survey)
    assert (surveyed.segment == surveyed.Segment).all()


def test_convert_tier_is_non_users_only(src):
    scores, _ = model.score(src)
    assert scores.loc[scores.tier == "convert", "non_user"].all()


def test_clip_flags_out_of_range(src):
    src.rx.loc[src.rx.In_Survey_Sample == 0, "Line_Switching_Rate"] = 9.0
    scores, _ = model.score(src)
    assert scores.loc[scores.FAKE_NPI.isin(src.rx.FAKE_NPI[src.rx.In_Survey_Sample == 0]), "features_clipped"].all()


def test_drivers_sorted_by_weight(src):
    _, fits = model.score(src)
    d = model.drivers(src, fits)
    w = d.full_coef.abs().tolist()
    assert w == sorted(w, reverse=True)
    assert {"mean_advocate", "mean_fence", "mean_holdout"} <= set(d.columns)
