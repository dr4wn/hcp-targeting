"""Survey-anchored scoring: learn stated intent from surveyed HCPs, score everyone."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEGMENTS, TARGET, Sources

TIERS = {
    "grow": "1 Grow: current advocate",
    "convert": "2 Convert: non-user with an advocate profile",
    "nurture": "3 Nurture: fence sitter",
    "holdout": "4 Deprioritize: holdout profile",
}


def regressor():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


@dataclass
class Fit:
    name: str
    features: list[str]
    r2: float
    mae: float
    seg_acc: float
    confusion: list[list[int]]
    coef: pd.Series
    reg: object
    clf: object


def training_frame(src: Sources) -> pd.DataFrame:
    return src.survey[["FAKE_NPI", TARGET, "Segment"]].merge(
        src.rx.drop(columns=["Segment", "In_Survey_Sample"]), on="FAKE_NPI"
    )


def fit(train: pd.DataFrame, features: list[str], name: str, folds: int = 10, seed: int = 0) -> Fit:
    """Cross-validate, then refit on all surveyed HCPs."""
    y, seg = train[TARGET], train.Segment
    cv_intent = np.clip(cross_val_predict(regressor(), train[features], y, cv=KFold(folds, shuffle=True, random_state=seed)), 0, 100)
    cv_seg = cross_val_predict(classifier(), train[features], seg, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    confusion = pd.crosstab(seg, cv_seg).reindex(index=SEGMENTS, columns=SEGMENTS, fill_value=0)
    reg, clf = regressor().fit(train[features], y), classifier().fit(train[features], seg)
    return Fit(
        name=name,
        features=features,
        r2=round(r2_score(y, cv_intent), 3),
        mae=round(mean_absolute_error(y, cv_intent), 1),
        seg_acc=round(accuracy_score(seg, cv_seg), 3),
        confusion=confusion.values.tolist(),
        coef=pd.Series(reg[-1].coef_, index=features),
        reg=reg,
        clf=clf,
    )


def clip_to_training(universe: pd.DataFrame, train: pd.DataFrame, features: list[str]):
    """Clip each feature to its surveyed range so scores never extrapolate."""
    lo, hi = train[features].min(), train[features].max()
    outside = (universe[features].lt(lo) | universe[features].gt(hi)).any(axis=1)
    return universe[features].clip(lo, hi, axis=1), outside


def priority(segment: str, segment_pre: str, non_user: bool) -> str:
    if segment == "Advocate" and not non_user:
        return "grow"
    if non_user and segment_pre == "Advocate":
        return "convert"
    if segment == "Advocate":
        return "grow"
    if segment == "Fence Sitter":
        return "nurture"
    return "holdout"


def score(src: Sources) -> tuple[pd.DataFrame, dict[str, Fit]]:
    train = training_frame(src)
    fits = {"full": fit(train, src.full_features, "full"), "pre": fit(train, src.pre_features, "pre")}
    X, outside = clip_to_training(src.rx, train, src.full_features)

    s = src.rx[["FAKE_NPI"]].copy()
    for name, f in fits.items():
        s[f"intent_{name}"] = np.clip(f.reg.predict(X[f.features]), 0, 100).round(1)
        proba = pd.DataFrame(f.clf.predict_proba(X[f.features]), columns=f.clf[-1].classes_)
        s[f"p_advocate_{name}"] = proba["Advocate"].round(3).values
        s[f"segment_{name}"] = proba.idxmax(axis=1).values

    rx = src.rx
    s["Ever_Prescribed_IMDELLTRA"] = rx.Ever_Prescribed_IMDELLTRA
    s["IMDELLTRA_Patient_Count_Last_Quarter"] = rx.IMDELLTRA_Patient_Count_Last_Quarter
    s["non_user"] = (rx.Ever_Prescribed_IMDELLTRA.eq(0) & rx.IMDELLTRA_Patient_Count_Last_Quarter.eq(0)
                     & rx.IMDELLTRA_Treatment_Initiation_Rate.eq(0))
    s["features_clipped"] = outside.values
    s["in_crm"] = s.FAKE_NPI.isin(src.crm.FAKE_NPI)
    s["in_digital"] = s.FAKE_NPI.isin(src.digital.FAKE_NPI)

    sv = src.survey[["FAKE_NPI", "Segment", TARGET]].rename(columns={"Segment": "survey_segment", TARGET: "survey_intent"})
    s = s.merge(sv, on="FAKE_NPI", how="left")
    # survey answer beats model
    s["segment"] = s.survey_segment.fillna(s.segment_full)
    s["segment_source"] = np.where(s.survey_segment.notna(), "survey", "model")
    s["tier"] = [priority(a, b, c) for a, b, c in zip(s.segment, s.segment_pre, s.non_user)]
    s["priority"] = s.tier.map(TIERS)
    s = s.sort_values(["priority", "intent_full"], ascending=[True, False]).reset_index(drop=True)
    return s, fits


def drivers(src: Sources, fits: dict[str, Fit]) -> pd.DataFrame:
    train = training_frame(src)
    d = pd.DataFrame({"full_coef": fits["full"].coef, "pre_coef": fits["pre"].coef}).round(2)
    means = train.groupby("Segment")[src.full_features].mean().T.round(2)
    d = d.join(means.rename(columns={"Advocate": "mean_advocate", "Fence Sitter": "mean_fence", "Holdout": "mean_holdout"}))
    return d.reindex(d.full_coef.abs().sort_values(ascending=False).index).rename_axis("feature").reset_index()
