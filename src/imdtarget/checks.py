"""Data quality checks worth raising before anyone acts on the scores."""
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .data import TARGET, Sources


def _row(id, issue, count, of, unit):
    return dict(id=id, issue=issue, count=count, of=of, unit=unit)


def best_unsurveyed_auc(src: Sources) -> float:
    """Best single pre-adoption feature at predicting ever-prescribed outside the survey; 0.5 is chance."""
    ns = src.rx[src.rx.In_Survey_Sample == 0]
    y = ns.Ever_Prescribed_IMDELLTRA
    aucs = [roc_auc_score(y, ns[c]) for c in src.pre_features if ns[c].nunique() > 1]
    return round(max(max(a, 1 - a) for a in aucs), 3)


def promo_measures_related(src: Sources, alpha: float = 0.05) -> tuple[int, int]:
    j = src.survey[["FAKE_NPI", TARGET]]
    j = j.merge(src.crm.drop(columns="In_Survey_Sample"), on="FAKE_NPI", how="left").merge(src.digital, on="FAKE_NPI", how="left")
    cols = list(src.crm.columns.drop(["FAKE_NPI", "In_Survey_Sample"])) + list(src.digital.columns.drop("FAKE_NPI"))
    hits = 0
    for c in cols:
        m = j[c].notna()
        if m.sum() > 10 and spearmanr(j.loc[m, TARGET], j.loc[m, c])[1] < alpha:
            hits += 1
    return hits, len(cols)


def run(src: Sources) -> pd.DataFrame:
    rx = src.rx
    never = rx[rx.Ever_Prescribed_IMDELLTRA == 0]
    both = src.access.merge(src.capacity, on="Institution_ID", suffixes=("_a", "_c"))
    hcp_files = [src.rx, src.survey, src.crm, src.digital]
    hits, n_promo = promo_measures_related(src)
    return pd.DataFrame([
        _row("never_with_patients", "Marked never prescribed, yet had IMDELLTRA patients last quarter",
             int((never.IMDELLTRA_Patient_Count_Last_Quarter > 0).sum()), len(never), "never-prescribers"),
        _row("imd_over_total", "More IMDELLTRA patients than total ES-SCLC patients",
             int((rx.IMDELLTRA_Patient_Count_Last_Quarter > rx.Total_ES_SCLC_Patients_Last_Quarter).sum()), len(rx), "HCPs"),
        _row("rate_over_100", "IMDELLTRA initiation rate above 100%",
             int((rx.IMDELLTRA_Treatment_Initiation_Rate > 100).sum()), len(rx), "HCPs"),
        _row("promo_signal", "Rep and digital measures related to stated intent (p < 0.05)", hits, n_promo, "measures"),
        _row("inst_link", "HCP files that carry an Institution_ID",
             sum("Institution_ID" in f.columns for f in hcp_files), len(hcp_files), "files"),
        _row("inst_region", "Institution IDs in both files whose region disagrees",
             int((both.Region_a != both.Region_c).sum()), len(both), "shared IDs"),
        _row("unsurveyed_signal", "Best single Rx measure at predicting ever-prescribed among unsurveyed HCPs (AUC, 0.5 = chance)",
             best_unsurveyed_auc(src), None, "AUC"),
    ])
