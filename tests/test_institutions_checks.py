import json

import pandas as pd
import pytest

from imdtarget import checks, institutions
from imdtarget.cli import main
from imdtarget.data import load
from conftest import make_institutions


def test_access_ease_direction():
    assert institutions.access_ease(pd.Series([1, 3, 5])).tolist() == [1.0, 0.5, 0.0]


def test_capacity_points_follow_dictionary():
    _, cap = make_institutions()
    # inst 1 has everything, inst 2 nothing, inst 3 infusion + weekend only
    assert institutions.capacity_points(cap).tolist() == [7, 0, 2]


def test_readiness_scores_only_shared_ids():
    acc, cap = make_institutions()
    inst = institutions.readiness(acc, cap)
    scored = inst[inst.readiness.notna()]
    assert set(scored.Institution_ID) == {"INST_001", "INST_002"}
    assert scored.iloc[0].Institution_ID == "INST_001"
    assert scored.set_index("Institution_ID").readiness["INST_001"] == 1.0


def test_region_conflict_flag():
    acc, cap = make_institutions()
    inst = institutions.readiness(acc, cap).set_index("Institution_ID")
    assert not inst.region_conflict["INST_001"]
    assert inst.region_conflict["INST_002"]


def test_checks_count_contradictions(src):
    rx = src.rx
    idx = rx.index[:5]
    rx.loc[idx, "Ever_Prescribed_IMDELLTRA"] = 0
    rx.loc[idx, "IMDELLTRA_Patient_Count_Last_Quarter"] = 2
    rx.loc[idx[:2], "Total_ES_SCLC_Patients_Last_Quarter"] = 1
    c = checks.run(src).set_index("id")
    assert c.loc["never_with_patients", "count"] >= 5
    assert c.loc["imd_over_total", "count"] >= 2
    assert c.loc["inst_link", "count"] == 0
    assert c.loc["inst_region", "count"] == 1
    assert 0.5 <= c.loc["unsurveyed_signal", "count"] <= 1


def test_load_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="FAKE Rx Data.xlsx"):
        load(tmp_path)


def test_cli_end_to_end(data_dir, tmp_path):
    out = tmp_path / "out"
    assert main([str(data_dir), str(out)]) == 0
    for name in ("hcp_scores.csv", "drivers.csv", "institutions.csv", "data_checks.csv", "summary.json"):
        assert (out / name).exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["hcps_scored"] == 300
    assert sum(summary["tiers"].values()) == 300


def test_cli_missing_data(tmp_path):
    assert main([str(tmp_path), str(tmp_path / "out")]) == 2
