import numpy as np
import pandas as pd
import pytest

from imdtarget.data import FILES, Sources

SEGS = ["Advocate", "Fence Sitter", "Holdout"]


def make_sources(n=300, n_survey=120, seed=0) -> Sources:
    """Small synthetic universe; surveyed HCPs get coherent signal, like the real files."""
    rng = np.random.default_rng(seed)
    npi = [f"FAKE_{i:05d}" for i in range(1, n + 1)]
    latent = rng.normal(size=n)
    surveyed = np.arange(n) < n_survey
    sig = np.where(surveyed, latent, rng.normal(size=n))
    seg = np.where(latent > 0.5, "Advocate", np.where(latent < -0.5, "Holdout", "Fence Sitter"))
    rx = pd.DataFrame({
        "FAKE_NPI": npi,
        "In_Survey_Sample": surveyed.astype(int),
        "Segment": np.where(surveyed, seg, None),
        "Ever_Prescribed_IMDELLTRA": (sig + rng.normal(0, 0.5, n) > 0).astype(int),
        "Used_ADC_or_BiTE_Last_Year": (sig + rng.normal(0, 1, n) > 0).astype(int),
        "Prescribed_Lurbinectedin": (-sig + rng.normal(0, 1, n) > 0).astype(int),
        "Prescribed_I_DXd": (-sig + rng.normal(0, 1, n) > 0).astype(int),
        "Use_of_Off_Label_Tx": (sig + rng.normal(0, 1, n) > 0.5).astype(int),
        "IMDELLTRA_Patient_Count_Last_Quarter": np.clip(np.round(sig + 1 + rng.normal(0, 0.5, n)), 0, 4).astype(int),
        "Time_Since_First_IMDELLTRA_Patient": np.clip(np.round(12 + 8 * sig + rng.normal(0, 3, n)), 0, 45).astype(int),
        "Total_ES_SCLC_Patients_Last_Quarter": rng.integers(3, 20, n),
        "2L_Treatment_Initiation_Count": np.clip(np.round(4 + 1.5 * sig + rng.normal(0, 1, n)), 0, 10).astype(int),
        "3L_or_Later_Treatment_Count": rng.integers(0, 4, n),
        "Other_Novel_Tx_Use_Count": np.clip(np.round(1.5 + sig + rng.normal(0, 0.7, n)), 0, 5).astype(int),
        "IMDELLTRA_Treatment_Initiation_Rate": np.clip(10 + 6 * sig + rng.normal(0, 3, n), 0, 100).round(1),
        "Line_Switching_Rate": rng.uniform(0, 0.6, n).round(2),
        "Median_Time_to_Treatment_Initiation": np.clip(np.round(9 - 4 * sig + rng.normal(0, 2, n)), 0, 21).astype(int),
    })
    survey = pd.DataFrame({
        "FAKE_NPI": np.array(npi)[surveyed],
        "Segment": seg[surveyed],
        "IMDELLTRA_Prescribing_12mo": np.clip(50 + 25 * latent[surveyed] + rng.normal(0, 6, n_survey), 0, 100).round(1),
    })
    crm_ids = rng.choice(npi, n // 2, replace=False)
    crm = pd.DataFrame({
        "FAKE_NPI": crm_ids, "In_Survey_Sample": 0,
        "Rep_Visit_Count_Last_90_Days": rng.integers(0, 10, len(crm_ids)).astype(float),
        "Exposure_to_MOA_Message": rng.integers(0, 2, len(crm_ids)).astype(float),
        "Exposure_to_Safety_Message": rng.integers(0, 2, len(crm_ids)).astype(float),
        "Rep_Rated_Receptivity": rng.integers(1, 6, len(crm_ids)).astype(float),
        "Samples_Requested": rng.integers(0, 2, len(crm_ids)).astype(float),
    })
    dig_ids = rng.choice(npi, n // 2, replace=False)
    digital = pd.DataFrame({
        "FAKE_NPI": dig_ids,
        "Opened_Branded_Email_Last_90_Days": rng.integers(0, 2, len(dig_ids)),
        "Attended_IMDELLTRA_Webinar": rng.integers(0, 2, len(dig_ids)),
        "Completed_CME_Module_On_ES_SCLC": rng.integers(0, 2, len(dig_ids)),
        "Visited_Branded_MOA_Website": rng.integers(0, 2, len(dig_ids)),
        "Digital_Engagement_Score": rng.integers(1, 6, len(dig_ids)).astype(float),
    })
    access, capacity = make_institutions()
    return Sources(rx=rx, survey=survey, crm=crm, digital=digital, access=access, capacity=capacity)


def make_institutions():
    access = pd.DataFrame({
        "Institution_ID": ["INST_001", "INST_002", "INST_003"],
        "Institution_Name": ["A Center", "B Center", "C Center"],
        "Institution_Type": ["Academic", "Community", "Academic"],
        "Region": ["West", "South", "Midwest"],
        "Urbanicity": ["Urban", "Rural", "Urban"],
        "Payer_Model": ["FFS", "VBC", "FFS"],
        "IMDELLTRA_Covered_By_Top_Payers": [1, 0, 1],
        "Prior_Auth_Required": [0, 1, 0],
        "Step_Therapy_Required": [0, 1, 0],
        "Avg_Approval_Timeline_Days": [10, 60, 20],
        "Covered_Patient_Share": [0.9, 0.3, 0.8],
        "Access_Score": [1, 5, 3],
    })
    capacity = pd.DataFrame({
        "Institution_ID": ["INST_001", "INST_002", "INSTC_099"],
        "Institution_Name": ["A Hospital", "B Hospital", "Z Hospital"],
        "Institution_Type": ["Academic", "Community", "Community"],
        "Region": ["West", "Northeast", "South"],
        "Urbanicity": ["Urban", "Urban", "Rural"],
        "Has_Infusion_Center_Onsite": [1, 0, 1],
        "Has_CRS_Monitoring_Protocol": [1, 0, 0],
        "Prior_BiTE_Experience": [1, 0, 0],
        "Trial_Site_For_IMDELLTRA": [1, 0, 0],
        "MSL_Tier": [1, 3, 2],
        "EHR_Integration_Level": [3, 1, 2],
        "Weekend_Oncology_Coverage": [1, 0, 1],
    })
    return access, capacity


@pytest.fixture
def src():
    return make_sources()


@pytest.fixture
def data_dir(tmp_path, src):
    d = tmp_path / "data"
    d.mkdir()
    for key, name in FILES.items():
        getattr(src, key).to_excel(d / name, index=False)
    return d
