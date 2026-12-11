"""Load the six source workbooks into DataFrames."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

FILES = {
    "rx": "FAKE Rx Data.xlsx",
    "survey": "FAKE Survey Data.xlsx",
    "crm": "FAKE CRM (Sales) Data.xlsx",
    "digital": "FAKE Digital Data.xlsx",
    "access": "FAKE Access Data (instutional).xlsx",
    "capacity": "FAKE Capacity Data (instutional).xlsx",
}

# imdelltra usage columns; dropped from the pre-adoption model
USAGE = [
    "Ever_Prescribed_IMDELLTRA",
    "IMDELLTRA_Patient_Count_Last_Quarter",
    "Time_Since_First_IMDELLTRA_Patient",
    "IMDELLTRA_Treatment_Initiation_Rate",
]
NON_FEATURES = ("FAKE_NPI", "Segment", "In_Survey_Sample")
TARGET = "IMDELLTRA_Prescribing_12mo"
SEGMENTS = ["Advocate", "Fence Sitter", "Holdout"]


@dataclass
class Sources:
    rx: pd.DataFrame
    survey: pd.DataFrame
    crm: pd.DataFrame
    digital: pd.DataFrame
    access: pd.DataFrame
    capacity: pd.DataFrame

    @property
    def full_features(self) -> list[str]:
        return [c for c in self.rx.columns if c not in NON_FEATURES]

    @property
    def pre_features(self) -> list[str]:
        return [c for c in self.full_features if c not in USAGE]


def load(data_dir) -> Sources:
    d = Path(data_dir)
    missing = [name for name in FILES.values() if not (d / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing in {d}: {', '.join(missing)}")
    # first sheet holds the data; Map sheets are documentation
    return Sources(**{key: pd.read_excel(d / name, sheet_name=0) for key, name in FILES.items()})
