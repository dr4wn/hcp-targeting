"""Institution readiness from the access and capacity files, each read by its own data dictionary."""
import pandas as pd

CAPACITY_MAX = 7


def access_ease(access_score: pd.Series) -> pd.Series:
    """Access_Score runs 1 (easy) to 5 (high restriction); map to 1.0 .. 0.0."""
    return (5 - access_score) / 4


def capacity_points(cap: pd.DataFrame) -> pd.Series:
    """One point each; MSL_Tier 1 is high priority, EHR_Integration_Level 3 is high."""
    return (
        cap.Has_Infusion_Center_Onsite
        + cap.Has_CRS_Monitoring_Protocol
        + cap.Prior_BiTE_Experience
        + cap.Trial_Site_For_IMDELLTRA
        + cap.MSL_Tier.eq(1)
        + cap.EHR_Integration_Level.eq(3)
        + cap.Weekend_Oncology_Coverage
    ).astype(int)


def readiness(access: pd.DataFrame, capacity: pd.DataFrame) -> pd.DataFrame:
    a = access.assign(access_ease=access_ease(access.Access_Score))
    c = capacity.assign(capacity_points=capacity_points(capacity))
    inst = a[["Institution_ID", "Institution_Name", "Institution_Type", "Region", "Urbanicity", "Access_Score", "access_ease",
              "IMDELLTRA_Covered_By_Top_Payers", "Prior_Auth_Required", "Avg_Approval_Timeline_Days"]].merge(
        c[["Institution_ID", "Institution_Name", "Region", "Urbanicity", "capacity_points"]],
        on="Institution_ID", how="outer", suffixes=("", "_capacity_file"))
    inst["readiness"] = (0.5 * inst.access_ease + 0.5 * inst.capacity_points / CAPACITY_MAX).round(3)
    inst["region_conflict"] = (inst.Region.notna() & inst.Region_capacity_file.notna()
                               & inst.Region.ne(inst.Region_capacity_file))
    return inst.sort_values("readiness", ascending=False, na_position="last").reset_index(drop=True)
