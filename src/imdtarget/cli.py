"""imdtarget DATA_DIR OUT_DIR: score every HCP and write CSVs plus a summary."""
import argparse
import json
import sys
from pathlib import Path

from . import checks, institutions, model
from .data import load


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="imdtarget", description="Score IMDELLTRA prescribing likelihood for every HCP")
    ap.add_argument("data_dir", type=Path, help="folder holding the six FAKE *.xlsx files")
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args(argv)

    try:
        src = load(args.data_dir)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    scores, fits = model.score(src)
    scores.to_csv(out / "hcp_scores.csv", index=False)
    model.drivers(src, fits).to_csv(out / "drivers.csv", index=False)
    inst = institutions.readiness(src.access, src.capacity)
    inst.to_csv(out / "institutions.csv", index=False)
    data_checks = checks.run(src)
    data_checks.to_csv(out / "data_checks.csv", index=False)

    summary = {
        "models": {n: {"r2": f.r2, "mae": f.mae, "segment_accuracy": f.seg_acc, "confusion": f.confusion} for n, f in fits.items()},
        "hcps_scored": len(scores),
        "tiers": scores.priority.value_counts().sort_index().to_dict(),
        "institutions_scored": int(inst.readiness.notna().sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["tiers"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
