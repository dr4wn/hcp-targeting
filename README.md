# hcp-targeting

![ci](https://github.com/dr4wn/hcp-targeting/actions/workflows/ci.yml/badge.svg)

Scores how likely each oncologist (HCP) is to prescribe IMDELLTRA (tarlatamab) for extensive-stage small cell lung cancer, and sorts them into targeting tiers. Built on a synthetic dataset from a pharma marketing exercise: 5,000 HCPs with prescribing history, a 200-HCP attitude survey, rep (CRM) and digital engagement, and institution access and capacity files.

## Approach

Only surveyed HCPs answered the outcome question ("For what percent of your ES-SCLC patients will you prescribe IMDELLTRA over the next 12 months?"). So the model learns from them and scores everyone else, the usual way survey segments are extended to a full HCP list.

1. **Train on the survey sample.** Ridge regression predicts stated intent and multinomial logistic regression predicts segment (Advocate, Fence Sitter, Holdout), both from Rx-history columns every HCP has. Accuracy comes from 10-fold cross-validation.
2. **Score the universe.** Each HCP's inputs are clipped to the surveyed range so the model never extrapolates. A survey answer, where one exists, overrides the predicted segment.
3. **Find non-users who look like adopters.** A second model drops IMDELLTRA's own usage columns. HCPs with no IMDELLTRA use that it types as Advocates form the Convert tier.
4. **Rank institutions separately.** Readiness combines access ease and capacity, each read by its own data dictionary. No HCP file carries an institution ID, so these can't be joined to HCPs.
5. **Report data problems** that limit any model built on these files.

| Tier | Rule |
| --- | --- |
| 1 Grow | Advocate profile with any IMDELLTRA use |
| 2 Convert | No IMDELLTRA use, typed Advocate by the model without usage columns |
| 3 Nurture | Fence-sitter profile |
| 4 Deprioritize | Holdout profile |

## Results on the synthetic data

| Model | Cross-validated R² (intent) | Mean abs. error | Segment accuracy |
| --- | --- | --- | --- |
| All Rx history | 0.734 | 11.7 points | 90.5% |
| Without IMDELLTRA usage columns | 0.666 | 13.5 points | 80.5% |

Tiers: 244 Grow, 225 Convert, 3,400 Nurture, 1,131 Deprioritize. Shorter time to start treatment, more use of other novel and off-label therapies, and more 2L starts raise predicted intent. Prescribing I-DXd lowers it. Rep and digital measures showed no relation to stated intent.

Data problems found:

- Outside the survey sample, prescribing history doesn't predict IMDELLTRA use (best single-measure AUC 0.517, where 0.5 is chance), so those 4,800 HCPs' scores cluster near the middle.
- 1,703 of 3,434 HCPs marked "never prescribed" had IMDELLTRA patients last quarter.
- 42 HCPs have more IMDELLTRA patients than total ES-SCLC patients.
- 34 of the 50 institution IDs found in both institution files disagree on region.

## Why not a Bayesian network

The project started as a BBN. A BBN needs a known causal structure and data to fill each node's probability table. Here the outcome exists for only 200 HCPs, the middle layer of beliefs exists only for those same 200, and the institution layer can't be joined to HCPs at all. A supervised model on the survey sample uses the data that exists and can be checked by cross-validation.

## Usage

```bash
pip install -e ".[dev]"
imdtarget path/to/data/ out/
pytest
```

`data/` must hold the six workbooks with their original names (`FAKE Rx Data.xlsx`, `FAKE Survey Data.xlsx`, `FAKE CRM (Sales) Data.xlsx`, `FAKE Digital Data.xlsx`, `FAKE Access Data (instutional).xlsx`, `FAKE Capacity Data (instutional).xlsx`). The source data isn't in this repo.

Outputs in `out/`:

| File | Contents |
| --- | --- |
| `hcp_scores.csv` | Every HCP: predicted intent, segment, tier, IMDELLTRA use flags, CRM/digital coverage |
| `drivers.csv` | Model weight per measure, with each surveyed segment's average |
| `institutions.csv` | Access ease, capacity points and readiness per institution |
| `data_checks.csv` | Data quality checks |
| `summary.json` | Model accuracy, confusion matrices and tier counts |

## Layout

```
src/imdtarget/
  data.py           load the workbooks, feature lists
  model.py          training, cross-validation, scoring, tiers, drivers
  institutions.py   access and capacity readiness
  checks.py         data quality checks
  cli.py            imdtarget command
tests/              synthetic fixtures; no source data needed
```

## License

MIT
