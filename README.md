# Inpatient Risk Prediction — Frequent Hospitalization Risk Screening

Streamlit calculator for the **frequent hospitalization** model of the accompanying manuscript
(CatBoost, 16 predictors, 2018 CHARLS wave → 2018–2020 frequent hospitalization).

Research prototype — **not** a medical device. The output is a risk estimate, not a diagnosis.

## What the model predicts

| Item | Value |
|---|---|
| Outcome | Frequent hospitalization: ≥2 inpatient episodes in the past year (0/1 = negative) |
| Prediction interval | 2018 predictors → 2018–2020 outcome |
| Intended population | Community-dwelling adults aged ≥45 years in China |
| Model | CatBoost, Platt (sigmoid) calibrated, 5-fold grouped CV |
| Test performance | AUC 0.7524 (95% CI 0.7178–0.7845); AP 0.2390; Brier 0.0765; n = 2,097 |

Deployed decision rule = the manuscript's **dual thresholds**, not the Youden cut-off:

| Band | Probability | Test share | Observed event rate |
|---|---|---|---|
| Low | < 0.0720 | 63.4% | 4.06% (NPV 95.94%) |
| Intermediate | 0.0720–0.1176 | 16.8% | 12.22% |
| High | ≥ 0.1176 | 19.8% | 21.63% (PPV 21.63%) |

The Youden threshold 0.052996 is used only for Table 3 / Figure 3 of the paper; it is kept in
`config/model_config.json` as a reference value and is never used for banding.

## Repository layout

| Path | Role |
|---|---|
| `streamlit_app.py` | entry point — UI and flow only |
| `preprocess.py` | raw 16 items → 16-column model matrix (pure NumPy) |
| `model_io.py` | artifact loading, sha256 / Python / library version checks (fails closed) |
| `i18n.py` | bilingual copy (labels follow Table 1 of the manuscript) |
| `logging_utils.py` | prediction log (JSONL, no identifiers) |
| `config/model_config.json` | single source of truth: thresholds, bands, fingerprints, target environment, input bounds |
| `saved_models/CAT_calibrated.joblib` | the calibrated CatBoost model, re-serialised under scikit-learn 1.4.2 |
| `saved_models/preprocess_params.json` | exported preprocessing parameters (binary map, 8 dummies, 13 z-score pairs, column order) |
| `requirements.txt` / `packages.txt` | pinned Python dependencies / apt package (`libgomp1` for CatBoost) |

The runtime never unpickles scikit-learn transformers: encoding and z-scoring are plain arithmetic
driven by `preprocess_params.json`, which was proven bitwise identical to the training transformers.

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

At start-up the app verifies the artifact fingerprints and compares the running interpreter and
library versions with `config/model_config.json`. Any mismatch stops the app with a readable message
instead of serving a prediction.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub — `streamlit_app.py` is the entry point; Community Cloud rebuilds
   on every push.
2. In **Advanced settings**, choose **Python 3.12**. This is the only place the version can be set,
   and it cannot be changed after deployment (delete and redeploy to change it).
3. Community Cloud installs `requirements.txt` (via `uv`) and the apt package in `packages.txt`.
4. Set `IRP_LOG_DIR` to a persistent location if you want logs to outlive the container.
5. Before the first deploy, make sure the artifact has been migrated (next section), otherwise the
   app deliberately shows the "artifact version mismatch" page.

## Environment

The manuscript's Methods section declares Python 3.10.19 / scikit-learn 1.4.2 / CatBoost 1.2.5.
Numeric behaviour is fixed by the scikit-learn / CatBoost / NumPy pins; the Python minor version
does not change predictions. Community Cloud only allows Python versions that still receive
security updates, and 3.10 reached end-of-life on 2026-10-01, so the deployed runtime is **3.12**
(`["3.10","3.11","3.12"]` is the accepted set; 3.13 is excluded because scikit-learn 1.4.2 has no
cp313 wheels).

If the paper must report the exact deployed runtime, use: *"developed under Python 3.10.19;
deployed on Python 3.12 with the same scikit-learn 1.4.2 and CatBoost 1.2.5, prediction parity
verified case-by-case."*

## Artifact provenance

`saved_models/CAT_calibrated.joblib` was trained on the paper's final run (serialised under
scikit-learn 1.7.2) and then **re-serialised under scikit-learn 1.4.2 / CatBoost 1.2.5 on
Python 3.12** so that it loads in this environment without any version warning. The migration was
gated by the five golden cases: predictions before and after re-serialisation are bitwise identical
(max drift 0.0) and match the reference probabilities to 8.7e-17. The record is stored in
`config/model_config.json → model.reserialized`.

No manual step is required at deploy time: `requirements.txt` alone reproduces the environment in
which this artifact was verified.

| Artifact | Bytes | sha256 |
|---|---|---|
| `CAT_calibrated.joblib` | 1,070,899 | `594a448ae53cc4dc23f4fe476c09c174bd5dd82f93a21b6dd65893453f621654` |
| `preprocess_params.json` | 1,998 | `24eebb017835bd401afe8e8d5d8ce21f789212611d7e95a32cd0912544176071` |

If a dependency pin is ever changed, re-run the migration in the new environment with the
maintenance kit (see the project handover) before committing.

## Data policy

- No CHARLS microdata is stored in this repository.
- The calculator accepts **single manual entry only** — no CSV or batch upload.
- Prediction logs contain the 16 numeric inputs, the probability and the band; no names or IDs.

## Monitoring and retraining

Before each release, re-run the migration check and compare artifact fingerprints. Every quarter,
compare the logged input distribution with the training distribution (means and quantiles of the 16
variables) and re-check AUC / average precision / calibration slope on newly available follow-up.
Retrain when discrimination or calibration drifts, and re-derive both band thresholds on the new
out-of-fold probabilities — never reuse the old thresholds in a new population.

## Licence

No licence yet — the repository is public but not licensed for reuse. The authors are expected to
add MIT or Apache-2.0 and archive a released version (Zenodo DOI) before submission.
