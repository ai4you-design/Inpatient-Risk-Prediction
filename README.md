# Inpatient Risk Prediction — Frequent Hospitalization Risk Screening

Streamlit calculator for the frequent-hospitalization model of the accompanying manuscript
(CatBoost, 16 predictors, 2018 CHARLS wave → 2018–2020 frequent hospitalization).

Research prototype — **not** a medical device. The output is a risk estimate, not a diagnosis.

## Model

| Item | Value |
|---|---|
| Outcome | Frequent hospitalization: ≥2 inpatient episodes in the past year (0/1 = negative) |
| Prediction window | 2018 predictors → 2018–2020 outcome |
| Intended population | Community-dwelling adults aged ≥45 years in China |
| Test performance | AUC 0.7524 (95% CI 0.7178–0.7845); AP 0.2390; Brier 0.0765; n = 2,097 |

| Band | Probability | Test share | Observed event rate |
|---|---|---|---|
| Low | < 0.0720 | 63.4% | 4.06% (NPV 95.94%) |
| Intermediate | 0.0720–0.1176 | 16.8% | 12.22% |
| High | ≥ 0.1176 | 19.8% | 21.63% (PPV 21.63%) |

The Youden threshold 0.052996 is the paper's classification cut-off (Table 3 / Figure 3) and is not
used for banding.

## Files

| Path | Role |
|---|---|
| `streamlit_app.py` | entry point — UI and flow |
| `preprocess.py` | raw 16 items → 16-column model matrix |
| `model_io.py` | artifact loading |
| `i18n.py` | bilingual copy |
| `logging_utils.py` | prediction log (JSONL, no identifiers) |
| `config/model_config.json` | thresholds, prevalence, input bounds |
| `saved_models/` | calibrated model and preprocessing parameters |
| `requirements.txt` / `packages.txt` | pinned dependencies / `libgomp1` for CatBoost |

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub; `streamlit_app.py` is the entry point.
2. In **Advanced settings** choose **Python 3.12**. The version cannot be changed after deployment.
3. `requirements.txt` and `packages.txt` are installed automatically.
4. Set `IRP_LOG_DIR` to a persistent path if logs should outlive the container.

No further configuration or migration step is required.

## Versions

Pinned in `requirements.txt`: streamlit 1.65.0, pandas 2.2.3, numpy 1.26.4, scipy 1.13.1,
scikit-learn 1.4.2, joblib 1.4.2, catboost 1.2.5. The model artifact was re-serialised under
scikit-learn 1.4.2 and matches the five golden test cases to 8.7e-17.

## Data policy

No CHARLS microdata is stored here. The calculator accepts single manual entry only, and the
prediction log contains the 16 numeric inputs, the probability and the band — no names or IDs.

## Monitoring

Re-check AUC, average precision and calibration slope on new follow-up every quarter, and re-derive
both band thresholds on the new out-of-fold probabilities rather than reusing the old ones.

## Licence

No licence yet — the repository is public but not licensed for reuse. The authors are expected to
add MIT or Apache-2.0 and archive a released version (Zenodo DOI) before submission.
