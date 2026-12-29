# SaaS Trial-to-Paid Conversion & Cohort Funnel Analyzer

End-to-end local SQLite + Python + Jupyter Notebook analytics and leak-free machine learning pipeline for a 14-day SaaS free trial.

## Pipeline & Artifacts
- `data/seed_Data.py` → seeds `data/saas_funnel.db` (4,000 users, 15,125 events, 29.28% paid conversion)
- `sql/01_funnel_dropoffs.sql` → stage-by-stage trial-to-paid funnel drop-offs by acquisition channel
- `sql/02_cohort_retention.sql` → 18-week signup cohort retention matrix (`2026-W22`–`2026-W39`)
- `src/build_Features.py` → leak-free Day-7 features (3,200 train at 29.16% paid; 800 test at 29.75% paid)
- `src/train_Model.py` → `LogisticRegression` vs. `XGBClassifier` (`data/test_predictions.csv`)
- `src/evaluate_Segments.py` → segment error breakdown and `reports/figures/` charts
- `notebooks/01_funnel_and_cohorts.ipynb` → SQL funnel & 18-week cohort retention narrative (saves `funnel_by_channel.png` and `cohort_retention_heatmap.png`)
- `notebooks/02_modeling_and_segments.ipynb` → imports `src.build_Features` and `src.train_Model`, compares models & key signals (saves `model_comparison.png` and `logreg_key_signals.png`)
- `notebooks/03_error_and_lift_review.ipynb` → calibration, PR/ROC curves, decile outreach lift & segment residuals (saves `pr_roc_curves.png`, `calibration_curve.png`, `outreach_lift_curve.png`, and `segment_residual_heatmap.png`)

## Funnel Drop-Offs by Channel
| Channel | Signups | Onboarded (%) | Activated (%) | Viewed Billing (%) | Paid (%) |
|---|---:|---:|---:|---:|---:|
| `referral` | 699 | 65.67% | 44.78% | 34.19% | 34.05% |
| `organic` | 1,647 | 63.33% | 40.74% | 33.88% | 30.97% |
| `paid_search` | 1,216 | 60.44% | 37.58% | 29.85% | 27.22% |
| `social` | 438 | 53.42% | 33.56% | 24.66% | 21.00% |

## Model Comparison (Test Set, n = 800, Chronological Split)
| Model | PR-AUC | ROC-AUC | Brier Score | Lift@10% |
|---|---:|---:|---:|---:|
| `logistic_regression` | **0.5507** | **0.7509** | **0.1734** | **2.10x** |
| `xgboost` | 0.5149 | 0.7413 | 0.1788 | 1.93x |

## Key Findings & Leakage Controls
- **Strict temporal cutoff:** Event features are aggregated strictly within `event_ts <= signup_date + 7 days`, and train/test splits are ordered chronologically by `signup_date`.
- **Top standardized drivers (`LogisticRegression`):** `hrs_to_first_core_d7` (`-0.464`), `device_type_mobile` (`-0.437`), and `acquisition_ch_social` (`-0.431`) were the strongest negative weights, while `did_onboard_d7` (`+0.239`), `billing_views_d7` (`+0.237`), and `active_days_d7` (`+0.169`) drove positive conversion.
- **Segment error audit:** Desktop predictions were well-calibrated (bias within `+0.005` to `+0.008`), whereas `referral` + `mobile` (`n = 34`) showed a **-0.113 bias** (38.2% actual vs. 26.9% predicted).

## Figures
![Trial-to-Paid Funnel by Acquisition Channel](reports/figures/funnel_by_channel.png)
![Precision-Recall and Calibration Curves](reports/figures/pr_and_calibration.png)

## How to Run
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python data\seed_Data.py
python -m src.build_Features
python -m src.train_Model
python -m src.evaluate_Segments
