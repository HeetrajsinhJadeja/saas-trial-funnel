import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.config import DATA_DIR, DB_PATH, FIGURES_DIR, SQL_DIR

FUNNEL_SQL = """
WITH stage_flags AS (
    SELECT
        u.user_id,
        u.acquisition_ch,
        MAX(CASE WHEN e.event_name = 'onboarding_complete' THEN 1 ELSE 0 END) AS did_onboard,
        MAX(CASE WHEN e.event_name = 'core_action' THEN 1 ELSE 0 END)         AS did_activate,
        MAX(CASE WHEN e.event_name = 'billing_view' THEN 1 ELSE 0 END)        AS viewed_billing,
        COALESCE(s.is_paid, 0)                                                AS is_paid
    FROM users u
    LEFT JOIN events e ON u.user_id = e.user_id
    LEFT JOIN subscriptions s ON u.user_id = s.user_id
    GROUP BY u.user_id, u.acquisition_ch, s.is_paid
)
SELECT
    acquisition_ch,
    COUNT(*) AS signups,
    100.0 * SUM(did_onboard) / COUNT(*) AS onboard_pct,
    100.0 * SUM(did_activate) / COUNT(*) AS activate_pct,
    100.0 * SUM(viewed_billing) / COUNT(*) AS billing_pct,
    100.0 * SUM(is_paid) / COUNT(*) AS paid_pct
FROM stage_flags
GROUP BY acquisition_ch
ORDER BY paid_pct DESC;
"""


def plot_Funnel_By_Channel(funnel_Df: pd.DataFrame, out_Path) -> None:
    melted = funnel_Df.melt(
        id_vars=["acquisition_ch", "signups"],
        value_vars=["onboard_pct", "activate_pct", "billing_pct", "paid_pct"],
        var_name="stage",
        value_name="pct",
    )
    stage_Labels = {
        "onboard_pct": "Onboarded",
        "activate_pct": "Activated",
        "billing_pct": "Viewed Billing",
        "paid_pct": "Paid",
    }
    melted["stage"] = melted["stage"].map(stage_Labels)

    plt.figure(figsize=(9, 5))
    sns.barplot(data=melted, x="stage", y="pct", hue="acquisition_ch")
    plt.title("Trial-to-Paid Funnel by Acquisition Channel")
    plt.ylabel("Share of Signups (%)")
    plt.xlabel("")
    plt.ylim(0, 80)
    plt.legend(title="Channel")
    plt.tight_layout()
    plt.savefig(out_Path, dpi=150)
    plt.close()


def plot_Pr_And_Calibration(preds_Df: pd.DataFrame, out_Path) -> None:
    y_True = preds_Df["is_paid"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for col, label in [("prob_logistic_regression", "Logistic Regression"), ("prob_xgboost", "XGBoost")]:
        y_Prob = preds_Df[col].to_numpy()
        prec, rec, _ = precision_recall_curve(y_True, y_Prob)
        ap = average_precision_score(y_True, y_Prob)
        axes[0].plot(rec, prec, label=f"{label} (AP={ap:.3f})")

        prob_True, prob_Pred = calibration_curve(y_True, y_Prob, n_bins=8, strategy="quantile")
        axes[1].plot(prob_Pred, prob_True, marker="o", label=label)

    axes[0].set_title("Precision-Recall Curve (Test Set)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()

    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    axes[1].set_title("Probability Calibration (Quantile Bins)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Conversion Rate")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_Path, dpi=150)
    plt.close()


def run_Evaluation() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    try:
        funnel_Df = pd.read_sql_query(FUNNEL_SQL, conn)
        cohort_Sql = (SQL_DIR / "02_cohort_retention.sql").read_text(encoding="utf-8")
        cohort_Df = pd.read_sql_query(cohort_Sql, conn)
    finally:
        conn.close()

    preds_Df = pd.read_csv(DATA_DIR / "test_predictions.csv")

    plot_Funnel_By_Channel(funnel_Df, FIGURES_DIR / "funnel_by_channel.png")
    plot_Pr_And_Calibration(preds_Df, FIGURES_DIR / "pr_and_calibration.png")

    # Segment-level error check for Logistic Regression
    preds_Df["abs_err_lr"] = (preds_Df["is_paid"] - preds_Df["prob_logistic_regression"]).abs()
    preds_Df["signed_bias_lr"] = preds_Df["prob_logistic_regression"] - preds_Df["is_paid"]

    seg_Summary = (
        preds_Df.groupby(["acquisition_ch", "device_type"], as_index=False)
        .agg(
            n_users=("user_id", "count"),
            actual_paid_rate=("is_paid", "mean"),
            pred_paid_rate=("prob_logistic_regression", "mean"),
            mae=("abs_err_lr", "mean"),
            bias=("signed_bias_lr", "mean"),
        )
        .sort_values("mae", ascending=False)
    )

    print("\nSegment Error Breakdown (Logistic Regression on Test Set):")
    print(seg_Summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nCohort rows computed: {len(cohort_Df)} | Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    run_Evaluation()