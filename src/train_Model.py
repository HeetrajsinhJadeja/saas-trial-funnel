import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import DATA_DIR, RANDOM_SEED

CAT_COLS = ["acquisition_ch", "device_type", "plan_tier"]
NUM_COLS = [
    "did_onboard_d7",
    "core_actions_d7",
    "invited_d7",
    "billing_views_d7",
    "active_days_d7",
    "hrs_to_first_core_d7",
]
TARGET_COL = "is_paid"


def calc_Top_Decile_Lift(y_True: np.ndarray, y_Prob: np.ndarray) -> float:
    df_Eval = pd.DataFrame({"y": y_True, "p": y_Prob}).sort_values("p", ascending=False)
    top_N = max(1, int(len(df_Eval) * 0.10))
    top_Rate = df_Eval.iloc[:top_N]["y"].mean()
    base_Rate = df_Eval["y"].mean()
    return float(top_Rate / base_Rate) if base_Rate > 0 else 0.0


def build_Preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )


def train_And_Compare() -> None:
    train_Df = pd.read_csv(DATA_DIR / "train_features.csv")
    test_Df = pd.read_csv(DATA_DIR / "test_features.csv")

    X_Train = train_Df[CAT_COLS + NUM_COLS]
    y_Train = train_Df[TARGET_COL].to_numpy()
    X_Test = test_Df[CAT_COLS + NUM_COLS]
    y_Test = test_Df[TARGET_COL].to_numpy()

    models = {
        "logistic_regression": Pipeline(
            [
                ("prep", build_Preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("prep", build_Preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }

    preds_Df = test_Df[["user_id", "signup_date", "acquisition_ch", "device_type", "plan_tier", TARGET_COL]].copy()

    print(f"{'Model':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'Brier':>8} {'Lift@10%':>10}")
    print("-" * 60)

    for name, pipe in models.items():
        pipe.fit(X_Train, y_Train)
        y_Prob = pipe.predict_proba(X_Test)[:, 1]
        preds_Df[f"prob_{name}"] = y_Prob

        pr_Auc = average_precision_score(y_Test, y_Prob)
        roc_Auc = roc_auc_score(y_Test, y_Prob)
        brier = brier_score_loss(y_Test, y_Prob)
        lift_10 = calc_Top_Decile_Lift(y_Test, y_Prob)

        print(f"{name:<22} {pr_Auc:>8.4f} {roc_Auc:>8.4f} {brier:>8.4f} {lift_10:>9.2f}x")

    out_Path = DATA_DIR / "test_predictions.csv"
    preds_Df.to_csv(out_Path, index=False)
    print(f"\nSaved out-of-sample predictions to {out_Path}")


if __name__ == "__main__":
    train_And_Compare()