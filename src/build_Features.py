import sqlite3
import pandas as pd
from src.config import DB_PATH, DATA_DIR, FEATURE_CUTOFF_DAYS, TRAIN_SPLIT_RATIO

FEATURE_QUERY = f"""
WITH windowed_events AS (
    SELECT
        u.user_id,
        u.signup_date,
        u.acquisition_ch,
        u.device_type,
        u.plan_tier,
        e.event_name,
        e.event_ts,
        (julianday(e.event_ts) - julianday(u.signup_date || ' 00:00:00')) AS hours_since_signup
    FROM users u
    LEFT JOIN events e
        ON u.user_id = e.user_id
       AND julianday(e.event_ts) <= julianday(u.signup_date || ' 00:00:00') + {FEATURE_CUTOFF_DAYS}
       AND julianday(e.event_ts) >= julianday(u.signup_date || ' 00:00:00')
),
user_agg AS (
    SELECT
        user_id,
        MIN(signup_date) AS signup_date,
        MIN(acquisition_ch) AS acquisition_ch,
        MIN(device_type) AS device_type,
        MIN(plan_tier) AS plan_tier,
        MAX(CASE WHEN event_name = 'onboarding_complete' THEN 1 ELSE 0 END) AS did_onboard_d7,
        SUM(CASE WHEN event_name = 'core_action' THEN 1 ELSE 0 END) AS core_actions_d7,
        MAX(CASE WHEN event_name = 'invite_sent' THEN 1 ELSE 0 END) AS invited_d7,
        MAX(CASE WHEN event_name = 'billing_view' THEN 1 ELSE 0 END) AS billing_views_d7,
        COUNT(DISTINCT CASE WHEN event_name IS NOT NULL THEN DATE(event_ts) END) AS active_days_d7,
        MIN(CASE WHEN event_name = 'core_action' THEN hours_since_signup END) AS hrs_to_first_core_d7
    FROM windowed_events
    GROUP BY user_id
)
SELECT
    ua.user_id,
    ua.signup_date,
    ua.acquisition_ch,
    ua.device_type,
    ua.plan_tier,
    COALESCE(ua.did_onboard_d7, 0) AS did_onboard_d7,
    COALESCE(ua.core_actions_d7, 0) AS core_actions_d7,
    COALESCE(ua.invited_d7, 0) AS invited_d7,
    COALESCE(ua.billing_views_d7, 0) AS billing_views_d7,
    COALESCE(ua.active_days_d7, 0) AS active_days_d7,
    COALESCE(ua.hrs_to_first_core_d7, 999.0) AS hrs_to_first_core_d7,
    COALESCE(s.is_paid, 0) AS is_paid
FROM user_agg ua
LEFT JOIN subscriptions s ON ua.user_id = s.user_id
ORDER BY ua.signup_date ASC, ua.user_id ASC;
"""


def build_Features() -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(FEATURE_QUERY, conn)
    finally:
        conn.close()

    split_Idx = int(len(df) * TRAIN_SPLIT_RATIO)
    train_Df = df.iloc[:split_Idx].copy()
    test_Df = df.iloc[split_Idx:].copy()

    train_Path = DATA_DIR / "train_features.csv"
    test_Path = DATA_DIR / "test_features.csv"
    train_Df.to_csv(train_Path, index=False)
    test_Df.to_csv(test_Path, index=False)

    print(
        f"Saved train={len(train_Df)} (paid={train_Df['is_paid'].mean():.2%}), "
        f"test={len(test_Df)} (paid={test_Df['is_paid'].mean():.2%}), "
        f"cutoff={FEATURE_CUTOFF_DAYS}d"
    )
    return train_Df, test_Df


if __name__ == "__main__":
    build_Features()