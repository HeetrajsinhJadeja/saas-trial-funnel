from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "saas_funnel.db"

SCHEMA_SQL = """
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
    user_id        INTEGER PRIMARY KEY,
    signup_date    TEXT NOT NULL,
    acquisition_ch TEXT NOT NULL,
    device_type    TEXT NOT NULL,
    plan_tier      TEXT NOT NULL
);

CREATE TABLE events (
    event_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL,
    event_ts       TEXT NOT NULL,
    event_name     TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE subscriptions (
    sub_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL UNIQUE,
    converted_date TEXT,
    is_paid        INTEGER NOT NULL,
    mrr_usd        REAL DEFAULT 0.0,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE INDEX idx_events_user_ts ON events(user_id, event_ts);
"""

CHANNEL_PROBS = [0.40, 0.30, 0.18, 0.12]
CHANNELS = ["organic", "paid_search", "referral", "social"]
DEVICES = ["desktop", "mobile"]
TIERS = ["starter", "pro", "team"]
TIER_MRR = {"starter": 29.0, "pro": 79.0, "team": 199.0}


def build_Dataset(num_Users: int = 4000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    start_Date = datetime(2026, 6, 1)
    signup_Offsets = rng.integers(0, 120, size=num_Users)
    signup_Dates = [start_Date + timedelta(days=int(d)) for d in signup_Offsets]

    acq_Channels = rng.choice(CHANNELS, size=num_Users, p=CHANNEL_PROBS)
    device_Types = rng.choice(DEVICES, size=num_Users, p=[0.72, 0.28])
    plan_Tiers = rng.choice(TIERS, size=num_Users, p=[0.55, 0.32, 0.13])

    users_Rows = []
    event_Rows = []
    sub_Rows = []

    for idx in range(num_Users):
        user_Id = idx + 1
        signup_Dt = signup_Dates[idx]
        ch = str(acq_Channels[idx])
        dev = str(device_Types[idx])
        tier = str(plan_Tiers[idx])

        users_Rows.append((user_Id, signup_Dt.strftime("%Y-%m-%d"), ch, dev, tier))
        event_Rows.append((user_Id, signup_Dt.strftime("%Y-%m-%d %H:%M:%S"), "signup"))

        # Latent engagement drives both Day-1..7 events and trial conversion
        ch_Boost = {"referral": 0.45, "organic": 0.20, "paid_search": 0.0, "social": -0.25}[ch]
        dev_Boost = 0.20 if dev == "desktop" else -0.25
        latent_Score = rng.normal(0.0, 1.0) + ch_Boost + dev_Boost

        onboard_Prob = 1.0 / (1.0 + np.exp(-(0.35 + 0.9 * latent_Score)))
        did_Onboard = rng.random() < onboard_Prob

        core_Count = 0
        invited = False
        viewed_Billing = False

        if did_Onboard:
            onboard_Ts = signup_Dt + timedelta(hours=int(rng.integers(1, 36)))
            event_Rows.append((user_Id, onboard_Ts.strftime("%Y-%m-%d %H:%M:%S"), "onboarding_complete"))

            core_Prob = 1.0 / (1.0 + np.exp(-(0.10 + 1.1 * latent_Score)))
            if rng.random() < core_Prob:
                core_Count = int(rng.integers(1, 9))
                for _ in range(core_Count):
                    day_Offset = int(rng.integers(0, 13))
                    ev_Ts = signup_Dt + timedelta(days=day_Offset, hours=int(rng.integers(0, 23)))
                    event_Rows.append((user_Id, ev_Ts.strftime("%Y-%m-%d %H:%M:%S"), "core_action"))

                if rng.random() < (0.25 if tier != "starter" else 0.10):
                    invited = True
                    inv_Ts = signup_Dt + timedelta(days=int(rng.integers(1, 10)))
                    event_Rows.append((user_Id, inv_Ts.strftime("%Y-%m-%d %H:%M:%S"), "invite_sent"))

        billing_Prob = 1.0 / (1.0 + np.exp(-(-1.40 + 0.85 * latent_Score + 0.15 * min(core_Count, 6))))
        if rng.random() < billing_Prob:
            viewed_Billing = True
            bill_Ts = signup_Dt + timedelta(days=int(rng.integers(4, 14)))
            event_Rows.append((user_Id, bill_Ts.strftime("%Y-%m-%d %H:%M:%S"), "billing_view"))

        conv_Logit = (
            -1.95
            + 0.95 * latent_Score
            + 0.18 * min(core_Count, 6)
            + (0.45 if invited else 0.0)
            + (0.85 if viewed_Billing else 0.0)
        )
        conv_Prob = 1.0 / (1.0 + np.exp(-conv_Logit))
        is_Paid = int(rng.random() < conv_Prob)

        if is_Paid:
            conv_Dt = signup_Dt + timedelta(days=int(rng.integers(7, 15)))
            sub_Rows.append((user_Id, conv_Dt.strftime("%Y-%m-%d"), 1, TIER_MRR[tier]))
        else:
            sub_Rows.append((user_Id, None, 0, 0.0))

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO users (user_id, signup_date, acquisition_ch, device_type, plan_tier) VALUES (?, ?, ?, ?, ?)",
            users_Rows,
        )
        conn.executemany(
            "INSERT INTO events (user_id, event_ts, event_name) VALUES (?, ?, ?)",
            event_Rows,
        )
        conn.executemany(
            "INSERT INTO subscriptions (user_id, converted_date, is_paid, mrr_usd) VALUES (?, ?, ?, ?)",
            sub_Rows,
        )
        conn.commit()
    finally:
        conn.close()

    df_Subs = pd.DataFrame(sub_Rows, columns=["user_id", "converted_date", "is_paid", "mrr_usd"])
    print(f"Seeded {DB_PATH} with {num_Users} users, {len(event_Rows)} events, paid rate={df_Subs['is_paid'].mean():.2%}")


if __name__ == "__main__":
    build_Dataset()