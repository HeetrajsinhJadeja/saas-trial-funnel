from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SQL_DIR = BASE_DIR / "sql"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DB_PATH = DATA_DIR / "saas_funnel.db"

TRIAL_DAYS = 14
FEATURE_CUTOFF_DAYS = 7
TRAIN_SPLIT_RATIO = 0.80
RANDOM_SEED = 42