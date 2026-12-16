"""Central configuration: paths, seeds and column definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "egypt_houses_price" / "Egypt_Houses_Price.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLES_DIR = ROOT / "data" / "samples"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# The listings were scraped in 2022; delivery years are measured from here.
REFERENCE_YEAR = 2022

# ----- raw schema (what a user / CSV must provide) -----
RAW_COLUMNS = [
    "Type", "Price", "Bedrooms", "Bathrooms", "Area", "Furnished", "Level",
    "Compound", "Payment_Option", "Delivery_Date", "Delivery_Term", "City",
]
TARGET_REG = "Price"          # regression target (EGP)
TARGET_CLF = "Price_Band"     # classification target, derived from Price
BAND_LABELS = ["Economy", "Mid-range", "Luxury"]

# Inputs available at prediction time (when a listing is posted) - Price is never an input.
INPUT_COLUMNS = [c for c in RAW_COLUMNS if c != TARGET_REG]

# ----- after cleaning + feature engineering -----
NUMERIC_BASE = ["Bedrooms", "Bathrooms", "Area", "Level_Num"]
NUMERIC_ENGINEERED = [
    "Years_To_Delivery", "Total_Rooms", "Area_Per_Room", "Bath_Per_Bed", "Log_Area",
]
CATEGORICAL_LOW = [
    "Type", "Furnished", "Payment_Option", "Delivery_Status", "Delivery_Term",
    "Region", "Is_Compound",
]
CATEGORICAL_HIGH = ["City", "Compound"]  # high-cardinality

# Columns used for clustering (no price / price band, i.e. no target labels).
CLUSTER_NUMERIC = ["Log_Area", "Bedrooms", "Bathrooms", "Level_Num", "Years_To_Delivery"]
CLUSTER_CATEGORICAL = ["Type_Group", "Region"]
