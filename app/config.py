from pathlib import Path

# ==================================================
# BASE DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ==================================================
# DIRECTORIES
# ==================================================

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# ==================================================
# MODEL FILES
# ==================================================

MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# ==================================================
# API INFORMATION
# ==================================================

API_TITLE = "Package Delivery Delay Prediction API"

API_VERSION = "1.0.0"

API_DESCRIPTION = (
    "REST API untuk prediksi keterlambatan "
    "pengiriman paket menggunakan Machine Learning."
)
# check file availability
def model_exists() -> bool:
    """
    Memeriksa apakah file model.joblib tersedia.
    """
    return MODEL_PATH.exists()


def metadata_exists() -> bool:
    """
    Memeriksa apakah file metadata.json tersedia.
    """
    return METADATA_PATH.exists()

CLASS_LABELS = {
    0: "Terlambat",
    1: "Tepat Waktu",
}