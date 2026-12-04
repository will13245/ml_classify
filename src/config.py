"""项目路径与实验常量。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TESTS_ARTIFACTS_DIR = ARTIFACTS_DIR / "tests"

MODEL_PATH = MODELS_DIR / "model.joblib"
META_PATH = MODELS_DIR / "model_meta.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
PRIMARY_METRIC = "f1_macro"
DEFAULT_THRESHOLD = 0.5
