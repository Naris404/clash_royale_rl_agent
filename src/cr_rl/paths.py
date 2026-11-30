"""Repository data paths shared by all package modules."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_PROJECT_ROOT = PACKAGE_ROOT.parents[1]
default_root = SOURCE_PROJECT_ROOT if (SOURCE_PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()
PROJECT_ROOT = Path(os.getenv("CR_RL_PROJECT_ROOT", default_root)).resolve()
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENT_RUNS_DIR = PROJECT_ROOT / "experiment_runs"
COACH_VALIDATION_DIR = EXPERIMENT_RUNS_DIR / "coach_validation"  # written by cr-rl-coach-validate
COACH_VALIDATION_RESULTS_FILENAME = "results.json"
EVAL_BAR_DIR = EXPERIMENT_RUNS_DIR / "eval_bar"  # written by cr-rl-eval-bar
EVAL_BAR_RESULTS_FILENAME = "results.json"
HINT_CHECK_DIR = EXPERIMENT_RUNS_DIR / "hint_check"  # written by cr-rl-hint-check
HINT_CHECK_RESULTS_FILENAME = "results.json"
WEB_DIR = PROJECT_ROOT / "web"
WEB_DIST_DIR = WEB_DIR / "dist"
