"""End-to-end training, model selection, calibration and evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_processing.preprocessing import (
    build_preprocessing_pipeline,
    split_features_target,
)
from evaluation.explain import shap_summary_dict
from evaluation.metrics import brier_skill_score, compare_models, evaluate_model
from modeling.calibration import calibrate_probabilities, fit_calibrator
from modeling.models import (
    LGBMClassifier,
    XGBClassifier,
    build_lightgbm_model,
    build_logistic_model,
    build_xgboost_model,
)
from modeling.tuning import tune_lightgbm, tune_xgboost
from training.artifacts import save_artifacts
from training.data import load_data, make_splits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Options for one model training run."""

    data_path: str | Path
    model_dir: str | Path
    val_size: float = 0.15
    test_size: float = 0.15
    model: str = "all"
    tune: bool = False
    tune_trials: int = 50
    calibration_method: str = "isotonic"
    random_state: int = 42


def _tune_models(
    config: TrainingConfig,
    X_train,
    y_train,
    X_val,
    y_val,
    scale_pos_weight: float,
) -> tuple[dict | None, dict | None]:
    """Tune the requested tree models and return their best parameters."""
    xgb_params = None
    lgb_params = None

    if not config.tune:
        return xgb_params, lgb_params

    if config.model in ("xgboost", "all"):
        logger.info("Tuning XGBoost with Optuna (%d trials)...", config.tune_trials)
        xgb_params = tune_xgboost(
            X_train,
            y_train,
            X_val,
            y_val,
            n_trials=config.tune_trials,
            random_state=config.random_state,
            scale_pos_weight=scale_pos_weight,
        )

    if config.model in ("lightgbm", "all"):
        logger.info("Tuning LightGBM with Optuna (%d trials)...", config.tune_trials)
        lgb_params = tune_lightgbm(
            X_train,
            y_train,
            X_val,
            y_val,
            n_trials=config.tune_trials,
            random_state=config.random_state,
        )

    return xgb_params, lgb_params


def _fit_models(
    config: TrainingConfig,
    X_train,
    y_train,
    X_val,
    y_val,
    scale_pos_weight: float,
    xgb_params: dict | None,
    lgb_params: dict | None,
) -> list[tuple[str, Any]]:
    """Fit each requested candidate model."""
    candidates: list[tuple[str, Any]] = []

    if config.model in ("logistic", "all"):
        logger.info("Training Logistic Regression...")
        model = build_logistic_model()
        model.fit(X_train, y_train)
        candidates.append(("logistic", model))

    if config.model in ("xgboost", "all"):
        logger.info("Training XGBoost%s...", " (tuned)" if xgb_params else "")
        model = (
            XGBClassifier(**xgb_params)
            if xgb_params
            else build_xgboost_model(scale_pos_weight=scale_pos_weight)
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        candidates.append(("xgboost", model))

    if config.model in ("lightgbm", "all"):
        logger.info("Training LightGBM%s...", " (tuned)" if lgb_params else "")
        model = LGBMClassifier(**lgb_params) if lgb_params else build_lightgbm_model()
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        candidates.append(("lightgbm", model))

    return candidates


def train_and_evaluate(config: TrainingConfig) -> dict:
    """Run the complete training workflow and save the selected model artifacts."""
    data = load_data(config.data_path)
    train_data, val_data, test_data = make_splits(
        data,
        val_size=config.val_size,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    X_train_raw, y_train = split_features_target(train_data)
    X_val_raw, y_val = split_features_target(val_data)
    X_test_raw, y_test = split_features_target(test_data)

    logger.info("Fitting preprocessing pipeline on training data...")
    preprocessor = build_preprocessing_pipeline()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

    y_train_array = y_train.to_numpy()
    y_val_array = y_val.to_numpy()
    y_test_array = y_test.to_numpy()

    positive_count = int(y_train_array.sum())
    negative_count = len(y_train_array) - positive_count
    scale_pos_weight = negative_count / max(positive_count, 1)
    logger.info(
        "Class distribution — train: %d pos, %d neg (scale_pos_weight=%.2f)",
        positive_count,
        negative_count,
        scale_pos_weight,
    )

    xgb_params, lgb_params = _tune_models(
        config,
        X_train,
        y_train_array,
        X_val,
        y_val_array,
        scale_pos_weight,
    )
    candidates = _fit_models(
        config,
        X_train,
        y_train_array,
        X_val,
        y_val_array,
        scale_pos_weight,
        xgb_params,
        lgb_params,
    )

    logger.info("Evaluating models on validation set...")
    validation_results = []
    for name, model in candidates:
        probabilities = model.predict_proba(X_val)[:, 1]
        result = evaluate_model(
            y_val_array,
            probabilities,
            model_name=name,
            split="validation",
        )
        logger.info(result.summary())
        validation_results.append((name, model, probabilities, result))

    comparison = compare_models([entry[3] for entry in validation_results])
    logger.info("Validation comparison:\n%s", comparison.to_string(index=False))

    best_name, best_model, best_val_probs, best_val_result = max(
        validation_results,
        key=lambda entry: entry[3].roc_auc,
    )
    logger.info("Best model: %s (ROC-AUC=%.4f)", best_name, best_val_result.roc_auc)

    logger.info(
        "Calibrating '%s' with method='%s'...",
        best_name,
        config.calibration_method,
    )
    calibrator = fit_calibrator(
        best_val_probs,
        y_val_array,
        method=config.calibration_method,
    )

    logger.info("Evaluating on held-out test set...")
    test_raw_probs = best_model.predict_proba(X_test)[:, 1]
    test_calibrated_probs = calibrate_probabilities(calibrator, test_raw_probs)

    test_result_raw = evaluate_model(
        y_test_array,
        test_raw_probs,
        model_name=f"{best_name}_raw",
        split="test",
    )
    test_result_calibrated = evaluate_model(
        y_test_array,
        test_calibrated_probs,
        model_name=f"{best_name}_calibrated",
        split="test",
    )
    logger.info(test_result_raw.summary())
    logger.info(test_result_calibrated.summary())

    bss = brier_skill_score(y_test_array, test_calibrated_probs)
    logger.info("Brier Skill Score (calibrated, test): %.4f", bss)

    shap_top: list[dict] = []
    if best_name in ("xgboost", "lightgbm"):
        logger.info("Computing SHAP feature importance on test set...")
        shap_top = shap_summary_dict(best_model, X_test, top_n=10)
        for index, entry in enumerate(shap_top, 1):
            logger.info(
                "  #%d  %-45s  mean|SHAP|=%.4f",
                index,
                entry["feature"],
                entry["mean_abs_shap"],
            )

    metrics = {
        "best_model": best_name,
        "tuning_enabled": config.tune,
        "tune_trials": config.tune_trials if config.tune else 0,
        "calibration_method": config.calibration_method,
        "validation": best_val_result.to_dict(),
        "test_raw": test_result_raw.to_dict(),
        "test_calibrated": test_result_calibrated.to_dict(),
        "brier_skill_score_test": round(bss, 6),
        "shap_top_features": shap_top,
        "all_validation_results": [entry[3].to_dict() for entry in validation_results],
        "xgb_best_params": xgb_params,
        "lgb_best_params": lgb_params,
    }

    logger.info("Saving artifacts to: %s", config.model_dir)
    save_artifacts(
        config.model_dir,
        best_model,
        preprocessor,
        calibrator,
        metrics,
    )
    logger.info("Training complete.")
    return metrics
