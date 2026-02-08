"""
Model training module with multiple regression models and evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import pickle
import logging
from typing import Dict, Tuple, Any
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error (SMAPE).

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        SMAPE score (0-1 scale)
    """
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    # Avoid division by zero
    denominator = np.where(denominator == 0, 1e-10, denominator)
    return np.mean(numerator / denominator)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluate model performance with multiple metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary of metric scores
    """
    metrics = {
        "smape": smape(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }
    return metrics


class PricePredictor:
    """Wrapper class for price prediction models."""

    def __init__(self, model_type: str = "xgboost", **kwargs):
        """
        Initialize price predictor.

        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'rf', 'gbm')
            **kwargs: Additional arguments for model initialization
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False

        # Initialize model based on type
        if model_type == "xgboost":
            self.model = xgb.XGBRegressor(
                n_estimators=kwargs.get("n_estimators", 500),
                max_depth=kwargs.get("max_depth", 8),
                learning_rate=kwargs.get("learning_rate", 0.05),
                subsample=kwargs.get("subsample", 0.8),
                colsample_bytree=kwargs.get("colsample_bytree", 0.8),
                min_child_weight=kwargs.get("min_child_weight", 3),
                gamma=kwargs.get("gamma", 0.1),
                reg_alpha=kwargs.get("reg_alpha", 0.1),
                reg_lambda=kwargs.get("reg_lambda", 1.0),
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == "lightgbm":
            self.model = lgb.LGBMRegressor(
                n_estimators=kwargs.get("n_estimators", 500),
                max_depth=kwargs.get("max_depth", 8),
                learning_rate=kwargs.get("learning_rate", 0.05),
                subsample=kwargs.get("subsample", 0.8),
                colsample_bytree=kwargs.get("colsample_bytree", 0.8),
                min_child_samples=kwargs.get("min_child_samples", 20),
                reg_alpha=kwargs.get("reg_alpha", 0.1),
                reg_lambda=kwargs.get("reg_lambda", 1.0),
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
        elif model_type == "rf":
            self.model = RandomForestRegressor(
                n_estimators=kwargs.get("n_estimators", 200),
                max_depth=kwargs.get("max_depth", 15),
                min_samples_split=kwargs.get("min_samples_split", 5),
                min_samples_leaf=kwargs.get("min_samples_leaf", 2),
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == "gbm":
            self.model = GradientBoostingRegressor(
                n_estimators=kwargs.get("n_estimators", 300),
                max_depth=kwargs.get("max_depth", 6),
                learning_rate=kwargs.get("learning_rate", 0.05),
                subsample=kwargs.get("subsample", 0.8),
                min_samples_split=kwargs.get("min_samples_split", 5),
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        logger.info(f"Initialized {model_type} model")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ):
        """
        Train the model.

        Args:
            X: Training features
            y: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
        """
        logger.info(f"Training {self.model_type} model...")
        logger.info(
            f"Training set: {X.shape}, Target range: [{y.min():.2f}, {y.max():.2f}]"
        )

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train with early stopping if validation set provided
        if (
            X_val is not None
            and y_val is not None
            and self.model_type in ["xgboost", "lightgbm"]
        ):
            X_val_scaled = self.scaler.transform(X_val)

            if self.model_type == "xgboost":
                self.model.fit(
                    X_scaled, y, eval_set=[(X_val_scaled, y_val)], verbose=False
                )
            elif self.model_type == "lightgbm":
                self.model.fit(
                    X_scaled,
                    y,
                    eval_set=[(X_val_scaled, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                )
        else:
            self.model.fit(X_scaled, y)

        self.is_fitted = True
        logger.info("Training complete")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input features

        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        # Ensure positive predictions
        predictions = np.maximum(predictions, 0.01)

        return predictions

    def save(self, filepath: str):
        """Save model to disk."""
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "is_fitted": self.is_fitted,
        }
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: str):
        """Load model from disk."""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        instance = cls(model_type=model_data["model_type"])
        instance.model = model_data["model"]
        instance.scaler = model_data["scaler"]
        instance.is_fitted = model_data["is_fitted"]

        logger.info(f"Model loaded from {filepath}")
        return instance


class EnsemblePredictor:
    """Ensemble of multiple models for improved predictions."""

    def __init__(self):
        self.models = []
        self.weights = []

    def add_model(self, model: PricePredictor, weight: float = 1.0):
        """Add a model to the ensemble."""
        self.models.append(model)
        self.weights.append(weight)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make ensemble predictions."""
        if not self.models:
            raise ValueError("No models in ensemble")

        # Normalize weights
        weights = np.array(self.weights)
        weights = weights / weights.sum()

        # Get predictions from all models
        predictions = np.zeros(len(X))
        for model, weight in zip(self.models, weights):
            predictions += weight * model.predict(X)

        return predictions

    def save(self, filepath: str):
        """Save ensemble to disk."""
        ensemble_dir = Path(filepath).parent / "ensemble_models"
        ensemble_dir.mkdir(exist_ok=True)

        # Save each model
        model_paths = []
        for i, model in enumerate(self.models):
            model_path = ensemble_dir / f"model_{i}.pkl"
            model.save(str(model_path))
            model_paths.append(str(model_path))

        # Save ensemble config
        config = {"model_paths": model_paths, "weights": self.weights}
        with open(filepath, "wb") as f:
            pickle.dump(config, f)

        logger.info(f"Ensemble saved to {filepath}")


def train_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_type: str = "xgboost",
    **model_kwargs,
) -> Tuple[PricePredictor, Dict[str, float]]:
    """
    Train a model and evaluate on validation set.

    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        model_type: Type of model to train
        **model_kwargs: Additional model parameters

    Returns:
        Tuple of (trained_model, validation_metrics)
    """
    # Initialize and train model
    model = PricePredictor(model_type=model_type, **model_kwargs)
    model.fit(X_train, y_train, X_val, y_val)

    # Evaluate on validation set
    y_pred = model.predict(X_val)
    metrics = evaluate_model(y_val, y_pred)

    logger.info(f"\n{model_type.upper()} Validation Results:")
    logger.info(f"  SMAPE: {metrics['smape']:.4f}")
    logger.info(f"  MAE: {metrics['mae']:.2f}")
    logger.info(f"  RMSE: {metrics['rmse']:.2f}")
    logger.info(f"  R²: {metrics['r2']:.4f}")

    return model, metrics


def train_multiple_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: str = "models",
) -> Dict[str, Any]:
    """
    Train multiple models and compare performance.

    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        output_dir: Directory to save models

    Returns:
        Dictionary with trained models and metrics
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = {}

    # XGBoost
    logger.info("\n" + "=" * 50)
    logger.info("Training XGBoost")
    logger.info("=" * 50)
    xgb_model, xgb_metrics = train_and_evaluate(
        X_train,
        y_train,
        X_val,
        y_val,
        model_type="xgboost",
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
    )
    xgb_model.save(f"{output_dir}/xgboost_model.pkl")
    results["xgboost"] = {"model": xgb_model, "metrics": xgb_metrics}

    # LightGBM
    logger.info("\n" + "=" * 50)
    logger.info("Training LightGBM")
    logger.info("=" * 50)
    lgb_model, lgb_metrics = train_and_evaluate(
        X_train,
        y_train,
        X_val,
        y_val,
        model_type="lightgbm",
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
    )
    lgb_model.save(f"{output_dir}/lightgbm_model.pkl")
    results["lightgbm"] = {"model": lgb_model, "metrics": lgb_metrics}

    # Find best model
    best_model_name = min(results.keys(), key=lambda k: results[k]["metrics"]["smape"])
    best_model = results[best_model_name]["model"]
    best_model.save(f"{output_dir}/best_model.pkl")

    logger.info(f"\n{'='*50}")
    logger.info(f"Best Model: {best_model_name.upper()}")
    logger.info(f"Best SMAPE: {results[best_model_name]['metrics']['smape']:.4f}")
    logger.info(f"{'='*50}\n")

    # Save metrics summary
    metrics_summary = {name: data["metrics"] for name, data in results.items()}
    with open(f"{output_dir}/metrics_summary.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    return results


if __name__ == "__main__":
    # Load preprocessed features
    logger.info("Loading features...")
    X_train = np.load("data/train_features.npy")
    X_val = np.load("data/val_features.npy")

    # Load target values
    train_df = pd.read_csv("data/train_preprocessed.csv")
    val_df = pd.read_csv("data/val_preprocessed.csv")

    y_train = train_df["price"].values
    y_val = val_df["price"].values

    # Train models
    results = train_multiple_models(X_train, y_train, X_val, y_val)

    logger.info("Training complete!")
