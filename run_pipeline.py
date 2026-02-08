"""
Complete end-to-end pipeline for training and prediction.
"""

import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import sys

sys.path.append(".")
from src.preprocess import DataPreprocessor, create_train_val_split
from src.feature_engineering import extract_and_save_features
from src.model_train import train_multiple_models
from src.predict import generate_test_predictions

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories."""
    directories = ["data", "data/images", "models", "notebooks"]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    logger.info("Directories created")


def run_preprocessing(train_csv: str, download_images: bool = True):
    """Run preprocessing pipeline."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 1: DATA PREPROCESSING")
    logger.info("=" * 70)

    preprocessor = DataPreprocessor()

    # Preprocess training data
    train_df = preprocessor.preprocess(
        train_csv, is_train=True, download_imgs=download_images, max_workers=10
    )

    # Create train-validation split
    train_df, val_df = create_train_val_split(train_df, val_size=0.15)

    # Save preprocessed data
    train_df.to_csv("data/train_preprocessed.csv", index=False)
    val_df.to_csv("data/val_preprocessed.csv", index=False)

    logger.info(
        f"✓ Preprocessing complete: {len(train_df)} train, {len(val_df)} val samples"
    )
    return train_df, val_df


def run_feature_extraction(
    train_df: pd.DataFrame, val_df: pd.DataFrame, batch_size: int = 32
):
    """Run feature extraction pipeline."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: FEATURE EXTRACTION")
    logger.info("=" * 70)

    # Extract training features
    logger.info("Extracting training features...")
    train_features = extract_and_save_features(
        train_df, "data/train_features.npy", batch_size=batch_size
    )

    # Extract validation features
    logger.info("Extracting validation features...")
    val_features = extract_and_save_features(
        val_df, "data/val_features.npy", batch_size=batch_size
    )

    logger.info(f"✓ Feature extraction complete")
    logger.info(f"  Train features: {train_features.shape}")
    logger.info(f"  Val features: {val_features.shape}")

    return train_features, val_features


def run_model_training(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Run model training pipeline."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: MODEL TRAINING")
    logger.info("=" * 70)

    # Load features
    X_train = np.load("data/train_features.npy")
    X_val = np.load("data/val_features.npy")

    # Load targets
    y_train = train_df["price"].values
    y_val = val_df["price"].values

    # Train models
    results = train_multiple_models(X_train, y_train, X_val, y_val, output_dir="models")

    logger.info("✓ Model training complete")
    return results


def run_test_prediction(
    test_csv: str, download_images: bool = True, batch_size: int = 32
):
    """Run test prediction pipeline."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: TEST PREDICTION")
    logger.info("=" * 70)

    predictions_df = generate_test_predictions(
        test_csv=test_csv,
        model_path="models/best_model.pkl",
        output_path="test_out.csv",
        download_images=download_images,
        batch_size=batch_size,
    )

    logger.info("✓ Test predictions generated")
    return predictions_df


def main(args):
    """Run complete pipeline."""
    logger.info("\n" + "=" * 70)
    logger.info("SMART PRODUCT PRICING - ML PIPELINE")
    logger.info("=" * 70)

    # Setup
    setup_directories()

    # Step 1: Preprocessing
    if args.skip_preprocessing:
        logger.info("Skipping preprocessing (loading existing data)...")
        train_df = pd.read_csv("data/train_preprocessed.csv")
        val_df = pd.read_csv("data/val_preprocessed.csv")
    else:
        train_df, val_df = run_preprocessing(args.train_csv, args.download_images)

    # Step 2: Feature Extraction
    if args.skip_features:
        logger.info("Skipping feature extraction (loading existing features)...")
    else:
        run_feature_extraction(train_df, val_df, args.batch_size)

    # Step 3: Model Training
    if args.skip_training:
        logger.info("Skipping model training (using existing model)...")
    else:
        run_model_training(train_df, val_df)

    # Step 4: Test Prediction
    if args.test_csv and not args.skip_prediction:
        run_test_prediction(args.test_csv, args.download_images, args.batch_size)

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 70)
    logger.info("\nGenerated Files:")
    logger.info("  ✓ data/train_preprocessed.csv")
    logger.info("  ✓ data/val_preprocessed.csv")
    logger.info("  ✓ data/train_features.npy")
    logger.info("  ✓ data/val_features.npy")
    logger.info("  ✓ models/best_model.pkl")
    logger.info("  ✓ models/xgboost_model.pkl")
    logger.info("  ✓ models/lightgbm_model.pkl")
    logger.info("  ✓ models/metrics_summary.json")
    if args.test_csv and not args.skip_prediction:
        logger.info("  ✓ test_out.csv")
    logger.info("\nNext Steps:")
    logger.info("  1. Review metrics in models/metrics_summary.json")
    logger.info("  2. Explore data in notebooks/exploration.ipynb")
    logger.info("  3. Submit test_out.csv to competition")
    logger.info("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run complete ML pipeline for Smart Product Pricing Challenge"
    )

    # Input files
    parser.add_argument(
        "--train-csv", default="data/train.csv", help="Path to training CSV file"
    )
    parser.add_argument(
        "--test-csv", default="data/test.csv", help="Path to test CSV file"
    )

    # Processing options
    parser.add_argument(
        "--no-download",
        dest="download_images",
        action="store_false",
        help="Skip image downloading (use existing images)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for feature extraction"
    )

    # Skip options
    parser.add_argument(
        "--skip-preprocessing", action="store_true", help="Skip preprocessing step"
    )
    parser.add_argument(
        "--skip-features", action="store_true", help="Skip feature extraction step"
    )
    parser.add_argument(
        "--skip-training", action="store_true", help="Skip model training step"
    )
    parser.add_argument(
        "--skip-prediction", action="store_true", help="Skip test prediction step"
    )

    args = parser.parse_args()

    try:
        main(args)
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        sys.exit(1)
