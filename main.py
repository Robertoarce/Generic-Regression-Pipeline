#!/usr/bin/env python
"""
Simple Regression Pipeline

A streamlined regression pipeline with essential features:
- Configurable via YAML files
- Multiple model support
- Automated preprocessing
- Model evaluation and persistence
- Optional experiment tracking

Usage:
    python main.py [--config CONFIG_NAME]

Examples:
    python main.py                     # Use default configuration
    python main.py --config my_config  # Use custom configuration
"""

import os
import argparse
import logging
import datetime
import traceback
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from config import load_config, load_data
from utils import (
    evaluate_model,
    train_model_with_cv,
    save_model,
    create_model_instance,
    compare_models_results,
    init_experiment_tracker,
    tune_hyperparameters,
    select_features,
    calculate_permutation_importance,
    plot_feature_importance,
    plot_validation_curve,
    plot_partial_dependence
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def build_preprocessor(config: Dict[str, Any]) -> ColumnTransformer:
    """
    Build preprocessing pipeline for features.

    Args:
        config: Configuration dictionary

    Returns:
        ColumnTransformer with preprocessing steps
    """
    transformers = []

    # Numeric features preprocessing
    numeric_features = config["features"]["numeric"]
    if numeric_features:
        numeric_steps = []

        # Handle missing values
        if config["preprocessing"]["handle_missing"]:
            strategy = config["preprocessing"]["impute_strategy"]
            numeric_steps.append(
                ('imputer', SimpleImputer(strategy=strategy))
            )

        # Scaling
        if config["preprocessing"]["scaling"]["enabled"]:
            scaler_name = config["preprocessing"]["scaling"]["method"]
            if scaler_name == "StandardScaler":
                numeric_steps.append(('scaler', StandardScaler()))
            elif scaler_name == "MinMaxScaler":
                numeric_steps.append(('scaler', MinMaxScaler()))

        if numeric_steps:
            from sklearn.pipeline import Pipeline as SubPipeline
            numeric_pipeline = SubPipeline(numeric_steps)
            transformers.append(
                ('numeric', numeric_pipeline, numeric_features))
        else:
            transformers.append(('numeric', 'passthrough', numeric_features))

    # Categorical features preprocessing
    categorical_features = config["features"].get("categorical", [])
    if categorical_features:
        from sklearn.preprocessing import OneHotEncoder
        cat_steps = []

        # Handle missing values
        if config["preprocessing"]["handle_missing"]:
            cat_steps.append(
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing'))
            )

        # One-hot encoding
        cat_steps.append(
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        )

        from sklearn.pipeline import Pipeline as SubPipeline
        cat_pipeline = SubPipeline(cat_steps)
        transformers.append(
            ('categorical', cat_pipeline, categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder='drop'
    )

    return preprocessor


def create_pipeline(config: Dict[str, Any], model_name: str) -> Pipeline:
    """
    Create complete ML pipeline with preprocessing and model.

    Args:
        config: Configuration dictionary
        model_name: Name of the model to use

    Returns:
        Complete scikit-learn pipeline
    """
    logger.info(f"Building pipeline for {model_name}...")

    # Build preprocessor
    preprocessor = build_preprocessor(config)

    # Create model instance
    model = create_model_instance(config, model_name)

    # Combine into pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    logger.info("Pipeline created successfully")
    return pipeline


def split_data(
    df: pd.DataFrame,
    config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split data into train/validation/test sets.

    Args:
        df: Complete dataset
        config: Configuration dictionary

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    logger.info("Splitting data...")

    target = config["target"]
    X = df.drop(columns=[target])
    y = df[target]

    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )

    # Second split: train vs val
    val_ratio = config["data"]["val_size"] / (1 - config["data"]["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        random_state=config["data"]["random_state"]
    )

    logger.info(
        f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_single_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: Dict[str, Any],
    model_name: str,
    tracker=None
) -> Tuple[Pipeline, Dict[str, float]]:
    """
    Train a single model and evaluate it.

    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        config: Configuration dictionary
        model_name: Name of model to train
        tracker: Optional experiment tracker

    Returns:
        Trained pipeline and validation metrics
    """
    logger.info(f"Training {model_name}...")

    # Create pipeline
    pipeline = create_pipeline(config, model_name)

    # Hyperparameter tuning
    if config.get("hyperparameter_tuning", {}).get("enabled", False):
        param_grid = config["model_definitions"][model_name].get(
            "param_grid", {})
        if param_grid:
            pipeline, tuning_results = tune_hyperparameters(
                pipeline, X_train, y_train, param_grid, config
            )
            if tracker and tracker.is_active:
                tracker.log_metrics({
                    "best_cv_score": tuning_results.get("best_score", 0),
                    "best_params": str(tuning_results.get("best_params", {}))
                })
            cv_metrics = {}
        else:
            logger.warning(
                f"No parameter grid found for {model_name}, skipping tuning")
            cv_metrics = {}
    # Train with optional cross-validation (if not already tuned)
    elif config["cross_validation"]["enabled"]:
        pipeline, cv_metrics = train_model_with_cv(
            pipeline, X_train, y_train, config
        )
        logger.info(
            f"CV RMSE: {cv_metrics['cv_rmse_mean']:.4f} ± {cv_metrics['cv_rmse_std']:.4f}")
    else:
        pipeline.fit(X_train, y_train)
        cv_metrics = {}

    # Evaluate on validation set
    val_metrics = evaluate_model(pipeline, X_val, y_val, "validation")

    # Log to tracker
    if tracker and tracker.is_active:
        tracker.log_metrics({**cv_metrics, **val_metrics})
        tracker.log_model_info(model_name, "validation", val_metrics)

    all_metrics = {**cv_metrics, **val_metrics}

    logger.info(
        f"{model_name} - Val RMSE: {val_metrics['validation_rmse']:.4f}")

    return pipeline, all_metrics


def train_multiple_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: Dict[str, Any],
    tracker=None
) -> Tuple[Pipeline, str, Dict[str, float]]:
    """
    Train and compare multiple models.

    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        X_test: Test features
        y_test: Test target
        config: Configuration dictionary
        tracker: Optional experiment tracker

    Returns:
        Best model, model name, and its metrics
    """
    logger.info("Training and comparing multiple models...")

    models = {}
    all_metrics = {}

    for model_name in config["models"]["enabled"]:
        try:
            model, metrics = train_single_model(
                X_train, y_train, X_val, y_val, config, model_name, tracker
            )
            models[model_name] = model
            all_metrics[model_name] = metrics

        except Exception as e:
            logger.error(f"Failed to train {model_name}: {e}")
            continue

    if not models:
        raise ValueError("No models were successfully trained")

    # Select best model based on validation RMSE (lower is better)
    best_model_name = min(
        models.keys(),
        key=lambda name: all_metrics[name].get('validation_rmse', float('inf'))
    )

    best_model = models[best_model_name]
    best_metrics = all_metrics[best_model_name]

    logger.info(f"Best model: {best_model_name}")

    # Evaluate best model on test set
    test_metrics = evaluate_model(best_model, X_test, y_test, "test")
    best_metrics.update(test_metrics)

    # Log comparison
    if tracker and tracker.is_active:
        comparison_df = compare_models_results(all_metrics)
        logger.info(f"\nModel Comparison:\n{comparison_df.to_string()}")
        tracker.log_metrics(test_metrics)

    return best_model, best_model_name, best_metrics


def analyze_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    config: Dict[str, Any]
):
    """
    Perform model analysis and interpretability.

    Args:
        model: Trained model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        model_name: Name of the model
        config: Configuration dictionary
    """
    interp_config = config.get("interpretability", {})

    if not interp_config.get("enabled", False):
        return

    logger.info("Performing model analysis...")

    # Create plots directory
    plot_dir = interp_config.get("plot_dir", "./plots/")
    os.makedirs(plot_dir, exist_ok=True)

    # Permutation feature importance
    if interp_config.get("permutation_importance", False):
        logger.info("Calculating permutation feature importance...")
        importance_df = calculate_permutation_importance(
            model, X_test, y_test, config
        )
        plot_path = os.path.join(
            plot_dir, f"{model_name}_permutation_importance.png")
        plot_feature_importance(
            importance_df,
            top_n=interp_config.get("top_n_features", 10),
            save_path=plot_path
        )

    # Validation curves
    if interp_config.get("validation_curves", False):
        logger.info("Generating validation curves...")
        param_info = config["model_definitions"][model_name].get(
            "param_grid", {})

        # Plot validation curve for first parameter
        if param_info:
            param_name = list(param_info.keys())[0]
            param_range = param_info[param_name]
            if param_range and None not in param_range:
                plot_path = os.path.join(
                    plot_dir, f"{model_name}_validation_curve_{param_name}.png")
                try:
                    plot_validation_curve(
                        create_pipeline(config, model_name),
                        X_train,
                        y_train,
                        param_name,
                        param_range,
                        config,
                        save_path=plot_path
                    )
                except Exception as e:
                    logger.warning(f"Could not create validation curve: {e}")

    # Partial dependence plots
    if interp_config.get("partial_dependence", False):
        logger.info("Generating partial dependence plots...")
        top_n = min(interp_config.get(
            "top_n_features", 5), len(X_train.columns))
        plot_path = os.path.join(
            plot_dir, f"{model_name}_partial_dependence.png")
        try:
            plot_partial_dependence(
                model,
                X_test,
                list(range(top_n)),
                save_path=plot_path
            )
        except Exception as e:
            logger.warning(f"Could not create partial dependence plots: {e}")


def main(config_name: str = None):
    """
    Main training workflow.

    Args:
        config_name: Name of configuration file to use
    """
    try:
        # Load configuration
        config = load_config(config_name)
        logger.info(f"Starting regression pipeline: {config['project_name']}")
        logger.info(f"Target variable: {config['target']}")
        logger.info(f"Models: {config['models']['enabled']}")

        # Initialize experiment tracker
        tracker = init_experiment_tracker(config)
        if tracker:
            tracker.initialize()
            logger.info("Experiment tracking initialized")

        # Load data
        df = load_data(config)
        logger.info(f"Data loaded: {df.shape}")
        logger.info(
            f"Target stats - Mean: {df[config['target']].mean():.4f}, Std: {df[config['target']].std():.4f}")

        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, config)

        # Feature selection (applied to all splits)
        if config.get("feature_selection", {}).get("enabled", False):
            logger.info("Applying feature selection...")
            X_train, selected_features, selector = select_features(
                X_train, y_train, config)
            X_val = X_val[selected_features]
            X_test = X_test[selected_features]
            logger.info(
                f"Selected {len(selected_features)} features: {selected_features}")

        # Train model(s)
        if config["models"]["compare"] and len(config["models"]["enabled"]) > 1:
            # Multiple model comparison
            best_model, best_model_name, metrics = train_multiple_models(
                X_train, y_train, X_val, y_val, X_test, y_test, config, tracker
            )
        else:
            # Single model training
            model_name = config["models"]["enabled"][0]
            model, metrics = train_single_model(
                X_train, y_train, X_val, y_val, config, model_name, tracker
            )

            # Evaluate on test set
            test_metrics = evaluate_model(model, X_test, y_test, "test")
            metrics.update(test_metrics)

            if tracker and tracker.is_active:
                tracker.log_metrics(test_metrics)

            best_model = model
            best_model_name = model_name

        # Analyze model (interpretability, feature importance, etc.)
        analyze_model(
            best_model, X_train, y_train, X_test, y_test, best_model_name, config
        )

        # Save model
        if config["model_persistence"]["enabled"]:
            metadata = {
                "model_name": best_model_name,
                "project_name": config["project_name"],
                "target": config["target"],
                "metrics": metrics,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "features": list(X_train.columns),
                "created_at": datetime.datetime.now().isoformat()
            }
            save_model(best_model, config, metadata, tracker)
            logger.info("Model saved successfully")

        # Final summary
        logger.info("\n" + "="*60)
        logger.info(f"Training completed successfully!")
        logger.info(f"Best model: {best_model_name}")
        logger.info(f"Test RMSE: {metrics.get('test_rmse', 0):.4f}")
        logger.info(f"Test MAE: {metrics.get('test_mae', 0):.4f}")
        logger.info(f"Test R²: {metrics.get('test_r2', 0):.4f}")
        logger.info("="*60 + "\n")

        # Finish tracking
        if tracker:
            tracker.finish(success=True)

    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.error(traceback.format_exc())

        if 'tracker' in locals() and tracker:
            tracker.finish(success=False)

        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple Regression Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Configuration name (without .yaml extension)"
    )
    args = parser.parse_args()

    main(config_name=args.config)
