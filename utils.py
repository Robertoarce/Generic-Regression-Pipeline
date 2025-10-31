#!/usr/bin/env python
"""
Utility Functions for Regression Pipeline

Includes functions for:
- Model evaluation and metrics
- Model training with cross-validation
- Model persistence
- Experiment tracking
"""

import os
import pickle
import logging
import datetime
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_validate,
    KFold,
    RandomizedSearchCV,
    GridSearchCV,
    validation_curve
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_regression,
    RFE
)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

logger = logging.getLogger(__name__)


# ============== METRICS AND EVALUATION ==============

def calculate_regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.

    Args:
        y_true: True target values
        y_pred: Predicted target values
        prefix: Prefix for metric names (e.g., "train_", "test_")

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Core regression metrics
    metrics[f"{prefix}rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
    metrics[f"{prefix}mae"] = mean_absolute_error(y_true, y_pred)
    metrics[f"{prefix}r2"] = r2_score(y_true, y_pred)

    # Mean Squared Error
    metrics[f"{prefix}mse"] = mean_squared_error(y_true, y_pred)

    # MAPE (handle division by zero)
    try:
        if (y_true != 0).all():
            metrics[f"{prefix}mape"] = mean_absolute_percentage_error(
                y_true, y_pred) * 100
    except:
        pass

    # Additional metrics
    residuals = y_true - y_pred
    metrics[f"{prefix}mean_residual"] = residuals.mean()
    metrics[f"{prefix}std_residual"] = residuals.std()

    return metrics


def evaluate_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "test"
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: Trained model pipeline
        X: Features
        y: True target values
        dataset_name: Name of dataset (for metric prefixes)

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"Evaluating model on {dataset_name} set...")

    # Make predictions
    y_pred = model.predict(X)

    # Calculate metrics
    metrics = calculate_regression_metrics(
        y_true=y, y_pred=y_pred, prefix=f"{dataset_name}_")

    # Log summary
    logger.info(f"{dataset_name.capitalize()} - RMSE: {metrics[f'{dataset_name}_rmse']:.4f}, "
                f"MAE: {metrics[f'{dataset_name}_mae']:.4f}, "
                f"R²: {metrics[f'{dataset_name}_r2']:.4f}")

    return metrics


# ============== MODEL TRAINING ==============

def train_model_with_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    config: Dict[str, Any]
) -> Tuple[Pipeline, Dict[str, float]]:
    """
    Train model with cross-validation.

    Args:
        pipeline: Model pipeline to train
        X: Training features
        y: Training target
        config: Configuration dictionary

    Returns:
        Fitted pipeline and CV metrics
    """
    cv_config = config["cross_validation"]

    # Create cross-validation splitter
    cv = KFold(
        n_splits=cv_config["n_folds"],
        shuffle=True,
        random_state=config["data"]["random_state"]
    )

    # Define scoring metrics
    scoring = {
        'neg_rmse': 'neg_root_mean_squared_error',
        'neg_mae': 'neg_mean_absolute_error',
        'r2': 'r2'
    }

    logger.info(f"Performing {cv_config['n_folds']}-fold cross-validation...")

    # Perform cross-validation
    cv_results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )

    # Calculate mean and std for each metric
    cv_metrics = {
        'cv_rmse_mean': -cv_results['test_neg_rmse'].mean(),
        'cv_rmse_std': cv_results['test_neg_rmse'].std(),
        'cv_mae_mean': -cv_results['test_neg_mae'].mean(),
        'cv_mae_std': cv_results['test_neg_mae'].std(),
        'cv_r2_mean': cv_results['test_r2'].mean(),
        'cv_r2_std': cv_results['test_r2'].std(),
    }

    # Train on full training set
    pipeline.fit(X, y)

    return pipeline, cv_metrics


def create_model_instance(config: Dict[str, Any], model_name: str):
    """
    Create model instance from configuration.

    Args:
        config: Configuration dictionary
        model_name: Name of model to create

    Returns:
        Model instance

    Raises:
        ValueError: If model name is not found or cannot be imported
    """
    model_defs = config["model_definitions"]

    if model_name not in model_defs:
        raise ValueError(
            f"Model '{model_name}' not found in configuration. "
            f"Available models: {list(model_defs.keys())}"
        )

    model_def = model_defs[model_name]

    # Import model class
    try:
        import importlib
        module = importlib.import_module(model_def["module"])
        model_class = getattr(module, model_def["class_name"])
    except (ImportError, AttributeError) as e:
        raise ValueError(
            f"Could not import {model_def['class_name']} from {model_def['module']}: {e}")

    # Get initialization parameters
    init_params = model_def.get("init_params", {}).copy()

    # Add random_state if model supports it
    if "random_state" in model_class().get_params():
        init_params["random_state"] = config["data"]["random_state"]

    # Create instance
    model = model_class(**init_params)

    logger.info(f"Created {model_name} instance")

    return model


# ============== MODEL PERSISTENCE ==============

def save_model(
    model: Pipeline,
    config: Dict[str, Any],
    metadata: Dict[str, Any],
    tracker=None
) -> str:
    """
    Save model to disk.

    Args:
        model: Trained model pipeline
        config: Configuration dictionary
        metadata: Model metadata
        tracker: Optional experiment tracker

    Returns:
        Path to saved model file
    """
    save_dir = config["model_persistence"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # Generate filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"model_{timestamp}.pkl"
    model_path = os.path.join(save_dir, model_filename)

    # Save model
    try:
        import cloudpickle
        with open(model_path, "wb") as f:
            cloudpickle.dump(model, f)
    except ImportError:
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    logger.info(f"Model saved to {model_path}")

    # Save metadata
    metadata_path = model_path.replace(".pkl", "_metadata.json")
    import json
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Metadata saved to {metadata_path}")

    # Log to tracker
    if tracker and tracker.is_active:
        try:
            tracker.log_artifact(model_path, "model")
        except Exception as e:
            logger.warning(f"Could not log model to tracker: {e}")

    return model_path


def load_model(model_path: str) -> Pipeline:
    """
    Load model from disk.

    Args:
        model_path: Path to model file

    Returns:
        Loaded model pipeline
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        import cloudpickle
        with open(model_path, "rb") as f:
            model = cloudpickle.load(f)
    except ImportError:
        with open(model_path, "rb") as f:
            model = pickle.load(f)

    logger.info(f"Model loaded from {model_path}")

    return model


# ============== MODEL COMPARISON ==============

def compare_models_results(models_metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Compare performance of multiple models.

    Args:
        models_metrics: Dictionary mapping model names to their metrics

    Returns:
        DataFrame with comparison results
    """
    comparison_data = []

    for model_name, metrics in models_metrics.items():
        row = {"model": model_name}

        # Add key metrics
        for metric in ["validation_rmse", "validation_mae", "validation_r2",
                       "cv_rmse_mean", "cv_r2_mean"]:
            row[metric] = metrics.get(metric, None)

        comparison_data.append(row)

    df = pd.DataFrame(comparison_data)

    # Sort by validation RMSE (lower is better)
    if "validation_rmse" in df.columns:
        df = df.sort_values("validation_rmse", ascending=True)

    return df


# ============== HYPERPARAMETER TUNING ==============

def tune_hyperparameters(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Dict[str, Any],
    config: Dict[str, Any]
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Perform hyperparameter tuning.

    Args:
        pipeline: Model pipeline to tune
        X_train: Training features
        y_train: Training target
        param_grid: Parameter grid for search
        config: Configuration dictionary

    Returns:
        Best pipeline and tuning results
    """
    tuning_config = config.get("hyperparameter_tuning", {})

    if not tuning_config.get("enabled", False):
        return pipeline, {}

    logger.info("Starting hyperparameter tuning...")

    # Create CV splitter
    cv = KFold(
        n_splits=tuning_config.get("cv_folds", 5),
        shuffle=True,
        random_state=config["data"]["random_state"]
    )

    # Choose search method
    method = tuning_config.get("method", "RandomizedSearchCV")
    scoring = tuning_config.get("scoring", "neg_root_mean_squared_error")

    if method == "GridSearchCV":
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
    else:  # RandomizedSearchCV
        n_iter = tuning_config.get("n_iter", 20)
        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            random_state=config["data"]["random_state"],
            verbose=1
        )

    # Perform search
    search.fit(X_train, y_train)

    results = {
        "best_params": search.best_params_,
        "best_score": -search.best_score_,  # Convert back to positive RMSE
        "cv_results": search.cv_results_
    }

    logger.info(f"Best parameters: {search.best_params_}")
    logger.info(f"Best CV score (RMSE): {-search.best_score_:.4f}")

    return search.best_estimator_, results


# ============== FEATURE SELECTION ==============

def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    config: Dict[str, Any]
) -> Tuple[pd.DataFrame, list, Any]:
    """
    Perform feature selection.

    Args:
        X: Features
        y: Target
        config: Configuration dictionary

    Returns:
        Transformed features, selected feature names, selector object
    """
    fs_config = config.get("feature_selection", {})

    if not fs_config.get("enabled", False):
        return X, list(X.columns), None

    method = fs_config.get("method", "SelectKBest")
    k = fs_config.get("k", 10)

    logger.info(f"Performing feature selection with {method}...")

    if method == "SelectKBest":
        score_func_name = fs_config.get("score_func", "f_regression")
        score_func = f_regression if score_func_name == "f_regression" else mutual_info_regression

        selector = SelectKBest(score_func=score_func, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)

        # Get selected feature names
        mask = selector.get_support()
        selected_features = X.columns[mask].tolist()

        # Get feature scores
        scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_
        }).sort_values('score', ascending=False)

        logger.info(f"Selected {len(selected_features)} features")
        logger.info(f"Top 5 features: {scores.head()['feature'].tolist()}")

        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features, selector

    elif method == "RFE":
        from sklearn.ensemble import RandomForestRegressor
        estimator = RandomForestRegressor(
            n_estimators=50, random_state=config["data"]["random_state"])
        selector = RFE(estimator, n_features_to_select=k)
        X_selected = selector.fit_transform(X, y)

        mask = selector.get_support()
        selected_features = X.columns[mask].tolist()

        logger.info(
            f"RFE selected {len(selected_features)} features: {selected_features}")

        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features, selector

    else:
        logger.warning(f"Unknown feature selection method: {method}")
        return X, list(X.columns), None


# ============== FEATURE IMPORTANCE ==============

def calculate_permutation_importance(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    config: Dict[str, Any],
    n_repeats: int = 10
) -> pd.DataFrame:
    """
    Calculate permutation feature importance.

    Args:
        model: Trained model
        X: Features
        y: Target
        config: Configuration dictionary
        n_repeats: Number of times to permute each feature

    Returns:
        DataFrame with feature importance scores
    """
    logger.info("Calculating permutation feature importance...")

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=config["data"]["random_state"],
        n_jobs=-1,
        scoring='neg_root_mean_squared_error'
    )

    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance_mean': result.importances_mean,
        'importance_std': result.importances_std
    }).sort_values('importance_mean', ascending=False)

    logger.info(f"Top 5 important features:\n{importance_df.head()}")

    return importance_df


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    save_path: Optional[str] = None
):
    """
    Plot feature importance.

    Args:
        importance_df: DataFrame with feature importance
        top_n: Number of top features to plot
        save_path: Path to save the plot (optional)
    """
    try:
        import matplotlib.pyplot as plt

        top_features = importance_df.head(top_n)

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_features)), top_features['importance_mean'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importances')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"Feature importance plot saved to {save_path}")
        else:
            plt.show()

        plt.close()

    except ImportError:
        logger.warning("matplotlib not available, skipping plot")


# ============== VALIDATION CURVES ==============

def plot_validation_curve(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    param_name: str,
    param_range: list,
    config: Dict[str, Any],
    save_path: Optional[str] = None
):
    """
    Plot validation curve for a hyperparameter.

    Args:
        pipeline: Model pipeline
        X: Features
        y: Target
        param_name: Name of parameter to vary
        param_range: Range of parameter values
        config: Configuration dictionary
        save_path: Path to save plot (optional)
    """
    try:
        import matplotlib.pyplot as plt

        logger.info(f"Computing validation curve for {param_name}...")

        train_scores, val_scores = validation_curve(
            pipeline,
            X,
            y,
            param_name=param_name,
            param_range=param_range,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )

        # Convert to positive RMSE
        train_scores_mean = -np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        val_scores_mean = -np.mean(val_scores, axis=1)
        val_scores_std = np.std(val_scores, axis=1)

        plt.figure(figsize=(10, 6))
        plt.plot(param_range, train_scores_mean,
                 label='Training score', color='blue', marker='o')
        plt.fill_between(param_range,
                         train_scores_mean - train_scores_std,
                         train_scores_mean + train_scores_std,
                         alpha=0.2, color='blue')

        plt.plot(param_range, val_scores_mean,
                 label='Validation score', color='red', marker='o')
        plt.fill_between(param_range,
                         val_scores_mean - val_scores_std,
                         val_scores_mean + val_scores_std,
                         alpha=0.2, color='red')

        plt.xlabel(param_name)
        plt.ylabel('RMSE')
        plt.title(f'Validation Curve for {param_name}')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"Validation curve saved to {save_path}")
        else:
            plt.show()

        plt.close()

    except ImportError:
        logger.warning(
            "matplotlib not available, skipping validation curve plot")


# ============== PARTIAL DEPENDENCE PLOTS ==============

def plot_partial_dependence(
    model: Pipeline,
    X: pd.DataFrame,
    features: list,
    save_path: Optional[str] = None
):
    """
    Plot partial dependence plots.

    Args:
        model: Trained model
        X: Features
        features: List of feature indices or names to plot
        save_path: Path to save plot (optional)
    """
    try:
        import matplotlib.pyplot as plt

        logger.info("Computing partial dependence plots...")

        # Convert feature names to indices if needed
        if isinstance(features[0], str):
            feature_indices = [list(X.columns).index(f)
                               for f in features if f in X.columns]
        else:
            feature_indices = features

        fig, ax = plt.subplots(figsize=(12, 8))

        display = PartialDependenceDisplay.from_estimator(
            model,
            X,
            feature_indices,
            ax=ax,
            n_jobs=-1
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"Partial dependence plot saved to {save_path}")
        else:
            plt.show()

        plt.close()

    except ImportError:
        logger.warning(
            "matplotlib not available, skipping partial dependence plots")
    except Exception as e:
        logger.warning(f"Could not create partial dependence plots: {e}")


# ============== EXPERIMENT TRACKING ==============

def init_experiment_tracker(config: Dict[str, Any]):
    """
    Initialize experiment tracking if enabled.

    Args:
        config: Configuration dictionary

    Returns:
        Experiment tracker object or None
    """
    if not config.get("experiment_tracking", {}).get("enabled", False):
        return None

    platform = config["experiment_tracking"].get("platform", "wandb")

    if platform == "wandb":
        try:
            tracker = WandBTracker(config)
            return tracker
        except ImportError:
            logger.warning("wandb not installed, experiment tracking disabled")
            return None
    else:
        logger.warning(f"Unknown tracking platform: {platform}")
        return None


class WandBTracker:
    """Simple Weights & Biases experiment tracker."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize W&B tracker.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.is_active = False
        self.run = None

        try:
            import wandb
            self.wandb = wandb
        except ImportError:
            raise ImportError(
                "wandb package required for experiment tracking. Install with: pip install wandb")

    def initialize(self):
        """Initialize W&B run."""
        try:
            tracking_config = self.config["experiment_tracking"]

            self.run = self.wandb.init(
                project=tracking_config.get("project", "regression-pipeline"),
                entity=tracking_config.get("entity"),
                name=tracking_config.get("run_name"),
                tags=tracking_config.get("tags", []),
                config=self.config
            )

            self.is_active = True
            logger.info("W&B tracking initialized")

        except Exception as e:
            logger.warning(f"Could not initialize W&B: {e}")
            self.is_active = False

    def log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics to W&B."""
        if self.is_active:
            try:
                self.wandb.log(metrics)
            except Exception as e:
                logger.warning(f"Could not log metrics: {e}")

    def log_model_info(self, model_name: str, dataset: str, metrics: Dict[str, float]):
        """Log model performance info."""
        if self.is_active:
            try:
                self.wandb.log({
                    f"{model_name}_{dataset}_rmse": metrics.get(f"{dataset}_rmse"),
                    f"{model_name}_{dataset}_mae": metrics.get(f"{dataset}_mae"),
                    f"{model_name}_{dataset}_r2": metrics.get(f"{dataset}_r2"),
                })
            except Exception as e:
                logger.warning(f"Could not log model info: {e}")

    def log_artifact(self, artifact_path: str, artifact_type: str = "model"):
        """Log artifact to W&B."""
        if self.is_active:
            try:
                artifact = self.wandb.Artifact(
                    name=os.path.basename(artifact_path),
                    type=artifact_type
                )
                artifact.add_file(artifact_path)
                self.run.log_artifact(artifact)
            except Exception as e:
                logger.warning(f"Could not log artifact: {e}")

    def finish(self, success: bool = True):
        """Finish W&B run."""
        if self.is_active:
            try:
                if success:
                    self.wandb.finish(exit_code=0)
                else:
                    self.wandb.finish(exit_code=1)
            except Exception as e:
                logger.warning(f"Could not finish W&B run: {e}")


if __name__ == "__main__":
    print("Utility Functions Module")

    # Test metrics calculation
    np.random.seed(42)
    y_true = pd.Series(np.random.randn(100) * 10 + 50)
    y_pred = y_true + np.random.randn(100) * 2

    metrics = calculate_regression_metrics(y_true, y_pred, "test_")
    print("\nSample regression metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    print("\nUtilities module loaded successfully")
