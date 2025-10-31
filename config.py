#!/usr/bin/env python
"""
Configuration Loading Module

Simple YAML-based configuration loader for the regression pipeline.
"""

import os
import logging
from typing import Dict, Any, Optional

import yaml
import pandas as pd

logger = logging.getLogger(__name__)


def load_config(config_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_name: Name of config file (without .yaml extension).
                    If None, loads 'default_config.yaml'

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is invalid
    """
    # Determine config file path
    if config_name is None:
        config_file = "default_config.yaml"
    else:
        config_file = f"{config_name}.yaml"

    # Look in configs/ directory first, then current directory
    config_paths = [
        os.path.join("configs", config_file),
        config_file
    ]

    config_path = None
    for path in config_paths:
        if os.path.exists(path):
            config_path = path
            break

    if config_path is None:
        raise FileNotFoundError(
            f"Configuration file not found: {config_file}. "
            f"Searched in: {config_paths}"
        )

    # Load YAML
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        logger.info(f"Configuration loaded from {config_path}")

        # Validate required fields
        required_fields = ["project_name",
                           "target", "data", "models", "features"]
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required field in config: {field}")

        return config

    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing YAML file {config_path}: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading configuration: {e}")


def load_data(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load dataset from configured source.

    Args:
        config: Configuration dictionary

    Returns:
        Loaded DataFrame

    Raises:
        FileNotFoundError: If data file doesn't exist
        ValueError: If data format is unsupported
    """
    source_path = config["data"]["source_path"]

    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Data file not found: {source_path}")

    # Determine file type and load
    if source_path.endswith('.csv'):
        df = pd.read_csv(source_path)
    elif source_path.endswith('.parquet'):
        df = pd.read_parquet(source_path)
    elif source_path.endswith('.json'):
        df = pd.read_json(source_path)
    elif source_path.endswith('.xlsx') or source_path.endswith('.xls'):
        df = pd.read_excel(source_path)
    else:
        # Default to CSV
        try:
            df = pd.read_csv(source_path)
        except Exception as e:
            raise ValueError(
                f"Unsupported file format or error reading {source_path}: {e}")

    logger.info(f"Data loaded from {source_path}: {df.shape}")

    # Validate target column exists
    target = config["target"]
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found in data. "
            f"Available columns: {list(df.columns)}"
        )

    # Validate feature columns exist
    all_features = (
        config["features"]["numeric"] +
        config["features"].get("categorical", [])
    )
    missing_features = set(all_features) - set(df.columns)
    if missing_features:
        raise ValueError(
            f"Features not found in data: {missing_features}. "
            f"Available columns: {list(df.columns)}"
        )

    return df


def list_available_configs() -> list:
    """
    List all available configuration files.

    Returns:
        List of configuration names (without .yaml extension)
    """
    configs = []

    # Check configs/ directory
    if os.path.exists("configs"):
        for file in os.listdir("configs"):
            if file.endswith(".yaml"):
                configs.append(file.replace(".yaml", ""))

    # Check current directory
    for file in os.listdir("."):
        if file.endswith("_config.yaml"):
            configs.append(file.replace(".yaml", ""))

    return sorted(set(configs))


if __name__ == "__main__":
    print("Configuration Module")
    print(f"\nAvailable configurations: {list_available_configs()}")

    try:
        config = load_config()
        print(f"\nDefault config loaded successfully")
        print(f"Project: {config.get('project_name', 'N/A')}")
        print(f"Target: {config.get('target', 'N/A')}")
        print(f"Models: {config.get('models', {}).get('enabled', [])}")
    except Exception as e:
        print(f"\nCould not load default config: {e}")
