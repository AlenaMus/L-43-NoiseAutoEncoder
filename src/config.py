"""Configuration loader for the Progressive UNet project.

Loads and validates config.yaml into a typed namespace.
"""

import os
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Nested configuration object built from a YAML file.

    Allows attribute-style access: cfg.training.batch_size
    """

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:
        return f"Config({vars(self)})"


def load_config(config_path: str | None = None) -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml. If None, searches for
                     config.yaml in the current directory and parent directories.

    Returns:
        Config object with attribute-style access.

    Raises:
        FileNotFoundError: If no config.yaml is found.
    """
    if config_path is None:
        # Search upward from current working directory
        search_dir = Path.cwd()
        for _ in range(5):
            candidate = search_dir / "config.yaml"
            if candidate.exists():
                config_path = str(candidate)
                break
            search_dir = search_dir.parent
        else:
            raise FileNotFoundError(
                "Could not find config.yaml. Please specify the path explicitly."
            )

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    cfg = Config(raw)

    # Resolve relative paths against the config file's directory
    config_dir = Path(config_path).parent

    def resolve(path: str) -> str:
        p = Path(path)
        if not p.is_absolute():
            return str(config_dir / p)
        return path

    cfg.data.data_dir = resolve(cfg.data.data_dir)
    cfg.training.checkpoint_dir = resolve(cfg.training.checkpoint_dir)
    cfg.evaluation.results_dir = resolve(cfg.evaluation.results_dir)
    cfg.ui.predictions_dir = resolve(cfg.ui.predictions_dir)

    # Ensure output directories exist
    for directory in [
        cfg.training.checkpoint_dir,
        cfg.evaluation.results_dir,
        cfg.ui.predictions_dir,
    ]:
        os.makedirs(directory, exist_ok=True)

    return cfg
