"""Configuration loader for the training pipeline."""
import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """Configuration handler for the entire training pipeline."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)

    def __getitem__(self, key: str) -> Any:
        return self._config[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)
    
    def __repr__(self) -> str:
        import json
        return json.dumps(self._config, indent=2, default=str)

    @property
    def dict(self) -> Dict[str, Any]:
        return self._config
