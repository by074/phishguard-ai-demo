"""Runtime options for a local inference backend."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_SUBJECT_CHARS = 1_000
MAX_BODY_CHARS = 100_000


class ConfigurationError(ValueError):
    """An application setting is missing or unsupported."""


@dataclass(frozen=True)
class ModelConfig:
    backend: str = "sklearn"
    model_path: Path | None = None
    threshold_path: Path | None = None

    @classmethod
    def from_environment(cls):
        backend = os.environ.get("CSI4900_BACKEND", "sklearn").strip().lower()
        if backend not in {"demo", "sklearn", "distilbert"}:
            raise ConfigurationError("CSI4900_BACKEND must be demo, sklearn, or distilbert.")
        if backend == "demo":
            return cls("demo")

        def configured_path(name, default=None):
            value = os.environ.get(name, default or "").strip()
            if not value:
                raise ConfigurationError(f"Set {name} for the {backend} backend.")
            return (PROJECT_ROOT / Path(value).expanduser()).resolve()

        return cls(
            backend,
            configured_path("CSI4900_MODEL_PATH", "models/final/naive_bayes_v2.joblib" if backend == "sklearn" else None),
            configured_path("CSI4900_THRESHOLD_PATH", "models/final/model_config.json" if backend == "sklearn" else None),
        )

