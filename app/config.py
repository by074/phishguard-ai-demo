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
    backend: str = "demo"
    model_path: Path | None = None
    threshold_path: Path | None = None

    @classmethod
    def from_environment(cls):
        backend = os.environ.get("CSI4900_BACKEND", "demo").strip().lower()
        if backend not in {"demo", "sklearn", "distilbert"}:
            raise ConfigurationError("CSI4900_BACKEND must be demo, sklearn, or distilbert.")
        if backend == "demo":
            return cls()

        def configured_path(name):
            value = os.environ.get(name, "").strip()
            if not value:
                raise ConfigurationError(f"Set {name} for the {backend} backend.")
            return (PROJECT_ROOT / Path(value).expanduser()).resolve()

        return cls(
            backend,
            configured_path("CSI4900_MODEL_PATH"),
            configured_path("CSI4900_THRESHOLD_PATH"),
        )
