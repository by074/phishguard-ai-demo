"""Predictor selection. Only the demonstration backend is enabled."""

from app.config import ConfigurationError, ModelConfig
from app.predictor import MockPredictor, Predictor


def load_predictor(config: ModelConfig) -> Predictor:
    if config.backend == "demo":
        return MockPredictor()
    if config.backend not in {"sklearn", "distilbert"}:
        raise ConfigurationError("Unknown prediction backend.")
    if config.model_path is None or config.threshold_path is None:
        raise ConfigurationError("Configure both the model and Validation threshold paths.")
    if config.backend == "sklearn" and not config.model_path.is_file():
        raise ConfigurationError("The configured scikit-learn pipeline file is missing.")
    if config.backend == "distilbert" and not config.model_path.is_dir():
        raise ConfigurationError("The configured DistilBERT checkpoint directory is missing.")
    if not config.threshold_path.is_file():
        raise ConfigurationError("The configured Validation threshold file is missing.")

    # Connect the selected model's adapter here after its preprocessing, classes,
    # score definition and saved Validation threshold have been verified.
    raise ConfigurationError("This backend is reserved for final model integration. Use Demo Mode for now.")
