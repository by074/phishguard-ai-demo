"""Load the selected, integrity-checked local model."""
import hashlib
import json

from app.config import ConfigurationError, ModelConfig
from app.predictor import FrozenNaiveBayesPredictor, MockPredictor, Predictor

EXPECTED_HASH = "112abdfda0c302d74768592bab511866a772ffae10ab0f8a796d1d584ba3cd38"
EXPECTED_THRESHOLD = 0.557420252393563

def load_predictor(config: ModelConfig) -> Predictor:
    if config.backend == "demo":
        return MockPredictor()
    if config.backend not in {"sklearn", "distilbert"}:
        raise ConfigurationError("Unknown prediction backend.")
    if config.model_path is None or config.threshold_path is None:
        raise ConfigurationError("Configure both model and threshold paths.")
    if config.backend == "distilbert":
        raise ConfigurationError("DistilBERT backend is not available; checkpoint missing or unsupported.")
    if not config.model_path.is_file():
        raise ConfigurationError("The configured scikit-learn pipeline file is missing.")
    if not config.threshold_path.is_file():
        raise ConfigurationError("The configured Validation threshold file is missing.")
    try:
        import sklearn
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.feature_extraction.text import TfidfVectorizer
        import io
        metadata = json.loads(config.threshold_path.read_text(encoding="utf-8"))
        raw = config.model_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED_HASH or metadata["model_sha256"] != digest:
            raise ValueError("Model checksum mismatch.")
        threshold = float(metadata["threshold"])
        if threshold != EXPECTED_THRESHOLD or metadata["model_name"] != "Naive Bayes V2":
            raise ValueError("Frozen model configuration mismatch.")
        if metadata["sklearn_version"] != sklearn.__version__:
            raise ValueError("Scikit-learn version mismatch.")
        pipeline = joblib.load(io.BytesIO(raw))
        if (not isinstance(pipeline, Pipeline)
            or not isinstance(pipeline.named_steps.get("tfidf"), TfidfVectorizer)
            or not isinstance(pipeline.named_steps.get("classifier"), MultinomialNB)
            or list(pipeline.classes_) != [0, 1]):
            raise ValueError("Unexpected frozen pipeline.")
        return FrozenNaiveBayesPredictor(pipeline, threshold)
    except Exception as error:
        raise ConfigurationError("Unable to verify or load the frozen model.") from error
