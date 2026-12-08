import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import MAX_BODY_CHARS, PROJECT_ROOT, ConfigurationError, ModelConfig
from app.features import find_warning_signs
from app.model_loader import load_predictor
from app.predictor import Email, MockPredictor, Prediction


class PredictionTests(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaisesRegex(ValueError, "Enter an email"):
            Email(" ", "\n")

    def test_subject_only(self):
        self.assertEqual(MockPredictor().predict(Email("Lunch on Tuesday", "")).label_id, 0)

    def test_body_only(self):
        self.assertEqual(
            MockPredictor().predict(Email("", "Urgent: verify your password.")).label_id, 1
        )

    def test_long_email(self):
        result = MockPredictor().predict(Email("Long", "a" * MAX_BODY_CHARS))
        self.assertEqual(result.label, "Legitimate")
        with self.assertRaisesRegex(ValueError, "input limit"):
            Email("Long", "a" * (MAX_BODY_CHARS + 1))

    def test_url_observations(self):
        usual = Email("", "See https://example.org/meeting.")
        unusual = Email("", "Click the link: http://192.0.2.10/login")
        self.assertEqual(find_warning_signs(usual), [])
        self.assertEqual(
            {sign.title for sign in find_warning_signs(unusual)},
            {"Link request", "Unusual URL structure"},
        )

    def test_mock_reproducibility_and_output_schema(self):
        email = Email("Urgent", "Verify your password")
        result = MockPredictor().predict(email)
        self.assertEqual(result, MockPredictor().predict(email))
        self.assertEqual(
            asdict(result),
            dict(label="Phishing", label_id=1, phishing_score=result.phishing_score,
                 threshold=0.50, model_name="Demo Predictor", score_kind="demo", is_demo=True),
        )
        self.assertGreaterEqual(result.phishing_score, result.threshold)

    def test_margin_preserves_negative_values(self):
        result = Prediction.from_score(-1.5, -2.0, "Example SVM", "score")
        self.assertEqual((result.label_id, result.phishing_score, result.is_demo), (1, -1.5, False))

    def test_analysis_does_not_write_log_or_call_network(self):
        email = Email("private-subject-marker", "https://example.org/private-body-marker")
        output = io.StringIO()
        with (
            patch("builtins.open", side_effect=AssertionError("unexpected file I/O")),
            patch("io.open", side_effect=AssertionError("unexpected file I/O")),
            patch("socket.socket", side_effect=AssertionError("unexpected network I/O")),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            MockPredictor().predict(email)
            find_warning_signs(email)
        self.assertEqual(output.getvalue(), "")


class ConfigurationTests(unittest.TestCase):
    def test_frozen_is_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ModelConfig.from_environment().backend, "sklearn")
            self.assertFalse(load_predictor(ModelConfig.from_environment()).predict(Email("Meeting", "Tomorrow")).is_demo)

    def test_invalid_backend_and_missing_options(self):
        with patch.dict(os.environ, {"CSI4900_BACKEND": "unknown"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "CSI4900_BACKEND"):
                ModelConfig.from_environment()
        with patch.dict(os.environ, {"CSI4900_BACKEND": "distilbert"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "CSI4900_MODEL_PATH"):
                ModelConfig.from_environment()

    def test_missing_model_files(self):
        absent = PROJECT_ROOT / "app" / "tests" / "missing-test-artifact"
        for backend in ("sklearn", "distilbert"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ConfigurationError, "missing"):
                    load_predictor(ModelConfig(backend, absent, absent))

    def test_missing_threshold(self):
        with self.assertRaisesRegex(ConfigurationError, "threshold file is missing"):
            load_predictor(ModelConfig("sklearn", Path(__file__), Path(__file__).with_suffix(".missing")))


class StreamlitTests(unittest.TestCase):
    def test_analyze_then_clear(self):
        with patch.dict(os.environ, {"CSI4900_BACKEND": "demo"}):
            app = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py")).run()
            self.assertFalse(app.exception)
            self.assertIn("DEMO MODE", app.warning[0].value)
            app.button[0].click().run()
            self.assertIn("Enter an email", app.error[0].value)
            app.text_input[0].set_value("Urgent")
            app.text_area[0].set_value("Verify your password.")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("Phishing", app.warning[1].value)
            self.assertEqual(app.metric[1].value, "0.50")
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_input[0].value, "")
            self.assertEqual(app.text_area[0].value, "")
            self.assertNotIn("analysis", app.session_state)
            self.assertEqual(len(app.metric), 0)


class FrozenModelTests(unittest.TestCase):
    def test_scores_and_threshold_match_pipeline(self):
        with patch.dict(os.environ, {}, clear=True):
            predictor = load_predictor(ModelConfig.from_environment())
        for email in (Email("Meeting", "Tomorrow at noon"), Email("Urgent", "Verify your password immediately")):
            result = predictor.predict(email)
            expected = predictor.pipeline.predict_proba([f"{email.subject} {email.body}"])[0, 1]
            self.assertEqual(result.phishing_score, expected)
            self.assertEqual(result.threshold, 0.557420252393563)
            self.assertEqual(result.label_id, int(expected >= result.threshold))
            self.assertFalse(result.is_demo)

    def test_reject_modified_model(self):
        config = ModelConfig.from_environment()
        with self.assertRaises(ConfigurationError):
            load_predictor(ModelConfig("sklearn", Path(__file__), config.threshold_path))

    def test_real_scanner(self):
        with patch.dict(os.environ, {}, clear=True):
            app = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py")).run()
            self.assertFalse(app.exception)
            app.text_input[0].set_value("Urgent")
            app.text_area[0].set_value("Verify your password.")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(app.metric[1].value, "0.557420")
            self.assertIn("Naive Bayes V2", " ".join(c.value for c in app.caption))
