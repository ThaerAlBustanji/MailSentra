"""
Local AI analysis with the trained scikit-learn pipeline in models/.

The model classifies emails as ham, spam, or phishing. It analyses only word
patterns, so no warning signals are reported. Arabic support is experimental,
and Arabic spam has not been validated; Arabic results say so.

The model file is loaded once and reused. joblib files can run code when
loaded, so only the project's own trusted file at MODEL_PATH is ever loaded.
"""

import logging
import re
import threading

import joblib
from django.conf import settings

from .groq import AnalysisError, AnalysisResult

logger = logging.getLogger(__name__)

MODEL_PATH = (settings.BASE_DIR / "models" / "experiments" / "three_class"
              / "ham_spam_phishing_B_langref_emailidf_tw002_20261027.joblib")
LABEL_MAP = {"ham": "ham", "spam": "spam", "phishing": "phishing"}  # model label -> MailSentra classification
EXPLANATIONS = {
    "ham": "The local model classified this email as ham: its wording is closer to the legitimate "
           "emails it was trained on than to the spam and phishing examples.",
    "spam": "The local model classified this email as spam: its wording is closer to the unsolicited "
            "bulk and promotional emails it was trained on than to the legitimate or phishing ones.",
    "phishing": "The local model classified this email as phishing: its wording is closer to the phishing "
                "emails it was trained on than to the legitimate or spam ones. This is based on word patterns "
                "only; links, attachments, and the sender were not checked.",
}
ARABIC = re.compile("[؀-ۿ]")
ARABIC_NOTE = (" Arabic support is experimental: results for Arabic emails are less reliable, and Arabic "
               "spam detection has not been validated.")

_lock = threading.Lock()
_cache = {}  # path -> loaded pipeline; failed loads are not cached


def load_model(path=None):
    path = path or MODEL_PATH
    with _lock:
        if path in _cache:
            return _cache[path]
        if not path.is_file():
            raise AnalysisError(
                "The local AI model file is missing. Restore the three-class model file set in MODEL_PATH."
            )
        try:
            model = joblib.load(path)
            if isinstance(model, dict):  # experiment files store {"pipeline": ..., "metadata": ...}
                model = model.get("pipeline")
        except Exception as error:
            logger.warning("Local model could not be loaded: %s", type(error).__name__)
            raise AnalysisError(
                "The local AI model couldn’t be loaded. Restore the three-class model file set in MODEL_PATH."
            ) from None
        if not hasattr(model, "predict") or set(getattr(model, "classes_", ())) != set(LABEL_MAP):
            logger.warning("Local model file is not the expected ham/spam/phishing classifier")
            raise AnalysisError(
                "The local AI model file isn’t the expected ham/spam/phishing classifier. Restore the "
                "three-class model file set in MODEL_PATH."
            )
        _cache[path] = model
        return model


def analyze_email(sender, subject, body):
    """Classify one email with the local model. The sender isn't used: the model wasn't trained on it."""
    model = load_model()
    text = f"{subject}\n{body}" if subject else body
    try:
        label = str(model.predict([text])[0])
    except Exception as error:
        logger.warning("Local model prediction failed: %s", type(error).__name__)
        raise AnalysisError("The local AI model couldn’t analyze this email. Try again.") from None

    classification = LABEL_MAP.get(label)
    if classification is None:
        logger.warning("Local model returned an unexpected label")
        raise AnalysisError("The local AI model returned an unexpected result. Try again.")

    explanation = EXPLANATIONS[classification]
    if ARABIC.search(text):
        explanation += ARABIC_NOTE
    return AnalysisResult(
        classification=classification,
        explanation=explanation,
        warning_signals=(),
        model=MODEL_PATH.name,
        body_truncated=False,
    )
