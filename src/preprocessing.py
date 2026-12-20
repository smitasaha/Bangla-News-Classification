# src/preprocessing.py
import re
import unicodedata

PREPROCESS_VERSION = "v2_nfc"   # change this string whenever preprocessing changes (invalidates caches)
_WS = re.compile(r"\s+")


def make_text_processor(model_cfg):
    """Return a function str -> str for this model. Raises if a required normalizer is missing."""
    norm = None
    if model_cfg.get("use_csebuetnlp_normalizer"):
        try:
            from normalizer import normalize as norm
        except ImportError as e:
            raise ImportError(
                "BanglaBERT needs the csebuetnlp normalizer: "
                "pip install git+https://github.com/csebuetnlp/normalizer") from e

    def process(text) -> str:
        if not isinstance(text, str):          # NaN / None
            return ""
        text = unicodedata.normalize("NFC", text)   # shared by all models
        text = _WS.sub(" ", text).strip()
        if norm is not None and text:
            text = norm(text)                        # BanglaBERT only
        return text

    return process