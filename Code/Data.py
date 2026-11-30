"""Read precomputed Gemini negative scores; never score or rewrite the source."""

import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
DEFAULT_SENTIMENT_PATH = PROJECT_ROOT / "data" / "tweets_SIVB_gemini_sentiment.npz"
SENTIMENT_FUNCTIONS = ("mean", "log", "exp")


def sentiment_signals_from_mean(mean_signal):
    """Transform the already normalized x=A/M, preserving the mean exactly.

    The caller computes A only once with its original sampling/summation route.
    log1p/expm1 retain accuracy near zero; the exponential uses x, never A.
    """
    if type(mean_signal) is not float:
        if isinstance(mean_signal, bool) or not isinstance(mean_signal, Real):
            raise ValueError("mean_signal must be a finite real number in [0, 1].")
        mean_signal = float(mean_signal)
    if not math.isfinite(mean_signal) or not 0 <= mean_signal <= 1:
        raise ValueError("mean_signal must be finite and in [0, 1].")
    return mean_signal, math.log1p(mean_signal), -math.expm1(-mean_signal)


def validate_scores(scores):
    """Return a nonempty, finite, real float64 vector in [0, 1].

    Preserve row order, duplicates and zero scores: every row is a distinct tweet.
    Numeric strings, booleans, complex numbers and object arrays are not scores.
    """
    values = np.asarray(scores)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional array.")
    if values.dtype.kind not in "iuf":
        raise ValueError("scores must contain real numeric values.")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("scores must be finite and in [0, 1].")
    return values


def _validate_metadata(metadata, row_count):
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object.")
    count = metadata.get("row_count")
    if isinstance(count, bool) or not isinstance(count, int) or count != row_count:
        raise ValueError("metadata row_count must match the length of scores.")
    if metadata.get("score_columns") != ["negative_score"]:
        raise ValueError('metadata score_columns must be ["negative_score"].')
    scorer = metadata.get("scorer")
    if not isinstance(scorer, dict):
        raise ValueError("metadata scorer must be a JSON object.")
    # Optional provenance is validated when present, never synthesized.
    for container, keys in (
        (scorer, ("backend", "model", "prompt_sha256")),
        (metadata, ("text_sha256", "prompt_sha256")),
    ):
        for key in keys:
            if key in container and (
                not isinstance(container[key], str) or not container[key].strip()
            ):
                raise ValueError(f"metadata {key} must be a non-empty string.")
    if "backend" in scorer and scorer["backend"] != "Gemini":
        raise ValueError("metadata scorer backend must be Gemini when present.")
    if "cache_format_version" in metadata:
        version = metadata["cache_format_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("metadata cache_format_version must be a positive integer.")


def load_sentiment_scores(file_path=DEFAULT_SENTIMENT_PATH):
    """Load (scores, metadata) once, without pickle, API calls or cache fallback.

    The NPZ itself is the entire tweet pool. A caller can supply another path
    without changing the project-relative default or prompting interactively.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Gemini sentiment NPZ not found: {path.resolve()}")
    try:
        # Own the file handle too: even a failure while opening a corrupt ZIP
        # must close it, before NumPy can return its context-managed NpzFile.
        with path.open("rb") as source_file, np.load(source_file, allow_pickle=False) as source:
            missing = {"scores", "metadata"} - set(source.files)
            if missing:
                raise ValueError(f"Missing required NPZ keys: {sorted(missing)}")
            scores = validate_scores(source["scores"])
            raw_metadata = source["metadata"]
            if raw_metadata.shape != () or raw_metadata.dtype.kind not in "US":
                raise ValueError("metadata must be a scalar JSON string.")
            metadata = json.loads(raw_metadata.item())
            _validate_metadata(metadata, scores.size)
    except (OSError, ValueError, TypeError, AttributeError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Invalid Gemini sentiment NPZ {path}: {exc}") from exc
    return scores, metadata


def hash_file(file_path):
    """Compute source provenance once per execution, using bounded memory."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
