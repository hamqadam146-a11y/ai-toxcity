"""Contextual intent classifier (multi-label) - English, Urdu and Roman Urdu.

Model artifact layout (written by ``training/train.py``)::

    models/<version>/model.joblib     sklearn pipeline: char+word TF-IDF -> one-vs-rest logistic regression
    models/<version>/manifest.json    version, labels, sha256 of model.joblib, metrics, training data summary

The manifest checksum is verified before loading (the artifact is a pickle, so only load artifacts you trained).
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path

import numpy as np

from .constants import LABELS

log = logging.getLogger("hamqadam.classifier")


class ModelUnavailable(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IntentClassifier:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self.pipeline = None
        self.labels: list[str] = []
        self.version = "unloaded"
        self.manifest: dict = {}
        self.load()

    def load(self) -> None:
        import joblib  # local import keeps module import cheap

        manifest_path = self.model_dir / "manifest.json"
        model_path = self.model_dir / "model.joblib"
        if not manifest_path.exists() or not model_path.exists():
            raise ModelUnavailable(f"model artifact not found in {self.model_dir} - run `python -m training.train`")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = sha256_file(model_path)
        if digest != manifest.get("sha256"):
            raise ModelUnavailable("model checksum mismatch - refusing to load a modified artifact")
        pipeline = joblib.load(model_path)
        labels = manifest["labels"]
        unknown = set(labels) - set(LABELS)
        if unknown:
            raise ModelUnavailable(f"model has unknown labels {unknown}")
        with self._lock:
            self.pipeline, self.labels, self.manifest = pipeline, labels, manifest
            self.version = manifest.get("version", "unknown")
        log.info("Loaded intent model %s (%d labels)", self.version, len(labels))

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        if not self.ready:
            raise ModelUnavailable("model not loaded")
        pipeline, labels = self.pipeline, self.labels
        probs = pipeline.predict_proba(texts)
        if isinstance(probs, list):  # some estimators return one array per label
            probs = np.column_stack([p[:, 1] for p in probs])
        return [{lab: float(row[i]) for i, lab in enumerate(labels)} for row in probs]
