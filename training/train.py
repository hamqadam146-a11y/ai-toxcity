"""Train the multilingual intent classifier and write a versioned, checksummed model artifact.

    python -m training.train                                   # bootstrap data only
    python -m training.train --extra data/reviewed.jsonl       # + real labelled data / admin review exports

Extra data format (JSONL or CSV): ``text`` + ``labels`` (JSON list or ``|``-separated, empty = clean message).
Text goes through exactly the same normalisation as production (``build_views(...).deob``).
"""
from __future__ import annotations

import os
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hamqadam_safety.constants import LABELS  # noqa: E402
from hamqadam_safety.normalize import build_views  # noqa: E402


def read_rows(path: Path) -> list[dict]:
    rows = []
    if path.suffix == ".csv":
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                labs = r.get("labels", "") or ""
                labs = json.loads(labs) if labs.strip().startswith("[") else [x for x in labs.split("|") if x]
                rows.append({"text": r["text"], "labels": labs})
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    bad = [r for r in rows if set(r.get("labels", [])) - set(LABELS)]
    if bad:
        raise SystemExit(f"{path}: unknown labels in {len(bad)} rows, e.g. {bad[0]}")
    return rows


def build_pipeline(c: float) -> Pipeline:
    features = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 3), min_df=2, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b", max_features=200_000)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=4000, solver="liblinear"), n_jobs=int(os.getenv("HQ_TRAIN_JOBS", "2")))
    return Pipeline([("features", features), ("clf", clf)])


def evaluate(pipe: Pipeline, texts: list[str], y: np.ndarray, threshold: float = 0.5) -> dict:
    probs = pipe.predict_proba(texts)
    pred = (probs >= threshold).astype(int)
    p, r, f, s = precision_recall_fscore_support(y, pred, zero_division=0)
    clean_true = y.sum(axis=1) == 0
    fp_rate = float(((pred.sum(axis=1) > 0) & clean_true).sum() / max(1, clean_true.sum()))
    return {
        "per_label": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4),
                            "support": int(s[i])} for i, lab in enumerate(LABELS)},
        "macro_f1": round(float(np.mean(f)), 4),
        "clean_false_positive_rate": round(fp_rate, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "training" / "data"))
    ap.add_argument("--extra", nargs="*", default=[], help="additional labelled JSONL/CSV files (real data, review exports)")
    ap.add_argument("--extra-weight", type=int, default=3, help="repeat real data N times to outweigh synthetic data")
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--c", type=float, default=6.0)
    ap.add_argument("--no-promote", action="store_true", help="do not copy the new model to models/current")
    args = ap.parse_args()

    data = Path(args.data)
    train = read_rows(data / "train.jsonl")
    val = read_rows(data / "val.jsonl")
    extra: list[dict] = []
    for p in args.extra:
        extra += read_rows(Path(p))
    if extra:
        # hold out 15% of the real data for evaluation; it matters more than synthetic validation
        rng = np.random.default_rng(13)
        idx = rng.permutation(len(extra))
        cut = int(len(extra) * 0.15)
        val += [extra[i] for i in idx[:cut]]
        train += [extra[i] for i in idx[cut:]] * args.extra_weight

    mlb = MultiLabelBinarizer(classes=LABELS)
    x_train = [build_views(r["text"]).deob for r in train]
    y_train = mlb.fit_transform([r["labels"] for r in train])
    x_val = [build_views(r["text"]).deob for r in val]
    y_val = mlb.transform([r["labels"] for r in val])

    t0 = time.time()
    pipe = build_pipeline(args.c)
    pipe.fit(x_train, y_train)
    train_secs = round(time.time() - t0, 1)
    metrics = evaluate(pipe, x_val, y_val)

    version = "intent-" + time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / version
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(pipe, model_path, compress=3)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "version": version,
        "labels": LABELS,
        "sha256": digest,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "algorithm": "tfidf(char_wb 2-5 + word 1-3) -> one-vs-rest logistic regression",
        "hyperparameters": {"C": args.c},
        "train_rows": len(train),
        "val_rows": len(val),
        "extra_files": args.extra,
        "train_seconds": train_secs,
        "metrics": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("version", "train_rows", "val_rows", "train_seconds", "metrics")}, indent=2))

    if not args.no_promote:
        current = Path(args.out) / "current"
        if current.exists():
            shutil.rmtree(current)
        shutil.copytree(out_dir, current)
        print(f"promoted {version} -> {current}")


if __name__ == "__main__":
    main()
