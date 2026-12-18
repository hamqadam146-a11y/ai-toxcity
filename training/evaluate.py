"""Evaluate the full detection stack (rules + validators + ML) on the golden set.

    python -m training.evaluate            # current model + factory rules
    python -m training.evaluate --verbose  # print every mismatch
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hamqadam_safety.classifier import IntentClassifier, ModelUnavailable  # noqa: E402
from hamqadam_safety.constants import VIOLATIONS  # noqa: E402
from hamqadam_safety.default_rules import default_rules  # noqa: E402
from hamqadam_safety.engine import analyze  # noqa: E402
from hamqadam_safety.normalize import build_views  # noqa: E402
from hamqadam_safety.rules import RuleSet, compile_rules  # noqa: E402
from training.golden_set import GOLDEN  # noqa: E402


def predict_code(text: str, rules: RuleSet, clf: IntentClassifier | None) -> tuple[str, list[str]]:
    views = build_views(text)
    ml = clf.predict([views.deob])[0] if clf else None
    a = analyze(views, rules, ml)
    if a.violations:
        return VIOLATIONS[a.violations[0].violation_type].error_code, a.reason_codes
    return "ALLOW", a.reason_codes


def run_golden(rules: RuleSet, clf: IntentClassifier | None, cases=GOLDEN) -> dict:
    """Returns metrics + mismatches. Used by the admin release gate as well."""
    tp = fp = fn = tn = wrong_code = 0
    mism = []
    by_lang = Counter()
    by_lang_ok = Counter()
    t0 = time.perf_counter()
    for text, expect, lang in cases:
        got, reasons = predict_code(text, rules, clf)
        ok = got == expect
        by_lang[lang] += 1
        by_lang_ok[lang] += ok
        if expect == "ALLOW":
            tn += got == "ALLOW"
            fp += got != "ALLOW"
        else:
            if got == "ALLOW":
                fn += 1
            else:
                tp += 1
                wrong_code += got != expect
        if not ok:
            mism.append({"text": text, "expected": expect, "got": got, "reasons": reasons[:4]})
    n = len(cases)
    ms = (time.perf_counter() - t0) * 1000 / max(1, n)
    negatives = tn + fp
    positives = tp + fn
    return {
        "cases": n,
        "accuracy_exact_code": round(sum(by_lang_ok.values()) / n, 4),
        "false_positive_rate": round(fp / max(1, negatives), 4),
        "recall": round(tp / max(1, positives), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "wrong_code_among_detected": wrong_code,
        "per_language_accuracy": {k: round(by_lang_ok[k] / by_lang[k], 4) for k in by_lang},
        "avg_latency_ms": round(ms, 2),
        "mismatches": mism,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "current"))
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rules = compile_rules(default_rules())
    clf = None
    if not args.no_ml:
        try:
            clf = IntentClassifier(args.model)
        except ModelUnavailable as e:
            print(f"model unavailable: {e}; evaluating rules only")
    rep = run_golden(rules, clf)
    mism = rep.pop("mismatches")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.verbose or mism:
        print(f"\n{len(mism)} mismatches:")
        for m in mism:
            print(f"  [{m['expected']} -> {m['got']}] {m['text']}   {m['reasons']}")


if __name__ == "__main__":
    main()
