"""Detection quality: golden set (spec 4.1 false-positive test set in EN / UR / Roman UR) + unit checks."""
import pytest

from hamqadam_safety.classifier import IntentClassifier
from hamqadam_safety.default_rules import default_rules
from hamqadam_safety.normalize import build_views
from hamqadam_safety.rules import compile_rules
from training.evaluate import run_golden
from conftest import ROOT


@pytest.fixture(scope="module")
def stack():
    return compile_rules(default_rules()), IntentClassifier(ROOT / "models" / "current")


def test_golden_set_release_gate(stack):
    rules, clf = stack
    rep = run_golden(rules, clf)
    assert rep["false_positive_rate"] <= 0.02, rep["mismatches"]
    assert rep["recall"] >= 0.95, rep["mismatches"]
    for lang, acc in rep["per_language_accuracy"].items():
        assert acc >= 0.9, (lang, rep["mismatches"])


def test_rules_only_mode_still_catches_deterministic(stack):
    rules, _ = stack
    rep = run_golden(rules, None)
    assert rep["false_positive_rate"] == 0.0, rep["mismatches"]


@pytest.mark.parametrize("raw,expected", [
    ("zero three zero zero one two three four five six seven", "03001234567"),
    ("number do 03001234567", "number do 03001234567"),
    ("do din baad", "do din baad"),
])
def test_spelled_digits(raw, expected):
    assert build_views(raw).numeric == expected


def test_normalization_views():
    v = build_views("F*U*C*K   y0u!!!  ۰۳۰۰")
    assert "0300" in v.norm
    assert v.deob.startswith("fuck you")
