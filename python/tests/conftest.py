"""Shared test settings.

Promotion now needs a significant rolling-backtest win over "guess the majority direction", which random
test data rarely gives. Most tests only need *a* champion, so by default the significance level is relaxed
and the rolling backtest uses two blocks (faster). Tests of the rule itself use ``strict_promotion``.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from silver_trader import agent, training  # noqa: E402


@pytest.fixture(autouse=True)
def lenient_promotion(request, monkeypatch):
    if "strict_promotion" in request.keywords:
        return
    monkeypatch.setattr(agent, "PROMOTION_ALPHA", 1.01)
    monkeypatch.setattr(training, "ROLL_FOLDS", 2)


def pytest_configure(config):
    config.addinivalue_line("markers", "strict_promotion: use the real promotion significance level")
