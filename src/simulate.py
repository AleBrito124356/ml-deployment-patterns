"""Generate live traffic from the training distribution, optionally shifted.

Drift monitoring is only meaningful against traffic whose provenance you
know. This module draws applicants from exactly the generator the model was
trained on (``train_demo.generate_features``) and applies a named scenario:

    baseline           no change: PSI should stay < 0.10 on every feature
    income_shock       annual_income x 0.65 (a recession hitting incomes)
    utilization_spike  credit_utilization + 0.15 (clipped to [0, 1])
    recession          income_shock + utilization_spike

Each scenario touches only the features it names, so a drift detector should
flag exactly those and nothing else; ``tests/test_drift.py`` checks that.

Run::

    python -m src.simulate --scenario baseline  --rows 1000 --seed 2026 --out data/sample_applicants.csv
    python -m src.simulate --scenario recession --rows 1000 --seed 2027 --out data/sample_applicants_recession.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.train_demo import FEATURE_SPEC, generate_features

Features = Dict[str, np.ndarray]


def _income_shock(features: Features) -> Features:
    features["annual_income"] = np.clip(features["annual_income"] * 0.65, 8_000.0, None)
    return features


def _utilization_spike(features: Features) -> Features:
    features["credit_utilization"] = np.clip(features["credit_utilization"] + 0.15, 0.0, 1.0)
    return features


def _recession(features: Features) -> Features:
    return _utilization_spike(_income_shock(features))


SCENARIOS: Dict[str, Callable[[Features], Features]] = {
    "baseline": lambda f: f,
    "income_shock": _income_shock,
    "utilization_spike": _utilization_spike,
    "recession": _recession,
}

# Which features each scenario shifts (the ground truth for drift tests).
SHIFTED_FEATURES: Dict[str, List[str]] = {
    "baseline": [],
    "income_shock": ["annual_income"],
    "utilization_spike": ["credit_utilization"],
    "recession": ["annual_income", "credit_utilization"],
}

# Decimals kept when writing CSVs (small, readable files; ints stay ints).
_DECIMALS = {
    "age": 1,
    "annual_income": 0,
    "debt_to_income": 4,
    "credit_utilization": 4,
    "credit_history_length": 2,
    "loan_amount": 0,
}


def simulate(scenario: str, rows: int, seed: int, round_values: bool = True) -> pd.DataFrame:
    """A DataFrame of ``rows`` applicants under ``scenario`` (columns in model order)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}', expected one of {sorted(SCENARIOS)}")
    features, _ = generate_features(rows, seed)
    features = SCENARIOS[scenario](features)
    frame = pd.DataFrame({name: features[name] for name, _ in FEATURE_SPEC})
    for name, dtype in FEATURE_SPEC:
        if dtype.startswith("int"):
            frame[name] = frame[name].astype(np.int64)
        elif round_values and name in _DECIMALS:
            frame[name] = frame[name].round(_DECIMALS[name])
    return frame


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate (optionally drifted) live traffic.")
    parser.add_argument("--scenario", default="baseline", choices=sorted(SCENARIOS))
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", required=True, help="output CSV path")
    args = parser.parse_args(argv)

    frame = simulate(args.scenario, args.rows, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    shifted = ", ".join(SHIFTED_FEATURES[args.scenario]) or "none"
    print(f"Wrote {out}: {len(frame)} rows, scenario={args.scenario} (shifted: {shifted})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
