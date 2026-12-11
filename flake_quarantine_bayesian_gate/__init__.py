"""Flake Quarantine Bayesian Gate: Beta-binomial CI regression vs flake classifier."""
from .core import (
    BayesianFlakeGate,
    BetaPosterior,
    GateError,
    GatePolicy,
    GateVerdict,
    SuiteGateReport,
    TestClassification,
    TestRunObservation,
    beta_cdf,
    beta_credible_interval,
)

__version__ = "0.1.0"
__all__ = [
    "BayesianFlakeGate",
    "BetaPosterior",
    "GateError",
    "GatePolicy",
    "GateVerdict",
    "SuiteGateReport",
    "TestClassification",
    "TestRunObservation",
    "beta_cdf",
    "beta_credible_interval",
]
