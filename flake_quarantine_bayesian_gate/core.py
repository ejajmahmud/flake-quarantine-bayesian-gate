"""Pure-Python Beta-binomial Bayesian inference engine for CI flake classification."""
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class GateError(ValueError):
    """Raised when test observations or policy parameters are invalid."""


class GateVerdict(str, Enum):
    PASS = "pass"
    GENUINE_REGRESSION = "genuine_regression"
    FLAKY_QUARANTINE = "flaky_quarantine"
    INCONCLUSIVE_RETRY = "inconclusive_retry"


@dataclass
class TestRunObservation:
    """Observed pass/fail counts for one test in the current PR and historical baseline."""

    test_id: str
    passed_count: int
    failed_count: int
    historical_passes: int = 0
    historical_failures: int = 0


@dataclass
class GatePolicy:
    """Priors and decision thresholds for Beta-binomial failure classification."""

    prior_alpha: float = 0.5
    prior_beta: float = 9.5
    regression_threshold: float = 0.50
    regression_confidence: float = 0.85
    flake_lower: float = 0.03
    flake_upper: float = 0.45
    flake_confidence: float = 0.65
    max_reruns: int = 5
    min_observations: int = 2
    fail_on_inconclusive: bool = True


@dataclass
class BetaPosterior:
    """Posterior Beta(alpha, beta) distribution over the test's failure probability p."""

    alpha: float
    beta: float
    mean: float
    variance: float
    ci_low: float
    ci_high: float
    prob_above_regression_threshold: float
    prob_in_flake_band: float


@dataclass
class TestClassification:
    """Classification output for a single test case."""

    test_id: str
    verdict: GateVerdict
    current_failure_rate: float
    historical_failure_rate: Optional[float]
    posterior: BetaPosterior
    shift_log_odds: float
    recommended_reruns: int
    quarantine_recommended: bool
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "verdict": self.verdict.value,
            "current_failure_rate": round(self.current_failure_rate, 4),
            "historical_failure_rate": (
                round(self.historical_failure_rate, 4)
                if self.historical_failure_rate is not None
                else None
            ),
            "posterior": {
                "alpha": round(self.posterior.alpha, 3),
                "beta": round(self.posterior.beta, 3),
                "mean": round(self.posterior.mean, 4),
                "ci_95": [round(self.posterior.ci_low, 4), round(self.posterior.ci_high, 4)],
                "prob_above_regression_threshold": round(
                    self.posterior.prob_above_regression_threshold, 4
                ),
                "prob_in_flake_band": round(self.posterior.prob_in_flake_band, 4),
            },
            "shift_log_odds": round(self.shift_log_odds, 4),
            "recommended_reruns": self.recommended_reruns,
            "quarantine_recommended": self.quarantine_recommended,
            "rationale": self.rationale,
        }


@dataclass
class SuiteGateReport:
    """Suite-wide CI verification verdict aggregating all test classifications."""

    gate_passed: bool
    total_tests: int
    passing: List[str] = field(default_factory=list)
    regressions: List[str] = field(default_factory=list)
    quarantined: List[str] = field(default_factory=list)
    inconclusive: List[str] = field(default_factory=list)
    classifications: List[TestClassification] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate_passed": self.gate_passed,
            "total_tests": self.total_tests,
            "passing": self.passing,
            "regressions": self.regressions,
            "quarantined": self.quarantined,
            "inconclusive": self.inconclusive,
            "classifications": [c.to_dict() for c in self.classifications],
        }


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta via modified Lentz method."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def beta_cdf(x: float, alpha: float, beta: float) -> float:
    """Compute regularized incomplete beta function I_x(alpha, beta) = P(X <= x)."""
    if alpha <= 0 or beta <= 0:
        raise GateError("Beta parameters alpha and beta must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(alpha + beta)
        - math.lgamma(alpha)
        - math.lgamma(beta)
        + alpha * math.log(x)
        + beta * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (alpha + 1.0) / (alpha + beta + 2.0):
        return min(1.0, max(0.0, bt * _betacf(alpha, beta, x) / alpha))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(beta, alpha, 1.0 - x) / beta))


def beta_credible_interval(
    alpha: float, beta: float, level: float = 0.95
) -> Tuple[float, float]:
    """Compute equal-tailed Bayesian credible interval [low, high] via bisection."""
    tail = (1.0 - level) / 2.0

    def quantile(target: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if beta_cdf(mid, alpha, beta) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return quantile(tail), quantile(1.0 - tail)


class BayesianFlakeGate:
    """Classifies CI test failures into true regressions, known flakes, or retries."""

    def __init__(self, policy: Optional[GatePolicy] = None) -> None:
        self.policy = policy or GatePolicy()
        if self.policy.prior_alpha <= 0 or self.policy.prior_beta <= 0:
            raise GateError("Prior alpha and beta must be positive")

    def _build_posterior(self, alpha: float, beta: float) -> BetaPosterior:
        total = alpha + beta
        mean = alpha / total
        variance = (alpha * beta) / (total * total * (total + 1.0))
        ci_low, ci_high = beta_credible_interval(alpha, beta, level=0.95)
        prob_reg = 1.0 - beta_cdf(self.policy.regression_threshold, alpha, beta)
        prob_flake = max(
            0.0,
            beta_cdf(self.policy.flake_upper, alpha, beta)
            - beta_cdf(self.policy.flake_lower, alpha, beta),
        )
        return BetaPosterior(
            alpha=alpha,
            beta=beta,
            mean=mean,
            variance=variance,
            ci_low=ci_low,
            ci_high=ci_high,
            prob_above_regression_threshold=prob_reg,
            prob_in_flake_band=prob_flake,
        )

    def _recommended_reruns(self, cur_passes: int, cur_fails: int, prior_a: float, prior_b: float) -> int:
        # Simulate extra passing or failing runs needed to cross confidence threshold.
        for extra in range(1, self.policy.max_reruns + 1):
            p_fail = 1.0 - beta_cdf(
                self.policy.regression_threshold,
                0.5 + cur_fails + extra,
                0.5 + cur_passes,
            )
            p_pass_flake = beta_cdf(
                self.policy.flake_upper,
                prior_a + cur_fails,
                prior_b + cur_passes + extra,
            )
            if p_fail >= self.policy.regression_confidence or p_pass_flake >= self.policy.flake_confidence:
                return extra
        return self.policy.max_reruns

    def classify(self, obs: TestRunObservation) -> TestClassification:
        if (
            obs.passed_count < 0
            or obs.failed_count < 0
            or obs.historical_passes < 0
            or obs.historical_failures < 0
        ):
            raise GateError(f"Negative run counts for test '{obs.test_id}'")
        cur_total = obs.passed_count + obs.failed_count
        if cur_total == 0:
            raise GateError(f"Test '{obs.test_id}' has zero current observations")

        cur_fail_rate = obs.failed_count / float(cur_total)
        hist_total = obs.historical_passes + obs.historical_failures
        hist_fail_rate = (
            obs.historical_failures / float(hist_total) if hist_total > 0 else None
        )

        # Current PR posterior uses Jeffreys Beta(0.5, 0.5) so genuine regressions aren't masked by historical passes.
        pr_alpha = 0.5 + obs.failed_count
        pr_beta = 0.5 + obs.passed_count
        pr_post = self._build_posterior(pr_alpha, pr_beta)

        # Combined posterior incorporates historical baseline when assessing chronic flakiness.
        comb_alpha = self.policy.prior_alpha + obs.historical_failures + obs.failed_count
        comb_beta = self.policy.prior_beta + obs.historical_passes + obs.passed_count
        comb_post = self._build_posterior(comb_alpha, comb_beta)

        # Log-odds shift between current PR failure rate and historical baseline.
        hist_p = (obs.historical_failures + self.policy.prior_alpha) / (
            hist_total + self.policy.prior_alpha + self.policy.prior_beta
        )
        cur_p = (obs.failed_count + 0.5) / (cur_total + 1.0)
        shift_log_odds = math.log(cur_p / (1.0 - cur_p)) - math.log(hist_p / (1.0 - hist_p))

        if obs.failed_count == 0:
            return TestClassification(
                test_id=obs.test_id,
                verdict=GateVerdict.PASS,
                current_failure_rate=0.0,
                historical_failure_rate=hist_fail_rate,
                posterior=comb_post,
                shift_log_odds=shift_log_odds,
                recommended_reruns=0,
                quarantine_recommended=False,
                rationale=f"Passed all {cur_total} runs in current PR",
            )

        # Strong current regression signal (especially if historically stable).
        if (
            pr_post.prob_above_regression_threshold >= self.policy.regression_confidence
            or (cur_total >= self.policy.min_observations and obs.passed_count == 0 and pr_post.mean >= self.policy.regression_threshold)
        ):
            # If historically already failing > 40% of the time and mixed results, check flake.
            if hist_fail_rate is not None and hist_fail_rate >= 0.25 and obs.passed_count > 0:
                return TestClassification(
                    test_id=obs.test_id,
                    verdict=GateVerdict.FLAKY_QUARANTINE,
                    current_failure_rate=cur_fail_rate,
                    historical_failure_rate=hist_fail_rate,
                    posterior=comb_post,
                    shift_log_odds=shift_log_odds,
                    recommended_reruns=0,
                    quarantine_recommended=True,
                    rationale=(
                        f"Mixed PR results ({obs.failed_count}/{cur_total} fail) consistent with "
                        f"chronic historical flake ({hist_fail_rate:.1%})"
                    ),
                )
            return TestClassification(
                test_id=obs.test_id,
                verdict=GateVerdict.GENUINE_REGRESSION,
                current_failure_rate=cur_fail_rate,
                historical_failure_rate=hist_fail_rate,
                posterior=pr_post,
                shift_log_odds=shift_log_odds,
                recommended_reruns=0,
                quarantine_recommended=False,
                rationale=(
                    f"P(p > {self.policy.regression_threshold:.0%})={pr_post.prob_above_regression_threshold:.2%}, "
                    f"shift_log_odds={shift_log_odds:+.2f}"
                ),
            )

        # Check if failure fits known flake band and passes at least once or has historical flake evidence.
        known_flake_evidence = (
            hist_fail_rate is not None
            and hist_fail_rate >= self.policy.flake_lower
            and comb_post.prob_in_flake_band >= self.policy.flake_confidence
        )
        if known_flake_evidence and obs.passed_count > 0 and shift_log_odds < 1.5:
            return TestClassification(
                test_id=obs.test_id,
                verdict=GateVerdict.FLAKY_QUARANTINE,
                current_failure_rate=cur_fail_rate,
                historical_failure_rate=hist_fail_rate,
                posterior=comb_post,
                shift_log_odds=shift_log_odds,
                recommended_reruns=0,
                quarantine_recommended=True,
                rationale=(
                    f"P(flake_band)={comb_post.prob_in_flake_band:.2%} with historical rate "
                    f"{hist_fail_rate:.1%} and {obs.passed_count} passing PR run(s)"
                ),
            )

        reruns = self._recommended_reruns(
            obs.passed_count, obs.failed_count, self.policy.prior_alpha, self.policy.prior_beta
        )
        return TestClassification(
            test_id=obs.test_id,
            verdict=GateVerdict.INCONCLUSIVE_RETRY,
            current_failure_rate=cur_fail_rate,
            historical_failure_rate=hist_fail_rate,
            posterior=pr_post,
            shift_log_odds=shift_log_odds,
            recommended_reruns=reruns,
            quarantine_recommended=False,
            rationale=(
                f"Insufficient evidence ({obs.failed_count}/{cur_total} failed); "
                f"recommend {reruns} rerun(s)"
            ),
        )

    def evaluate_suite(self, observations: Sequence[TestRunObservation]) -> SuiteGateReport:
        classifications = [self.classify(o) for o in observations]
        passing = [c.test_id for c in classifications if c.verdict == GateVerdict.PASS]
        regressions = [c.test_id for c in classifications if c.verdict == GateVerdict.GENUINE_REGRESSION]
        quarantined = [c.test_id for c in classifications if c.verdict == GateVerdict.FLAKY_QUARANTINE]
        inconclusive = [c.test_id for c in classifications if c.verdict == GateVerdict.INCONCLUSIVE_RETRY]

        gate_passed = (len(regressions) == 0) and (
            not self.policy.fail_on_inconclusive or len(inconclusive) == 0
        )
        return SuiteGateReport(
            gate_passed=gate_passed,
            total_tests=len(classifications),
            passing=passing,
            regressions=regressions,
            quarantined=quarantined,
            inconclusive=inconclusive,
            classifications=classifications,
        )
