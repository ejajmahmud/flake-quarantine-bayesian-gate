import contextlib
import io
import json
import os
import tempfile
import unittest
from flake_quarantine_bayesian_gate import (
    BayesianFlakeGate,
    GateError,
    GatePolicy,
    GateVerdict,
    TestRunObservation,
    beta_cdf,
    beta_credible_interval,
)
from flake_quarantine_bayesian_gate.cli import main


class TestFlakeQuarantineBayesianGate(unittest.TestCase):
    def test_beta_cdf_matches_exact_analytical_values(self):
        # Beta(1, 1) is Uniform(0, 1): CDF(x) == x.
        self.assertAlmostEqual(beta_cdf(0.25, 1.0, 1.0), 0.25, places=6)
        self.assertAlmostEqual(beta_cdf(0.75, 1.0, 1.0), 0.75, places=6)
        # Beta(2, 1) CDF(x) = x^2.
        self.assertAlmostEqual(beta_cdf(0.5, 2.0, 1.0), 0.25, places=6)
        # Symmetric Beta(3, 3) median is 0.5.
        self.assertAlmostEqual(beta_cdf(0.5, 3.0, 3.0), 0.5, places=6)
        lo, hi = beta_credible_interval(10.0, 10.0, 0.95)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_detects_genuine_regression_when_repeatedly_failing(self):
        gate = BayesianFlakeGate()
        cls = gate.classify(
            TestRunObservation(
                "test_checkout_calc",
                passed_count=0,
                failed_count=5,
                historical_passes=200,
                historical_failures=0,
            )
        )
        self.assertEqual(cls.verdict, GateVerdict.GENUINE_REGRESSION)
        self.assertFalse(cls.quarantine_recommended)
        self.assertGreater(cls.shift_log_odds, 2.0)

    def test_quarantines_known_chronic_flake_with_mixed_pr_runs(self):
        gate = BayesianFlakeGate()
        cls = gate.classify(
            TestRunObservation(
                "test_flaky_socket",
                passed_count=3,
                failed_count=1,
                historical_passes=80,
                historical_failures=20,
            )
        )
        self.assertEqual(cls.verdict, GateVerdict.FLAKY_QUARANTINE)
        self.assertTrue(cls.quarantine_recommended)

    def test_single_failure_without_history_requests_adaptive_reruns(self):
        gate = BayesianFlakeGate(GatePolicy(prior_alpha=0.5, prior_beta=9.5, max_reruns=5))
        cls = gate.classify(TestRunObservation("test_new", passed_count=0, failed_count=1))
        self.assertEqual(cls.verdict, GateVerdict.INCONCLUSIVE_RETRY)
        self.assertGreaterEqual(cls.recommended_reruns, 1)
        self.assertLessEqual(cls.recommended_reruns, 5)

    def test_suite_evaluation_and_error_handling(self):
        gate = BayesianFlakeGate()
        report = gate.evaluate_suite([
            TestRunObservation("t_ok", passed_count=2, failed_count=0),
            TestRunObservation("t_flake", passed_count=2, failed_count=1, historical_passes=85, historical_failures=15),
        ])
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.passing, ["t_ok"])
        self.assertEqual(report.quarantined, ["t_flake"])

        with self.assertRaises(GateError):
            gate.classify(TestRunObservation("bad", passed_count=0, failed_count=0))
        with self.assertRaises(GateError):
            beta_cdf(0.5, -1.0, 2.0)

    def test_cli_demo_and_strict_gate_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertFalse(data["gate_passed"])
        self.assertEqual(data["regressions"], ["test_billing_invoice_total"])

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump([{"test_id": "t_reg", "passed_count": 0, "failed_count": 4}], fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--file", path, "--strict-gate"])
            self.assertEqual(rc2, 1)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
