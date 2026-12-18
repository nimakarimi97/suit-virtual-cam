"""Tests for the deterministic PR review bot."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from pr_review_bot import classify, render_report, risk_flags  # noqa: E402


class TestPrReviewBot(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify("src/compositing.py"), "Vision pipeline")
        self.assertEqual(classify(".github/workflows/ci.yml"), "CI/CD & workflows")
        self.assertEqual(classify("docs/BENCHMARKS.md"), "Docs")
        self.assertEqual(classify("whatever.txt"), "Other")

    def test_flags_source_without_tests(self):
        flags = risk_flags(["src/compositing.py"])
        self.assertTrue(any("without tests" in f for f in flags))
        self.assertTrue(any("Hands/arms" in f for f in flags))

    def test_no_missing_test_flag_when_tests_change(self):
        flags = risk_flags(["src/compositing.py", "tests/test_compositing.py"])
        self.assertFalse(any("without tests" in f for f in flags))

    def test_workflow_and_binary_flags(self):
        flags = risk_flags([".github/workflows/cd.yml", "docs/assets/x.png"])
        self.assertTrue(any("Workflow" in f for f in flags))
        self.assertTrue(any("Binary" in f for f in flags))

    def test_report_contains_marker_and_status(self):
        report = render_report(["README.md"], "success", "720p 23 ms")
        self.assertIn("suit-virtual-cam-pr-review-bot", report)
        self.assertIn("✅", report)
        self.assertIn("720p 23 ms", report)


if __name__ == "__main__":
    unittest.main()
