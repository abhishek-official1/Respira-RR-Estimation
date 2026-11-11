import unittest

import numpy as np
import pandas as pd

from experiments import causal_smooth, paired_subject_bootstrap, selective_metrics


class ExperimentTests(unittest.TestCase):
    def test_causal_smooth_resets_after_gap_and_uses_only_prior_prediction(self):
        frame = pd.DataFrame({
            "dataset": ["a"] * 4,
            "subject_id": ["s"] * 4,
            "record_id": ["r"] * 4,
            "start_sec": [0, 4, 8, 100],
            "window_sec": [32] * 4,
            "pred_ensemble": [10.0, 20.0, 30.0, 40.0],
            "reference_rr_bpm": [100.0, 0.0, 100.0, 0.0],
        })
        got = causal_smooth(frame, alpha=0.5)
        # Hand calculation: 10; (10+20)/2=15; (15+30)/2=22.5; reset after the gap to 40.
        np.testing.assert_allclose(got, [10.0, 15.0, 22.5, 40.0])
        frame["reference_rr_bpm"] = 999.0
        np.testing.assert_allclose(causal_smooth(frame, alpha=0.5), got)

    def test_selective_metrics_reports_exact_retained_coverage(self):
        frame = pd.DataFrame({
            "dataset": ["d"] * 4,
            "reference_rr_bpm": [10.0, 10.0, 10.0, 10.0],
            "prediction": [10.0, 12.0, 14.0, 16.0],
            "subject_id": ["a", "b", "c", "d"],
        })
        got = selective_metrics(frame, np.array([0.3, 0.1, 0.4, 0.2]), 0.5)
        # The two lowest uncertainty scores retain errors of 2 and 6 bpm: mean 4.
        self.assertEqual(got["coverage"], 0.5)
        self.assertEqual(got["n_retained"], 2)
        self.assertEqual(got["mae"], 4.0)
        self.assertEqual(got["subject_mae"], 4.0)

    def test_bootstrap_uses_subject_as_unit(self):
        frame = pd.DataFrame({
            "dataset": ["d"] * 3,
            "subject_id": ["a", "a", "b"],
            "reference_rr_bpm": [0.0, 0.0, 0.0],
        })
        got = paired_subject_bootstrap(
            frame, np.array([2.0, 2.0, 2.0]), np.array([1.0, 1.0, 3.0]),
            n_boot=100, seed=1,
        )
        self.assertEqual(got["subjects"], 2)
        self.assertEqual(got["mean_subject_mae_improvement"], 0.0)


if __name__ == "__main__":
    unittest.main()
