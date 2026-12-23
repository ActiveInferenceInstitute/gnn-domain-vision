import json
import tempfile
import unittest
from pathlib import Path

from vision_study import study
from vision_study.core import GLIMPSE_BUDGETS, POLICIES, SCENES


class VisionStudyTests(unittest.TestCase):
    def test_protocol_declares_visibility_and_synthetic_fixation_boundary(self):
        protocol = study.collect_protocol()
        self.assertEqual(protocol["pinned_scenes"]["scenes"], SCENES)
        self.assertEqual(protocol["observation_budget"]["glimpse_budgets"], list(GLIMPSE_BUDGETS))
        self.assertEqual(set(protocol["policies"]) - {"report_rule"}, set(POLICIES))
        self.assertIn("not human", protocol["synthetic_fixation"])
        self.assertIn("No MIT/Tubingen", protocol["pinned_scenes"]["saliency_benchmark_note"])
        self.assertIn("No remote", protocol["release_boundary"])

    def test_generate_and_verify_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "evidence"
            study.generate_all(target)
            analysis = json.loads((target / "analysis.json").read_text())
            rows = json.loads((target / "trial-results.json").read_text())
            scene_data = json.loads((target / "scene-data.json").read_text())
            gate = analysis["gate_checks"]
            self.assertTrue(gate["pilot_gate_satisfied"])
            self.assertTrue(gate["equal_pixel_budget_all_policies"])
            self.assertTrue(gate["visibility_mask_ok"])
            self.assertTrue(gate["no_unobserved_cell_accessed"])
            self.assertTrue(gate["separate_synthetic_fixation_present"])
            self.assertTrue(gate["greedy_best_at_max_k"])
            self.assertEqual(gate["trial_rows"], len(rows))
            self.assertEqual(len(scene_data["scenes"]), SCENES)
            self.assertIn("synthetic_fixation", scene_data)
            self.assertEqual(set(analysis["fixation_comparison_synthetic"]), set(POLICIES))
            old = study.EVIDENCE_DIR
            try:
                study.EVIDENCE_DIR = target
                result = study.verify_existing()
                self.assertTrue(result["ok"])
                self.assertEqual(result["replayed_files"], 5)
            finally:
                study.EVIDENCE_DIR = old


if __name__ == "__main__":
    unittest.main()
