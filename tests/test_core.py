import math
import unittest

from vision_study.core import (
    CELLS,
    CENTER_ORDER,
    CLASSES,
    DEV_SCENES,
    GLIMPSE_BUDGETS,
    PIXELS_PER_GLIMPSE,
    POLICIES,
    PRIMARY_K,
    SALIENCY_ORDER,
    SCENES,
    channel_symbol,
    choose_next_cell,
    entropy_bits,
    expected_information_gain,
    fixation_comparison,
    make_scenes,
    posterior_from_observations,
    run_all_trials,
    run_policy,
    synthetic_fixation_distribution,
)


class VisionCoreTests(unittest.TestCase):
    def test_scenes_pinned_and_split(self):
        first = make_scenes()
        second = make_scenes()
        self.assertEqual(first, second)
        self.assertEqual(len(first), SCENES)
        dev = [scene for scene in first if scene["split"] == "development"]
        held = [scene for scene in first if scene["split"] == "held_out"]
        self.assertEqual(len(dev), DEV_SCENES)
        self.assertEqual(len(held), SCENES - DEV_SCENES)
        self.assertEqual({scene["scene_id"] for scene in dev} & {scene["scene_id"] for scene in held}, set())
        for scene in first:
            self.assertTrue(0 <= scene["class"] < CLASSES)
            self.assertEqual(len(scene["symbols"]), CELLS)
            self.assertTrue(all(0 <= symbol < CLASSES for symbol in scene["symbols"]))
        self.assertEqual(channel_symbol(0, 0), 0)
        self.assertEqual(len({channel_symbol(scene_class, 0) for scene_class in range(CLASSES)}), CLASSES)

    def test_posterior_and_entropy(self):
        uniform = posterior_from_observations({})
        self.assertEqual(len(uniform), CLASSES)
        self.assertTrue(all(abs(p - 1.0 / CLASSES) < 1e-12 for p in uniform))
        self.assertAlmostEqual(entropy_bits(uniform), math.log(CLASSES, 2), places=12)
        observations = {0: channel_symbol(2, 0)}
        posterior = posterior_from_observations(observations)
        self.assertAlmostEqual(sum(posterior), 1.0, places=12)
        self.assertEqual(max(range(CLASSES), key=lambda c: posterior[c]), 2)
        self.assertLess(entropy_bits(posterior), entropy_bits(uniform))

    def test_greedy_information_gain_prefers_informative_cell(self):
        gain_full = expected_information_gain({}, 0)
        gain_partial = expected_information_gain({}, 1)
        gain_weak = expected_information_gain({}, 2)
        self.assertGreater(gain_full, gain_partial)
        self.assertGreater(gain_partial, gain_weak)
        self.assertEqual(expected_information_gain({}, 1), expected_information_gain({}, 1))
        self.assertEqual(choose_next_cell({}, "saliency"), SALIENCY_ORDER[0])
        self.assertEqual(choose_next_cell({}, "center_bias"), CENTER_ORDER[0])
        with self.assertRaises(ValueError):
            choose_next_cell({}, "unknown")

    def test_policy_visibility_and_equal_budget(self):
        scene = make_scenes()[DEV_SCENES]
        for policy in POLICIES:
            for glimpse_budget in GLIMPSE_BUDGETS:
                first = run_policy(scene, policy, glimpse_budget)
                second = run_policy(scene, policy, glimpse_budget)
                self.assertEqual(first, second)
                self.assertTrue(first["visibility_mask_ok"])
                self.assertEqual(len(first["chosen_cells"]), glimpse_budget)
                self.assertEqual(len(set(first["chosen_cells"])), glimpse_budget)
                self.assertEqual(first["accessed_cells"], sorted(first["chosen_cells"]))
                self.assertEqual(first["pixel_units"], glimpse_budget * PIXELS_PER_GLIMPSE)
                self.assertIn(first["correct"], (0, 1))
        with self.assertRaises(ValueError):
            run_policy(scene, "unknown", 2)

    def test_all_trials_and_fixation_comparison(self):
        scenes = make_scenes()
        rows = run_all_trials(scenes)
        held = [scene for scene in scenes if scene["split"] == "held_out"]
        self.assertEqual(len(rows), len(held) * len(GLIMPSE_BUDGETS) * len(POLICIES))
        self.assertTrue(all(row["visibility_mask_ok"] for row in rows))
        self.assertTrue(all(row["pixel_units"] == row["glimpse_budget"] * PIXELS_PER_GLIMPSE for row in rows))
        fixation = synthetic_fixation_distribution()
        self.assertEqual(len(fixation["distribution"]), CELLS)
        self.assertAlmostEqual(sum(fixation["distribution"]), 1.0, places=9)
        comparison = fixation_comparison(rows, fixation)
        self.assertEqual(set(comparison), set(POLICIES))
        for policy in POLICIES:
            self.assertTrue(math.isfinite(comparison[policy]["first_glimpse_kl_bits"]))
            self.assertTrue(0 <= comparison[policy]["top3_overlap"] <= 3)
        primary = [row for row in rows if row["glimpse_budget"] == PRIMARY_K]
        self.assertEqual(len(primary), len(held) * len(POLICIES))


if __name__ == "__main__":
    unittest.main()
