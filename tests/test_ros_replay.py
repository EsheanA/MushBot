import unittest

import numpy as np

from render_ros import replay
from simulation.cycle import release_pose, tray_layout


class ReplayTests(unittest.TestCase):
    def setUp(self):
        xyz = np.array([[0., 0., 2.], [3., 3., 5.]])
        self.caps = {k: {"xyz": xyz + k} for k in (1, 2)}
        self.qs = {k: [{"world_contact": np.eye(4)}] for k in self.caps}
        clouds = {k: cap["xyz"] for k, cap in self.caps.items()}
        self.slots, _ = tray_layout(clouds, 2)
        self.rows = [
            dict(target=f"{k}A", score=70-i, eligible=2-i, eligible_caps=2-i,
                 world_release=release_pose(clouds[k], self.qs[k][0], self.slots[i]).tolist())
            for i, k in enumerate((2, 1))
        ]

    def test_preserves_logged_decisions(self):
        picks, _, _ = replay(self.caps, self.qs, self.rows)
        self.assertEqual([(p.name, p.score) for p in picks], [("2A", 70), ("1A", 69)])

    def test_early_stop_keeps_original_slot(self):
        _, slots, _ = replay(self.caps, self.qs, self.rows[:1])
        np.testing.assert_allclose(slots, self.slots)

    def test_inconsistent_log_rejected(self):
        for bad in ([], self.rows[:1]*2, [dict(self.rows[0], target="1Z")]):
            with self.assertRaises(ValueError):
                replay(self.caps, self.qs, bad)
        self.rows[1]["world_release"][0][3] += 10
        with self.assertRaises(ValueError):
            replay(self.caps, self.qs, self.rows)
