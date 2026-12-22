import unittest
import numpy as np

from first_pick import pick_frames
from planning.poses import grasp_poses, transform_points
from planning.ranking import approach_blocked, rank_grasps, score


class FirstPickTests(unittest.TestCase):
    def setUp(self):
        pre, contact = grasp_poses(np.array([20., 30., 40.]), [.6, 0, .8])
        self.q = dict(world_pre=pre, world_contact=contact, edge_px=30,
                      radius_px=15, radius_mm=5, rms_mm=.25, tilt_deg=22.5)

    def test_midway_obstacle_in_rotated_frame(self):
        obstacles = transform_points(self.q['world_contact'], np.array([[3, 0, -40]]))
        self.assertTrue(approach_blocked(self.q, obstacles))
        self.assertIsNone(score(self.q, obstacles))

    def test_clear_and_rejected(self):
        points = transform_points(self.q['world_contact'], np.array([[6, 0, -40], [0, 0, -82]]))
        self.assertEqual(score(self.q, points), 50.)
        for update in [dict(edge_px=14), dict(tilt_deg=50), dict(rms_mm=.6)]:
            self.assertIsNone(score(dict(self.q, **update), points))

    def test_target_excluded_and_alternatives_sorted(self):
        clouds = {4: np.array([[20., 30., 40.]])}
        self.assertEqual(rank_grasps(clouds, {4: []}), [])
        ranked = rank_grasps(clouds, {4: [self.q, dict(self.q, rms_mm=.1)]})
        self.assertEqual([entry[2] for entry in ranked], ['B', 'A'])

    def test_rigid_motion_only_after_contact(self):
        points = np.array([[20., 30., 40.], [21., 31., 39.]])
        frames = list(pick_frames(points, self.q))
        for stage, pose, moved in frames:
            if stage != 'Lift':
                np.testing.assert_array_equal(moved, points)
            else:
                np.testing.assert_allclose(moved[0], pose[:3, 3])
                np.testing.assert_allclose(moved[1]-moved[0], points[1]-points[0])
        np.testing.assert_allclose(frames[-1][2], points+[30., 0., 40.])
