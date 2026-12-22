import unittest
import numpy as np

from planning.poses import grasp_poses
from simulation.cycle import plan, simulate, tray_layout


def candidate(point, normal, error):
    pre, contact = grasp_poses(np.asarray(point), normal)
    return dict(world_pre=pre, world_contact=contact, rms_mm=error,
                tilt_deg=0., radius_mm=5., edge_px=30., radius_px=15.)


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.clouds = {1: np.array([[0.,0.,60.], [2.,2.,57.]]),
                       2: np.array([[0.,0.,25.], [2.,2.,23.]])}
        self.candidates = {k:[candidate(p[0], [0,0,1], .2 if k == 1 else .1)]
                           for k,p in self.clouds.items()}
        self.slots, _ = tray_layout(self.clouds, 2)
        self.picks = plan(self.clouds, self.candidates, self.slots)

    def test_removal_unblocks_next_grasp(self):
        self.assertEqual([p.key for p in self.picks], [1, 2])
        self.assertEqual([p.eligible for p in self.picks], [1, 1])
        self.assertEqual(len(self.clouds), 2)

    def test_no_more_grasps(self):
        self.candidates[2] = []
        self.assertEqual(len(plan(self.clouds, self.candidates, self.slots)), 1)

    def test_release_and_tray_bounds(self):
        released = {}
        for i, stage, _, pose, scene in simulate(self.clouds, self.picks, 6):
            key = self.picks[i].key
            if stage == 'Release':
                released[key] = scene[key]
                self.assertAlmostEqual(scene[key][:,2].min(), self.slots[i,2])
                np.testing.assert_allclose(scene[key][:,:2].mean(0), self.slots[i,:2])
            for k, xyz in released.items():
                np.testing.assert_allclose(scene[k], xyz)
            if stage in ('Attach','Lift','Raise','Transfer','Lower'):
                np.testing.assert_allclose(scene[key][0], pose[:3,3],atol=1e-8)
        self.assertEqual(len(released), 2)

    def test_empty_return_rotates_wrist(self):
        self.candidates[2][0] = candidate(self.clouds[2][0], [.25,0,.97], .1)
        picks = plan(self.clouds, self.candidates, self.slots)
        turns = [pose for _, phase, _, pose, _ in simulate(self.clouds,picks,6) if phase=='Return']
        self.assertTrue(turns)
        for pose in turns:
            np.testing.assert_allclose(pose[:3,:3].T @ pose[:3,:3],np.eye(3),atol=1e-8)
        np.testing.assert_allclose(turns[-1][:3,:3],picks[1].destination[:3,:3],atol=1e-8)
