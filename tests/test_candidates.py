import unittest

import numpy as np

from planning.candidates import edge_distances, generate_candidates, sample_candidates
from planning.poses import transform


def flat_cap(depth=100.0):
    v, u = np.indices((11, 11)).reshape(2, -1)
    return dict(uv=np.column_stack((u, v)), camera=np.array([100, 100, 5, 5, 1]),
                world_camera=transform(np.diag([1., -1., -1.]), [0, 0, 300]),
                xyz=np.column_stack(((u-5)*depth/100, (5-v)*depth/100,
                                     np.full(len(u), 300-depth))))


class CandidateTests(unittest.TestCase):
    def test_padding_and_hole(self):
        uv = flat_cap()['uv']
        self.assertEqual(edge_distances(uv)[60], 6)
        # Missing diagonal neighbour of the centre at (5, 5).
        np.testing.assert_allclose(edge_distances(np.delete(uv, 72, axis=0))[60],
                                   np.sqrt(2))

    def test_suppression_and_clearance(self):
        uv = np.array([[1, 1], [2, 1], [4, 5], [30, 30]])
        edges = np.array([6., 5., 4., 3.])
        ids = sample_candidates(uv, edges, np.full(4, 3.), separation=5)
        self.assertEqual(ids, [0, 2])
        np.testing.assert_array_equal(edges, [6, 5, 4, 3])

    def test_depth_changes_clearance(self):
        self.assertEqual(generate_candidates(flat_cap(50)), [])
        self.assertEqual(len(generate_candidates(flat_cap(100))), 1)

    def test_flat_surface_and_world_pose(self):
        cap = flat_cap()
        q = generate_candidates(cap)[0]
        self.assertEqual(q['uv'], [5, 5])
        self.assertEqual(q['neighbors'], 81)
        self.assertEqual(q['radius_px'], 5)
        self.assertAlmostEqual(q['rms_mm'], 0.)
        self.assertAlmostEqual(q['tilt_deg'], 0.)
        np.testing.assert_allclose(np.array(q['world_contact'])[:3, 3], [0, 0, 200])
        np.testing.assert_allclose(np.array(q['world_pre'])[:3, 3], [0, 0, 250])

    def test_unequal_focal_lengths(self):
        cap = flat_cap()
        cap['camera'][1] = 150
        self.assertEqual(generate_candidates(cap), [])

    def test_insufficient_samples(self):
        self.assertEqual(generate_candidates(flat_cap(), radius_mm=0.1), [])
