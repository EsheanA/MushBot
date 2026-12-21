import unittest
import numpy as np

from perception.cloud import deproject, estimate_normal
from perception.outlier import remove_outliers
from planning.poses import transform, rotation_from_normal, grasp_poses
from simulation.attachment import attach, move_attached


class GeometryTests(unittest.TestCase):
    def test_pixel_order_and_depth(self):
        rgb = np.arange(12).reshape(2, 2, 3)
        depth = np.array([[0., 10.], [np.nan, 20.]])
        xyz, colors, uv = deproject(rgb, depth, np.ones_like(depth, bool), 2, 2, 0, 0, .1)
        np.testing.assert_allclose(xyz, [[.5, 0, 1], [1, 1, 2]])
        np.testing.assert_array_equal(colors, rgb[:, 1])
        np.testing.assert_array_equal(uv, [[1, 0], [1, 1]])

    def test_filter_and_normal(self):
        points = np.array([[x,y,250.] for x in range(-6,7) for y in range(-6,7)])
        clean, keep = remove_outliers(np.vstack([points,[0,0,900]]))
        self.assertFalse(keep[-1])
        normal, _ = estimate_normal(clean, 84)
        np.testing.assert_allclose(normal, [0,0,-1])

    def test_line_rejected(self):
        with self.assertRaises(ValueError):
            estimate_normal(np.arange(300).reshape(100,3), 50)

    def test_rotation(self):
        for n in ([0,1,0], [0,-1,0], [.6,0,-.8]):
            R = rotation_from_normal(n)
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(R), 1.)
            np.testing.assert_allclose(R[:,2], -np.array(n))

    def test_lesson_pose_and_attachment(self):
        pre, contact = grasp_poses(np.array([30,10,250]), [.6,0,-.8])
        np.testing.assert_allclose(pre[:3,3], [60,10,210])
        camera = transform(np.diag([1,-1,-1]), [0,0,300])
        pose = camera @ contact
        np.testing.assert_allclose(pose[:3,3], [30,-10,50])
        points = np.array([[30,-10,50], [38,-10,44]])
        local = attach(points, pose)
        np.testing.assert_allclose(move_attached(local, pose), points)
        np.testing.assert_allclose(move_attached(local, np.eye(4)), [[0,0,0],[10,0,0]], atol=1e-10)
