import unittest
import numpy as np
from perception.components import largest_component


class ComponentTests(unittest.TestCase):
    def test_diagonal_and_row_order(self):
        uv = np.array([[11, 53], [7, 30], [10, 52], [8, 30], [12, 54]])
        np.testing.assert_array_equal(largest_component(uv), [True, False, True, False, True])

    def test_solid(self):
        self.assertTrue(largest_component([[8, 20], [8, 21]]).all())

    def test_empty(self):
        self.assertEqual(largest_component(np.empty((0, 2), int)).size, 0)
