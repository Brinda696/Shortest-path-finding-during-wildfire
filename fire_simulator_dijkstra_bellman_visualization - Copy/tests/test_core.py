"""Small deterministic regression tests for the DSA wildfire prototype.
Run from the project root with: python -m unittest discover -s tests -v
"""
import unittest
import numpy as np

from fire_simulator.fire_grid import FireGrid
from fire_simulator.fire_model import update_fire
from fire_simulator.pathfinding import dijkstra_path


class CoreTests(unittest.TestCase):
    def make_grid(self, rows=5, cols=5):
        grid = FireGrid(rows, cols, 10.0)
        grid.landcover = np.full((rows, cols), 30, dtype=np.int32)
        grid.flammability = np.full((rows, cols), 0.6, dtype=np.float32)
        return grid

    def test_dijkstra_returns_route(self):
        grid = self.make_grid()
        path = dijkstra_path(
            grid, (2, 0), (2, 4), np.zeros((5, 5), dtype=np.float32),
            fire_buffer_m=0,
        )
        self.assertEqual(path[0], (2, 0))
        self.assertEqual(path[-1], (2, 4))
        self.assertTrue(all(0 <= r < 5 and 0 <= c < 5 for r, c in path))

    def test_blocked_goal_does_not_silently_move(self):
        grid = self.make_grid()
        grid.set_state(2, 4, FireGrid.BURNING)
        path = dijkstra_path(
            grid, (2, 0), (2, 4), np.zeros((5, 5), dtype=np.float32),
            fire_buffer_m=0,
        )
        self.assertEqual(path, [])

    def test_invalid_endpoint_raises(self):
        grid = self.make_grid()
        with self.assertRaises(ValueError):
            dijkstra_path(
                grid, (-1, 0), (2, 4), np.zeros((5, 5), dtype=np.float32),
                fire_buffer_m=0,
            )

    def test_set_state_keeps_progress_consistent(self):
        grid = self.make_grid()
        grid.set_state(1, 1, FireGrid.BURNED)
        self.assertEqual(int(grid.grid_state[1, 1]), FireGrid.BURNED)
        self.assertEqual(float(grid.burn_progress[1, 1]), 1.0)
        self.assertEqual(float(grid.ignition_progress[1, 1]), 0.0)

    def test_fire_update_rejects_nonpositive_dt(self):
        grid = self.make_grid()
        grid.ignite(2, 2)
        with self.assertRaises(ValueError):
            update_fire(grid, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
