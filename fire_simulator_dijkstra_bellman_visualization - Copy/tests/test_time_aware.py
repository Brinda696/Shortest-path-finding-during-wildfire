import unittest
import numpy as np
from fire_simulator.fire_grid import FireGrid
from fire_simulator.pathfinding import (
    predict_fire_arrival_times, time_aware_dijkstra_path,
    time_aware_bellman_ford_path, route_metrics,
)

class TimeAwarePathTests(unittest.TestCase):
    def make_grid(self, rows=7, cols=7):
        grid = FireGrid(rows, cols, cell_size=10.0)
        grid.landcover = np.full((rows, cols), 30, dtype=np.int32)
        grid.flammability = np.full((rows, cols), 0.6, dtype=np.float32)
        return grid

    def test_no_fire_means_no_predicted_arrival(self):
        grid = self.make_grid()
        arrival = predict_fire_arrival_times(grid, wind_speed=0.0, wind_dir_rad=0.0)
        self.assertTrue(np.isinf(arrival).all())

    def test_fire_source_has_zero_arrival(self):
        grid = self.make_grid()
        grid.ignite(3, 3)
        arrival = predict_fire_arrival_times(grid, wind_speed=0.0, wind_dir_rad=0.0)
        self.assertEqual(arrival[3, 3], 0.0)
        self.assertTrue(np.isfinite(arrival[3, 4]))

    def test_time_aware_path_returns_route_when_no_fire(self):
        grid = self.make_grid()
        elev = np.zeros((7, 7), dtype=np.float32)
        arrival = np.full((7, 7), np.inf)
        path = time_aware_dijkstra_path(grid, (3, 0), (3, 6), elev, arrival)
        self.assertTrue(path)
        self.assertEqual(path[0], (3, 0))
        self.assertEqual(path[-1], (3, 6))

    def test_current_fire_cell_is_not_used_as_endpoint(self):
        grid = self.make_grid()
        grid.ignite(3, 0)
        elev = np.zeros((7, 7), dtype=np.float32)
        arrival = predict_fire_arrival_times(grid, wind_speed=0.0, wind_dir_rad=0.0)
        path = time_aware_dijkstra_path(grid, (3, 0), (3, 6), elev, arrival)
        self.assertEqual(path, [])

    def test_bellman_ford_matches_dijkstra_when_no_fire(self):
        grid = self.make_grid()
        elev = np.zeros((7, 7), dtype=np.float32)
        arrival = np.full((7, 7), np.inf)
        dijkstra = time_aware_dijkstra_path(grid, (3, 0), (3, 6), elev, arrival)
        bellman = time_aware_bellman_ford_path(grid, (3, 0), (3, 6), elev, arrival)
        d_cost = route_metrics(dijkstra, grid, elev)['estimated_time_s']
        b_cost = route_metrics(bellman, grid, elev)['estimated_time_s']
        self.assertTrue(dijkstra)
        self.assertTrue(bellman)
        self.assertAlmostEqual(d_cost, b_cost, places=8)

    def test_bellman_ford_respects_fire_deadline(self):
        grid = self.make_grid()
        elev = np.zeros((7, 7), dtype=np.float32)
        arrival = np.full((7, 7), np.inf)
        arrival[3, 3] = 1.0  # the direct centre cell is unsafe to enter
        path = time_aware_bellman_ford_path(
            grid, (3, 0), (3, 6), elev, arrival, safety_margin_s=0.0
        )
        self.assertTrue(path)
        self.assertNotIn((3, 3), path)

    def test_route_metrics(self):
        grid = self.make_grid()
        elev = np.zeros((7, 7), dtype=np.float32)
        metrics = route_metrics([(3, 0), (3, 1), (3, 2)], grid, elev)
        self.assertTrue(metrics['reachable'])
        self.assertAlmostEqual(metrics['distance_m'], 20.0)

if __name__ == '__main__':
    unittest.main()
