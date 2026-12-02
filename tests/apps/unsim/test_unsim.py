# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import math
import unittest

from solvcon.apps import unsim


def bottleneck():
    road = unsim.Network()
    road.add_link('approach', 'origin', 'junction', 100)
    road.add_link('narrow', 'junction', 'dest', 100,
                  speed=5, jam_density=0.06)
    road.add_link('bypass', 'origin', 'dest', 700)
    road.add_demand('origin', 'dest', 0, 100, 1.1)
    return road


class TransmissionTC(unittest.TestCase):
    def test_published_merge(self):
        road = unsim.Network()
        for name in ('west', 'north'):
            road.add_link(name, name, 'junction', 1000)
        road.add_link('exit', 'junction', 'dest', 1000)
        road.add_demand('west', 'dest', 0, 1000, 0.45)
        road.add_demand('north', 'dest', 400, 1000, 0.6)
        run = unsim.simulate(road, dt=5, duration=1200)
        self.assertEqual(run.generated[-1], 810)
        self.assertEqual(run.completed[-1], 740)
        self.assertEqual(run.total_travel_time, 136825)

    def test_fractional_travel_and_demand_times(self):
        road = unsim.Network()
        road.add_link('road', 'start', 'end', 25, speed=10)
        road.add_demand('start', 'end', 0.25, 20.75, 0.2)
        run = unsim.simulate(road, dt=1, duration=30)
        link = run.links['road']
        self.assertAlmostEqual(link.entered[1], 0.15)
        self.assertEqual(link.exited[2], 0)
        self.assertAlmostEqual(link.exited[3], 0.075)
        self.assertAlmostEqual(run.completed[-1], 4.1)
        self.assertAlmostEqual(run.total_travel_time, 4.1 * 2.5)
        self.assertAlmostEqual(link.state(10, 12).density, 0.02)
        self.assertAlmostEqual(link.state(10, 12).speed, 10)

    def test_spillback_and_conservation(self):
        run = unsim.simulate(bottleneck(), dt=1, duration=180)
        link = run.links['approach']
        self.assertAlmostEqual(link.state(35, 50).flow, 0.15)
        self.assertAlmostEqual(link.state(35, 50).density, 0.17)
        self.assertAlmostEqual(link.entered[80] - link.entered[79], 0.15)
        self.assertGreater(run.queued[80], 0)
        for i, generated in enumerate(run.generated):
            on_road = sum(x.entered[i] - x.exited[i]
                          for x in run.links.values())
            self.assertAlmostEqual(generated,
                                   on_road + run.completed[i] + run.queued[i])
            for x in run.links.values():
                occupied = x.entered[i] - x.exited[i]
                self.assertGreaterEqual(occupied, -1.e-10)
                self.assertLessEqual(occupied,
                                     x.link.length * x.link.jam_density)

    def test_merge_priority_and_unused_share(self):
        road = unsim.Network()
        road.add_link('a', 'a', 'm', 400, priority=3)
        road.add_link('b', 'b', 'm', 400)
        road.add_link('exit', 'm', 'd', 100)
        road.add_demand('a', 'd', 0, 120, 0.8)
        road.add_demand('b', 'd', 0, 120, 0.8)
        run = unsim.simulate(road, dt=1, duration=220)
        for name, flow in [('a', 0.6), ('b', 0.2)]:
            curve = run.links[name].exited
            self.assertAlmostEqual(curve[41] - curve[40], flow)
        self.assertAlmostEqual(run.links['b'].exited[201] -
                               run.links['b'].exited[200], 0.8)

    def test_fifo_across_destinations(self):
        road = unsim.Network()
        road.add_link('shared', 'o', 'm', 100)
        road.add_link('left', 'm', 'left', 100)
        road.add_link('right', 'm', 'right', 100)
        road.add_demand('o', 'left', 0, 20, 1.2)
        road.add_demand('o', 'right', 20, 30, 0.4)
        run = unsim.simulate(road, dt=1, duration=70)
        self.assertAlmostEqual(run.links['right'].entered[35], 0)
        self.assertAlmostEqual(run.arrivals_by_destination['left'], 24)
        self.assertAlmostEqual(run.arrivals_by_destination['right'], 4)

    def test_time_step_and_disconnected_demand(self):
        road = bottleneck()
        with self.assertRaisesRegex(ValueError, 'time step'):
            unsim.simulate(road, dt=10, duration=100)
        road.add_link('isolated', 'elsewhere', 'island', 50)
        road.add_demand('origin', 'island', 0, 10, 0.1)
        with self.assertRaisesRegex(ValueError, 'no route'):
            unsim.simulate(road, dt=1, duration=100)


class RouteChoiceTC(unittest.TestCase):
    def test_reroute_when_short_path_fills(self):
        road = bottleneck()
        fixed = unsim.simulate(road, dt=1, duration=180)
        dynamic = unsim.simulate(road, dt=1, duration=180, routing='dynamic')
        self.assertEqual(fixed.links['bypass'].entered[-1], 0)
        self.assertEqual(dynamic.links['bypass'].entered[1], 0)
        self.assertGreater(dynamic.links['bypass'].entered[100], 0)
        self.assertGreater(dynamic.completed[-1], fixed.completed[-1])

    def test_demand_scale_gradient_with_origin_queue(self):
        road = bottleneck()
        options = dict(dt=1, duration=120)
        scale, h = 0.95, 1.e-5
        value, slope = unsim.travel_time_sensitivity(
            road, demand_scale=scale, **options)
        times = [unsim.simulate(road, demand_scale=s, **options)
                 .total_travel_time for s in (scale - h, scale, scale + h)]
        self.assertAlmostEqual(value, times[1])
        self.assertAlmostEqual(slope, (times[2] - times[0]) / (2 * h),
                               places=5)

    def test_zero_demand_right_derivative(self):
        road = unsim.Network()
        road.add_link('road', 'start', 'end', 100)
        road.add_demand('start', 'end', 0, 10, 2)
        value, slope = unsim.travel_time_sensitivity(
            road, dt=1, duration=100, demand_scale=0)
        self.assertEqual(value, 0)
        self.assertAlmostEqual(slope, 20 * 5)

    def test_logit_toll_gradient(self):
        road = unsim.Network()
        road.add_link('fast', 'o', 'd', 120)
        road.add_link('slow', 'o', 'd', 220)
        road.add_demand('o', 'd', 0, 30, 0.2)
        options = dict(dt=1, duration=100, routing='logit', temperature=8)
        toll = 1.5
        value, slope = unsim.travel_time_sensitivity(
            road, toll_link='fast', tolls={'fast': toll}, **options)
        share = 1 / (1 + math.exp((11 - 6 - toll) / 8))
        self.assertAlmostEqual(value, 6 * (6 + 5 * share))
        self.assertAlmostEqual(slope, 6 * 5 * share * (1 - share) / 8)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
