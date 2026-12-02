# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import NamedTuple
import math

from ._network import Link
from ._tangent import Tangent


class TrafficState(NamedTuple):
    flow: float
    density: float
    speed: float


def _boundary(history, t, dt):
    if t < 0:
        return 0.0, 0.0
    i = min(int(t / dt), len(history) - 2)
    flow = (history[i + 1] - history[i]) / dt
    return history[i] + flow * (t - i * dt), flow


@dataclass
class Counts:
    """Cumulative vehicles crossing each end at time i * dt."""

    link: Link
    dt: float
    entered: list = field(default_factory=lambda: [0.0])
    exited: list = field(default_factory=lambda: [0.0])

    def state(self, t, x):
        """Flow (veh/s), density (veh/m), and speed (m/s) at a point."""
        road = self.link
        if not (0 <= t <= self.dt * (len(self.entered) - 1) and
                0 <= x <= road.length):
            raise ValueError("point outside the link or simulation horizon")
        free, inflow = _boundary(self.entered, t - x / road.speed, self.dt)
        left = road.length - x
        congested, outflow = _boundary(self.exited, t - left / road.wave_speed,
                                       self.dt)
        if free <= congested + road.jam_density * left:
            return TrafficState(inflow, inflow / road.speed, road.speed)
        density = road.jam_density - outflow / road.wave_speed
        return TrafficState(outflow, density, outflow / density)


@dataclass
class Result:
    dt: float
    links: dict
    generated: list
    completed: list
    queued: list
    arrivals_by_destination: dict

    @property
    def total_travel_time(self):
        """Vehicle-seconds up to the horizon, including origin queues."""
        return self.dt * sum(g - c for g, c in
                             zip(self.generated[:-1], self.completed[:-1]))


def _lagged(history, lag):
    pos = max(0.0, len(history) - lag)
    index = int(pos)
    fraction = pos - index
    if fraction == 0:
        return history[index]
    return history[index] + fraction * (history[index + 1] - history[index])


@dataclass
class Cohort:
    remaining: float
    fractions: dict


def _enqueue(queue, volumes):
    total = sum(volumes.values())
    if total > 0:
        queue.append(Cohort(total, {d: v / total for d, v in volumes.items()
                                    if v > 0}))


@dataclass
class Sender:
    name: str | None
    queue: deque
    available: float
    priority: float


def _transfer(node, senders, turns, space, inflow, outflow, arrivals):
    # Raise all feasible incoming flows in proportion to merge priority.
    # Stop at a cohort boundary, a sending limit, or a full receiving link.
    while True:
        active = []
        rates = defaultdict(float)
        limit = math.inf
        for sender in senders:
            if not sender.queue or sender.available <= 0:
                continue
            front = sender.queue[0]
            movements = [(dest, target, share * part)
                         for dest, share in front.fractions.items()
                         for target, part in turns[dest, node].items()]
            if any(space[k] <= 0 for _, k, fraction in movements
                   if k is not None and fraction > 0):
                continue
            active.append((sender, movements))
            amount = min(front.remaining, sender.available)
            limit = min(limit, amount / sender.priority)
            for _, target, fraction in movements:
                if target is not None and fraction > 0:
                    rates[target] += sender.priority * fraction

        if not active:
            return
        for target, rate in rates.items():
            limit = min(limit, space[target] / rate)
        for target, rate in rates.items():
            if limit >= space[target] / rate:
                space[target] = 0.0
            else:
                space[target] -= limit * rate
        for sender, movements in active:
            count = limit * sender.priority
            if limit >= sender.available / sender.priority:
                sender.available = 0.0
            else:
                sender.available -= count
            if limit >= sender.queue[0].remaining / sender.priority:
                sender.queue.popleft()
            else:
                sender.queue[0].remaining -= count
            outflow[sender.name] += count
            for dest, target, fraction in movements:
                if target is None:
                    arrivals[dest] += count * fraction
                else:
                    inflow[target][dest] += count * fraction


def simulate(network, *, dt, duration, routing='fixed', temperature=60.0,
             demand_scale=1.0, tolls=None):
    """Run from empty roads. Tolls and logit temperature are in seconds."""
    if not all(math.isfinite(x) and x > 0 for x in (dt, duration)):
        raise ValueError("dt and duration must be finite and positive")
    steps = round(duration / dt)
    if steps < 1 or not math.isclose(steps * dt, duration, rel_tol=1.e-12):
        raise ValueError("duration must be a multiple of dt")
    if routing not in ('fixed', 'dynamic', 'logit'):
        raise ValueError("unknown routing mode")
    if routing == 'logit' and not (math.isfinite(temperature) and
                                   temperature > 0):
        raise ValueError("logit temperature must be finite and positive")
    if not math.isfinite(demand_scale) or demand_scale < 0:
        raise ValueError("demand scale must be finite and nonnegative")
    tolls = {} if tolls is None else tolls
    if any(k not in network.links or not math.isfinite(v) or v < 0
           for k, v in tolls.items()):
        raise ValueError("tolls require a known road and nonnegative seconds")

    links = network.links
    for link in links.values():
        if dt > link.length / max(link.speed, link.wave_speed):
            raise ValueError(f"time step too large for link {link.name}")
    counts = {k: Counts(link, dt) for k, link in links.items()}
    queues = defaultdict(deque)
    origins = {d.origin: deque() for d in network.demands}
    arrivals = {d.destination: 0.0 for d in network.demands}
    result = Result(dt, counts, [0.0], [0.0], [0.0], arrivals)
    nodes = sorted(set(origins) | set(network.incoming))

    for step in range(steps):
        supply, sending, costs = {}, {}, {}
        for k, link in links.items():
            entered, exited = counts[k].entered, counts[k].exited
            ready = _lagged(entered, link.length / (link.speed * dt))
            cleared = _lagged(exited, link.length / (link.wave_speed * dt))
            capacity = link.capacity * dt
            sending[k] = min(capacity, max(0.0, ready - exited[-1]))
            vacancies = cleared + link.jam_density * link.length - entered[-1]
            supply[k] = min(capacity, max(0.0, vacancies))
            if step == 0 or routing != 'fixed':
                occupancy = entered[-1] - exited[-1]
                costs[k] = link.travel_time(occupancy) + tolls.get(k, 0.0)
        if step == 0 or routing != 'fixed':
            temp = temperature if routing == 'logit' else None
            turns = network.turns(costs, temp)

        external = defaultdict(lambda: defaultdict(float))
        for d in network.demands:
            start = max(d.start, step * dt)
            end = min(d.end, (step + 1) * dt)
            if start < end:
                external[d.origin][d.destination] += (
                    (end - start) * d.flow * demand_scale)
        generated = sum(sum(v.values()) for v in external.values())
        for origin, volumes in external.items():
            _enqueue(origins[origin], volumes)

        inflow = defaultdict(lambda: defaultdict(float))
        outflow = defaultdict(float)
        for node in nodes:
            incoming = network.incoming.get(node, ())
            senders = [Sender(link.name, queues[link.name], sending[link.name],
                              link.priority) for link in incoming]
            if node in origins:
                senders.append(Sender(None, origins[node], math.inf, 1.0))
            _transfer(node, senders, turns, supply, inflow, outflow, arrivals)

        for k, history in counts.items():
            history.entered.append(history.entered[-1] +
                                   sum(inflow[k].values()))
            history.exited.append(history.exited[-1] + outflow[k])
            _enqueue(queues[k], inflow[k])
        result.generated.append(result.generated[-1] + generated)
        result.completed.append(sum(arrivals.values()))
        result.queued.append(max(0.0, result.queued[-1] + generated
                                 - outflow[None]))
    return result


def travel_time_sensitivity(network, *, toll_link=None, **options):
    """Return vehicle-seconds and the local slope in one simulation pass.

    Select a link toll in seconds or, by default, the network demand scale.
    At a branch boundary the slope follows the selected arithmetic branch.
    """
    if toll_link is None and options.get('demand_scale') == 0:
        # At zero load cohorts have no destination fractions. The right
        # derivative equals the slope throughout the free-flow regime.
        demand = sum(d.flow * (d.end - d.start) for d in network.demands)
        if demand > 0:
            capacity = min(link.capacity for link in network.links.values())
            scale = capacity * options['dt'] / (2 * demand)
            options['demand_scale'] = scale
            value = simulate(network, **options).total_travel_time
            return 0.0, value / scale
    if toll_link is None:
        options['demand_scale'] = Tangent(options.get('demand_scale', 1), 1)
    else:
        tolls = dict(options.get('tolls') or {})
        tolls[toll_link] = Tangent(tolls.get(toll_link, 0), 1)
        options['tolls'] = tolls
    value = simulate(network, **options).total_travel_time
    return float(value), getattr(value, 'slope', 0.0)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
