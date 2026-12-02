# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math

from ._tangent import exp


@dataclass(frozen=True)
class Link:
    name: str
    start: str
    end: str
    length: float
    speed: float
    wave_speed: float
    jam_density: float
    priority: float

    @property
    def capacity(self):
        return self.jam_density / (1 / self.speed + 1 / self.wave_speed)

    def travel_time(self, occupancy):
        density = occupancy / self.length
        if density <= self.capacity / self.speed:
            return self.length / self.speed
        speed = self.wave_speed * (self.jam_density / density - 1)
        return self.length / max(speed, 0.01)


@dataclass(frozen=True)
class Demand:
    origin: str
    destination: str
    start: float
    end: float
    flow: float


class Network:
    """Directed roads and time-dependent origin-destination demand."""

    def __init__(self):
        self.links = {}
        self.demands = []
        self.incoming = defaultdict(list)
        self.outgoing = defaultdict(list)

    def add_link(self, name, start, end, length, speed=20.0,
                 wave_speed=5.0, jam_density=0.2, priority=1.0):
        if not all(isinstance(s, str) and s for s in (name, start, end)):
            raise ValueError("link and node names must be nonempty strings")
        if name in self.links or start == end:
            raise ValueError("duplicate link name or self-loop")
        values = (length, speed, wave_speed, jam_density, priority)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("link parameters must be finite and positive")
        link = Link(name, start, end, *values)
        self.links[name] = link
        self.incoming[end].append(link)
        self.outgoing[start].append(link)
        return link

    def add_demand(self, origin, destination, start, end, flow):
        if origin not in self.outgoing or destination not in self.incoming:
            raise ValueError("demand endpoints must connect to roads")
        if origin == destination:
            raise ValueError("demand endpoints must differ")
        if (not all(math.isfinite(x) for x in (start, end, flow)) or
                not 0 <= start < end or flow < 0):
            raise ValueError("invalid demand interval or flow")
        self.demands.append(Demand(origin, destination, start, end, flow))

    def turns(self, costs, temperature):
        """Return next-link fractions indexed by destination and node."""
        turns = {}
        for dest in dict.fromkeys(d.destination for d in self.demands):
            distance = {dest: 0.0}
            heap = [(0.0, dest)]
            while heap:
                dist, node = heapq.heappop(heap)
                if dist > distance[node]:
                    continue
                for link in self.incoming.get(node, ()):
                    cost = dist + costs[link.name]
                    if cost < distance.get(link.start, math.inf):
                        distance[link.start] = cost
                        heapq.heappush(heap, (cost, link.start))

            for node, dist in distance.items():
                if node == dest:
                    turns[dest, node] = {None: 1.0}
                    continue
                # Decreasing distance prevents cycles within this route tree.
                options = {link.name: costs[link.name] + distance[link.end]
                           for link in self.outgoing[node]
                           if distance.get(link.end, math.inf) < dist}
                best = min(options, key=options.get)
                if temperature is None:
                    turns[dest, node] = {best: 1.0}
                else:
                    weights = {k: exp((options[best] - v) / temperature)
                               for k, v in options.items()}
                    total = sum(weights.values())
                    turns[dest, node] = {k: v / total
                                         for k, v in weights.items() if v}
        for demand in self.demands:
            if (demand.destination, demand.origin) not in turns:
                raise ValueError(f"no route from {demand.origin} "
                                 f"to {demand.destination}")
        return turns


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
