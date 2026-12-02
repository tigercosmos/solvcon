# UNsim network traffic

The headless `solvcon.apps.unsim` application models traffic on directed
roads. It implements the Link Transmission Model and priority-based junctions
described in [Toru Seo's UNsim](https://github.com/toruseo/UNsim).
The [model paper](https://doi.org/10.48550/arXiv.2604.11380) describes the
upstream differentiable simulator.

## Run the merge

From a built checkout, run the two-origin merge from the upstream README.
The optional plot shows speed along the west approach and the exit road.

```sh
python3 -m solvcon.apps.unsim --plot merge.png
```

Over 1,200 seconds, 810 vehicles request a trip and 740 reach the destination.
The network accumulates 136,825 vehicle-seconds of travel time through that
horizon. This includes time spent waiting to enter and time accrued by
unfinished trips.

## Define a network

Link endpoints create nodes. Lengths are in meters, speeds in meters per
second, jam densities in vehicles per meter, and demand rates in vehicles per
second. A demand interval includes its start and excludes its end. Choose a
time step no longer than the forward and backward wave travel times on every
link. The duration must contain a whole number of time steps.

```python
from solvcon.apps.unsim import Network, simulate, travel_time_sensitivity

network = Network()
network.add_link('direct', 'origin', 'dest', length=120)
network.add_link('detour', 'origin', 'dest', length=220)
network.add_demand('origin', 'dest', start=0, end=30, flow=0.2)

options = dict(dt=1, duration=100, routing='logit', temperature=8,
               tolls={'direct': 1.5})
run = simulate(network, **options)
print(run.completed[-1])
print(run.links['direct'].state(t=10, x=60))

time, slope = travel_time_sensitivity(network, toll_link='direct', **options)
```

Each link stores cumulative entry and exit counts at times `i * dt`. Their
difference gives the number of vehicles on the link. The point state gives
flow, density, and speed. The result also records generated trips, completed
trips, the total queue at origins, and final arrivals by destination.

## Route choice and sensitivities

The default `fixed` mode uses shortest paths on empty roads. The `dynamic`
mode updates the shortest paths each step from the current mean link density.
Both add link tolls, expressed in seconds, to travel time. The `logit` mode
splits traffic among outgoing links that reduce the estimated remaining cost
to the destination. A higher temperature spreads traffic more evenly.
Queued cohorts retain their destination. At a junction, a blocked movement
holds the rest of its cohort back.

The sensitivity calculation uses scalar forward-mode automatic
differentiation. The example returns the derivative of total travel time
with respect to the direct link toll. Omit `toll_link` to differentiate with
respect to a multiplier on all demand. Interpret a slope locally. Capacity
thresholds and changes in the set of eligible routes can create kinks.
This implementation runs on the CPU. The upstream project provides the
JAX backend, GPU execution, and large-network optimization examples.

<!-- vim: set ft=markdown ff=unix fenc=utf8 et sw=2 ts=2 sts=2 tw=79: -->
