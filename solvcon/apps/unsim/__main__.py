# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import argparse

from . import Network, simulate


def _plot(result, path):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3.8), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    times = np.arange(len(result.generated), dtype='float64') * result.dt
    roads = (result.links['west'], result.links['exit'])
    distance = 0
    for history in roads:
        edges = np.linspace(0, history.link.length, 51, dtype='float64')
        centers = (edges[1:] + edges[:-1]) / 2
        speeds = [[history.state(t, x).speed for t in times[:-1] +
                   result.dt / 2] for x in centers]
        mesh = ax.pcolormesh(times, edges + distance, speeds,
                             vmin=0, vmax=20, cmap='viridis')
        distance += history.link.length
    ax.axhline(roads[0].link.length, color='white', linestyle='--')
    ax.set(xlabel='Time (s)', ylabel='Distance from west origin (m)',
           title='Traffic speed along the west approach and exit road')
    fig.colorbar(mesh, ax=ax, label='Speed (m/s)')
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description="Run the UNsim merge case.")
    parser.add_argument('--plot', metavar='FILE',
                        help="save a time-space diagram of traffic speed")
    args = parser.parse_args()
    network = Network()
    network.add_link('west', 'west origin', 'merge', 1000)
    network.add_link('north', 'north origin', 'merge', 1000)
    network.add_link('exit', 'merge', 'destination', 1000)
    network.add_demand('west origin', 'destination', 0, 1000, 0.45)
    network.add_demand('north origin', 'destination', 400, 1000, 0.6)
    result = simulate(network, dt=5, duration=1200)
    print(f'Requested trips: {result.generated[-1]:.1f}')
    print(f'Completed trips: {result.completed[-1]:.1f}')
    print(f'Total travel time: {result.total_travel_time:.1f} vehicle-s')
    if args.plot:
        _plot(result, args.plot)


if __name__ == '__main__':
    main()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
