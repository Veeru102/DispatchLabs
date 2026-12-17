"""Synthetic traffic: a seeded, clearly *simulated* congestion model.

Nothing here is measured. It exists so the routing and dispatch machinery can be exercised
under conditions that change the answers (rush hours, incidents, closures) on any graph,
reproducibly. Results produced under it describe the software, not a city. The recorded
schedule (:mod:`dispatch_sim.traffic.recorded`) is the one grounded in data.

The model, deliberately simple and stated in full:

* **Speed bands** stand in for road class, which the graph does not store: free-flow speed
  below 32 km/h (local), 32-56 (collector), 56-80 (arterial), 80 and up (highway).
* **Time of day.** A congestion index ``c(h)`` in ``[0, 1]``: Gaussian peaks at 08:00 (sd
  1 h) and 17:30 (sd 1.25 h) over a daytime floor of 0.3. A band's multiplier is
  ``1 + sensitivity[band] * c(h) * region_intensity * exp(noise)``, with sensitivities 0.2,
  0.5, 0.9 and 1.4 (a highway at the height of the evening peak runs ~2.4x free flow).
* **Space.** The graph's bounding box is cut into ``regions`` x ``regions`` cells; each gets a
  fixed log-normal intensity (sd 0.35), so some districts are consistently worse. With a
  ``city_seed`` the intensities come from it alone, so days with different ``seed`` share a
  city and differ only by the day's noise, incidents and closures: the predictable and the
  unpredictable parts of traffic. :func:`synthetic_profile` averages such days.
* **Noise.** An AR(1) process per (band, region) group across epochs (0.7 carry-over,
  sd 0.15): congestion drifts rather than jumping.
* **Incidents.** Poisson in time; each slows every collector-or-larger arc within two hops
  of a random junction by 2.5-5x for 15-45 minutes.
* **Closures.** Poisson in time; each closes a random road in both directions for
  20-90 minutes. A closure is kept only if the network stays strongly connected with every
  closure overlapping it in force, so no stop ever becomes unreachable (checked on the union,
  which is conservative: removing fewer arcs cannot disconnect what more arcs did not).

Congestion multipliers are never below 1: synthetic traffic only ever slows the free-flow
times, which are themselves posted (or default) speeds from OpenStreetMap.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from dispatch_sim.traffic.schedule import (
    DEFAULT_EPOCH_SECONDS,
    TrafficSchedule,
    reverse_arcs,
    strongly_connected_without,
)

if TYPE_CHECKING:
    from dispatch_sim.geo.road import RoadGraph

BAND_EDGES_KMH = (32.0, 56.0, 80.0)
BAND_NAMES = ("local", "collector", "arterial", "highway")
SENSITIVITY = np.array([0.2, 0.5, 0.9, 1.4])


def congestion_index(hour: float) -> float:
    """How congested the network is at ``hour`` (0-24), from 0 to 1."""
    h = hour % 24.0
    am = math.exp(-0.5 * ((h - 8.0) / 1.0) ** 2)
    pm = math.exp(-0.5 * ((h - 17.5) / 1.25) ** 2)
    peak = max(am, pm)
    daytime = 0.3 if 6.5 <= h <= 21.0 else 0.05
    return min(1.0, peak + daytime * (1.0 - peak))


def speed_bands(graph: RoadGraph) -> np.ndarray:
    """Band per arc (0 local .. 3 highway), from its free-flow speed."""
    lengths = graph.lengths_cm.astype(np.float64)
    times = graph.free_flow.astype(np.float64)
    kmh = lengths / np.maximum(times, 1.0) * 3.6  # cm per cs is m/s
    return np.digitize(kmh, BAND_EDGES_KMH).astype(np.int32)


def synthetic_schedule(
    graph: RoadGraph,
    *,
    seed: int,
    duration_s: float,
    start_hour: float = 17.0,
    epoch_s: float = DEFAULT_EPOCH_SECONDS,
    incidents_per_hour: float = 4.0,
    closures_per_hour: float = 2.0,
    regions: int = 4,
    city_seed: int | None = None,
) -> TrafficSchedule:
    """A reproducible simulated schedule over ``duration_s`` seconds starting at
    ``start_hour``. Same graph and arguments, same schedule, bit for bit."""
    if graph.metric != "time":
        raise ValueError("traffic is a time metric; load the graph with metric='time'")
    rng = np.random.default_rng(seed)
    epochs = max(1, math.ceil(duration_s / epoch_s))
    starts = np.arange(epochs, dtype=np.float64) * epoch_s
    hours = start_hour + (starts + epoch_s / 2) / 3600.0

    band = speed_bands(graph)
    tails = graph.arc_tails()
    lat, lon = graph.lat[tails], graph.lon[tails]

    def cell(values: np.ndarray, extent: np.ndarray) -> np.ndarray:
        lo, hi = float(extent.min()), float(extent.max())
        scaled = (values - lo) / max(hi - lo, 1e-12) * regions
        return np.clip(scaled.astype(np.int32), 0, regions - 1)

    region = cell(lat, graph.lat) * regions + cell(lon, graph.lon)
    cells = regions * regions
    group = (band * cells + region).astype(np.int32)

    if city_seed is None:
        intensity = rng.lognormal(0.0, 0.35, cells)
    else:
        intensity = np.random.default_rng([city_seed, 0x5EED]).lognormal(0.0, 0.35, cells)
    noise = np.zeros((epochs, len(SENSITIVITY) * cells))
    noise[0] = rng.normal(0.0, 0.15 / math.sqrt(1 - 0.7**2), noise.shape[1])
    for i in range(1, epochs):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0.0, 0.15, noise.shape[1])
    group_band = np.repeat(np.arange(len(SENSITIVITY)), cells)
    group_region = np.tile(np.arange(cells), len(SENSITIVITY))
    congestion = np.array([congestion_index(h) for h in hours])
    factor = 1.0 + (
        SENSITIVITY[group_band][None, :]
        * congestion[:, None]
        * intensity[group_region][None, :]
        * np.exp(noise)
    )

    per_epoch: list[dict[int, float]] = [{} for _ in range(epochs)]

    def covered(start: float, minutes: float) -> range:
        first = int(np.searchsorted(starts, start, side="right")) - 1
        last = int(np.searchsorted(starts, start + minutes * 60.0, side="left")) - 1
        return range(max(first, 0), max(first, last) + 1)

    # Incidents: a cluster of slow arcs around a random junction.
    heads = graph.arc_heads()
    indptr = graph.arc_offsets()
    incidents = []
    for _ in range(int(rng.poisson(incidents_per_hour * duration_s / 3600.0))):
        start = float(rng.uniform(0.0, duration_s))
        minutes = float(rng.uniform(15.0, 45.0))
        slow = float(rng.uniform(2.5, 5.0))
        centre = int(rng.integers(len(graph)))
        frontier, seen = {centre}, {centre}
        for _hop in range(2):
            nxt: set[int] = set()
            for v in frontier:
                nxt.update(int(w) for w in heads[indptr[v] : indptr[v + 1]])
            frontier = nxt - seen
            seen |= nxt
        slow_arcs = [
            a
            for v in sorted(seen)
            for a in range(int(indptr[v]), int(indptr[v + 1]))
            if band[a] >= 1 and int(heads[a]) in seen
        ]
        for i in covered(start, minutes):
            for a in slow_arcs:
                per_epoch[i][a] = max(per_epoch[i].get(a, 1.0), slow)
        incidents.append(
            {"start_s": start, "minutes": minutes, "slowdown": slow, "arcs": len(slow_arcs)}
        )

    # Closures: one road, both ways, kept only if nobody is cut off.
    accepted: list[tuple[range, np.ndarray]] = []
    rejected = 0
    for _ in range(int(rng.poisson(closures_per_hour * duration_s / 3600.0))):
        start = float(rng.uniform(0.0, duration_s))
        minutes = float(rng.uniform(20.0, 90.0))
        arc = np.array([int(rng.integers(len(heads)))], dtype=np.int64)
        arcs = np.union1d(arc, reverse_arcs(graph, arc))
        span = covered(start, minutes)
        overlapping = [a for r, a in accepted if set(r) & set(span)]
        if not strongly_connected_without(graph, np.concatenate([arcs, *overlapping])):
            rejected += 1
            continue
        accepted.append((span, arcs))
        for i in span:
            for a in arcs.tolist():
                per_epoch[i][a] = math.inf

    overrides = tuple(
        (
            np.asarray(sorted(d), dtype=np.int64),
            np.asarray([d[a] for a in sorted(d)], dtype=np.float64),
        )
        for d in per_epoch
    )
    return TrafficSchedule(
        label=f"synthetic (simulated, seed {seed})",
        simulated=True,
        starts=starts,
        group=group,
        factor=factor,
        overrides=overrides,
        start_hour=start_hour,
        info={
            "source": "synthetic",
            "seed": seed,
            **({} if city_seed is None else {"city_seed": city_seed}),
            "regions": regions,
            "incidents": len(incidents),
            "closures": len(accepted),
            "closures_rejected_for_connectivity": rejected,
            "arcs_by_band": {name: int((band == i).sum()) for i, name in enumerate(BAND_NAMES)},
        },
    )


def synthetic_profile(
    graph: RoadGraph,
    *,
    city_seed: int,
    day_seeds: list[int],
    duration_s: float,
    start_hour: float = 17.0,
    epoch_s: float = DEFAULT_EPOCH_SECONDS,
    regions: int = 4,
) -> TrafficSchedule:
    """A typical day: the mean group multipliers of ``day_seeds`` days in the city
    ``city_seed``, with no incidents or closures. What a historical forecast would know,
    provided the day it is used on is not among ``day_seeds``."""
    days = [
        synthetic_schedule(
            graph,
            seed=s,
            city_seed=city_seed,
            duration_s=duration_s,
            start_hour=start_hour,
            epoch_s=epoch_s,
            regions=regions,
            incidents_per_hour=0,
            closures_per_hour=0,
        )
        for s in day_seeds
    ]
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    return TrafficSchedule(
        label=f"profile (simulated: mean of {len(days)} synthetic days)",
        simulated=True,
        starts=days[0].starts,
        group=days[0].group,
        factor=np.mean([d.factor for d in days], axis=0),
        overrides=tuple(empty for _ in range(days[0].epochs)),
        start_hour=start_hour,
        info={"source": "synthetic profile", "city_seed": city_seed, "day_seeds": day_seeds},
    )
