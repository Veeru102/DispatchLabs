"""Native routing core for dispatch-sim.

Contraction hierarchies (point-to-point, many-to-many, one-to-all), customizable contraction
hierarchies for weights that change (with a nested-dissection order), exact k-nearest
neighbour indexes over a changing set of nodes, time-dependent earliest-arrival routing
(Dijkstra, and A* with CH-Potentials), and a plain Dijkstra baseline, over integer weights
(road centimetres, or centiseconds of travel time). Optional: the simulation falls back to
its SciPy router when this package is not installed.
"""

from dispatch_native._core import (
    UNREACHABLE,
    UNREACHABLE_U32,
    BucketKNN,
    CHQuery,
    ContractionHierarchy,
    CustomizableCH,
    Dijkstra,
    Graph,
    NetworkExpansionKNN,
    TDRouter,
    nested_dissection_order,
)

__all__ = [
    "UNREACHABLE",
    "UNREACHABLE_U32",
    "BucketKNN",
    "CHQuery",
    "ContractionHierarchy",
    "CustomizableCH",
    "Dijkstra",
    "Graph",
    "NetworkExpansionKNN",
    "TDRouter",
    "nested_dissection_order",
]


def routingkit_available() -> bool:
    """Whether this build includes the RoutingKit baseline (benchmarking only)."""
    try:
        import dispatch_native._routingkit  # noqa: F401
    except ImportError:
        return False
    return True
