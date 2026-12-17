"""Native routing core for dispatch-sim.

Contraction hierarchies (point-to-point, many-to-many, one-to-all), customizable contraction
hierarchies for weights that change (with a nested-dissection order), exact k-nearest
neighbour indexes over a changing set of nodes, time-dependent routing (leave at and
arrive by; Dijkstra, and A* with CH-Potentials), services that answer from many threads while
the metric changes (RoutingService, TDService), and a plain Dijkstra baseline, over integer
weights (road centimetres, or centiseconds of travel time). Optional: the simulation falls
back to its SciPy router when this package is not installed.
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
    RoutingService,
    TDRouter,
    TDService,
    nested_dissection_order,
    steady_ns,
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
    "RoutingService",
    "TDRouter",
    "TDService",
    "nested_dissection_order",
    "steady_ns",
]


def routingkit_available() -> bool:
    """Whether this build includes the RoutingKit baseline (benchmarking only)."""
    try:
        import dispatch_native._routingkit  # noqa: F401
    except ImportError:
        return False
    return True
