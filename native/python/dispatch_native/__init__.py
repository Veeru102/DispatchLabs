"""Native routing core for dispatch-sim.

Contraction hierarchies (point-to-point, many-to-many, one-to-all) and a plain Dijkstra
baseline over the road graph's integer-centimetre weights. Optional: the simulation falls
back to its SciPy router when this package is not installed.
"""

from dispatch_native._core import (
    UNREACHABLE,
    UNREACHABLE_U32,
    CHQuery,
    ContractionHierarchy,
    Dijkstra,
    Graph,
)

__all__ = [
    "UNREACHABLE",
    "UNREACHABLE_U32",
    "CHQuery",
    "ContractionHierarchy",
    "Dijkstra",
    "Graph",
]


def routingkit_available() -> bool:
    """Whether this build includes the RoutingKit baseline (benchmarking only)."""
    try:
        import dispatch_native._routingkit  # noqa: F401
    except ImportError:
        return False
    return True
