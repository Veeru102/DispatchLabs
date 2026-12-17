"""Changing road conditions: schedules of congestion, incidents and closures.

:class:`TrafficSchedule` is the format. :func:`synthetic_schedule` makes a seeded, simulated
one for any graph; :func:`load_recorded` reads one built from real measurements. Every
schedule says which it is (``simulated``, ``label``), and results carry that label.
"""

from dispatch_sim.traffic.schedule import DEFAULT_EPOCH_SECONDS, TrafficSchedule
from dispatch_sim.traffic.synthetic import synthetic_profile, synthetic_schedule

__all__ = ["DEFAULT_EPOCH_SECONDS", "TrafficSchedule", "synthetic_profile", "synthetic_schedule"]
