from __future__ import annotations

from dispatch_sim.rng import RandomStreams, derive_seed


def test_derive_seed_is_stable_and_stream_dependent() -> None:
    assert derive_seed(42, "orders") == derive_seed(42, "orders")
    assert derive_seed(42, "orders") != derive_seed(42, "dashers")
    assert derive_seed(42, "orders") != derive_seed(43, "orders")
    # Pin the value so an accidental change to the derivation is caught.
    assert derive_seed(42, "orders") == 2522714262701973645


def test_streams_are_independent_and_reproducible() -> None:
    a = RandomStreams(1)
    b = RandomStreams(1)
    xs = [a.stream("orders").random() for _ in range(5)]
    # Drawing from a different stream in `b` first must not affect its "orders" stream.
    _ = [b.stream("dashers").random() for _ in range(50)]
    ys = [b.stream("orders").random() for _ in range(5)]
    assert xs == ys


def test_stream_is_cached_but_fresh_is_not() -> None:
    s = RandomStreams(3)
    first = s.stream("x").random()
    second = s.stream("x").random()
    assert first != second  # same object, advancing
    assert s.fresh("x").random() == first  # fresh restart
