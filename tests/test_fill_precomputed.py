from __future__ import annotations

import numpy as np
import pytest

import boost_histogram as bh


def test_1d_equivalent_to_string_fill():
    h1 = bh.Histogram(bh.axis.StrCategory(["a", "b", "c"]))
    h2 = bh.Histogram(bh.axis.StrCategory(["a", "b", "c"]))

    h1.fill(["a", "c", "b", "a", "zzz"])  # zzz lands in overflow
    idx = np.array([0, 2, 1, 0, 3], dtype=np.int32)
    h2._hist._fill_with_precomputed(idx, precomputed_axes={0})

    assert np.array_equal(h1.view(flow=True), h2.view(flow=True))


def test_2d_mixed_values_and_indices():
    axes = (bh.axis.Regular(10, 0, 1), bh.axis.StrCategory(["a", "b"]))
    h1 = bh.Histogram(*axes)
    h2 = bh.Histogram(*axes)

    x = np.array([0.05, 0.15, 0.95, -1.0, 2.0])  # includes under/overflow
    h1.fill(x, ["a", "b", "a", "b", "a"])
    idx = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    h2._hist._fill_with_precomputed(x, idx, precomputed_axes={1})

    assert np.array_equal(h1.view(flow=True), h2.view(flow=True))


def test_weighted_fill():
    h1 = bh.Histogram(bh.axis.StrCategory(["a", "b"]), storage=bh.storage.Weight())
    h2 = bh.Histogram(bh.axis.StrCategory(["a", "b"]), storage=bh.storage.Weight())

    w = np.array([1.0, 2.0, 3.0])
    h1.fill(["a", "b", "a"], weight=w)
    h2._hist._fill_with_precomputed(
        np.array([0, 1, 0], dtype=np.int32), precomputed_axes={0}, weight=w
    )

    assert np.array_equal(h1.view(flow=True), h2.view(flow=True))


def test_boundary_indices_accepted():
    # valid indices are [0, size + overflow): two bins plus the overflow bin
    h = bh.Histogram(bh.axis.StrCategory(["a", "b"]))
    h._hist._fill_with_precomputed(np.array([0, 2], dtype=np.int32), precomputed_axes={0})
    assert h.view(flow=True).sum() == 2
    assert h.view(flow=True)[-1] == 1


@pytest.mark.parametrize("bad", [[-1], [3], [99], [0, 1, -7]])
def test_out_of_range_indices_raise(bad):
    h = bh.Histogram(bh.axis.StrCategory(["a", "b"]))
    with pytest.raises(ValueError):
        h._hist._fill_with_precomputed(np.array(bad, dtype=np.int32), precomputed_axes={0})


def test_length_mismatch_raises():
    h = bh.Histogram(bh.axis.Regular(10, 0, 1), bh.axis.StrCategory(["a", "b"]))
    with pytest.raises(ValueError):
        h._hist._fill_with_precomputed(
            np.array([0.5, 0.6, 0.7]),
            np.array([0, 1], dtype=np.int32),
            precomputed_axes={1},
        )
