# -*- coding: utf-8 -*-
# Copyright 2007-2026 The HyperSpy developers
#
# This file is part of HyperSpy.
#
# HyperSpy is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# HyperSpy is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with HyperSpy. If not, see <https://www.gnu.org/licenses/#GPL>.

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent

import hyperspy.api as hs


def _make_named_signal(signal_class, shape, names):
    signal = signal_class(np.zeros(shape))
    for axis, name in zip(signal.axes_manager.navigation_axes, names):
        axis.name = name
    return signal


def _key_event(canvas, ax, key):
    x, y = ax.transAxes.transform((0.5, 0.5))
    return KeyEvent("key_press_event", canvas, key=key, x=x, y=y)


def test_plot_navigation_dimensions_by_index_and_name():
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 7, 11, 13),
        ("alpha", "beta", "gamma", "delta"),
    )
    try:
        s.plot(navigation_dimensions=(1, 3))
        assert s._plot.navigation_dimensions == (1, 3)
        assert s._plot._navigation_badge.get_text() == "←/→ beta   ↑/↓ delta"

        s.plot(navigation_dimensions=("gamma", "alpha"))
        assert s._plot.navigation_dimensions == (2, 0)
        assert s._plot._navigation_badge.get_text() == "←/→ gamma   ↑/↓ alpha"
    finally:
        if s._plot is not None:
            s._plot.close()


def test_axes_manager_navigation_dimensions_default_and_plot_override():
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 7, 11, 13),
        ("alpha", "beta", "gamma", "delta"),
    )
    try:
        s.axes_manager.navigation_dimensions = ("beta", "gamma")
        assert s.axes_manager.navigation_dimensions == (1, 2)

        s.plot()
        assert s._plot.navigation_dimensions == (1, 2)
        assert s.axes_manager.navigation_dimensions == (1, 2)

        s.plot(navigation_dimensions=(0, 3))
        assert s._plot.navigation_dimensions == (0, 3)
        assert s.axes_manager.navigation_dimensions == (1, 2)
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_dimensions_live_update_badge_and_axes():
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 7, 11, 13),
        ("alpha", "beta", "gamma", "delta"),
    )
    try:
        s.plot(navigation_dimensions=(1, 3))
        for axis in s.axes_manager.navigation_axes:
            axis.index = 1
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert s.axes_manager.navigation_axes[1].index == 2

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "ctrl+shift+right")
        )
        assert s._plot.navigation_dimensions == (2, 3)
        assert s._plot._navigation_badge.get_text() == "←/→ gamma   ↑/↓ delta"
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_badge_updates_on_dimension_selection_in_2d():
    s = _make_named_signal(
        hs.signals.Signal2D,
        (3, 5, 7, 11),
        ("scan_x", "scan_y"),
    )
    try:
        s.plot(navigation_dimensions=(1, 0))
        assert s._plot._navigation_badge.get_text() == "←/→ scan_y   ↑/↓ scan_x"
        for axis in s.axes_manager.navigation_axes:
            axis.index = 1
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert s.axes_manager.navigation_axes[1].index == 2

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "ctrl+shift+down")
        )
        assert s._plot.navigation_dimensions == (1, 1)
        assert s._plot._navigation_badge.get_text() == "←/→ scan_y   ↑/↓ scan_y"
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_badge_fallback_names():
    s = hs.signals.Signal1D(np.zeros((5, 7, 13)))
    try:
        s.plot()
        assert s._plot._navigation_badge.get_text() == "←/→ dim 0   ↑/↓ dim 1"

        for axis in s.axes_manager.navigation_axes:
            axis.name = "duplicate"
        s.plot()
        assert (
            s._plot._navigation_badge.get_text()
            == "←/→ duplicate (dim 0)   ↑/↓ duplicate (dim 1)"
        )
    finally:
        if s._plot is not None:
            s._plot.close()


def test_single_navigation_dimension_badge_and_keys():
    s = _make_named_signal(hs.signals.Signal1D, (7, 13), ("position",))
    try:
        s.plot()
        assert s._plot.navigation_dimensions == (0,)
        assert s._plot._navigation_badge.get_text() == "←/→ position"
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax

        for key in (
            "shift+right",
            "shift+left",
            "shift+up",
            "shift+down",
            "ctrl+shift+right",
            "ctrl+shift+down",
        ):
            canvas.callbacks.process("key_press_event", _key_event(canvas, ax, key))
        assert s._plot.navigation_dimensions == (0,)
    finally:
        if s._plot is not None:
            s._plot.close()


def test_no_navigation_dimensions_no_badge():
    s = hs.signals.Signal1D(np.zeros(13))
    try:
        s.plot()
        assert s._plot.navigation_dimensions == ()
        assert s._plot._navigation_badge is None
    finally:
        if s._plot is not None:
            s._plot.close()


def test_plot_navigation_dimensions_invalid():
    s = hs.signals.Signal1D(np.zeros((5, 7, 13)))
    try:
        with pytest.raises(ValueError):
            s.plot(navigation_dimensions=("missing",))
    finally:
        if s._plot is not None:
            s._plot.close()
