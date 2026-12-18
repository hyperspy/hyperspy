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

from unittest import mock

import matplotlib
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent
from packaging.version import Version

import hyperspy.api as hs
from hyperspy.defaults_parser import preferences
from hyperspy.drawing.image import ImagePlot
from hyperspy.drawing.signal1d import Signal1DFigure


def _make_named_signal(signal_class, shape, names):
    signal = signal_class(np.zeros(shape))
    for axis, name in zip(signal.axes_manager.navigation_axes, names):
        axis.name = name
    return signal


def _key_event(canvas, ax, key):
    x, y = ax.transAxes.transform((0.5, 0.5))
    return KeyEvent("key_press_event", canvas, key=key, x=x, y=y)


def _canvas_buffer(canvas):
    return np.asarray(canvas.buffer_rgba()).copy()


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

        s.plot(navigation_dimensions=("alpha", "gamma"))
        assert s._plot.navigation_dimensions == (0, 2)
        assert s._plot._navigation_badge.get_text() == "←/→ alpha   ↑/↓ gamma"
    finally:
        if s._plot is not None:
            s._plot.close()


def test_axes_manager_navigation_dimensions_and_plot_selection():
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

        s.axes_manager.navigation_dimensions = ("beta", "delta")
        assert s._plot.navigation_dimensions == (1, 3)
        assert s._plot._navigation_badge.get_text() == "←/→ beta   ↑/↓ delta"

        s.plot(navigation_dimensions=(0, 3))
        assert s._plot.navigation_dimensions == (0, 3)
        assert s.axes_manager.navigation_dimensions == (0, 3)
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
        assert s.axes_manager.navigation_dimensions == (2, 3)
        assert s._plot._navigation_badge.get_text() == "←/→ gamma   ↑/↓ delta"
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_badge_updates_on_dimension_selection_in_2d():
    s = _make_named_signal(
        hs.signals.Signal2D,
        (3, 5, 7, 11, 13),
        ("scan_x", "scan_y", "scan_z"),
    )
    try:
        s.plot(navigation_dimensions=(0, 2))
        assert s._plot._navigation_badge.get_text() == "←/→ scan_x   ↑/↓ scan_z"
        for axis in s.axes_manager.navigation_axes:
            axis.index = 1
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert s.axes_manager.navigation_axes[0].index == 2

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "ctrl+shift+right")
        )
        assert s._plot.navigation_dimensions == (1, 2)
        assert s.axes_manager.navigation_dimensions == (1, 2)
        assert s._plot._navigation_badge.get_text() == "←/→ scan_y   ↑/↓ scan_z"
    finally:
        if s._plot is not None:
            s._plot.close()


@pytest.mark.parametrize("navigator_kind", ["image", "line"])
def test_navigation_badge_rendered_after_dimension_selection(navigator_kind):
    if navigator_kind == "image":
        s = _make_named_signal(
            hs.signals.Signal1D,
            (3, 5, 7, 11, 13),
            ("alpha", "beta", "gamma", "delta"),
        )
        kwargs = {"navigation_dimensions": (1, 3)}
        expected_type = ImagePlot
        expected_dimensions = (2, 3)
        expected_text = "←/→ gamma   ↑/↓ delta"
    else:
        s = _make_named_signal(
            hs.signals.Signal1D,
            (3, 5, 7, 13),
            ("alpha", "beta", "gamma"),
        )
        kwargs = {
            "navigation_dimensions": (0, 1),
            "navigator": "spectrum",
        }
        expected_type = Signal1DFigure
        expected_dimensions = (1, 2)
        expected_text = "←/→ beta   ↑/↓ gamma"
    try:
        s.plot(**kwargs)
        badge_plot = s._plot._navigation_badge_plot
        assert isinstance(badge_plot, expected_type)
        badge = s._plot._navigation_badge
        canvas = badge_plot.figure.canvas
        assert badge.get_animated() is canvas.supports_blit

        if canvas.supports_blit:
            canvas.draw()
            before = _canvas_buffer(canvas)
            canvas.callbacks.process(
                "key_press_event",
                _key_event(canvas, badge_plot.ax, "ctrl+shift+right"),
            )
            after = _canvas_buffer(canvas)
            assert not np.array_equal(before, after)
        else:
            canvas.callbacks.process(
                "key_press_event",
                _key_event(canvas, badge_plot.ax, "ctrl+shift+right"),
            )

        assert s._plot.navigation_dimensions == expected_dimensions
        assert badge.get_text() == expected_text
    finally:
        if s._plot is not None:
            s._plot.close()


@pytest.mark.skipif(
    Version(matplotlib.__version__) < Version("3.9.0"),
    reason="Subfigures plotting requires matplotlib >= 3.9.0",
)
def test_navigation_fft_shift_focus_sync_and_cleanup():
    s = _make_named_signal(
        hs.signals.Signal2D,
        (3, 5, 7, 16, 16),
        ("alpha", "beta", "gamma"),
    )
    try:
        s.plot(fft_shift=True, navigation_dimensions=(0, 1))
        plot = s._plot
        assert plot.axes_manager is not s.axes_manager
        assert plot._navigation_dimensions_axes_manager is s.axes_manager
        assert plot._navigation_badge.get_text() == "←/→ alpha   ↑/↓ beta"

        s.axes_manager.navigation_dimensions = (0, 2)
        assert plot.navigation_dimensions == (0, 2)
        assert plot._navigation_badge.get_text() == "←/→ alpha   ↑/↓ gamma"

        canvas = plot.signal_plot.figure.canvas
        ax = plot.signal_plot.ax
        canvas.callbacks.process(
            "key_press_event",
            _key_event(canvas, ax, "ctrl+shift+right"),
        )
        assert plot.navigation_dimensions == (1, 2)
        assert s.axes_manager.navigation_dimensions == (1, 2)
        assert plot._navigation_badge.get_text() == "←/→ beta   ↑/↓ gamma"

        for axis in plot.axes_manager.navigation_axes:
            axis.index = 0
        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert plot.axes_manager.navigation_axes[1].index == 1
        assert plot.axes_manager.navigation_axes[0].index == 0

        callback = plot._on_navigation_dimensions_changed
        event = s.axes_manager.events.navigation_dimensions_changed
        assert callback in event.connected
        plot.close()
        assert callback not in event.connected
        assert plot._navigation_dimensions_axes_manager is None
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_subfigure_connects_one_key_handler():
    original_use_subfigure = preferences.Plot.use_subfigure
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 7, 11, 13),
        ("alpha", "beta", "gamma", "delta"),
    )
    try:
        preferences.Plot.use_subfigure = True
        s.plot(navigation_dimensions=(1, 3))
        plot = s._plot
        assert plot.signal_plot.figure.canvas is plot.navigator_plot.figure.canvas
        assert len(plot._navigation_cids) == 1
        badge_plot = plot._navigation_badge_plot
        canvas = badge_plot.figure.canvas
        canvas.callbacks.process(
            "key_press_event",
            _key_event(canvas, badge_plot.ax, "ctrl+shift+right"),
        )
        assert plot.navigation_dimensions == (2, 3)
    finally:
        preferences.Plot.use_subfigure = original_use_subfigure
        if s._plot is not None:
            s._plot.close()


def test_navigation_only_plot_handles_keys_and_disconnects():
    s = hs.signals.Signal1D(np.zeros((3, 5, 7))).transpose(signal_axes=0)
    for axis, name in zip(s.axes_manager.navigation_axes, ("alpha", "beta", "gamma")):
        axis.name = name
    try:
        s.plot(navigation_dimensions=(0, 1))
        plot = s._plot
        assert plot.signal_plot is None
        assert len(plot._navigation_cids) == 1
        badge_plot = plot._navigation_badge_plot
        canvas = badge_plot.figure.canvas
        ax = badge_plot.ax
        for axis in s.axes_manager.navigation_axes:
            axis.index = 0

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert s.axes_manager.navigation_axes[0].index == 1

        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "ctrl+shift+right")
        )
        assert plot.navigation_dimensions == (1, 2)
        assert s.axes_manager.navigation_dimensions == (1, 2)
        assert plot._navigation_badge.get_text() == "←/→ beta   ↑/↓ gamma"

        cids = [cid for _, cid in plot._navigation_cids]
        plot.close()
        assert plot._navigation_cids == []
        key_callbacks = canvas.callbacks.callbacks.get("key_press_event", {})
        assert all(cid not in key_callbacks for cid in cids)
    finally:
        if s._plot is not None:
            s._plot.close()


def test_navigation_badge_export_skips_blit_draw(tmp_path):
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 13),
        ("alpha", "beta"),
    )
    try:
        s.plot(navigation_dimensions=(0, 1))
        badge_plot = s._plot._navigation_badge_plot
        figure = badge_plot.get_mpl_figure()
        assert figure.canvas.supports_blit
        with mock.patch.object(
            badge_plot, "_draw_animated", wraps=badge_plot._draw_animated
        ) as draw_animated:
            figure.savefig(tmp_path / "navigation.png")
        draw_animated.assert_not_called()
        assert badge_plot._background is None
        assert (tmp_path / "navigation.png").stat().st_size > 0
    finally:
        if s._plot is not None:
            s._plot.close()


@pytest.mark.parametrize("navigator_kind", ["image", "line", "signal"])
def test_navigation_badge_outside_axes(navigator_kind):
    if navigator_kind == "image":
        s = _make_named_signal(
            hs.signals.Signal1D,
            (3, 5, 13),
            ("alpha", "beta"),
        )
        kwargs = {}
    elif navigator_kind == "line":
        s = _make_named_signal(
            hs.signals.Signal1D,
            (3, 5, 7, 13),
            ("alpha", "beta", "gamma"),
        )
        kwargs = {"navigator": "spectrum"}
    else:
        s = _make_named_signal(
            hs.signals.Signal2D,
            (3, 5, 7, 11),
            ("alpha", "beta"),
        )
        kwargs = {"navigator": None}
    try:
        s.plot(**kwargs)
        badge_plot = s._plot._navigation_badge_plot
        figure = badge_plot.get_mpl_figure()
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        badge_bbox = s._plot._navigation_badge.get_window_extent(renderer)
        axes_bbox = badge_plot.ax.get_window_extent(renderer)
        assert badge_bbox.y0 >= axes_bbox.y1 - 1e-6
        assert badge_bbox.x1 <= figure.bbox.x1
        assert badge_bbox.y1 <= figure.bbox.y1
    finally:
        if s._plot is not None:
            s._plot.close()


def test_plot_hide_navigation_badge():
    s = _make_named_signal(
        hs.signals.Signal1D,
        (3, 5, 7, 13),
        ("alpha", "beta", "gamma"),
    )
    try:
        s.plot(navigation_dimensions=(0, 1), show_navigation_badge=False)
        assert s._plot._navigation_badge is None
        assert s._plot._navigation_badge_plot is None
        assert s._plot.navigation_dimensions == (0, 1)

        for axis in s.axes_manager.navigation_axes:
            axis.index = 0
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax
        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "shift+right")
        )
        assert s.axes_manager.navigation_axes[0].index == 1
        canvas.callbacks.process(
            "key_press_event", _key_event(canvas, ax, "ctrl+shift+right")
        )
        assert s._plot.navigation_dimensions == (1, 2)
        assert s._plot._navigation_badge is None

        s._plot.close()
        s.plot()
        assert s._plot._navigation_badge is not None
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
        with pytest.raises(ValueError):
            s.plot(navigation_dimensions=(1, 0))
        with pytest.raises(ValueError):
            s.plot(navigation_dimensions=(1, 1))
    finally:
        if s._plot is not None:
            s._plot.close()
