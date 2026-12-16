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

import types
from unittest import mock

import matplotlib
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent
from packaging.version import Version

import hyperspy.api as hs
from hyperspy.defaults_parser import preferences
from hyperspy.drawing._widgets.rectangles import RectangleWidget, SquareWidget
from hyperspy.drawing.image import ImagePlot
from hyperspy.drawing.mpl_hse import MPL_HyperSignal1D_Explorer
from hyperspy.drawing.widget import ResizableDraggableWidgetBase


def _make_handler(klass, method_name, target):
    """Bind a real instance method to a mock object."""
    method = getattr(klass, method_name)
    setattr(target, method_name, types.MethodType(method, target))


class TestKeyHandlerPreferences:
    def test_key2switch_right_pointer_reads_preference(self):
        explorer = mock.MagicMock(right_pointer_on=False)
        _make_handler(MPL_HyperSignal1D_Explorer, "key2switch_right_pointer", explorer)

        original = preferences.Plot.key_toggle_pointer
        try:
            preferences.Plot.key_toggle_pointer = "q"

            event = mock.MagicMock(key="e")
            explorer.key2switch_right_pointer(event)
            assert explorer.right_pointer_on is False, (
                '"e" should not toggle when key_toggle_pointer is "q"'
            )

            event = mock.MagicMock(key="q")
            explorer.key2switch_right_pointer(event)
            assert explorer.right_pointer_on is True
        finally:
            preferences.Plot.key_toggle_pointer = original

    def test_image_on_key_press_contrast_reads_preference(self):
        plot = mock.MagicMock()
        plot.gui_adjust_contrast = mock.MagicMock()
        plot.toggle_norm = mock.MagicMock()
        _make_handler(ImagePlot, "on_key_press", plot)

        original = preferences.Plot.key_adjust_contrast
        try:
            preferences.Plot.key_adjust_contrast = "z"

            event = mock.MagicMock(key="h")
            plot.on_key_press(event)
            plot.gui_adjust_contrast.assert_not_called()

            event = mock.MagicMock(key="z")
            plot.on_key_press(event)
            plot.gui_adjust_contrast.assert_called_once()
        finally:
            preferences.Plot.key_adjust_contrast = original

    def test_image_on_key_press_log_reads_preference(self):
        plot = mock.MagicMock()
        plot.gui_adjust_contrast = mock.MagicMock()
        plot.toggle_norm = mock.MagicMock()
        _make_handler(ImagePlot, "on_key_press", plot)

        original = preferences.Plot.key_toggle_log
        try:
            preferences.Plot.key_toggle_log = "g"

            event = mock.MagicMock(key="l")
            plot.on_key_press(event)
            plot.toggle_norm.assert_not_called()

            event = mock.MagicMock(key="g")
            plot.on_key_press(event)
            plot.toggle_norm.assert_called_once()
        finally:
            preferences.Plot.key_toggle_log = original

    def test_signal1d_log_toggle_default_key(self):
        s = hs.signals.Signal1D(np.arange(1.0, 13.0))
        s.plot(navigator=False)
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax
        x, y = ax.transAxes.transform((0.5, 0.5))

        original = preferences.Plot.key_toggle_log
        try:
            preferences.Plot.key_toggle_log = "l"
            for expected_scale in ("log", "linear"):
                event = KeyEvent("key_press_event", canvas, key="l", x=x, y=y)
                assert event.inaxes is ax
                canvas.callbacks.process("key_press_event", event)
                assert ax.get_yscale() == expected_scale
        finally:
            preferences.Plot.key_toggle_log = original
            s._plot.close()

    def test_signal1d_log_toggle_reads_preference(self):
        s = hs.signals.Signal1D(np.arange(1.0, 13.0))
        s.plot(navigator=False)
        canvas = s._plot.signal_plot.figure.canvas
        ax = s._plot.signal_plot.ax
        x, y = ax.transAxes.transform((0.5, 0.5))

        original = preferences.Plot.key_toggle_log
        try:
            preferences.Plot.key_toggle_log = "g"
            for key, expected_scale in (("l", "linear"), ("g", "log")):
                event = KeyEvent("key_press_event", canvas, key=key, x=x, y=y)
                assert event.inaxes is ax
                canvas.callbacks.process("key_press_event", event)
                assert ax.get_yscale() == expected_scale
        finally:
            preferences.Plot.key_toggle_log = original
            s._plot.close()

    @pytest.mark.skipif(
        Version(matplotlib.__version__) < Version("3.9.0"),
        reason="Subfigures plotting requires matplotlib >= 3.9.0",
    )
    def test_signal1d_log_toggle_ignores_navigator_axes(self):
        s = hs.signals.Signal1D(np.arange(7 * 13, dtype=float).reshape(7, 13))
        original_use_subfigure = preferences.Plot.use_subfigure
        original_key_toggle_log = preferences.Plot.key_toggle_log
        try:
            preferences.Plot.use_subfigure = True
            preferences.Plot.key_toggle_log = "l"
            s.plot()
            navigator_ax = s._plot.navigator_plot.ax
            signal_ax = s._plot.signal_plot.ax
            canvas = s._plot.signal_plot.figure.canvas
            x, y = navigator_ax.transAxes.transform((0.5, 0.5))

            event = KeyEvent("key_press_event", canvas, key="l", x=x, y=y)
            assert event.inaxes is navigator_ax
            s._plot.key2toggle_log(event)
            assert signal_ax.get_yscale() == "linear"
        finally:
            preferences.Plot.use_subfigure = original_use_subfigure
            preferences.Plot.key_toggle_log = original_key_toggle_log
            if s._plot is not None:
                s._plot.close()

    def test_widget_on_key_press_increase_reads_preference(self):
        widget = mock.MagicMock()
        widget.increase_size = mock.MagicMock()
        widget.decrease_size = mock.MagicMock()
        _make_handler(ResizableDraggableWidgetBase, "on_key_press", widget)

        original = preferences.Plot.key_widget_increase
        try:
            preferences.Plot.key_widget_increase = "="

            event = mock.MagicMock(key="+")
            widget.on_key_press(event)
            widget.increase_size.assert_not_called()

            event = mock.MagicMock(key="=")
            widget.on_key_press(event)
            widget.increase_size.assert_called_once()
        finally:
            preferences.Plot.key_widget_increase = original

    def test_widget_on_key_press_decrease_reads_preference(self):
        widget = mock.MagicMock()
        widget.increase_size = mock.MagicMock()
        widget.decrease_size = mock.MagicMock()
        _make_handler(ResizableDraggableWidgetBase, "on_key_press", widget)

        original = preferences.Plot.key_widget_decrease
        try:
            preferences.Plot.key_widget_decrease = "_"

            event = mock.MagicMock(key="-")
            widget.on_key_press(event)
            widget.decrease_size.assert_not_called()

            event = mock.MagicMock(key="_")
            widget.on_key_press(event)
            widget.decrease_size.assert_called_once()
        finally:
            preferences.Plot.key_widget_decrease = original

    def test_rectangle_on_key_press_reads_preference(self):
        rect = mock.MagicMock(selected=True)
        rect._increase_xsize = mock.MagicMock()
        rect._decrease_xsize = mock.MagicMock()
        rect._increase_ysize = mock.MagicMock()
        rect._decrease_ysize = mock.MagicMock()
        _make_handler(RectangleWidget, "on_key_press", rect)

        original = preferences.Plot.key_rectangle_x_increase
        try:
            preferences.Plot.key_rectangle_x_increase = "j"

            event = mock.MagicMock(key="j")
            rect.on_key_press(event)
            rect._increase_xsize.assert_called_once()
        finally:
            preferences.Plot.key_rectangle_x_increase = original

    def test_rectangle_on_key_press_ignores_when_not_selected(self):
        rect = mock.MagicMock(selected=False)
        rect._increase_xsize = mock.MagicMock()
        _make_handler(RectangleWidget, "on_key_press", rect)

        event = mock.MagicMock(key=preferences.Plot.key_rectangle_x_increase)
        rect.on_key_press(event)
        rect._increase_xsize.assert_not_called()

    # --- jump-to-click tests ---

    def test_jump_to_click_reads_preference(self):
        """SquareWidget._onjumpclick must respect key_jump_to_click."""
        sq = mock.MagicMock(position=(5, 5))
        sq.is_pointer = True
        _make_handler(SquareWidget, "_onjumpclick", sq)

        original = preferences.Plot.key_jump_to_click
        try:
            preferences.Plot.key_jump_to_click = "ctrl"

            # Wrong key → no jump
            event_shift = mock.MagicMock(key="shift", inaxes=True)
            sq._onjumpclick(event_shift)
            assert sq.position == (5, 5), (
                "shift should not jump when key_jump_to_click=ctrl"
            )

            # Correct key → jump
            event_ctrl = mock.MagicMock(key="ctrl", inaxes=True, xdata=10, ydata=20)
            sq._onjumpclick(event_ctrl)
            assert sq.position == (10, 20), (
                "ctrl should jump when key_jump_to_click=ctrl"
            )
        finally:
            preferences.Plot.key_jump_to_click = original

    def test_jump_to_click_ignores_when_not_pointer(self):
        """_onjumpclick must be a no-op when is_pointer is False."""
        sq = mock.MagicMock(position=(5, 5))
        sq.is_pointer = False
        _make_handler(SquareWidget, "_onjumpclick", sq)

        event = mock.MagicMock(
            key=preferences.Plot.key_jump_to_click, inaxes=True, xdata=99, ydata=99
        )
        sq._onjumpclick(event)
        assert sq.position == (5, 5)

    def test_jump_to_click_ignores_when_out_of_axes(self):
        """_onjumpclick must be a no-op when event.inaxes is False."""
        sq = mock.MagicMock(position=(5, 5))
        sq.is_pointer = True
        _make_handler(SquareWidget, "_onjumpclick", sq)

        event = mock.MagicMock(
            key=preferences.Plot.key_jump_to_click, inaxes=False, xdata=99, ydata=99
        )
        sq._onjumpclick(event)
        assert sq.position == (5, 5)

    # --- rotation snap test ---

    def test_rotation_snap_reads_preference(self):
        """Line2DWidget._onmousemove snap branch must use key_rotation_snap."""

        from hyperspy.drawing._widgets.line2d import Line2DWidget

        s = hs.signals.Signal2D(np.arange(12 * 25).reshape(12, 25))
        s.plot(navigator=False)
        widget = Line2DWidget(s.axes_manager)
        widget.set_mpl_ax(s._plot.signal_plot.ax)
        initial = np.array([[2.0, 6.0], [8.0, 6.0]])
        centre = initial.mean(axis=0)
        start = np.array([10.0, 6.0])
        theta = np.deg2rad(20)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        end = centre + rotation @ (start - centre)
        end_pixels = widget.ax.transData.transform(end)

        original = preferences.Plot.key_rotation_snap
        try:
            preferences.Plot.key_rotation_snap = "alt"
            angles = {}
            for key in ("shift", "alt"):
                widget.position = initial
                widget.picked = True
                widget.func = widget.FUNC_ROTATE
                widget._drag_store = (widget.position, widget.size)
                widget._drag_start = start
                event = mock.MagicMock(
                    key=key,
                    xdata=end[0],
                    ydata=end[1],
                    x=end_pixels[0],
                    y=end_pixels[1],
                    inaxes=True,
                )

                widget._onmousemove(event)

                positions = widget.ax.transData.transform(np.array(widget.position))
                vector = positions[1] - positions[0]
                angles[key] = abs(np.degrees(np.arctan2(vector[1], vector[0])))

            np.testing.assert_allclose([angles["shift"], angles["alt"]], [20, 30])
        finally:
            preferences.Plot.key_rotation_snap = original
            s._plot.close()

    # --- model plot key handler tests ---

    def test_adjust_position_toggle_reads_preference(self):
        """Model1D._on_key_press must use key_toggle_adjust_position."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._position_widgets = {}
        model._plot_components = False
        model._plot = mock.MagicMock(is_active=True)
        _make_handler(Model1D, "_on_key_press", model)

        original = preferences.Plot.key_toggle_adjust_position
        try:
            preferences.Plot.key_toggle_adjust_position = "m"

            # Wrong key → no-op
            event = mock.MagicMock(key="a")
            model._on_key_press(event)
            model.enable_adjust_position.assert_not_called()

            # Correct key + no widgets → enable
            event = mock.MagicMock(key="m")
            model._on_key_press(event)
            model.enable_adjust_position.assert_called_once()
        finally:
            preferences.Plot.key_toggle_adjust_position = original

    def test_adjust_position_toggle_disables_when_active(self):
        """_on_key_press must disable when _position_widgets is non-empty."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._position_widgets = {"fake": [mock.MagicMock()]}
        model._plot_components = False
        model._plot = mock.MagicMock(is_active=True)
        _make_handler(Model1D, "_on_key_press", model)

        event = mock.MagicMock(key=preferences.Plot.key_toggle_adjust_position)
        model._on_key_press(event)
        model.disable_adjust_position.assert_called_once()

    def test_plot_components_toggle_reads_preference(self):
        """Model1D._on_key_press must use key_toggle_plot_components."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._position_widgets = {}
        model._plot_components = True
        model._plot = mock.MagicMock(is_active=True)
        _make_handler(Model1D, "_on_key_press", model)

        original = preferences.Plot.key_toggle_plot_components
        try:
            preferences.Plot.key_toggle_plot_components = "b"

            # Wrong key → no-op
            event = mock.MagicMock(key="w")
            model._on_key_press(event)
            model.disable_plot_components.assert_not_called()

            # Correct key + components are showing → disable
            event = mock.MagicMock(key="b")
            model._on_key_press(event)
            model.disable_plot_components.assert_called_once()
        finally:
            preferences.Plot.key_toggle_plot_components = original

    def test_plot_components_toggle_default_is_w(self):
        assert preferences.Plot.key_toggle_plot_components == "w"

    def test_plot_components_toggle_enables_when_hidden(self):
        """_on_key_press must enable when _plot_components is False."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._position_widgets = {}
        model._plot_components = False
        model._plot = mock.MagicMock(is_active=True)
        _make_handler(Model1D, "_on_key_press", model)

        event = mock.MagicMock(key=preferences.Plot.key_toggle_plot_components)
        model._on_key_press(event)
        model.enable_plot_components.assert_called_once()

    def test_residual_toggle_reads_preference(self):
        """Model1D._on_key_press must use key_toggle_residual."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._position_widgets = {}
        model._plot_components = False
        model._plot = mock.MagicMock(is_active=True)
        _make_handler(Model1D, "_on_key_press", model)

        original = preferences.Plot.key_toggle_residual
        try:
            preferences.Plot.key_toggle_residual = "z"

            # Wrong key → no-op
            event = mock.MagicMock(key="t")
            model._on_key_press(event)
            model._toggle_residual.assert_not_called()

            # Correct key → toggle
            event = mock.MagicMock(key="z")
            model._on_key_press(event)
            model._toggle_residual.assert_called_once()
        finally:
            preferences.Plot.key_toggle_residual = original

    def test_toggle_residual_creates_line_when_none(self):
        """_toggle_residual() creates a Signal1DLine when no residual line exists."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        model._residual_for_plot = mock.MagicMock()
        model._plot = mock.MagicMock(is_active=True)
        model._plot.signal_plot = mock.MagicMock()
        model._residual_line = None

        _make_handler(Model1D, "_toggle_residual", model)

        with mock.patch(
            "hyperspy.models.model1d.hyperspy.drawing.signal1d.Signal1DLine"
        ) as MockLine:
            model._toggle_residual()
            MockLine.assert_called_once()
            MockLine.return_value.set_line_properties.assert_called_once_with(
                color="green", type="line"
            )
            model._plot.signal_plot.add_line.assert_called_once_with(
                MockLine.return_value
            )
            MockLine.return_value.plot.assert_called_once()

    def test_toggle_residual_removes_line_when_exists(self):
        """_toggle_residual() closes and deletes the residual line when it exists."""
        from hyperspy.models.model1d import Model1D

        model = mock.MagicMock()
        residual_mock = mock.MagicMock()
        model._residual_line = residual_mock
        model._plot = mock.MagicMock(is_active=True)

        _make_handler(Model1D, "_toggle_residual", model)

        model._toggle_residual()
        residual_mock.close.assert_called_once()
