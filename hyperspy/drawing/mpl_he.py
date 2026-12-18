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

import logging
import warnings
from functools import partial
from threading import Lock

import matplotlib
from traits.api import Undefined

from hyperspy.defaults_parser import preferences
from hyperspy.drawing import image, signal1d, widgets
from hyperspy.events import Event, Events

_logger = logging.getLogger(__name__)
_lock = Lock()


def _is_widget_backend():
    backend = matplotlib.get_backend()
    # in ipympl 0.9.4/ipython 8.24, the backend name changed from ipympl to widget
    return backend.lower() in ["ipympl", "widget", "module://ipympl.backend_nbagg"]


class MPL_HyperExplorer:
    """ """

    def __init__(self):
        self.signal_data_function = None
        self.navigator_data_function = None
        # args to pass to `__call__`
        self.signal_data_function_kwargs = {}
        self.axes_manager = None
        self.signal_title = ""
        self.navigator_title = ""
        self.quantity_label = ""
        self.signal_plot = None
        self.navigator_plot = None
        self.axis = None
        self.pointer = None
        self._pointer_nav_dim = None
        self.navigation_dimensions = ()
        self.show_navigation_badge = True
        self._navigation_dimensions_axes_manager = None
        self._navigation_badge = None
        self._navigation_badge_plot = None
        self._navigation_cids = []

        self.events = Events()
        self.events.closed = Event(
            """
            Event that triggers when the figure window is closed.

            Parameters
            ----------
            obj:  SpectrumFigure instances
                The instance that triggered the event.
            """,
            arguments=["obj"],
        )

    def plot_signal(self, **kwargs):
        # This method should be implemented by the subclasses.
        # Doing nothing is good enough for signal_dimension==0 though.
        if self.axes_manager.signal_dimension == 0:
            return
        if self.signal_data_function_kwargs.get("fft_shift", False):
            self.axes_manager = self.axes_manager.deepcopy()
            for axis in self.axes_manager.signal_axes:
                axis.offset = -axis.high_value / 2.0

    def plot_navigator(self, title=None, **kwargs):
        """
        Parameters
        ----------
        title : str, optional
            Title of the navigator. The default is None.
        **kwargs : dict
            The kwargs are passed to plot method of
            :meth:`hyperspy.drawing.image.ImagePlot` or
            :meth:`hyperspy.drawing.signal1d.Signal1DLine`.

        """
        if self.axes_manager.navigation_dimension == 0:
            return
        if self.navigator_data_function is None:
            return
        if self.navigator_data_function == "slider":
            self._get_navigation_sliders()
            return
        title = title or self.signal_title + " Navigator" if self.signal_title else ""

        if len(self.navigator_data_function().shape) == 1:
            # Create the figure
            fig = kwargs.pop("fig", None)
            sf = signal1d.Signal1DFigure(
                title=title,
                # Passed to figure creation
                _on_figure_window_close=self.close,
                fig=fig,
            )
            axis = self.axes_manager.navigation_axes[0]
            sf.xlabel = "%s" % str(axis)
            if axis.units is not Undefined:
                sf.xlabel += " (%s)" % axis.units
            sf.ylabel = r"$\Sigma\mathrm{data\,over\,all\,other\,axes}$"
            sf.axis = axis
            sf.axes_manager = self.axes_manager
            self.navigator_plot = sf

            # Create a line to the left axis with the default indices
            sl = signal1d.Signal1DLine()
            sl.data_function = self.navigator_data_function

            # Set all kwargs value to the image figure before passing the rest
            # of the kwargs to plot method of the image figure
            for key in list(kwargs.keys()):
                if hasattr(sl, key):
                    setattr(sl, key, kwargs.pop(key))
            sl.set_line_properties(
                color="blue", type="step" if axis.is_uniform else "line"
            )
            # Add the line to the figure
            sf.add_line(sl)
            sf.plot()
            self.pointer.set_mpl_ax(sf.ax)
            if self.axes_manager.navigation_dimension > 1:
                self._get_navigation_sliders()
                for axis in self.axes_manager.navigation_axes[:-2]:
                    axis.events.index_changed.connect(sf.update, [])
                    self.events.closed.connect(
                        partial(axis.events.index_changed.disconnect, sf.update), []
                    )
            self.navigator_plot = sf
        elif len(self.navigator_data_function().shape) >= 2:
            # Create the figure
            imf = image.ImagePlot(
                title=title,
            )
            imf.data_function = self.navigator_data_function

            # Set all kwargs value to the image figure before passing the rest
            # of the kwargs to plot method of the image figure
            for key, value in list(kwargs.items()):
                if hasattr(imf, key):
                    setattr(imf, key, kwargs.pop(key))

            # Navigator labels
            if self.axes_manager.navigation_dimension == 1:
                imf.yaxis = self.axes_manager.navigation_axes[0]
                imf.xaxis = self.axes_manager.signal_axes[0]
            elif self.axes_manager.navigation_dimension >= 2:
                imf.yaxis = self.axes_manager.navigation_axes[1]
                imf.xaxis = self.axes_manager.navigation_axes[0]
                if self.axes_manager.navigation_dimension > 2:
                    self._get_navigation_sliders()
                    for axis in self.axes_manager.navigation_axes[2:]:
                        axis.events.index_changed.connect(imf.update, [])
                        self.events.closed.connect(
                            partial(axis.events.index_changed.disconnect, imf.update),
                            [],
                        )

            if "cmap" not in kwargs.keys() or kwargs["cmap"] is None:
                kwargs["cmap"] = preferences.Plot.cmap_navigator
            imf.plot(
                # Passed to figure creation
                _on_figure_window_close=self.close,
                # Other kwargs
                **kwargs,
            )
            self.pointer.set_mpl_ax(imf.ax)
            self.navigator_plot = imf

    def _get_navigation_sliders(self):
        try:
            self.axes_manager.gui_navigation_sliders(
                title=self.signal_title + " navigation sliders"
            )
        except (ValueError, ImportError) as e:
            _logger.warning("Navigation sliders not available. " + str(e))

    def close_navigator_plot(self):
        if self.navigator_plot:
            self.navigator_plot.close()

    @property
    def is_active(self):
        """A plot is active when it has the figure open meaning that it has
        either one of 'signal_plot' or 'navigation_plot' is not None and it
        has a attribute 'figure' which is not None.
        """
        if self.signal_plot and self.signal_plot.figure:
            return True
        elif self.navigator_plot and self.navigator_plot.figure:
            return True
        else:
            return False

    def plot(self, **kwargs):
        self._navigation_dimensions_axes_manager = self.axes_manager
        navigation_dimensions_event = self._navigation_dimensions_axes_manager.events.navigation_dimensions_changed
        if (
            self._on_navigation_dimensions_changed
            not in navigation_dimensions_event.connected
        ):
            navigation_dimensions_event.connect(
                self._on_navigation_dimensions_changed, []
            )
        # Parse the kwargs for plotting complex data
        for key in ["power_spectrum", "fft_shift"]:
            if key in kwargs:
                self.signal_data_function_kwargs[key] = kwargs.pop(key)
        if not _is_widget_backend() and "plot_style" in kwargs:
            warnings.warn(
                "The `plot_style` keyword is only used when the `ipympl` or `widget`"
                "plotting backends are used."
            )
        plot_style = kwargs.pop("plot_style", None)

        # matplotlib plotting backend
        def plot_sig_and_nav(plot_style):
            if self.pointer is None:
                pointer = self.assign_pointer()
                if pointer is not None:
                    self.pointer = pointer(self.axes_manager)
                    self.pointer.is_pointer = True
                    self.pointer.color = "red"
                    self.pointer.connect_navigate()
                self.plot_navigator(**kwargs.pop("navigator_kwds", {}))
                if pointer is not None:
                    self.events.closed.connect(self.pointer.disconnect, [])
            self.plot_signal(**kwargs)
            self._create_navigation_badge()
            self._connect_navigation_keys()
            if _is_widget_backend() and "fig" not in kwargs:
                if plot_style not in ["vertical", "horizontal", None]:
                    raise ValueError(
                        "plot_style must be one of ['vertical', 'horizontal', None]"
                    )
                if plot_style is None:
                    plot_style = preferences.Plot.widget_plot_style
                # If widgets do not already exist, we will `display` them at the end
                from IPython.display import display
                from ipywidgets.widgets import HBox, VBox

                # lock to use IPython.display.display with kernel subshells
                # See https://github.com/matplotlib/ipympl/pull/603
                with _lock:
                    if self.signal_plot is None and self.navigator_plot is not None:
                        # in case the signal is navigation only
                        display(self.navigator_plot.figure.canvas)
                    elif self.navigator_plot is None:
                        # in case the signal is signal  only
                        display(self.signal_plot.figure.canvas)
                    elif plot_style == "horizontal":
                        display(
                            HBox(
                                [
                                    self.navigator_plot.figure.canvas,
                                    self.signal_plot.figure.canvas,
                                ]
                            )
                        )
                    else:  # plot_style == "vertical":
                        display(
                            VBox(
                                [
                                    self.navigator_plot.figure.canvas,
                                    self.signal_plot.figure.canvas,
                                ]
                            )
                        )

        if _is_widget_backend() and "fig" not in kwargs:
            with matplotlib.pyplot.ioff():
                plot_sig_and_nav(plot_style)
        else:
            plot_sig_and_nav(plot_style)

    def _navigation_badge_text(self):
        if not self.navigation_dimensions:
            return ""
        nav_axes = self.axes_manager.navigation_axes
        names = [str(axis.name) for axis in nav_axes]

        def _axis_label(dimension_index):
            name = names[dimension_index]
            if name in ("", "<undefined>"):
                return f"dim {dimension_index}"
            if names.count(name) > 1:
                return f"{name} (dim {dimension_index})"
            return name

        labels = []
        if len(self.navigation_dimensions) > 0:
            labels.append(f"←/→ {_axis_label(self.navigation_dimensions[0])}")
        if len(self.navigation_dimensions) > 1:
            labels.append(f"↑/↓ {_axis_label(self.navigation_dimensions[1])}")
        return "   ".join(labels)

    def _create_navigation_badge(self):
        if not self.show_navigation_badge or not self.navigation_dimensions:
            return
        if (
            self.navigator_plot is not None
            and getattr(self.navigator_plot, "ax", None) is not None
        ):
            badge_plot = self.navigator_plot
        elif (
            self.signal_plot is not None
            and getattr(self.signal_plot, "ax", None) is not None
        ):
            badge_plot = self.signal_plot
        else:
            return
        ax = badge_plot.ax
        figure = badge_plot.get_mpl_figure()
        self._navigation_badge_plot = badge_plot
        self._navigation_badge = ax.text(
            0.99,
            0.99,
            self._navigation_badge_text(),
            transform=figure.transFigure,
            ha="right",
            va="top",
            fontsize=8,
            color="black",
            bbox={
                "facecolor": "white",
                "alpha": 0.75,
                "edgecolor": "none",
                "boxstyle": "round,pad=0.25",
            },
            zorder=10,
            clip_on=False,
            animated=figure.canvas.supports_blit,
        )
        self._navigation_badge.set_in_layout(False)
        badge_plot.render_figure()

    def _update_navigation_badge(self):
        if self._navigation_badge is None:
            return
        self._navigation_badge.set_text(self._navigation_badge_text())
        if (
            self._navigation_badge_plot is not None
            and self._navigation_badge_plot.figure is not None
        ):
            self._navigation_badge_plot.render_figure()

    def _connect_navigation_keys(self):
        if not self.axes_manager.navigation_axes:
            return
        canvases = []
        for plot in (self.signal_plot, self.navigator_plot):
            figure = getattr(plot, "figure", None)
            if figure is None:
                continue
            canvas = figure.canvas
            if all(canvas is not existing for existing in canvases):
                canvases.append(canvas)
        for canvas in canvases:
            cid = canvas.mpl_connect("key_press_event", self._on_navigation_key_press)
            self._navigation_cids.append((canvas, cid))

    def _on_navigation_dimensions_changed(self, obj=None):
        axes_manager = self._navigation_dimensions_axes_manager
        if axes_manager is None:
            return
        dimensions = axes_manager.navigation_dimensions
        if dimensions != self.navigation_dimensions:
            self.navigation_dimensions = dimensions
            self._update_navigation_badge()

    def _on_navigation_key_press(self, event):
        updated_dimensions = self.axes_manager.key_navigator(
            event, navigation_dimensions=self.navigation_dimensions
        )
        if (
            updated_dimensions is not None
            and updated_dimensions != self.navigation_dimensions
        ):
            axes_manager = self._navigation_dimensions_axes_manager
            if axes_manager is not None:
                axes_manager.navigation_dimensions = updated_dimensions

    def assign_pointer(self):
        if self.navigator_data_function is None:
            nav_dim = 0
        elif self.navigator_data_function == "slider":
            nav_dim = 0
        else:
            nav_dim = len(self.navigator_data_function().shape)

        if nav_dim == 2:  # It is an image
            if self.axes_manager.navigation_dimension > 1:
                Pointer = widgets.SquareWidget
            else:  # It is the image of a "spectrum stack"
                Pointer = widgets.HorizontalLineWidget
        elif nav_dim == 1:  # It is a spectrum
            Pointer = widgets.VerticalLineWidget
        else:
            Pointer = None
        self._pointer_nav_dim = nav_dim
        return Pointer

    def close(self):
        """
        Close the plot of the signals.

        This function is called programmatically or on matplotlib close
        callback.
        When closing, it does the following:
        1. trigger a closed event
        2. disconnect the closed event
        3. run the close method of the signal_plot and navigator_plot
        4. reset the attribute
        """
        for canvas, cid in self._navigation_cids:
            canvas.mpl_disconnect(cid)
        self._navigation_cids.clear()
        axes_manager = self._navigation_dimensions_axes_manager
        if axes_manager is not None:
            navigation_dimensions_event = (
                axes_manager.events.navigation_dimensions_changed
            )
            if (
                self._on_navigation_dimensions_changed
                in navigation_dimensions_event.connected
            ):
                navigation_dimensions_event.disconnect(
                    self._on_navigation_dimensions_changed
                )
        self._navigation_dimensions_axes_manager = None

        self.events.closed.trigger(obj=self)
        for f in self.events.closed.connected:
            self.events.closed.disconnect(f)

        for p in [self.signal_plot, self.navigator_plot]:
            if p is not None:
                p.close()

        self.navigator_plot = None
        self.signal_plot = None
        self._navigation_badge = None
        self._navigation_badge_plot = None
