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

import copy
import inspect
import logging
import math
import numbers
import warnings
from collections.abc import Iterable
from contextlib import contextmanager

import numpy as np
import traits.api as t
from traits.trait_errors import TraitError

import hyperspy.api as hs
from hyperspy.defaults_parser import preferences
from hyperspy.events import Event, Events
from hyperspy.exceptions import VisibleDeprecationWarning
from hyperspy.misc import array_tools, utils
from hyperspy.misc._sympy_parse import lambdify_ordered, parse_expression
from hyperspy.misc.math_tools import isfloat
from hyperspy.ui_registry import add_gui_method, get_gui

_logger = logging.getLogger(__name__)


FACTOR_DOCSTRING = """factor : float (default: 0.25)
            'factor' is an adjustable value used to determine the prefix of
            the units. The product `factor * scale * size` is passed to the
            pint `to_compact` method to determine the prefix."""


class ndindex_nat(np.ndindex):
    def __next__(self):
        return super().__next__()[::-1]


def create_axis(**kwargs):
    """Creates a uniform, a non-uniform axis or a functional axis depending on
    the kwargs provided. If `axis` or  `expression` are provided, a non-uniform
    or a functional axis is created, respectively. Otherwise a uniform axis is
    created, which can be defined by `scale`, `size` and `offset`.

    Alternatively, the offset_index of the offset channel can be specified.

    Parameters
    ----------
    axis : iterable of values (list, tuple or 1D numpy array) (optional)
    expression : Component function in SymPy text expression format (str) (optional)
    offset : float (optional)
    scale : float (optional)
    size : number of channels (optional)

    Returns
    -------
    A DataAxis, FunctionalDataAxis or a UniformDataAxis

    """
    if "axis" in kwargs.keys():  # non-uniform axis
        axis_class = DataAxis
    elif "expression" in kwargs.keys():  # Functional axis
        axis_class = FunctionalDataAxis
    else:  # if not argument is provided fall back to uniform axis
        axis_class = UniformDataAxis
    return axis_class(**kwargs)


class UnitConversion:
    """
    Parent class containing unit conversion functionalities of
    Uniform Axis.

    Parameters
    ----------
    offset : float
        The first value of the axis vector.
    scale : float
        The spacing between axis points.
    size : int
        The number of points in the axis.
    """

    def __init__(self, units=None, scale=1.0, offset=0.0):
        if units is None:
            units = t.Undefined
        self.units = units
        self.scale = scale
        self.offset = offset

    def _ignore_conversion(self, units):
        if units == t.Undefined:
            return True
        try:
            hs._ureg(units)
        except Exception:
            warnings.warn(f"Unit {units} not supported for conversion. Nothing done.")
            return True
        return False

    def _convert_compact_units(self, factor=0.25, inplace=True):
        """
        Convert units to "human-readable" units, which means with a
        convenient prefix.

        Parameters
        ----------
        %s
        """
        if self._ignore_conversion(self.units):
            return
        scale = self.scale * hs._ureg(self.units)
        scale_size = factor * scale * self.size
        converted_units = "{:~}".format(scale_size.to_compact().units)
        return self._convert_units(converted_units, inplace=inplace)

    _convert_compact_units.__doc__ %= FACTOR_DOCSTRING

    def _get_value_from_value_with_units(self, value):
        if self.units is t.Undefined:
            raise ValueError(
                "Units conversion can't be perfomed "
                f"because the axis '{self}' doesn't have "
                "units."
            )
        value = hs._ureg.parse_expression(value)
        if not hasattr(value, "units"):
            raise ValueError(f"`{value}` should contain an units.")

        return float(value.to(self.units).magnitude)

    def _convert_units(self, converted_units, inplace=True):
        if self._ignore_conversion(converted_units) or self._ignore_conversion(
            self.units
        ):
            return
        scale_pint = self.scale * hs._ureg(self.units)
        offset_pint = self.offset * hs._ureg(self.units)
        scale = float(scale_pint.to(hs._ureg(converted_units)).magnitude)
        offset = float(offset_pint.to(hs._ureg(converted_units)).magnitude)
        units = "{:~}".format(scale_pint.to(hs._ureg(converted_units)).units)
        if inplace:
            self.scale = scale
            self.offset = offset
            self.units = units
        else:
            return scale, offset, units

    def convert_to_units(self, units=None, inplace=True, factor=0.25):
        """
        Convert the scale and the units of the current axis. If the unit
        of measure is not supported by the pint library, the scale and units
        are not modified.

        Parameters
        ----------
        units : {str | None}
            Default = None
            If str, the axis will be converted to the provided units.
            If `"auto"`, automatically determine the optimal units to avoid
            using too large or too small numbers. This can be tweaked by the
            `factor` argument.
        inplace : bool
            If `True`, convert the axis in place. if `False` return the
            `scale`, `offset` and `units`.
        %s
        """
        if units is None:
            out = self._convert_compact_units(factor, inplace=inplace)
        else:
            out = self._convert_units(units, inplace=inplace)
        return out

    convert_to_units.__doc__ %= FACTOR_DOCSTRING

    def _get_quantity(self, attribute="scale"):
        if attribute == "scale" or attribute == "offset":
            units = self.units
            if units == t.Undefined:
                units = ""
            return getattr(self, attribute) * hs._ureg(units)
        else:
            raise ValueError(
                "`attribute` argument can only take the `scale` or the `offset` value."
            )

    def _set_quantity(self, value, attribute="scale"):
        if attribute == "scale" or attribute == "offset":
            units = "" if self.units == t.Undefined else self.units
            if isinstance(value, str):
                value = hs._ureg.parse_expression(value)
            if isinstance(value, numbers.Real):
                warnings.warn(
                    "Setting a quantity using a number is deprecated "
                    "and will be removed in HyperSpy 3.0. "
                    "The current units will be used.",
                    VisibleDeprecationWarning,
                    stacklevel=2,
                )
                value = value * hs._ureg(units)

            # to be consistent, we also need to convert the other one
            # (scale or offset) when both units differ.
            if value.units != units and value.units != "" and units != "":
                other = "offset" if attribute == "scale" else "scale"
                other_quantity = self._get_quantity(other).to(value.units)
                setattr(self, other, float(other_quantity.magnitude))

            self.units = "{:~}".format(value.units)
            setattr(self, attribute, float(value.magnitude))
        else:
            raise ValueError(
                "`attribute` argument can only take the `scale` or the `offset` value."
            )

    @property
    def units(self):
        return self._units

    @units.setter
    def units(self, s):
        if s == "":
            self._units = t.Undefined
        self._units = s


@add_gui_method(toolkey="hyperspy.DataAxis")
class BaseDataAxis(t.HasTraits):
    """Parent class defining common attributes for all DataAxis classes.

    Parameters
    ----------
    name : str, optional
        Name string by which the axis can be accessed. `<undefined>` if not set.
    units : str, optional
         String for the units of the axis vector. `<undefined>` if not set.
    navigate : bool, optional
        True for a navigation axis. Default False (signal axis).
    is_binned : bool, optional
        True if data along the axis is binned. Default False.
    """

    name = t.Str()
    units = t.Str()
    size = t.CInt()
    low_value = t.Float()
    high_value = t.Float()
    value = t.Range("low_value", "high_value")
    low_index = t.Int(0)
    high_index = t.Int()
    slice = t.Instance(slice)
    navigate = t.Bool(False)
    is_binned = t.Bool(False)
    index = t.Range("low_index", "high_index")
    axis = t.Array()

    def __init__(
        self,
        index_in_array=None,
        name=None,
        units=None,
        navigate=False,
        is_binned=False,
        **kwargs,
    ):
        super().__init__()
        if name is None:
            name = t.Undefined
        if units is None:
            units = t.Undefined

        self.events = Events()
        if "_type" in kwargs:
            _type = kwargs.get("_type")
            if _type != self.__class__.__name__:
                raise ValueError(
                    f"The passed `_type` ({_type}) of axis is "
                    "inconsistent with the given attributes."
                )
        _name = self.__class__.__name__
        self.events.index_changed = Event(
            """
            Event that triggers when the index of the `{}` changes

            Triggers after the internal state of the `{}` has been
            updated.

            Parameters
            ----------
            obj : The {} that the event belongs to.
            index : The new index
            """.format(_name, _name, _name),
            arguments=["obj", "index"],
        )
        self.events.value_changed = Event(
            """
            Event that triggers when the value of the `{}` changes

            Triggers after the internal state of the `{}` has been
            updated.

            Parameters
            ----------
            obj : The {} that the event belongs to.
            value : The new value
            """.format(_name, _name, _name),
            arguments=["obj", "value"],
        )

        self._suppress_value_changed_trigger = False
        self._suppress_update_value = False
        self.name = name
        self.units = units
        self.low_index = 0

        self.index = 0
        self.navigate = navigate
        self.is_binned = is_binned
        self.axes_manager = None
        self._is_uniform = False

        # The slice must be updated even if the default value did not
        # change to correctly set its value.
        self._do_update_slice(self.navigate)

    @property
    def is_uniform(self):
        return self._is_uniform

    @t.observe("index")
    def _index_changed(self, event=None):
        self.events.index_changed.trigger(obj=self, index=self.index)
        if not self._suppress_update_value:
            new_value = self.axis[self.index]
            if new_value != self.value:
                self.value = new_value

    @t.observe("value")
    def _value_changed(self, event=None):
        old_index = self.index
        new_index = self.value2index(event.new)
        if old_index != new_index:
            self.index = new_index
            if event.new == self.axis[self.index]:
                self.events.value_changed.trigger(obj=self, value=event.new)
        else:
            new_value = self.index2value(new_index)
            if new_value == event.old:
                self._suppress_value_changed_trigger = True
                try:
                    self.value = new_value
                finally:
                    self._suppress_value_changed_trigger = False

            elif new_value == event.new and not self._suppress_value_changed_trigger:
                self.events.value_changed.trigger(obj=self, value=event.new)

    @property
    def index_in_array(self):
        if self.axes_manager is not None:
            return self.axes_manager._axes.index(self)
        else:
            raise AttributeError(
                "This {} does not belong to an AxesManager"
                " and therefore its index_in_array attribute "
                " is not defined".format(self.__class__.__name__)
            )

    @property
    def index_in_axes_manager(self):
        if self.axes_manager is not None:
            return self.axes_manager._get_axes_in_natural_order().index(self)
        else:
            raise AttributeError(
                "This {} does not belong to an AxesManager"
                " and therefore its index_in_array attribute "
                " is not defined".format(self.__class__.__name__)
            )

    def _get_positive_index(self, index):
        # To be used with re
        if index < 0:
            index = self.size + index
            if index < 0:
                raise IndexError("index out of bounds")
        return index

    def _get_index(self, value):
        if isfloat(value):
            return self.value2index(value)
        else:
            return value

    def _get_array_slices(self, slice_):
        """Returns a slice to slice the corresponding data axis.

        Parameters
        ----------
        slice_ : {float, int, slice}

        Returns
        -------
        my_slice : slice

        """
        if isinstance(slice_, slice):
            if not self.is_uniform and isfloat(slice_.step):
                raise ValueError("Float steps are only supported for uniform axes.")

        v2i = self.value2index

        if isinstance(slice_, slice):
            start = slice_.start
            stop = slice_.stop
            step = slice_.step
        else:
            if isfloat(slice_):
                start = v2i(slice_)
            else:
                start = self._get_positive_index(slice_)
            stop = start + 1
            step = None

        start = self._parse_value(start)
        stop = self._parse_value(stop)
        step = self._parse_value(step)

        if isfloat(step):
            step = int(round(step / self.scale))

        if isfloat(start):
            try:
                start = v2i(start)
            except ValueError:
                if start > self.high_value:
                    # The start value is above the axis limit
                    raise IndexError(
                        "Start value above axis high bound for  axis %s."
                        "value: %f high_bound: %f"
                        % (repr(self), start, self.high_value)
                    )
                else:
                    # The start value is below the axis limit,
                    # we slice from the start.
                    start = None
        if isfloat(stop):
            try:
                stop = v2i(stop)
            except ValueError:
                if stop < self.low_value:
                    # The stop value is below the axis limits
                    raise IndexError(
                        "Stop value below axis low bound for  axis %s."
                        "value: %f low_bound: %f" % (repr(self), stop, self.low_value)
                    )
                else:
                    # The stop value is below the axis limit,
                    # we slice until the end.
                    stop = None

        if step == 0:
            raise ValueError("slice step cannot be zero")

        return slice(start, stop, step)

    def _slice_me(self, slice_):
        raise NotImplementedError("This method must be implemented by subclasses")

    def _get_name(self):
        name = (
            self.name
            if self.name is not t.Undefined
            else ("Unnamed " + utils.ordinal(self.index_in_axes_manager))
            if self.axes_manager is not None
            else "Unnamed"
        )
        return name

    def __repr__(self):
        text = "<%s axis, size: %i" % (
            self._get_name(),
            self.size,
        )
        if self.navigate is True:
            text += ", index: %i" % self.index
        text += ">"
        return text

    def __str__(self):
        return self._get_name() + " axis"

    @t.observe("size")
    def update_index_bounds(self, event):
        self.high_index = self.size - 1

    @t.observe("axis")
    def _update_bounds(self, event):
        if len(self.axis) != 0:
            self.low_value, self.high_value = (self.axis.min(), self.axis.max())

    @t.observe("navigate")
    def _update_slice(self, event):
        self._do_update_slice(event.new)

    def _do_update_slice(self, value):
        if value is False:
            self.slice = slice(None)
        else:
            self.slice = None

    def get_axis_dictionary(self):
        return {
            "_type": self.__class__.__name__,
            "name": _parse_axis_attribute(self.name),
            "units": _parse_axis_attribute(self.units),
            "navigate": self.navigate,
            "is_binned": self.is_binned,
        }

    def copy(self):
        return self.__class__(**self.get_axis_dictionary())

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        cp = self.copy()
        return cp

    def _parse_value_from_string(self, value):
        """Return calibrated value from a suitable string"""
        if len(value) == 0:
            raise ValueError("Cannot index with an empty string")
        # Starting with 'rel', it must be relative slicing
        elif value.startswith("rel"):
            try:
                relative_value = float(value[3:])
            except ValueError:
                raise ValueError("`rel` must be followed by a number in range [0, 1].")
            if relative_value < 0 or relative_value > 1:
                raise ValueError("Relative value must be in range [0, 1]")
            value = self.low_value + relative_value * (self.high_value - self.low_value)
        # if first character is a digit, try unit conversion
        # otherwise we don't support it
        elif value[0].isdigit():
            if self.is_uniform:
                value = self._get_value_from_value_with_units(value)
            else:
                raise ValueError("Unit conversion is only supported for uniform axis.")
        else:
            raise ValueError(f"`{value}` is not a suitable string for slicing.")

        return value

    def _parse_value(self, value):
        """Convert the input to calibrated value if string, otherwise,
        return the same value."""
        if isinstance(value, str):
            value = self._parse_value_from_string(value)
        elif isinstance(value, (list, tuple, np.ndarray)) or utils.is_dask_array(value):
            value = np.asarray(value)
            if value.dtype.type is np.str_:
                value = np.array([self._parse_value_from_string(v) for v in value])
        return value

    def value2index(self, value, rounding=round):
        """Return the closest index/indices to the given value(s) if between the axis limits.

        Parameters
        ----------
        value : float or numpy.ndarray
            The value(s) for which to find the closest index/indices.
        rounding : callable
            Handling of values between two axis points:

            - If ``rounding=round``, use round-half-away-from-zero strategy to find closest value.
            - If ``rounding=math.floor``, round to the next lower value.
            - If ``rounding=math.ceil``, round to the next higher value.

        Returns
        -------
        int or numpy array
            The closest index/indices to the given value(s).

        Raises
        ------
        ValueError
            If value is out of bounds or contains out of bounds values (array).
            If value is NaN or contains NaN values (array).
        """
        if value is None:
            return None
        else:
            value = np.asarray(value)

        # Should evaluate on both arrays and scalars. Raises error if there are
        # nan values in array
        if np.all((value >= self.low_value) * (value <= self.high_value)):
            # Only if all values will evaluate correctly do we implement rounding
            # function. Rounding functions will strictly operate on numpy arrays
            # and only evaluate self.axis - v input, v a scalar within value.
            if rounding is round:
                # Use argmin(abs) which will return the closest value
                # rounding_index = lambda x: np.abs(x).argmin()
                index = array_tools.numba_closest_index_round(self.axis, value).astype(
                    int
                )
            elif rounding is math.ceil:
                # Ceiling means finding index of the closest xi with xi - v >= 0
                # we look for argmin of strictly non-negative part of self.axis-v.
                # The trick is to replace strictly negative values with +np.inf
                index = array_tools.numba_closest_index_ceil(self.axis, value).astype(
                    int
                )
            elif rounding is math.floor:
                # flooring means finding index of the closest xi with xi - v <= 0
                # we look for armgax of strictly non-positive part of self.axis-v.
                # The trick is to replace strictly positive values with -np.inf
                index = array_tools.numba_closest_index_floor(self.axis, value).astype(
                    int
                )
            else:
                raise ValueError(
                    "Non-supported rounding function. Use "
                    "`round`, `math.ceil` or `math.floor`."
                )
            # initialise the index same dimension as input, force type to int
            # index = np.empty_like(value,dtype=int)
            # assign on flat, iterate on flat.
            # for i,v in enumerate(value):
            # index.flat[i] = rounding_index(self.axis - v)
            # Squeezing to get a scalar out if scalar in. See squeeze doc
            return np.squeeze(index)[()]
        else:
            raise ValueError(
                f"The value {value} is out of the limits "
                f"[{self.low_value:.3g}-{self.high_value:.3g}] of the "
                f'"{self._get_name()}" axis.'
            )

    def index2value(self, index):
        if utils.is_dask_array(index):
            index = index.compute()
        if isinstance(index, np.ndarray):
            return self.axis[index.ravel()].reshape(index.shape)
        else:
            return self.axis[index]

    def value_range_to_indices(self, v1, v2):
        """Convert the given range to index range.

        When a value is out of the axis limits, the endpoint is used instead.
        `v1` must be preceding `v2` in the axis values

          - if the axis scale is positive, it means v1 < v2
          - if the axis scale is negative, it means v1 > v2

        Parameters
        ----------
        v1, v2 : float
            The end points of the interval in the axis units.

        Returns
        -------
        i1 : int
            The index corresponding to the start of the interval [v1, v2].
        i2 : int
            The index corresponding to the end of the interval [v1, v2].
        """
        i1, i2 = 0, self.size - 1
        error_message = "Wrong order of the values: for axis with"
        if self._is_increasing_order:
            if v1 is not None and v2 is not None and v1 > v2:
                raise ValueError(
                    f"{error_message} increasing order, v2 ({v2}) "
                    f"must be greater than v1 ({v1})."
                )

            if v1 is not None and self.low_value < v1 <= self.high_value:
                i1 = self.value2index(v1)
            if v2 is not None and self.high_value > v2 >= self.low_value:
                i2 = self.value2index(v2)
        else:
            if v1 is not None and v2 is not None and v1 < v2:
                raise ValueError(
                    f"{error_message} decreasing order: v1 ({v1}) "
                    f"must be greater than v2 ({v2})."
                )

            if v1 is not None and self.high_value > v1 >= self.low_value:
                i1 = self.value2index(v1)
            if v2 is not None and self.low_value < v2 <= self.high_value:
                i2 = self.value2index(v2)
        return i1, i2

    def update_from(self, axis, attributes):
        """Copy values of specified axes fields from the passed AxesManager.

        Parameters
        ----------
        axis : :class:`~hyperspy.axes.BaseDataAxis`
            The instance to use as a source for values.
        attributes : iterable of str
            The name of the attribute to update. If the attribute does not
            exist in either of the AxesManagers, an AttributeError will be
            raised.

        Returns
        -------
        bool
            True if any changes were made, otherwise False.
        """
        any_changes = False
        changed = {}
        for f in attributes:
            a, b = getattr(self, f), getattr(axis, f)
            cond = np.allclose(a, b) if isinstance(a, np.ndarray) else a == b
            if not cond:
                changed[f] = getattr(axis, f)
        if len(changed) > 0:
            self.trait_set(**changed)
            any_changes = True
        return any_changes

    def convert_to_uniform_axis(self, keep_bounds=True, log_scale_error=True):
        """
        Convert to an uniform axis.

        Parameters
        ----------
        keep_bounds : bool
            If ``True``, the first and last value of the axis will not be changed.
            The new scale is calculated by substracting the last value by the first
            value and dividing by the number of intervals.
            If ``False``, the scale and offset are calculated using
            :meth:`numpy.polynomial.polynomial.Polynomial.fit`, which minimises
            the scale difference over the whole axis range but the bounds of
            the axis can change (in some cases quite significantly, in particular when the
            interval width is changing continuously). Default is ``True``.
        log_scale_error : bool
            If ``True``, the maximum scale error will be logged as INFO.
            Default is ``True``.

        Examples
        --------
        Using ``keep_bounds=True`` (default):

        >>> s = hs.data.luminescence_signal(uniform=False)
        >>> print(s.axes_manager)
        <Axes manager, axes: (|1024)>
                    Name |   size |  index |  offset |   scale |  units
        ================ | ====== | ====== | ======= | ======= | ======
        ---------------- | ------ | ------ | ------- | ------- | ------
                  Energy |   1024 |      0 | non-uniform axis |     eV
        >>> s.axes_manager[-1].convert_to_uniform_axis(keep_bounds=True)
        >>> print(s.axes_manager)
        <Axes manager, axes: (|1024)>
                    Name |   size |  index |  offset |   scale |  units
        ================ | ====== | ====== | ======= | ======= | ======
        ---------------- | ------ | ------ | ------- | ------- | ------
                  Energy |   1024 |      0 |     1.6 |  0.0039 |     eV

        Using ``keep_bounds=False``:

        >>> s = hs.data.luminescence_signal(uniform=False)
        >>> print(s.axes_manager)
        <Axes manager, axes: (|1024)>
                    Name |   size |  index |  offset |   scale |  units
        ================ | ====== | ====== | ======= | ======= | ======
        ---------------- | ------ | ------ | ------- | ------- | ------
                  Energy |   1024 |      0 | non-uniform axis |     eV
        >>> s.axes_manager[-1].convert_to_uniform_axis(keep_bounds=False)
        >>> print(s.axes_manager)
        <Axes manager, axes: (|1024)>
                    Name |   size |  index |  offset |   scale |  units
        ================ | ====== | ====== | ======= | ======= | ======
        ---------------- | ------ | ------ | ------- | ------- | ------
                  Energy |   1024 |      0 |     1.1 |  0.0033 |     eV

        See Also
        --------
        hyperspy.api.signals.BaseSignal.interpolate_on_axis

        Notes
        -----
        The function only converts the axis type and doesn't interpolate
        the data itself - see :meth:`~.api.signals.BaseSignal.interpolate_on_axis`
        to interpolate data on a uniform axis.
        """
        indices = np.arange(self.size)
        if keep_bounds:
            scale = (self.axis[-1] - self.axis[0]) / (self.size - 1)
            offset = self.axis[0]
        else:
            # polyfit minimize the error over the whole axis
            offset, scale = np.polynomial.Polynomial.fit(
                indices, self.axis, deg=1
            ).convert()
        d = self.get_axis_dictionary()
        axes_manager = self.axes_manager
        if "axis" in d:
            del d["axis"]
        if len(self.axis) > 1 and log_scale_error:
            scale_err = np.max(self.axis - (scale * indices + offset))
            _logger.info("The maximum scale error is {}.".format(scale_err))
        d["_type"] = "UniformDataAxis"
        d["size"] = self.size
        self.__class__ = UniformDataAxis
        self.__init__(**d, scale=scale, offset=offset)
        self.axes_manager = axes_manager

    @property
    def _is_increasing_order(self):
        """
        Determine if the axis has an increasing, decreasing order or no order
        at all.

        Returns
        -------
        True if order is increasing, False if order is decreasing, None
        otherwise.

        """
        steps = self.axis[1:] - self.axis[:-1]
        if np.all(steps > 0):
            return True
        elif np.all(steps < 0):
            return False
        else:
            # the axis is not ordered
            return None


class DataAxis(BaseDataAxis):
    """DataAxis class for a non-uniform axis defined through an ``axis`` array.

    The most flexible type of axis, where the axis points are directly given by
    an array named ``axis``. As this can be any array, the property
    ``is_uniform`` is automatically set to ``False``.

    Parameters
    ----------
    axis : numpy array or list
        The array defining the axis points.

    Examples
    --------
    Sample dictionary for a `DataAxis`:

    >>> dict0 = {'axis': np.arange(11)**2}
    >>> s = hs.signals.Signal1D(np.ones(12), axes=[dict0])
    >>> s.axes_manager[0].get_axis_dictionary()
    {'_type': 'DataAxis',
    'name': None,
    'units': None,
    'navigate': False,
    'is_binned': False,
    'axis': array([  0,   1,   4,   9,  16,  25,  36,  49,  64,  81, 100])}
    """

    def __init__(
        self,
        index_in_array=None,
        name=None,
        units=None,
        navigate=False,
        is_binned=False,
        axis=[1],
        **kwargs,
    ):
        super().__init__(
            index_in_array=index_in_array,
            name=name,
            units=units,
            navigate=navigate,
            is_binned=is_binned,
            **kwargs,
        )
        self.axis = axis
        self.update_axis()

    def _slice_me(self, slice_):
        """Returns a slice to slice the corresponding data axis and set the
        axis accordingly.

        Parameters
        ----------
        slice_ : {int, slice}

        Returns
        -------
        my_slice : slice

        """
        my_slice = self._get_array_slices(slice_)
        self.axis = self.axis[my_slice]
        self.update_axis()
        return my_slice

    def update_axis(self):
        """Set the value of an axis. The axis values need to be ordered.

        Raises
        ------
        ValueError
            If the axis values are not ordered.
        """
        if len(self.axis) > 1:
            if isinstance(self.axis, list):
                self.axis = np.asarray(self.axis)
            if self._is_increasing_order is None:
                raise ValueError("The non-uniform axis needs to be ordered.")
        self.size = len(self.axis)

    def get_axis_dictionary(self):
        d = super().get_axis_dictionary()
        d.update({"axis": self.axis})
        return d

    def calibrate(self, *args, **kwargs):
        raise TypeError("This function works only for uniform axes.")

    def update_from(self, axis, attributes=None):
        """Copy values of specified axes fields from the passed AxesManager.

        Parameters
        ----------
        axis : :class:`~hyperspy.axes.DataAxis`
            The instance to use as a source for values.
        attributes : iterable of str
            The name of the attribute to update. If the attribute does not
            exist in either of the AxesManagers, an AttributeError will be
            raised. If ``None``, ``units`` will be updated.

        Returns
        -------
        bool
            True if any changes were made, otherwise False.
        """
        if attributes is None:
            attributes = ["axis"]
        return super().update_from(axis, attributes)

    def crop(self, start=None, end=None):
        """Crop the axis in place.

        Parameters
        ----------
        start : int, float, or None
            The beginning of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.
        end : int, float, or None
            The end of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.
        """

        slice_ = self._get_array_slices(slice(start, end))
        self.axis = self.axis[slice_]
        self.size = len(self.axis)


class FunctionalDataAxis(BaseDataAxis):
    """DataAxis class for a non-uniform axis defined through an ``expression``.

    A `FunctionalDataAxis` is defined based on an ``expression`` that is
    evaluated to yield the axis points. The `expression` is a function defined
    as a ``string`` using the `SymPy <https://docs.sympy.org/latest/tutorial/intro.html>`_
    text expression format. An example would be ``expression = a / x + b``.
    Expressions are parsed with a restricted parser that accepts arithmetic,
    comparison and boolean operators and a subset of SymPy functions; any
    other function name raises an error.
    Any variables in the expression, in this case ``a`` and ``b`` must be
    defined as additional attributes of the axis. The property ``is_uniform``
    is automatically set to ``False``.

    .. note::

       If you use HyperSpy ``<2.6.0``, do not load files containing untrusted
       expressions. In affected versions, these expressions can execute Python
       during axis construction, including with ``lazy=True``. Upgrade to
       HyperSpy 2.6.0 or newer. Upgrading closes the code-execution issue; it
       does not bound the time or memory an expression may consume.
       See :ref:`trust-and-resource-limits`.

    ``x`` itself is an instance of `BaseDataAxis`. By default, it will be a
    `UniformDataAxis` with ``offset = 0`` and ``scale = 1`` of the given
    ``size``. However, it can also be initialized with custom ``offset`` and
    ``scale`` values. Alternatively, it can be a non-uniform `DataAxis`.

    Parameters
    ----------
    expression : str
        SymPy mathematical expression defining the axis.
    x : BaseDataAxis
        Defines x-values at which `expression` is evaluated.
    **parameters : dict
        Values for the variables in ``expression``. Each value must be a
        finite real number.

    Raises
    ------
    ValueError
        If a value in ``parameters`` is not a finite real number or cannot
        be represented as a finite float64 value. The error message names
        the parameter.

    Notes
    -----
    Parameter values are validated at construction. Integers and NumPy
    real scalars are kept as given, so integer parameters keep their type
    through save/load round-trips; other accepted numerics
    (:class:`fractions.Fraction`, finite :class:`decimal.Decimal` values, and
    finite SymPy real-number constants) are converted to ``float``. Boolean
    and NumPy boolean values, NaN and infinite values, complex values,
    strings and bytes, None, non-numeric objects, and ragged or nested
    sequences are rejected. :class:`fractions.Fraction`, NumPy real scalars,
    finite :class:`decimal.Decimal` values, and finite SymPy real-number
    constants are accepted, although ``Decimal`` and SymPy ``NumberSymbol``
    objects are not registered with Python's numeric abstract base classes.
    Integers or fractions too large for float64 are rejected.

    Invalid objects passed as ``x`` continue to raise the informative Traits
    ``TraitError``. Direct assignment to :attr:`~.component.Parameter.value`
    likewise retains its Traits type validation, while still accepting NaN
    and infinite values for deliberate NaN-masking workflows.

    Examples
    --------
    Sample dictionary for a FunctionalDataAxis:

    >>> dict0 = {'expression': 'a / (x + 1) + b', 'a': 100, 'b': 10, 'size': 500}
    >>> s = hs.signals.Signal1D(np.ones(500), axes=[dict0])
    >>> s.axes_manager[0].get_axis_dictionary()
    {'_type': 'FunctionalDataAxis',
    'name': None,
    'units': None,
    'navigate': False,
    'is_binned': False,
    'expression': 'a / (x + 1) + b',
    'size': 500,
    'x': {'_type': 'UniformDataAxis',
      'name': None,
      'units': None,
      'navigate': False,
      'is_binned': False,
      'size': 500,
      'scale': 1.0,
      'offset': 0.0},
    'a': 100,
    'b': 10}
    """

    def __init__(
        self,
        expression,
        x=None,
        index_in_array=None,
        name=None,
        units=None,
        navigate=False,
        size=1,
        is_binned=False,
        **parameters,
    ):
        super().__init__(
            index_in_array=index_in_array,
            name=name,
            units=units,
            navigate=navigate,
            is_binned=is_binned,
            **parameters,
        )
        import sympy

        # These trait needs to added dynamically to be removed when necessary
        self.add_trait("x", t.Instance(BaseDataAxis))
        if x is None:
            if size is t.Undefined:
                raise ValueError("Please provide either `x` or `size`.")
            self.x = UniformDataAxis(scale=1, offset=0, size=size)
        else:
            if isinstance(x, dict):
                self.x = create_axis(**x)
            else:
                self.x = x
                self.size = self.x.size
        self._expression = expression
        if "_type" in parameters:
            del parameters["_type"]
        # Compile function
        expr = parse_expression(self._expression)
        variables = ["x"]
        expr_parameters = [
            symbol for symbol in expr.free_symbols if symbol.name not in variables
        ]
        if set(parameters) != set([parameter.name for parameter in expr_parameters]):
            raise ValueError(
                "The values of the following expression parameters "
                f"must be given as keywords: {set(expr_parameters) - set(parameters)}"
            )
        expr_parameters.sort(key=lambda symbol: symbol.name)
        self._function_parameter_names = tuple(p.name for p in expr_parameters)
        function = lambdify_ordered([sympy.Symbol("x")] + expr_parameters, expr.evalf())
        function_signature = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in ("x",) + self._function_parameter_names
            ]
        )

        def _function(*args, **kwargs):
            """Evaluate the compiled function with user-facing argument names."""
            bound = function_signature.bind(*args, **kwargs)
            return function(*bound.args)

        self._function = _function
        # Deferred (function-local) import to avoid import cycles: axes.py
        # is imported very early and _validation pulls in sympy lazily.
        from hyperspy.misc._validation import validate_finite_real

        for parameter in parameters.keys():
            # Validate every value, then keep integers and NumPy real
            # scalars unchanged so that integer parameters keep their type
            # through save/load round-trips (the saved dictionary reads this
            # trait default raw). The remaining accepted numerics (Fraction,
            # Decimal, SymPy constants) cannot be broadcast by the compiled
            # expression, so they are converted to ``float``. Validation still
            # closes the file-load route because create_axis dispatches here
            # with values read from disk.
            original = parameters[parameter]
            validate_finite_real(original, parameter)
            if not isinstance(original, (int, float, np.integer, np.floating)):
                original = float(original)
            parameters[parameter] = original
            self.add_trait(parameter, t.CFloat(parameters[parameter]))
        self.parameters_list = list(parameters.keys())
        self.update_axis()
        self.observe(self.update_axis, self.parameters_list)

    def update_axis(self, event=None):
        self.axis = self._function(
            self.x.axis,
            *[getattr(self, name) for name in self._function_parameter_names],
        )
        # Set not valid values to np.nan
        self.axis[np.logical_not(np.isfinite(self.axis))] = np.nan
        self.size = len(self.axis)

    def update_from(self, axis, attributes=None):
        """Copy values of specified axes fields from the passed AxesManager.

        Parameters
        ----------
        axis : :class:`~hyperspy.axes.FunctionalDataAxis`
            The instance to use as a source for values.
        attributes : iterable of str or None
            A list of the name of the attribute to update. If an attribute does not
            exist in either of the AxesManagers, an AttributeError will be
            raised. If None, the parameters of `expression` are updated.

        Returns
        -------
        bool
            A boolean indicating whether any changes were made.
        """
        if attributes is None:
            attributes = self.parameters_list + ["_expression", "x"]
        return super().update_from(axis, attributes)

    def calibrate(self, *args, **kwargs):
        raise TypeError("This function works only for uniform axes.")

    def get_axis_dictionary(self):
        d = super().get_axis_dictionary()
        d["expression"] = self._expression
        d.update(
            {
                "size": _parse_axis_attribute(self.size),
            }
        )
        d.update(
            {
                "x": self.x.get_axis_dictionary(),
            }
        )
        for kwarg in self.parameters_list:
            d[kwarg] = getattr(self, kwarg)
        return d

    def convert_to_non_uniform_axis(self):
        """Convert to a non-uniform axis."""
        d = super().get_axis_dictionary()
        axes_manager = self.axes_manager
        d["_type"] = "DataAxis"
        self.__class__ = DataAxis
        self.__init__(**d, axis=self.axis)
        del self._expression
        del self._function
        self.remove_trait("x")
        self.axes_manager = axes_manager

    def crop(self, start=None, end=None):
        """Crop the axis in place.

        Parameters
        ----------
        start : int, float, or None
            The beginning of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.
        end : int, float, or None
            The end of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.

        Note
        ----
        When cropping an axis with descending axis values based on the axis
        calibration, the `start`/`end` tuple also has to be in descending
        order.
        """

        slice_ = self._get_array_slices(slice(start, end))
        self.x.crop(start=slice_.start, end=slice_.stop)
        self.size = self.x.size
        self.update_axis()

    crop.__doc__ = DataAxis.crop.__doc__

    def _slice_me(self, slice_):
        """Returns a slice to slice the 'x' vector of the corresponding
        functional data axis and set the axis accordingly.

        Parameters
        ----------
        slice_ : {float, int, slice}

        Returns
        -------
        my_slice : slice

        """
        my_slice = self._get_array_slices(slice_)
        self.x._slice_me(my_slice)
        self.update_axis()
        return my_slice


class UniformDataAxis(BaseDataAxis, UnitConversion):
    """DataAxis class for a uniform axis defined through a ``scale``, an
    ``offset`` and a ``size``.

    The most common type of axis. It is defined by the ``offset``, ``scale``
    and ``size`` parameters, which determine the `initial value`, `spacing` and
    `length` of the axis, respectively. The actual ``axis`` array is
    automatically calculated from these three values. The ``UniformDataAxis``
    is a special case of the ``FunctionalDataAxis`` defined by the function
    ``scale * x + offset``.

    Parameters
    ----------
    offset : float
        The first value of the axis vector.
    scale : float
        The spacing between axis points.
    size : int
        The number of points in the axis.

    Examples
    --------
    Sample dictionary for a `UniformDataAxis`:

    >>> dict0 = {'offset': 300, 'scale': 1, 'size': 500}
    >>> s = hs.signals.Signal1D(np.ones(500), axes=[dict0])
    >>> s.axes_manager[0].get_axis_dictionary() # doctest: +SKIP
    {'_type': 'UniformDataAxis',
     'name': <undefined>,
     'units': <undefined>,
     'navigate': False,
     'size': 500,
     'scale': 1.0,
     'offset': 300.0}
    """

    def __init__(
        self,
        index_in_array=None,
        name=None,
        units=None,
        navigate=False,
        size=1,
        scale=1.0,
        offset=0.0,
        is_binned=False,
        **kwargs,
    ):
        super().__init__(
            index_in_array=index_in_array,
            name=name,
            units=units,
            navigate=navigate,
            is_binned=is_binned,
            **kwargs,
        )
        # These traits need to added dynamically to be removed when necessary
        self.add_trait("scale", t.CFloat)
        self.add_trait("offset", t.CFloat)
        self.scale = scale
        self.offset = offset
        self.size = size
        self.update_axis()
        self._is_uniform = True
        self.observe(self.update_axis, ["scale", "offset", "size"])

    def _slice_me(self, _slice):
        """Returns a slice to slice the corresponding data axis and
        change the offset and scale of the UniformDataAxis accordingly.

        Parameters
        ----------
        _slice : {float, int, slice}

        Returns
        -------
        my_slice : slice
        """
        my_slice = self._get_array_slices(_slice)
        start, step = my_slice.start, my_slice.step

        if start is None:
            if step is None or step > 0:
                start = 0
            else:
                start = self.size - 1
        self.offset = self.index2value(start)
        if step is not None:
            self.scale *= step
        self.size = len(self.axis[my_slice])
        return my_slice

    def get_axis_dictionary(self):
        d = super().get_axis_dictionary()
        d.update({"size": self.size, "scale": self.scale, "offset": self.offset})
        return d

    def value2index(self, value, rounding=round):
        """Return the closest index/indices to the given value(s) if between the axis limits.

        Parameters
        ----------
        value : float, str, numpy.ndarray
            If string, should either be a calibrated unit like "20nm"
            or a relative slicing like "rel0.2".
        rounding : callable
            Handling of values intermediate between two axis points:
            If ``rounding=round``, use python's standard round-half-to-even strategy to find closest value.
            If ``rounding=math.floor``, round to the next lower value.
            If ``rounding=math.ceil``, round to the next higher value.

        Returns
        -------
        int or numpy.ndarray
            The closest index/indices to the given value(s).

        Raises
        ------
        ValueError
            If value is out of bounds or contains out of bounds values (array).
            If value is NaN or contains NaN values (array).
            If value is incorrectly formatted str or contains incorrectly
            formatted str (array).
        """

        if value is None:
            return None

        value = self._parse_value(value)

        multiplier = 1e12
        index = (
            1 / multiplier * np.trunc((value - self.offset) / self.scale * multiplier)
        )

        if rounding is round:
            # When value are negative, we need to use half away from zero
            # approach on the index, because the index is always positive
            index = np.where(
                value >= 0 if np.sign(self.scale) > 0 else value < 0,
                array_tools.round_half_towards_zero(index, decimals=0),
                array_tools.round_half_away_from_zero(index, decimals=0),
            )
        else:
            if rounding is math.ceil:
                rounding = np.ceil
            elif rounding is math.floor:
                rounding = np.floor

            index = rounding(index)

        if isinstance(value, np.ndarray):
            if np.isnan(value).any():
                raise ValueError("The value can't be 'Not a Number'.")
            index = index.astype(int)
            if np.all(self.size > index) and np.all(index >= 0):
                return index
            else:
                raise ValueError("One of the values is out of the axis limits")
        else:
            index = int(index)
            if self.size > index >= 0:
                return index
            else:
                raise ValueError("The value is out of the axis limits")

    def update_axis(self, event=None):
        self.axis = self.offset + self.scale * np.arange(self.size)

    def calibrate(self, value_tuple, index_tuple, modify_calibration=True):
        scale = (value_tuple[1] - value_tuple[0]) / (index_tuple[1] - index_tuple[0])
        offset = value_tuple[0] - scale * index_tuple[0]
        if modify_calibration is True:
            self.offset = offset
            self.scale = scale
        else:
            return offset, scale

    def update_from(self, axis, attributes=None):
        """Copy values of specified axes fields from the passed AxesManager.

        Parameters
        ----------
        axis : :class:`~hyperspy.axes.UniformDataAxis`
            The UniformDataAxis instance to use as a source for values.
        attributes : iterable of str or None
            The name of the attribute to update. If the attribute does not
            exist in either of the AxesManagers, an AttributeError will be
            raised. If `None`, `scale`, `offset` and `units` are updated.

        Returns
        -------
        bool
            A boolean indicating whether any changes were made.
        """
        if attributes is None:
            attributes = ["scale", "offset", "size"]
        return super().update_from(axis, attributes)

    def crop(self, start=None, end=None):
        """Crop the axis in place.
        Parameters
        ----------
        start : int, float, or None
            The beginning of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.
        end : int, float, or None
            The end of the cropping interval. If type is ``int``,
            the value is taken as the axis index. If type is ``float`` the index
            is calculated using the axis calibration. If `start`/`end` is
            ``None`` the method crops from/to the low/high end of the axis.
        """
        if start is None:
            start = 0
        if end is None:
            end = self.size
        # Use `_get_positive_index` to support reserved indexing
        i1 = self._get_positive_index(self._get_index(start))
        i2 = self._get_positive_index(self._get_index(end))

        self.offset = self.index2value(i1)
        self.size = i2 - i1
        self.update_axis()

    crop.__doc__ = DataAxis.crop.__doc__

    @property
    def scale_as_quantity(self):
        """
        Get the scale as a :class:`pint.Quantity` object. It can be set
        using a :class:`pint.Quantity` or a string, e.g. "0.1 nm".
        If string, it will parse using
        :meth:`pint.facets.plain.GenericPlainRegistry.parse_expression`.
        """
        return self._get_quantity("scale")

    @scale_as_quantity.setter
    def scale_as_quantity(self, value):
        self._set_quantity(value, "scale")

    @property
    def offset_as_quantity(self):
        """
        Get the offset as a :class:`pint.Quantity` object. It can be set
        using a :class:`pint.Quantity` or a string, e.g. "0.1 nm".
        If string, it will parse using
        :meth:`pint.facets.plain.GenericPlainRegistry.parse_expression`.
        """
        return self._get_quantity("offset")

    @offset_as_quantity.setter
    def offset_as_quantity(self, value):
        self._set_quantity(value, "offset")

    def convert_to_functional_data_axis(
        self, expression, units=None, name=None, **kwargs
    ):
        d = super().get_axis_dictionary()
        axes_manager = self.axes_manager
        if units:
            d["units"] = units
        if name:
            d["name"] = name
        d.update(kwargs)
        this_kwargs = self.get_axis_dictionary()
        d["_type"] = "FunctionalDataAxis"
        # Validate the complete conversion before mutating this axis or its traits.
        FunctionalDataAxis(expression=expression, x=UniformDataAxis(**this_kwargs), **d)
        self.remove_trait("scale")
        self.remove_trait("offset")
        self.__class__ = FunctionalDataAxis
        self.__init__(expression=expression, x=UniformDataAxis(**this_kwargs), **d)
        self.axes_manager = axes_manager

    def convert_to_non_uniform_axis(self):
        d = super().get_axis_dictionary()
        axes_manager = self.axes_manager
        self.__class__ = DataAxis
        d["_type"] = "DataAxis"
        self.remove_trait("scale")
        self.remove_trait("offset")
        self.__init__(**d, axis=self.axis)
        self.axes_manager = axes_manager


def _serpentine_iter(shape):
    """Similar to np.ndindex, but yields indices
    in serpentine pattern, like snake game.
    Takes shape in hyperspy order, not numpy order.

    Code by Stackoverflow user Paul Panzer,
    from https://stackoverflow.com/questions/57366966/

    Note that the [::-1] reversing is necessary to iterate first along
    the x-direction on multidimensional navigators.
    """
    shape = shape[::-1]
    N = len(shape)
    idx = N * [0]
    drc = N * [1]
    while True:
        yield (*idx,)[::-1]
        for j in reversed(range(N)):
            if idx[j] + drc[j] not in (-1, shape[j]):
                idx[j] += drc[j]
                break
            drc[j] *= -1
        else:  # pragma: no cover
            break


def _flyback_iter(shape):
    "Classic flyback scan pattern generator which yields indices in similar fashion to np.ndindex. Takes shape in hyperspy order, not numpy order."
    shape = shape[::-1]

    class ndindex_reversed(np.ndindex):
        def __next__(self):
            return super().__next__()[::-1]

    return ndindex_reversed(shape)


@add_gui_method(toolkey="hyperspy.AxesManager")
class AxesManager(t.HasTraits):
    """Contains and manages the data axes.

    It supports indexing, slicing, subscripting and iteration. As an iterator,
    iterate over the navigation coordinates returning the current indices.
    It can only be indexed and sliced to access the DataAxis objects that it
    contains. Standard indexing and slicing follows the "natural order" as in
    Signal, i.e. [nX, nY, ...,sX, sY,...] where `n` indicates a navigation axis
    and `s` a signal axis. In addition, AxesManager supports indexing using
    complex numbers a + bj, where b can be one of 0, 1, 2 and 3 and a valid
    index. If b is 3, AxesManager is indexed using the order of the axes in the
    array. If b is 1(2), indexes only the navigation(signal) axes in the
    natural order. In addition AxesManager supports subscription using
    axis name.

    Attributes
    ----------
    signal_axes, navigation_axes : list
        Contain the corresponding DataAxis objects

    coordinates, indices, iterpath

    Examples
    --------

    Create a spectrum with random data

    >>> s = hs.signals.Signal1D(np.random.random((2,3,4,5)))
    >>> s.axes_manager
    <Axes manager, axes: (4, 3, 2|5)>
                Name |   size |  index |  offset |   scale |  units
    ================ | ====== | ====== | ======= | ======= | ======
         <undefined> |      4 |      0 |       0 |       1 | <undefined>
         <undefined> |      3 |      0 |       0 |       1 | <undefined>
         <undefined> |      2 |      0 |       0 |       1 | <undefined>
    ---------------- | ------ | ------ | ------- | ------- | ------
         <undefined> |      5 |      0 |       0 |       1 | <undefined>
    >>> s.axes_manager[0]
    <Unnamed 0th axis, size: 4, index: 0>
    >>> s.axes_manager[3j]
    <Unnamed 2nd axis, size: 2, index: 0>
    >>> s.axes_manager[1j]
    <Unnamed 0th axis, size: 4, index: 0>
    >>> s.axes_manager[2j]
    <Unnamed 3rd axis, size: 5>
    >>> s.axes_manager[1].name = "y"
    >>> s.axes_manager["y"]
    <y axis, size: 3, index: 0>
    >>> for i in s.axes_manager:
    ...     print(i, s.axes_manager.indices)
    (0, 0, 0) (0, 0, 0)
    (1, 0, 0) (1, 0, 0)
    (2, 0, 0) (2, 0, 0)
    (3, 0, 0) (3, 0, 0)
    (3, 1, 0) (3, 1, 0)
    (2, 1, 0) (2, 1, 0)
    (1, 1, 0) (1, 1, 0)
    (0, 1, 0) (0, 1, 0)
    (0, 2, 0) (0, 2, 0)
    (1, 2, 0) (1, 2, 0)
    (2, 2, 0) (2, 2, 0)
    (3, 2, 0) (3, 2, 0)
    (3, 2, 1) (3, 2, 1)
    (2, 2, 1) (2, 2, 1)
    (1, 2, 1) (1, 2, 1)
    (0, 2, 1) (0, 2, 1)
    (0, 1, 1) (0, 1, 1)
    (1, 1, 1) (1, 1, 1)
    (2, 1, 1) (2, 1, 1)
    (3, 1, 1) (3, 1, 1)
    (3, 0, 1) (3, 0, 1)
    (2, 0, 1) (2, 0, 1)
    (1, 0, 1) (1, 0, 1)
    (0, 0, 1) (0, 0, 1)
    """

    _axes = t.List(BaseDataAxis)
    _step = t.Int(1)

    def __init__(self, axes_list):
        super().__init__()
        self.events = Events()
        self.events.indices_changed = Event(
            """
            Event that triggers when the indices of the `AxesManager` changes

            Triggers after the internal state of the `AxesManager` has been
            updated.

            Parameters
            ----------
            obj : The AxesManager that the event belongs to.
            """,
            arguments=["obj"],
        )
        self.events.any_axis_changed = Event(
            """
            Event that trigger when the space defined by the axes transforms.

            Specifically, it triggers when one or more of the following
            attributes changes on one or more of the axes:
                `offset`, `size`, `scale`

            Parameters
            ----------
            obj : The AxesManager that the event belongs to.
            """,
            arguments=["obj"],
        )
        self.events.navigation_dimensions_changed = Event(
            """
            Event that triggers when the navigation dimensions controlled by
            the arrow keys change.

            Parameters
            ----------
            obj : The AxesManager that the event belongs to.
            """,
            arguments=["obj"],
        )

        self._navigation_dimensions = None
        # Remove all axis for cases, we reinitiliase the AxesManager
        if self._axes:
            self.remove(self._axes)
        self.create_axes(axes_list)

        self._update_attributes()
        self._update_trait_handlers()
        self.iterpath = "serpentine"
        self._ragged = False

    @property
    def ragged(self):
        return self._ragged

    def _update_trait_handlers(self, remove=False):
        from traits.observation.api import trait as trait_expr

        things = {
            self._on_index_changed: trait_expr("_axes").list_items().trait("index"),
            self._on_slice_changed: trait_expr("_axes").list_items().trait("slice"),
            self._on_size_changed: trait_expr("_axes").list_items().trait("size"),
            self._on_scale_changed: trait_expr("_axes")
            .list_items()
            .trait("scale", optional=True),
            self._on_offset_changed: trait_expr("_axes")
            .list_items()
            .trait("offset", optional=True),
        }

        for k, v in things.items():
            self.observe(k, v, remove=remove)

    def _get_positive_index(self, axis):
        if axis < 0:
            axis += len(self._axes)
            if axis < 0:
                raise IndexError("index out of bounds")
        return axis

    def _array_indices_generator(self):
        shape = (
            self.navigation_shape[::-1]
            if self.navigation_size > 0
            else [
                1,
            ]
        )
        return np.ndindex(*shape)

    def _am_indices_generator(self):
        shape = (
            self.navigation_shape
            if self.navigation_size > 0
            else [
                1,
            ]
        )[::-1]
        return ndindex_nat(*shape)

    def __getitem__(self, y):
        """x.__getitem__(y) <==> x[y]"""
        if isinstance(y, str) or not np.iterable(y):
            if y == "nav":
                axes = self.navigation_axes
            elif y == "sig":
                axes = self.signal_axes
            else:
                return self[(y,)][0]
        else:
            axes = [self._axes_getter(ax) for ax in y]
        _, indices = np.unique([_id for _id in map(id, axes)], return_index=True)
        ans = utils.TupleSA(axes[i] for i in sorted(indices))
        return ans

    def _axes_getter(self, y):
        if isinstance(y, BaseDataAxis):
            if y in self._axes:
                return y
            else:
                raise ValueError(f"{y} is not in {self}")
        if isinstance(y, str):
            axes = list(self._get_axes_in_natural_order())
            while axes:
                axis = axes.pop()
                if y == axis.name:
                    return axis
            raise ValueError("There is no DataAxis named %s" % y)
        elif (
            isfloat(y.real)
            and not y.real.is_integer()
            or isfloat(y.imag)
            and not y.imag.is_integer()
        ):
            raise TypeError(
                "axesmanager indices must be integers, complex integers or strings"
            )
        if y.imag == 0:  # Natural order
            return self._get_axes_in_natural_order()[y]
        elif y.imag == 3:  # Array order
            # Array order
            return self._axes[int(y.real)]
        elif y.imag == 1:  # Navigation natural order
            #
            return self.navigation_axes[int(y.real)]
        elif y.imag == 2:  # Signal natural order
            return self.signal_axes[int(y.real)]
        else:
            raise IndexError(
                "axesmanager imaginary part of complex indices must be 0, 1, 2 or 3"
            )

    def __getslice__(self, i=None, j=None):
        """x.__getslice__(i, j) <==> x[i:j]"""
        return self._get_axes_in_natural_order()[i:j]

    def _get_axes_in_natural_order(self):
        return self.navigation_axes + self.signal_axes

    @property
    def _navigation_shape_in_array(self):
        return self.navigation_shape[::-1]

    @property
    def _signal_shape_in_array(self):
        return self.signal_shape[::-1]

    @property
    def shape(self):
        nav_shape = self.navigation_shape if self.navigation_shape != (0,) else tuple()
        sig_shape = self.signal_shape if self.signal_shape != (0,) else tuple()
        return nav_shape + sig_shape

    @property
    def signal_extent(self):
        """The low and high values of the signal axes."""
        signal_extent = []
        for signal_axis in self.signal_axes:
            signal_extent.append(signal_axis.low_value)
            signal_extent.append(signal_axis.high_value)
        return tuple(signal_extent)

    @property
    def navigation_extent(self):
        """The low and high values of the navigation axes."""
        navigation_extent = []
        for navigation_axis in self.navigation_axes:
            navigation_extent.append(navigation_axis.low_value)
            navigation_extent.append(navigation_axis.high_value)
        return tuple(navigation_extent)

    @property
    def all_uniform(self):
        if any([axis.is_uniform is False for axis in self._axes]):
            return False
        else:
            return True

    def remove(self, axes):
        """Remove one or more axes."""
        axes = self[axes]
        if not np.iterable(axes):
            axes = (axes,)
        for ax in axes:
            self._remove_one_axis(ax)

    def _remove_one_axis(self, axis):
        """Remove the given Axis.

        Raises
        ------
        ValueError
            If the Axis is not present.

        """
        axis = self._axes_getter(axis)
        axis.axes_manager = None
        self._axes.remove(axis)

    def __delitem__(self, i):
        self.remove(self[i])

    def _get_data_slice(self, fill=None):
        """Return a tuple of slice objects to slice the data.

        Parameters
        ----------
        fill: None or iterable of (int, slice)
            If not None, fill the tuple of index int with the given
            slice.

        """
        cslice = [
            slice(None),
        ] * len(self._axes)
        if fill is not None:
            for index, slice_ in fill:
                cslice[index] = slice_
        return tuple(cslice)

    def create_axes(self, axes_list):
        """Given a list of either axes dictionaries, these are
        added to the AxesManager. In case dictionaries defining the axes
        properties are passed, the
        :class:`~hyperspy.axes.DataAxis`,
        :class:`~hyperspy.axes.UniformDataAxis`,
        :class:`~hyperspy.axes.FunctionalDataAxis` instances are first
        created.

        The index of the axis in the array and in the `_axes` lists
        can be defined by the index_in_array keyword if given
        for all axes. Otherwise, it is defined by their index in the
        list.

        Parameters
        ----------
        axes_list : list of dict
            The list of axes to create.
        """
        # Reorder axes_list using index_in_array if it is defined
        # for all axes and the indices are not repeated.
        indices = set(
            [
                axis["index_in_array"]
                for axis in axes_list
                if hasattr(axis, "index_in_array")
            ]
        )
        if len(indices) == len(axes_list):
            axes_list.sort(key=lambda x: x["index_in_array"])
        for axis_dict in axes_list:
            if isinstance(axis_dict, dict):
                self._append_axis(**axis_dict)
            else:
                self._axes.append(axis_dict)

    def set_axis(self, axis, index_in_axes_manager):
        """Replace an axis of current signal with one given in argument.

        Parameters
        ----------
        axis : :class:`~hyperspy.axes.BaseDataAxis`
            The axis to replace the current axis with.
        index_in_axes_manager : int
            The index of the axis in current signal to replace
            with the axis passed in argument.
        """
        self._axes[index_in_axes_manager] = axis

    def _update_max_index(self):
        self._max_index = 1
        for i in self.navigation_shape:
            self._max_index *= i
        if self._max_index != 0:
            self._max_index -= 1

    @property
    def iterpath(self):
        """Sets the order of iterating through the indices in the navigation
        dimension. Can be either "flyback" or "serpentine", or an iterable
        of navigation indices.
        """
        return self._iterpath

    @iterpath.setter
    def iterpath(self, path):
        if isinstance(path, str):
            if path == "serpentine":
                self._iterpath = "serpentine"
                self._iterpath_generator = _serpentine_iter(self.navigation_shape)
            elif path == "flyback":
                self._iterpath = "flyback"
                self._iterpath_generator = _flyback_iter(self.navigation_shape)
            else:
                raise ValueError(
                    f'The iterpath scan pattern is set to `"{path}"`. '
                    'It must be either "serpentine" or "flyback", or an iterable '
                    "of navigation indices, and is set either as multifit "
                    "`iterpath` argument or `axes_manager.iterpath`"
                )
        else:
            # Passing a custom indices iterator
            try:
                iter(path)  # If this fails, its not an iterable and we raise TypeError
            except TypeError as e:
                raise TypeError(
                    f"The iterpath `{path}` is not an iterable. "
                    "Ensure it is an iterable like a list, array or generator."
                ) from e
            try:
                if not (inspect.isgenerator(path) or type(path) is GeneratorLen):
                    # If iterpath is a generator, then we can't check its first value, have to trust it
                    first_indices = path[0]
                    if not isinstance(first_indices, Iterable):
                        raise TypeError
                    assert len(first_indices) == self.navigation_dimension
            except TypeError as e:
                raise TypeError(
                    f"Each set of indices in the iterpath should be an iterable, e.g. `(0,)` or `(0,0,0)`. "
                    f"The first entry currently looks like: `{first_indices}`, and does not satisfy this requirement."
                ) from e
            except AssertionError as e:
                raise ValueError(
                    f"The current iterpath yields indices of length "
                    f"{len(path)}. It should deliver incides with length "
                    f"equal to the navigation dimension, which is {self.navigation_dimension}."
                ) from e
            else:
                self._iterpath = path
                self._iterpath_generator = iter(self._iterpath)

    def _get_iterpath_size(self, masked_elements=0):
        "Attempts to get the iterpath size, returning None if it is unknown"
        if isinstance(self.iterpath, str):
            # flyback and serpentine have well-defined lengths <- navigation_size
            maxval = self.navigation_size - masked_elements
        else:
            try:
                maxval = len(self.iterpath)
                if masked_elements:
                    # Checking if mask indices exist in the iterpath could take a long time,
                    # or may not be possible in the case of a generator.
                    _logger.info(
                        (
                            "The progressbar length cannot be estimated when using both custom iterpath and a mask."
                            "The progressbar may terminate before it appears complete. This can safely be ignored."
                        ),
                    )
            except TypeError:
                # progressbar is shown, so user can monitor "iterations per second"
                # but the length of the bar is unknown
                maxval = None
                _logger.info(
                    (
                        "The AxesManager `iterpath` is missing the `__len__` method, so does not have a known length. "
                        "The progressbar will only show run time and iterations per second, but no actual progress indicator."
                    ),
                )
        return maxval

    def __next__(self):
        """
        Standard iterator method, returns the current coordinates

        Returns
        -------
        self.indices : tuple of ints
            Returns a tuple containing the coordinates of the current
            iteration.

        """
        self.indices = next(self._iterpath_generator)
        return self.indices

    def __iter__(self):
        # re-initialize iterpath as it is set before correct data shape
        # is created before data shape is known
        self.iterpath = self._iterpath
        return self

    @contextmanager
    def switch_iterpath(self, iterpath=None):
        """
        Context manager to change iterpath. The original iterpath is restored
        when exiting the context.

        Parameters
        ----------
        iterpath : str, optional
            The iterpath to use. The default is None.

        Yields
        ------
        None.

        Examples
        --------
        >>> s = hs.signals.Signal1D(np.arange(2*3*4).reshape([3, 2, 4]))
        >>> with s.axes_manager.switch_iterpath('serpentine'):
        ...     for indices in s.axes_manager:
        ...         print(indices)
        (0, 0)
        (1, 0)
        (1, 1)
        (0, 1)
        (0, 2)
        (1, 2)
        """
        if iterpath is not None:
            original_iterpath = self._iterpath
            self._iterpath = iterpath
        try:
            yield
        finally:
            # if an error is raised when using this context manager, we
            # reset the original value of _iterpath
            if iterpath is not None:
                self.iterpath = original_iterpath

    def _append_axis(self, **kwargs):
        axis = create_axis(**kwargs)
        axis.axes_manager = self
        self._axes.append(axis)

    def _on_index_changed(self, event=None):
        self._update_attributes()
        self.events.indices_changed.trigger(obj=self)

    def _on_slice_changed(self, event=None):
        self._update_attributes()

    def _on_size_changed(self, event=None):
        self._update_attributes()
        self.events.any_axis_changed.trigger(obj=self)

    def _on_scale_changed(self, event=None):
        self.events.any_axis_changed.trigger(obj=self)

    def _on_offset_changed(self, event=None):
        self.events.any_axis_changed.trigger(obj=self)

    def convert_units(self, axes=None, units=None, same_units=True, factor=0.25):
        """Convert the scale and the units of the selected axes. If the unit
        of measure is not supported by the pint library, the scale and units
        are not changed.

        Parameters
        ----------
        axes : int, str, iterable of :class:`~hyperspy.axes.DataAxis` or None, default None
            Convert to a convenient scale and units on the specified axis.
            If int, the axis can be specified using the index of the
            axis in ``axes_manager``.
            If string, argument can be ``"navigation"`` or ``"signal"`` to
            select the navigation or signal axes. The axis name can also be
            provided. If ``None``, convert all axes.
        units : list of str, str or None, default None
            If list, the selected axes will be converted to the provided units.
            If string, the navigation or signal axes will be converted to the
            provided units.
            If ``None``, the scale and the units are converted to the appropriate
            scale and units to avoid displaying scalebar with >3 digits or too
            small number. This can be tweaked by the ``factor`` argument.
        same_units : bool
            If ``True``, force to keep the same units if the units of
            the axes differs. It only applies for the same kind of axis,
            ``"navigation"`` or ``"signal"``. By default the converted unit
            of the first axis is used for all axes. If ``False``, convert all
            axes individually.
        %s

        Notes
        -----
        Requires a uniform axis.
        """
        convert_navigation = convert_signal = True

        if axes is None:
            axes = self.navigation_axes + self.signal_axes
            convert_navigation = len(self.navigation_axes) > 0
        elif axes == "navigation":
            axes = self.navigation_axes
            convert_signal = False
            convert_navigation = len(self.navigation_axes) > 0
        elif axes == "signal":
            axes = self.signal_axes
            convert_navigation = False
        elif isinstance(axes, (UniformDataAxis, int, str)):
            if not isinstance(axes, UniformDataAxis):
                axes = self[axes]
            axes = (axes,)
            convert_navigation = axes[0].navigate
            convert_signal = not convert_navigation
        else:
            raise TypeError("Axes type `{}` is not correct.".format(type(axes)))

        for axis in axes:
            if not axis.is_uniform:
                raise NotImplementedError(
                    "This operation is not implemented for non-uniform axes "
                    f"such as {axis}"
                )

        if isinstance(units, str) or units is None:
            units = [units] * len(axes)
        elif isinstance(units, list):
            if len(units) != len(axes):
                raise ValueError(
                    "Length of the provided units list {} should "
                    "be the same than the length of the provided "
                    "axes {}.".format(units, axes)
                )
        else:
            raise TypeError(
                "Units type `{}` is not correct. It can be a "
                "`string`, a `list` of string or `None`."
                "".format(type(units))
            )

        if same_units:
            if convert_navigation:
                units_nav = units[: self.navigation_dimension]
                self._convert_axes_to_same_units(
                    self.navigation_axes, units_nav, factor
                )
            if convert_signal:
                offset = self.navigation_dimension if convert_navigation else 0
                units_sig = units[offset:]
                self._convert_axes_to_same_units(self.signal_axes, units_sig, factor)
        else:
            for axis, unit in zip(axes, units):
                axis.convert_to_units(unit, factor=factor)

    convert_units.__doc__ %= FACTOR_DOCSTRING

    def _convert_axes_to_same_units(self, axes, units, factor=0.25):
        # Check if the units are supported
        for axis in axes:
            if axis._ignore_conversion(axis.units):
                return

        # Set the same units for all axes, use the unit of the first axis
        # as reference
        axes[0].convert_to_units(units[0], factor=factor)
        unit = axes[0].units  # after conversion, in case units[0] was None.
        for axis in axes[1:]:
            # Convert only the units have the same dimensionality
            if hs._ureg(axis.units).dimensionality == hs._ureg(unit).dimensionality:
                axis.convert_to_units(unit, factor=factor)

    def update_axes_attributes_from(self, axes, attributes=None):
        """Update the axes attributes to match those given.

        The axes are matched by their index in the array. The purpose of this
        method is to update multiple axes triggering `any_axis_changed` only
        once.

        Parameters
        ----------
        axes : iterable of :class:`~hyperspy.axes.DataAxis`
            The axes to copy the attributes from.
        attributes : iterable of str
            The attributes to copy.
        """

        # To only trigger once even with several changes, we suppress here
        # and trigger manually below if there were any changes.
        changes = False
        with self.events.any_axis_changed.suppress():
            for axis in axes:
                changed = self._axes[axis.index_in_array].update_from(
                    axis=axis, attributes=attributes
                )
                changes = changes or changed
        if changes:
            self.events.any_axis_changed.trigger(obj=self)

    def _update_attributes(self):
        getitem_tuple = []
        values = []
        signal_axes = ()
        navigation_axes = ()
        for axis in self._axes:
            # Until we find a better place, take property of the axes
            # here to avoid difficult to debug bugs.
            axis.axes_manager = self
            if axis.slice is None:
                getitem_tuple += (axis.index,)
                values.append(axis.value)
                navigation_axes += (axis,)
            else:
                getitem_tuple += (axis.slice,)
                signal_axes += (axis,)
        if not signal_axes and navigation_axes:
            getitem_tuple[-1] = slice(axis.index, axis.index + 1)

        self._signal_axes = signal_axes[::-1]
        self._navigation_axes = navigation_axes[::-1]
        self._getitem_tuple = tuple(getitem_tuple)

        if len(self.signal_axes) == 1 and self.signal_axes[0].size == 1:
            self._signal_dimension = 0
        else:
            self._signal_dimension = len(self.signal_axes)
        self._navigation_dimension = len(self.navigation_axes)

        self._signal_size = np.prod(self.signal_shape) if self.signal_shape else 0
        self._navigation_size = (
            np.prod(self.navigation_shape) if self.navigation_shape else 0
        )

        self._update_max_index()
        self._validate_navigation_dimensions()

    @property
    def signal_axes(self):
        """The signal axes as a TupleSA.

        A TupleSA object is a tuple with a `set` method
        to easily set the attributes of its items.
        """
        return utils.TupleSA(self._signal_axes)

    @property
    def navigation_axes(self):
        """The navigation axes as a TupleSA.

        A TupleSA object is a tuple with a `set` method
        to easily set the attributes of its items.
        """
        return utils.TupleSA(self._navigation_axes)

    @property
    def signal_shape(self):
        """The shape of the signal space."""
        return tuple([axis.size for axis in self._signal_axes])

    @property
    def navigation_shape(self):
        """The shape of the navigation space."""
        if self.navigation_dimension != 0:
            return tuple([axis.size for axis in self._navigation_axes])
        else:
            return ()

    @property
    def signal_size(self):
        """The size of the signal space."""
        return self._signal_size

    @property
    def navigation_size(self):
        """The size of the navigation space."""
        return self._navigation_size

    @property
    def navigation_dimension(self):
        """The dimension of the navigation space."""
        return self._navigation_dimension

    @property
    def signal_dimension(self):
        """The dimension of the signal space."""
        return self._signal_dimension

    def _set_signal_dimension(self, value):
        if len(self._axes) == 0 or self._signal_dimension == value:
            # Nothing to be done
            return
        elif self.ragged and value > 0:
            raise ValueError(
                "Signal containing ragged array must have zero signal dimension."
            )
        elif value > len(self._axes):
            raise ValueError(
                "The signal dimension cannot be greater "
                f"than the number of axes which is {len(self._axes)}"
            )
        elif value < 0:
            raise ValueError("The signal dimension must be a positive integer")

        # Figure out which axis needs navigate=True
        tl = [True] * len(self._axes)
        if value != 0:
            tl[-value:] = (False,) * value
        for axis in self._axes:
            # Changing navigate attribute will update the axis._slice
            # which in turn will trigger _on_slice_changed and call
            # _update_attribute
            axis.navigate = tl.pop(0)

    @property
    def navigation_dimensions(self):
        """Navigation axes controlled by the arrow keys.

        The first index is controlled by the left/right arrows and the
        optional second index by the up/down arrows. When two dimensions are
        selected, the horizontal index must be lower than the vertical index.
        The setter accepts any dimension specification accepted by indexing an
        :class:`AxesManager`: an integer index, an axis name, a complex index
        or a :class:`BaseDataAxis`. Setting to ``None`` restores the default
        first two navigation axes.
        """
        if self._navigation_dimensions is None:
            return self._default_navigation_dimensions()
        return self._navigation_dimensions

    @navigation_dimensions.setter
    def navigation_dimensions(self, dimensions):
        previous = self.navigation_dimensions
        if dimensions is None:
            self._navigation_dimensions = None
        else:
            self._navigation_dimensions = self._normalize_navigation_dimensions(
                dimensions
            )
        if self.navigation_dimensions != previous:
            self.events.navigation_dimensions_changed.trigger(obj=self)

    def _default_navigation_dimensions(self):
        return tuple(range(min(self.navigation_dimension, 2)))

    def _validate_navigation_dimensions(self):
        dimensions = getattr(self, "_navigation_dimensions", None)
        if dimensions is None:
            return
        if (
            len(dimensions) > self.navigation_dimension
            or any(index >= self.navigation_dimension for index in dimensions)
            or (len(dimensions) == 2 and dimensions[0] >= dimensions[1])
        ):
            self._navigation_dimensions = None
            self.events.navigation_dimensions_changed.trigger(obj=self)

    def _resolve_navigation_dimension(self, dimension):
        try:
            axis = self._axes_getter(dimension)
        except (IndexError, TypeError) as exc:
            raise ValueError(f"Invalid navigation dimension: {dimension!r}") from exc
        for index, navigation_axis in enumerate(self.navigation_axes):
            if navigation_axis is axis:
                return index
        raise ValueError(f"{dimension!r} does not refer to a navigation axis")

    def _normalize_navigation_dimensions(self, dimensions):
        if dimensions is None:
            return self._default_navigation_dimensions()
        if isinstance(dimensions, (str, BaseDataAxis)) or not hasattr(
            dimensions, "__iter__"
        ):
            dimensions = (dimensions,)
        else:
            dimensions = tuple(dimensions)
        if not 1 <= len(dimensions) <= 2:
            raise ValueError("navigation_dimensions must contain one or two dimensions")
        if len(dimensions) > self.navigation_dimension:
            raise ValueError(
                "navigation_dimensions specifies more dimensions than available"
            )
        resolved = tuple(
            self._resolve_navigation_dimension(dimension) for dimension in dimensions
        )
        if len(resolved) == 2 and resolved[0] >= resolved[1]:
            raise ValueError(
                "The horizontal navigation dimension must be lower than the "
                "vertical navigation dimension"
            )
        return resolved

    def key_navigator(self, event, navigation_dimensions=None):
        """Set hotkeys for controlling the indices of the navigator plot."""

        if self.navigation_dimension == 0:
            # No hotkeys exist that do anything in this case
            return

        update_axes_manager = navigation_dimensions is None
        if update_axes_manager:
            dimensions = self.navigation_dimensions
        else:
            dimensions = self._normalize_navigation_dimensions(navigation_dimensions)

        if event.key == preferences.Plot.key_step_increase:
            self._step += 1
            return None if update_axes_manager else dimensions
        elif event.key == preferences.Plot.key_step_decrease:
            if self._step > 1:
                self._step -= 1
            return None if update_axes_manager else dimensions

        keyDict = {
            preferences.Plot.key_navigation_left: ("move", 0, -1),
            preferences.Plot.key_navigation_right: ("move", 0, +1),
            preferences.Plot.key_navigation_up: ("move", 1, -1),
            preferences.Plot.key_navigation_down: ("move", 1, +1),
            "4": ("move", 0, -1),
            "6": ("move", 0, +1),
            "8": ("move", 1, -1),
            "2": ("move", 1, +1),
            preferences.Plot.key_navigation_dimension_left: ("select", 0, -1),
            preferences.Plot.key_navigation_dimension_right: ("select", 0, +1),
            preferences.Plot.key_navigation_dimension_up: ("select", 1, -1),
            preferences.Plot.key_navigation_dimension_down: ("select", 1, +1),
        }
        action = keyDict.get(event.key)
        if action is not None:
            kind, dimension_slot, direction = action
            if kind == "move":
                if dimension_slot < len(dimensions):
                    axis = self.navigation_axes[dimensions[dimension_slot]]
                    try:
                        axis.index += direction * self._step
                    except TraitError:
                        pass
            elif dimension_slot < len(dimensions):
                new_dimensions = self._cycle_navigation_dimensions(
                    dimensions, dimension_slot, direction
                )
                if new_dimensions != dimensions:
                    if update_axes_manager:
                        self.navigation_dimensions = new_dimensions
                    else:
                        return new_dimensions
        return None if update_axes_manager else dimensions

    def _cycle_navigation_dimensions(self, dimensions, dimension_slot, direction):
        """Return navigation dimensions after cycling one arrow dimension."""
        navigation_dimension = self.navigation_dimension
        if len(dimensions) == 1:
            if dimension_slot != 0:
                return dimensions
            return ((dimensions[0] + direction) % navigation_dimension,)
        horizontal, vertical = dimensions
        if dimension_slot == 0:
            if direction > 0:
                new_horizontal = horizontal + 1
                if new_horizontal < vertical:
                    return (new_horizontal, vertical)
                if vertical + 1 < navigation_dimension:
                    return (new_horizontal, vertical + 1)
                return (0, 1)
            if horizontal > 0:
                return (horizontal - 1, vertical)
            return (navigation_dimension - 2, navigation_dimension - 1)
        if direction > 0:
            if vertical + 1 < navigation_dimension:
                return (horizontal, vertical + 1)
            return (horizontal, horizontal + 1)
        if vertical - 1 > horizontal:
            return (horizontal, vertical - 1)
        return (horizontal, navigation_dimension - 1)

    def copy(self):
        return copy.copy(self)

    def deepcopy(self):
        return copy.deepcopy(self)

    def __deepcopy__(self, *args):
        return AxesManager(self._get_axes_dicts())

    def _get_axes_dicts(self, axes=None):
        if axes is None:
            axes = self._axes
        axes_dicts = []
        for axis in axes:
            axes_dicts.append(axis.get_axis_dictionary())
        return axes_dicts

    def as_dictionary(self):
        am_dict = {}
        for i, axis in enumerate(self._axes):
            am_dict["axis-%i" % i] = axis.get_axis_dictionary()
        return am_dict

    def _get_signal_axes_dicts(self):
        return [axis.get_axis_dictionary() for axis in self.signal_axes[::-1]]

    def _get_navigation_axes_dicts(self):
        return [axis.get_axis_dictionary() for axis in self.navigation_axes[::-1]]

    def _get_dimension_str(self):
        string = "("
        for axis in self.navigation_axes:
            string += str(axis.size) + ", "
        string = string.rstrip(", ")
        string += "|"
        for axis in self.signal_axes:
            string += str(axis.size) + ", "
        string = string.rstrip(", ")
        if self.ragged:
            string += "ragged"
        string += ")"
        return string

    @staticmethod
    def _build_axis_table(field_names, custom_format_keys, extra_widths=None):
        from prettytable import PrettyTable

        def _num_fmt(f, v):
            return v if isinstance(v, str) else "%.5g" % v

        _base_widths = {
            "Name": 20,
            "size": 8,
            "offset": 11,
            "scale": 11,
            "units": 11,
        }
        widths = {**_base_widths, **(extra_widths or {})}

        table = PrettyTable()
        table.field_names = field_names
        table.custom_format = {k: _num_fmt for k in custom_format_keys}
        table.min_width = widths
        table.max_width = widths
        return table

    def _build_nav_table(self):
        table = self._build_axis_table(
            ["Name", "size", "index", "offset", "scale", "units"],
            ["size", "index", "offset", "scale"],
            extra_widths={"index": 6},
        )
        for ax in self.navigation_axes:
            if ax.is_uniform:
                offset, scale = ax.offset, ax.scale
            else:
                offset, scale = "non-uniform", "non-uniform"
            table.add_row([ax.name, ax.size, ax.index, offset, scale, ax.units])
        return table

    def _build_signal_table(self):
        table = self._build_axis_table(
            ["Name", "size", "offset", "scale", "units"],
            ["size", "offset", "scale"],
        )
        for ax in self.signal_axes:
            if ax.is_uniform:
                offset, scale = ax.offset, ax.scale
            else:
                offset, scale = "non-uniform", "non-uniform"
            table.add_row([ax.name, ax.size, offset, scale, ax.units])
        return table

    def __repr__(self):
        text = "<Axes manager, axes: %s>" % self._get_dimension_str()
        if self.navigation_axes:
            text += "\nNavigation axes:\n" + str(self._build_nav_table())
        if self.signal_axes:
            text += "\nSignal axes:\n" + str(self._build_signal_table())
        if self.ragged:
            text += "\nRagged axis | Variable length"
        return text

    def _repr_html_(self):
        html_attrs = {
            "style": "width:100%; border-collapse:collapse; text-align:center;",
            "border": "1",
        }
        text = (
            "<p><b>&lt; Axes manager, axes: %s &gt;</b></p>" % self._get_dimension_str()
        )
        if self.navigation_axes:
            text += "<p><b>Navigation axes</b></p>"
            text += self._build_nav_table().get_html_string(attributes=html_attrs)
        if self.signal_axes:
            text += "<p><b>Signal axes</b></p>"
            text += self._build_signal_table().get_html_string(attributes=html_attrs)
        if self.ragged:
            text += "<p>Ragged axis | Variable length</p>"
        return text

    @property
    def coordinates(self):
        """
        Get and set the current coordinates, if the navigation dimension
        is not 0. If the navigation dimension is 0, it raises
        AttributeError when attempting to set its value.
        """
        return tuple([axis.value for axis in self.navigation_axes])

    @coordinates.setter
    def coordinates(self, coordinates):
        # See class docstring
        if len(coordinates) != self.navigation_dimension:
            raise AttributeError(
                "The number of coordinates must be equal to the "
                "navigation dimension that is %i" % self.navigation_dimension
            )
        changes = False
        with self.events.indices_changed.suppress():
            for value, axis in zip(coordinates, self.navigation_axes):
                changes = changes or (axis.value != value)
                axis.value = value
        # Trigger only if the indices are changed
        if changes:
            self.events.indices_changed.trigger(obj=self)

    @property
    def indices(self):
        """
        Get and set the current indices, if the navigation dimension
        is not 0. If the navigation dimension is 0, it raises
        AttributeError when attempting to set its value.
        """
        return tuple([axis.index for axis in self.navigation_axes])

    @indices.setter
    def indices(self, indices):
        # See class docstring
        if len(indices) != self.navigation_dimension:
            raise AttributeError(
                "The number of indices must be equal to the "
                "navigation dimension that is %i" % self.navigation_dimension
            )
        changes = False
        with self.events.indices_changed.suppress():
            for index, axis in zip(indices, self.navigation_axes):
                changes = changes or (axis.index != index)
                axis.index = index
        # Trigger only if the indices are changed
        if changes:
            self.events.indices_changed.trigger(obj=self)

    def _get_axis_attribute_values(self, attr):
        return [getattr(axis, attr) for axis in self._axes]

    def _set_axis_attribute_values(self, attr, values):
        """Set the given attribute of all the axes to the given
        value(s)

        Parameters
        ----------
        attr : string
            The DataAxis attribute to set.
        values : any
            If iterable, it must have the same number of items
            as axes are in this AxesManager instance. If not iterable,
            the attribute of all the axes are set to the given value.

        """
        if not utils.isiterable(values):
            values = [
                values,
            ] * len(self._axes)
        elif len(values) != len(self._axes):
            raise ValueError(
                "Values must have the same number"
                "of items are axes are in this AxesManager"
            )
        for axis, value in zip(self._axes, values):
            setattr(axis, attr, value)

    @property
    def navigation_indices_in_array(self):
        return tuple([axis.index_in_array for axis in self.navigation_axes])

    @property
    def signal_indices_in_array(self):
        return tuple([axis.index_in_array for axis in self.signal_axes])

    @property
    def axes_are_aligned_with_data(self):
        """Verify if the data axes are aligned with the signal axes.

        When the data are aligned with the axes the axes order in `self._axes`
        is [nav_n, nav_n-1, ..., nav_0, sig_m, sig_m-1 ..., sig_0].

        Returns
        -------
        aligned : bool
        """
        nav_iia_r = self.navigation_indices_in_array[::-1]
        sig_iia_r = self.signal_indices_in_array[::-1]
        iia_r = nav_iia_r + sig_iia_r
        aligned = iia_r == tuple(range(len(iia_r)))
        return aligned

    def _sort_axes(self):
        """Sort _axes to align them.

        When the data are aligned with the axes the axes order in `self._axes`
        is [nav_n, nav_n-1, ..., nav_0, sig_m, sig_m-1 ..., sig_0]. This method
        sort the axes in this way. Warning: this doesn't sort the `data` axes.

        """
        am = self
        new_axes = am.navigation_axes[::-1] + am.signal_axes[::-1]
        self._axes = list(new_axes)

    def gui_navigation_sliders(self, title="", display=True, toolkit=None):
        return get_gui(
            self=self.navigation_axes,
            toolkey="hyperspy.navigation_sliders",
            display=display,
            toolkit=toolkit,
            title=title,
        )

    gui_navigation_sliders.__doc__ = """
        Navigation sliders to control the index of the navigation axes.

        Parameters
        ----------
        title: str
        %s
        %s
        """


class GeneratorLen:
    """
    Helper class for creating a generator-like object with a known length.
    Useful when giving a generator as input to the AxesManager iterpath, so that the
    length is known for the progressbar.

    Found at: https://stackoverflow.com/questions/7460836/how-to-lengenerator/7460986

    Parameters
    ----------
    gen : generator
        The Generator containing hyperspy navigation indices.
    length : int
        The manually-specified length of the generator.
    """

    def __init__(self, gen, length):
        self.gen = gen
        self.length = length

    def __len__(self):
        return self.length

    def __iter__(self):
        return self.gen


def _parse_axis_attribute(value):
    """Parse axis attribute"""
    if value is t.Undefined:
        return None
    else:
        return value
