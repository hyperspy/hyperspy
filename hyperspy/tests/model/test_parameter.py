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
from unittest import mock

import numpy as np
import pytest
from traits.api import TraitError

from hyperspy.component import Parameter
from hyperspy.components1d import Gaussian


def test_value_rejects_complex_number():
    # The Parameter.value trait boundary intentionally rejects complex
    # numbers; Expression constructor kwargs are validated before this point.
    with pytest.raises(TraitError):
        Parameter().value = 1 + 2j


class Dummy:
    def __init__(self):
        self.value = 1

    def add_one(self):
        self.value += 1


class DummyAxesManager:
    navigation_shape = ()
    indices = ()

    @property
    def _navigation_shape_in_array(self):
        return self.navigation_shape[::-1]


class TestParameterLen1:
    def setup_method(self, method):
        self.par = Parameter()

    def test_set_value(self):
        self.par.value = 2
        assert self.par.value == 2

    def test_set_value_wrong_length(self):
        with pytest.raises(ValueError):
            self.par.value = (2, 2)

    def test_set_value_bounded(self):
        self.par.bmin = 1
        self.par.bmax = 3
        self.par.ext_bounded = True
        assert self.par.value == 1
        self.par.value = 1.5
        assert self.par.value == 1.5
        self.par.value = 0.5
        assert self.par.value == 1
        self.par.value = 4
        assert self.par.value == 3
        self.par.bmax = 2
        assert self.par.value == 2
        self.par.value = 1.5
        self.par.bmin = 1.6
        assert self.par.value == 1.6

    def test_ext_force_positive(self):
        self.par.ext_bounded = True
        self.par.ext_force_positive = True
        self.par.value = -1.5
        assert self.par.value == 1.5
        self.par.bmax = 2
        self.par.value = -3
        assert self.par.value == 2

    def test_number_of_elements(self):
        assert len(self.par) == 1

    def test_default_value(self):
        assert self.par.value == 0

    def test_connect_disconnect(self):
        dummy = Dummy()
        self.par.events.value_changed.connect(dummy.add_one, [])
        self.par.value = 1
        assert dummy.value == 2

        # Setting the same value should not call the connected functions
        self.par.value = 1
        assert dummy.value == 2

        # After disconnecting dummy.value should not change
        self.par.events.value_changed.disconnect(dummy.add_one)
        self.par.value = 2
        assert dummy.value == 2

    def test_map_size0(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._create_array()
        self.par.value = 1
        self.par.std = 0.1
        self.par.store_current_value_in_array()
        assert self.par.map["values"][0] == 1
        assert self.par.map["is_set"][0]
        assert self.par.map["std"][0] == 0.1

    def test_map_size1(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._axes_manager.navigation_shape = [
            1,
        ]
        self.par._create_array()
        self.par.value = 1
        self.par.std = 0.1
        self.par.store_current_value_in_array()
        assert self.par.map["values"][0] == 1
        assert self.par.map["is_set"][0]
        assert self.par.map["std"][0] == 0.1

    def test_map_size2(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._axes_manager.navigation_shape = [
            2,
        ]
        self.par._axes_manager.indices = (1,)
        self.par._create_array()
        self.par.value = 1
        self.par.std = 0.1
        self.par.store_current_value_in_array()
        assert self.par.map["values"][1] == 1
        assert self.par.map["is_set"][1]
        assert self.par.map["std"][1] == 0.1


class TestParameterLen2:
    def setup_method(self, method):
        self.par = Parameter()
        self.par._number_of_elements = 2

    def test_set_value(self):
        self.par.value = (2, 2)
        assert self.par.value == (2, 2)

    def test_set_value_wrong_length(self):
        with pytest.raises(ValueError):
            self.par.value = 2

    def test_set_value_wrong_length2(self):
        with pytest.raises(ValueError):
            self.par.value = (2, 2, 2)

    def test_set_value_bounded(self):
        self.par.bmin = 1
        self.par.bmax = 3
        self.par.ext_bounded = True
        self.par.value = (1.5, 1.5)
        assert self.par.value == (1.5, 1.5)
        self.par.value = (0.5, 0.5)
        assert self.par.value == (1, 1)
        self.par.value = (4, 4)
        assert self.par.value == (3, 3)

    def test_ext_force_positive(self):
        self.par.ext_bounded = True
        self.par.ext_force_positive = True
        self.par.value = (2, -1.5)
        assert self.par.value == (2, 1.5)

    def test_number_of_elements(self):
        assert len(self.par) == 2

    def test_default_value(self):
        assert self.par.value == (0, 0)

    def test_connect_disconnect(self):
        dummy = Dummy()
        self.par.events.value_changed.connect(dummy.add_one, [])
        self.par.value = (1, 1)
        assert dummy.value == 2

        # Setting the same value should not call the connected functions
        self.par.value = (1, 1)
        assert dummy.value == 2

        # After disconnecting dummy.value should not change
        self.par.events.value_changed.disconnect(dummy.add_one)
        self.par.value = (2, 2)
        assert dummy.value == 2

    def test_map_size0(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._create_array()
        self.par.value = (1, 1)
        self.par.std = (0.1, 0.1)
        self.par.store_current_value_in_array()
        assert tuple(self.par.map["values"][0]) == (1, 1)
        assert self.par.map["is_set"][0]
        assert tuple(self.par.map["std"][0]) == (0.1, 0.1)

    def test_map_size1(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._axes_manager.navigation_shape = [
            1,
        ]
        self.par._create_array()
        self.par.value = (1, 1)
        self.par.std = (0.1, 0.1)
        self.par.store_current_value_in_array()
        assert tuple(self.par.map["values"][0]) == (1, 1)
        assert self.par.map["is_set"][0]
        assert tuple(self.par.map["std"][0]) == (0.1, 0.1)

    def test_map_size2(self):
        self.par._axes_manager = DummyAxesManager()
        self.par._axes_manager.navigation_shape = [
            2,
        ]
        self.par._axes_manager.indices = (1,)
        self.par._create_array()
        self.par.value = (1, 1)
        self.par.std = (0.1, 0.1)
        self.par.store_current_value_in_array()
        assert tuple(self.par.map["values"][1]) == (1, 1)
        assert self.par.map["is_set"][1]
        assert tuple(self.par.map["std"][1]) == (0.1, 0.1)

    def test_is_tuple(self):
        self.par.value = np.array((1, 2))
        assert isinstance(self.par.value, tuple)
        self.par.value = [1, 2]
        assert isinstance(self.par.value, tuple)


class TestParameterTwin:
    def setup_method(self, method):
        self.p1 = Parameter()
        self.p2 = Parameter()

    @pytest.mark.parametrize("linked", [False, True])
    @pytest.mark.parametrize("invalid_kind", ["component", "partial"])
    def test_invalid_twin_assignment(self, linked, invalid_kind):
        parameter = Gaussian().A
        parameter.value = 3
        self.p1.value = 5
        if linked:
            parameter.twin = self.p1

        invalid = Gaussian() if invalid_kind == "component" else Dummy()
        if invalid_kind == "partial":
            invalid._twins = set()

        old_twin = parameter.twin
        old_value = parameter.value
        with pytest.raises(
            TypeError, match=f"Parameter or None, not {type(invalid).__name__}"
        ):
            parameter.twin = invalid
        assert parameter.twin is old_twin
        assert parameter.value == pytest.approx(old_value)
        if invalid_kind == "partial":
            assert not invalid._twins
        if linked:
            self.p1.value = 7
            assert parameter.value == pytest.approx(7)

    def test_twin_parameter_subclass(self):
        class ParameterSubclass(Parameter):
            pass

        source = ParameterSubclass()
        source.value = 6
        self.p2.twin = source
        assert self.p2.twin is source
        assert self.p2.value == pytest.approx(6)
        self.p2.twin = None
        source.value = 8
        assert self.p2.twin is None
        assert self.p2.value == pytest.approx(6)

    def test_free_when_twin(self):
        assert self.p2.free
        self.p2.twin = self.p1
        assert not self.p2.free
        with pytest.raises(ValueError):
            self.p2.free = True

    def test_twin_value(self):
        self.p2.twin = self.p1
        self.p1.value = 3
        assert self.p1.value == self.p2.value
        self.p2.twin = None
        assert self.p1.value == self.p2.value
        self.p1.value = 2
        assert 3 == self.p2.value

    def test_twin_value_bounded(self):
        self.p2.bmax = 2
        self.p2.ext_bounded = True
        self.p2.twin = self.p1
        self.p1.value = 3
        assert self.p1.value == self.p2.value
        self.p2.twin = None
        assert self.p2.value == self.p2.bmax

    def test_twin_function(self):
        p1, p2 = self.p1, self.p2
        p2.twin_function_expr = "x + 2"
        assert p2._twin_inverse_function is not None
        assert p2._twin_inverse_sympy is not None
        assert p2.twin_inverse_function_expr == ""

        p2.twin_inverse_function_expr = "x - 2"
        p2.twin = p1
        assert p1.value == p2.value - 2
        p2.value = 10
        assert p1.value == 8

    def test_twin_reset(self):
        p1, p2 = self.p1, self.p2
        p2.twin = p1
        assert p2.twin is p1

        p2.twin = None
        assert p2.twin is None

    def test_twin_function_reset(self, caplog):
        p1, p2 = self.p1, self.p2
        p2.twin = p1
        p2.twin_function_expr = "x + 2"
        assert p2._twin_inverse_function is not None
        assert p2._twin_inverse_sympy is not None
        assert p2.twin_inverse_function_expr == ""

        p2.twin_function_expr = ""
        assert p2._twin_inverse_function is None
        assert p2._twin_inverse_sympy is None

    def test_setting_twin_function_error(self, caplog):
        with pytest.raises(ValueError):
            self.p2.twin_function_expr = "+ 1"

        assert self.p2.twin_function_expr == ""
        assert self.p2.twin_inverse_function_expr == ""
        assert self.p2._twin_inverse_sympy is None
        assert self.p2._twin_inverse_function is None

        with caplog.at_level(logging.WARNING):
            self.p2.twin_function_expr = "abs(x) - 1"

        assert "is not invertible" in caplog.text
        assert self.p2._twin_inverse_sympy is None
        assert self.p2._twin_inverse_function is None

        with pytest.raises(ValueError):
            self.p2.twin_inverse_function_expr = "+ 1"

    def test_twin_inverse_function_undefined(self, caplog):
        p1, p2 = self.p1, self.p2
        p2.twin = p1
        with caplog.at_level(logging.WARNING):
            p2.twin_function_expr = "abs(x) - 1"
        assert p2.twin_function_expr == "abs(x) - 1"
        assert p2._twin_inverse_sympy is None
        assert p2._twin_inverse_function is None
        assert p2.twin_inverse_function_expr == ""
        with pytest.raises(AttributeError):
            # twin_inversion_function undefined
            p2.value = 3

    def test_twin_no_double_event(self):
        """Verify that setting a twinned parameter fires value_changed
        exactly once — the re-entrance guard prevents the twin from
        re-triggering the source parameter's event."""
        self.p2.twin = self.p1

        p1_event_count = 0
        p2_event_count = 0

        def count_p1(*args, **kwargs):
            nonlocal p1_event_count
            p1_event_count += 1

        def count_p2(*args, **kwargs):
            nonlocal p2_event_count
            p2_event_count += 1

        self.p1.events.value_changed.connect(count_p1, [])
        self.p2.events.value_changed.connect(count_p2, [])
        self.p1.value = 3.5

        assert p1_event_count == 1, (
            f"p1.value_changed should fire once per change, got {p1_event_count}"
        )
        assert p2_event_count == 1, (
            "p2.value_changed should fire once when twin propagates, "
            f"got {p2_event_count}"
        )
        assert self.p1.value == 3.5
        assert self.p2.value == 3.5

    def test_twin_guard_resets(self):
        """Verify that the re-entrance guard resets properly between
        successive value changes — the twin must sync each time,
        not get stuck in a suppressed state."""
        self.p2.twin = self.p1

        p2_event_count = 0

        def count_p2(*args, **kwargs):
            nonlocal p2_event_count
            p2_event_count += 1

        self.p2.events.value_changed.connect(count_p2, [])
        self.p1.value = 1.0
        assert p2_event_count == 1

        self.p1.value = 2.0
        assert p2_event_count == 2, (
            f"p2 should receive a second event after guard resets, got {p2_event_count}"
        )

        self.p1.value = 3.0
        assert p2_event_count == 3, (
            f"p2 should receive a third event, got {p2_event_count}"
        )
        assert self.p1.value == 3.0
        assert self.p2.value == 3.0

    def test_twin_both_directions_no_loop(self):
        """Verify that a twin pair syncs bidirectionally without
        infinite recursion. The re-entrance guard prevents each side
        from triggering back once it's already being updated."""
        self.p2.twin = self.p1
        self.p1.value = 10.0
        assert self.p1.value == 10.0
        assert self.p2.value == 10.0

        # Setting the dest param — syncs BACK to source (twin is bidirectional)
        self.p2.value = 20.0
        assert self.p2.value == 20.0
        assert self.p1.value == 20.0, (
            "p1 SHOULD be updated when setting p2 manually (twin is bidirectional)"
        )

        # Now set p1 again — p2 should update via twin
        self.p1.value = 30.0
        assert self.p1.value == 30.0
        assert self.p2.value == 30.0

    def test_twin_guard_returns_early_when_updating(self):
        """The _updating_twin re-entrance guard prevents _on_twin_update
        from firing events when called from inside its own update cycle.
        This is the critical early-return branch that prevents
        feedback loops in bidirectional twin sync."""
        p2 = self.p2

        event_fired = False

        def check(*a, **kw):
            nonlocal event_fired
            event_fired = True

        p2.events.value_changed.connect(check, [])
        p2._updating_twin = True
        p2._on_twin_update(value=5.0)
        assert not event_fired, "Guard should prevent event when _updating_twin is True"

        p2._updating_twin = False
        p2._on_twin_update(value=10.0)
        assert event_fired, "Guard should allow event after _updating_twin reset"

    def test_inherit_connections(self):
        dummy = Dummy()
        self.p2.events.value_changed.connect(dummy.add_one, [])
        self.p2.twin = self.p1
        self.p1.value = 2
        assert dummy.value == 2
        # The next line calls add_one -> value = 3
        self.p2.twin = None
        # Next one shouldn't call add_one -> value = 3
        self.p1.value = 4
        assert dummy.value == 3
        self.p2.value = 10
        assert dummy.value == 4


class TestGeneralMethods:
    def setup_method(self, method):
        self.par = Parameter()
        self.par._axes_manager = mock.MagicMock()
        self.par.map = np.array(
            [(a, b, c) for a, b, c in zip([1, 3, 5], [2, 4, 6], [0, 0, 0])],
            dtype=[("values", "float"), ("std", "float"), ("is_set", bool)],
        )

    def test_as_signal(self):
        par = self.par

        # additional setup
        par._axes_manager._get_navigation_axes_dicts.return_value = [
            {
                "name": "one",
                "navigate": True,
                "offset": 0.0,
                "scale": 1.0,
                "size": 3,
                "units": "bar",
            },
        ]
        par._number_of_elements = 2
        par.component = mock.MagicMock()
        par.component.active_is_multidimensional = True
        par.component._active_array = np.array([1, 0, 1], dtype=bool)

        # testing
        s = par.as_signal("std")
        np.testing.assert_array_equal(s.data, np.array([2, np.nan, 6]))
        assert s.axes_manager[-1].name == "one"
        assert par._axes_manager._get_navigation_axes_dicts.called
        assert len(s.axes_manager._axes) == 2
        assert not s.axes_manager[-1].navigate
        assert s.axes_manager[0].navigate
        assert s.axes_manager[0].size == 2

    def test_store_current_values_normal_indices(self):
        par = self.par
        par._axes_manager.indices = (1,)
        par.value = 3.5
        par.std = 4.5
        par.store_current_value_in_array()
        assert par.map["is_set"][1]
        assert par.map["std"][1] == 4.5
        assert par.map["values"][1] == 3.5

    def test_store_current_values_no_indices(self):
        par = self.par
        par._axes_manager.indices = ()
        par.value = 3.5
        par.std = 4.5
        par.store_current_value_in_array()
        assert par.map["is_set"][0]
        assert par.map["std"][0] == 4.5
        assert par.map["values"][0] == 3.5
