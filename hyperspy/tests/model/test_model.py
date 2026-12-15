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

import hyperspy.api as hs
from hyperspy.decorators import lazifyTestClass
from hyperspy.misc.utils import slugify


class TestModelJacobians:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.zeros(1))
        m = s.create_model()
        self.weights = 0.3
        m.axis.axis = np.array([1, 0])
        m._channel_switches = np.array([0, 1], dtype=bool)
        m.append(hs.model.components1D.Gaussian())
        m[0].A.value = 1
        m[0].centre.value = 2.0
        m[0].sigma.twin = m[0].centre
        self.model = m

    def test_jacobian(self):
        m = self.model
        jac = m._jacobian((1, 2, 3), None, weights=self.weights)
        np.testing.assert_array_almost_equal(
            jac.squeeze(),
            self.weights
            * np.array([m[0].A.grad(0), m[0].sigma.grad(0) + m[0].centre.grad(0)]),
        )
        assert m[0].A.value == 1
        assert m[0].centre.value == 2
        assert m[0].sigma.value == 2


class TestModelCallMethod:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.empty(1))
        m = s.create_model()
        m.append(hs.model.components1D.Gaussian())
        m.append(hs.model.components1D.Gaussian())
        self.model = m

    def test_call_method(self):
        m = self.model

        m[1].active = False
        r1 = m._get_current_data()
        r2 = m._get_current_data(onlyactive=True)
        np.testing.assert_allclose(m[0].function(0) * 2, r1)
        np.testing.assert_allclose(m[0].function(0), r2)

    def test_call_method_binned(self):
        m = self.model
        m.remove(1)
        m.signal.axes_manager[-1].is_binned = True
        m.signal.axes_manager[-1].scale = 0.3
        r1 = m._get_current_data()
        np.testing.assert_allclose(m[0].function(0) * 0.3, r1)


class TestModelPlotCall:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.empty(1))
        m = s.create_model()
        m._get_current_data = mock.MagicMock()
        m._get_current_data.return_value = np.array([0.5, 0.25])
        m.axis = mock.MagicMock()
        m.fetch_stored_values = mock.MagicMock()
        m._channel_switches = np.array([0, 1, 1, 0, 0], dtype=bool)
        self.model = m

    def test_model2plot_own_am(self):
        m = self.model
        m.axis.axis.shape = (5,)
        res = m._model2plot(m.axes_manager)
        np.testing.assert_array_equal(
            res, np.array([np.nan, 0.5, 0.25, np.nan, np.nan])
        )
        assert m._get_current_data.called
        assert m._get_current_data.call_args[1] == {"onlyactive": True}
        assert not m.fetch_stored_values.called

    def test_model2plot_other_am(self):
        m = self.model
        res = m._model2plot(m.axes_manager.deepcopy(), out_of_range2nans=False)
        np.testing.assert_array_equal(res, np.array([0.5, 0.25]))
        assert m._get_current_data.called
        assert m._get_current_data.call_args[1] == {"onlyactive": True}
        assert 2 == m.fetch_stored_values.call_count


class TestResidualPlot:
    def setup_method(self, method):
        self.s = hs.signals.Signal1D(np.arange(1.0, 13.0))
        self.m = self.s.create_model()
        self.component = hs.model.components1D.Gaussian()
        self.m.append(self.component)

    def test_toggled_residual_updates_when_parameter_changes(self):
        self.m.plot()
        self.m._toggle_residual()

        self.component.A.value = 2.0

        np.testing.assert_allclose(
            self.m._residual_line.line.get_ydata(), self.m._residual_for_plot()
        )

    def test_hiding_residual_disconnects_callbacks(self):
        self.m.plot(plot_residual=True)
        residual = self.m._residual_line
        callback = residual._auto_update_line

        self.m._toggle_residual()

        assert callback not in self.component.events.active_changed.connected
        assert callback not in self.component.A.events.value_changed.connected

    def test_closing_plot_with_toggled_residual(self):
        self.m.plot()
        self.m._toggle_residual()

        self.m._plot.signal_plot.close()

        assert self.m._residual_line is None


class TestModelSettingPZero:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.empty(1))
        m = s.create_model()
        m.append(hs.model.components1D.Gaussian())

        m[0].A.value = 1.1
        m[0].centre._number_of_elements = 2
        m[0].centre.value = (2.2, 3.3)
        m[0].sigma.value = 4.4
        m[0].sigma.free = False

        m[0].A._bounds = (0.1, 0.11)
        m[0].centre._bounds = ((0.2, 0.21), (0.3, 0.31))
        m[0].sigma._bounds = (0.4, 0.41)

        self.model = m

    def test_setting_p0(self):
        m = self.model
        m.append(hs.model.components1D.Gaussian())
        m[-1].active = False
        m.p0 = None
        m._set_p0()
        assert m.p0 == (1.1, 2.2, 3.3)

    def test_fetching_from_p0(self):
        m = self.model

        m.append(hs.model.components1D.Gaussian())
        m[-1].active = False
        m[-1].A.value = 100
        m[-1].sigma.value = 200
        m[-1].centre.value = 300

        m.p0 = (1.2, 2.3, 3.4, 5.6, 6.7, 7.8)
        m._fetch_values_from_p0()
        assert m[0].A.value == 1.2
        assert m[0].centre.value == (2.3, 3.4)
        assert m[0].sigma.value == 4.4
        assert m[1].A.value == 100
        assert m[1].sigma.value == 200
        assert m[1].centre.value == 300

    def test_setting_boundaries(self):
        m = self.model
        m.append(hs.model.components1D.Gaussian())
        m[-1].active = False

        m._set_boundaries()

        assert m.free_parameters_boundaries == [(0.1, 0.11), (0.2, 0.21), (0.3, 0.31)]

    def test_setting_mpfit_parameters_info(self):
        m = self.model
        m[0].A.bmax = None
        m[0].centre.bmin = None
        m[0].centre.bmax = 0.31
        m.append(hs.model.components1D.Gaussian())
        m[-1].active = False

        m._set_mpfit_parameters_info()

        assert m.mpfit_parinfo == [
            {"limited": [True, False], "limits": [0.1, 0]},
            {"limited": [False, True], "limits": [0, 0.31]},
            {"limited": [False, True], "limits": [0, 0.31]},
        ]


class TestModel1D:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.empty(1))
        m = s.create_model()
        self.model = m

    def test_errfunc(self):
        m = self.model
        m._model_function = mock.MagicMock()
        m._model_function.return_value = 3.0
        np.testing.assert_equal(m._errfunc(None, 1.0, None), 2.0)
        np.testing.assert_equal(m._errfunc(None, 1.0, 0.3), 0.6)

    def test_errfunc_sq(self):
        m = self.model
        m._model_function = mock.MagicMock()
        m._model_function.return_value = 3.0 * np.ones(2)
        np.testing.assert_equal(m._errfunc_sq(None, np.ones(2), None), 8.0)
        np.testing.assert_equal(m._errfunc_sq(None, np.ones(2), 0.3), 0.72)

    def test_gradient_ls(self):
        m = self.model
        m._errfunc = mock.MagicMock()
        m._errfunc.return_value = 0.1
        m._jacobian = mock.MagicMock()
        m._jacobian.return_value = np.ones((1, 2)) * 7.0
        np.testing.assert_allclose(m._gradient_ls(None, None), 2.8)

    def test_gradient_ml(self):
        m = self.model
        m._model_function = mock.MagicMock()
        m._model_function.return_value = 3.0 * np.ones(2)
        m._jacobian = mock.MagicMock()
        m._jacobian.return_value = np.ones((1, 2)) * 7.0
        np.testing.assert_allclose(m._gradient_ml(None, 1.2), 8.4)

    def test_gradient_huber(self):
        m = self.model
        m._errfunc = mock.MagicMock()
        m._errfunc.return_value = 0.1
        m._jacobian = mock.MagicMock()
        m._jacobian.return_value = np.ones((1, 2)) * 7.0
        np.testing.assert_allclose(m._gradient_huber(None, None), 1.4)

    def test_model_function(self):
        m = self.model
        m.append(hs.model.components1D.Gaussian())
        m[0].A.value = 1.3
        m[0].centre.value = 0.003
        m[0].sigma.value = 0.1
        param = (100, 0.1, 0.2)
        np.testing.assert_array_almost_equal(176.03266338, m._model_function(param))
        assert m[0].A.value == 100
        assert m[0].centre.value == 0.1
        assert m[0].sigma.value == 0.2

    def test_append_existing_component(self):
        g = hs.model.components1D.Gaussian()
        m = self.model
        m.append(g)
        with pytest.raises(ValueError, match="Component already in model"):
            m.append(g)

    def test_append_component(self):
        g = hs.model.components1D.Gaussian()
        m = self.model
        m.append(g)
        assert g in m
        assert g.model is m
        assert g._axes_manager is m.axes_manager
        assert all([hasattr(p, "map") for p in g.parameters])

    def test_access_component_by_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        assert m["test"] is g2

    def test_access_component_by_index(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        assert m[1] is g2

    def test_component_name_when_append(self):
        m = self.model
        gs = [
            hs.model.components1D.Gaussian(),
            hs.model.components1D.Gaussian(),
            hs.model.components1D.Gaussian(),
        ]
        m.extend(gs)
        assert m["Gaussian"] is gs[0]
        assert m["Gaussian_0"] is gs[1]
        assert m["Gaussian_1"] is gs[2]

    def test_several_component_with_same_name(self):
        m = self.model
        gs = [
            hs.model.components1D.Gaussian(),
            hs.model.components1D.Gaussian(),
            hs.model.components1D.Gaussian(),
        ]
        m.extend(gs)
        m[0]._name = "hs.model.components1D.Gaussian"
        m[1]._name = "hs.model.components1D.Gaussian"
        m[2]._name = "hs.model.components1D.Gaussian"

        with pytest.raises(ValueError, match=r"Component name .* not found in model"):
            m["Gaussian"]

    def test_no_component_with_that_name(self):
        m = self.model
        with pytest.raises(ValueError, match=r"Component name .* not found in model"):
            m["Voigt"]

    def test_component_already_in_model(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        with pytest.raises(ValueError, match="Component already in model"):
            m.extend((g1, g1))

    def test_remove_component(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        m.remove(g1)
        assert len(m) == 0

    def test_remove_component_by_index(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        m.remove(0)
        assert len(m) == 0

    def test_remove_component_by_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        m.remove(g1.name)
        assert len(m) == 0

    def test_delete_component_by_index(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        del m[0]
        assert g1 not in m

    def test_delete_component_by_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        del m[g1.name]
        assert g1 not in m

    def test_delete_slice(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g3 = hs.model.components1D.Gaussian()
        g3.A.twin = g1.A
        g1.sigma.twin = g2.sigma
        m.extend([g1, g2, g3])
        del m[:2]
        assert g1 not in m
        assert g2 not in m
        assert g3 in m
        assert not g1.sigma.twin
        assert not g1.A._twins

    def test_get_component_by_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        assert m._get_component("test") is g2

    def test_get_component_by_index(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        assert m._get_component(1) is g2

    def test_get_component_by_component(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        assert m._get_component(g2) is g2

    def test_get_component_wrong(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        g2 = hs.model.components1D.Gaussian()
        g2.name = "test"
        m.extend((g1, g2))
        with pytest.raises(ValueError, match="Not a component or component id"):
            m._get_component(1.2)

    def test_components_class_default(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        assert getattr(m.components, g1.name) is g1

    def test_components_class_change_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        g1.name = "test"
        assert getattr(m.components, g1.name) is g1

    def test_components_class_change_name_del_default(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        g1.name = "test"

        with pytest.raises(AttributeError, match="object has no attribute 'Gaussian'"):
            getattr(m.components, "Gaussian")

    def test_components_class_change_invalid_name(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        g1.name = "1, Test This!"
        assert getattr(m.components, slugify(g1.name, valid_variable_name=True)) is g1

    def test_components_class_change_name_del_default2(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        invalid_name = "1, Test This!"
        g1.name = invalid_name
        g1.name = "test"
        with pytest.raises(AttributeError, match=r"object has no attribute .*"):
            getattr(m.components, slugify(invalid_name))

    def test_snap_parameter_bounds(self):
        m = self.model
        g1 = hs.model.components1D.Gaussian()
        m.append(g1)
        g2 = hs.model.components1D.Gaussian()
        m.append(g2)
        g3 = hs.model.components1D.Gaussian()
        m.append(g3)
        g4 = hs.model.components1D.Gaussian()
        m.append(g4)
        p = hs.model.components1D.Polynomial(3)
        m.append(p)

        g1.A.value = 3.0
        g1.centre.bmin = 300.0
        g1.centre.value = 1.0
        g1.sigma.bmax = 15.0
        g1.sigma.value = 30

        g2.A.value = 1
        g2.A.bmin = 0.0
        g2.A.bmax = 3.0
        g2.centre.value = 0
        g2.centre.bmin = 1
        g2.centre.bmax = 3.0
        g2.sigma.value = 4
        g2.sigma.bmin = 1
        g2.sigma.bmax = 3.0

        g3.A.bmin = 0
        g3.A.value = -3
        g3.A.free = False

        g3.centre.value = 15
        g3.centre.bmax = 10
        g3.centre.free = False

        g3.sigma.value = 1
        g3.sigma.bmin = 0
        g3.sigma.bmax = 0

        g4.active = False
        g4.A.value = 300
        g4.A.bmin = 500
        g4.centre.value = 0
        g4.centre.bmax = -1
        g4.sigma.value = 1
        g4.sigma.bmin = 10
        p.a0.value = 1
        p.a1.value = 2
        p.a2.value = 3
        p.a3.value = 4
        p.a0.bmin = 2
        p.a1.bmin = 2
        p.a2.bmin = 2
        p.a3.bmin = 2
        p.a0.bmax = 3
        p.a1.bmax = 3
        p.a2.bmax = 3
        p.a3.bmax = 3

        m.ensure_parameters_in_bounds()
        np.testing.assert_allclose(g1.A.value, 3.0)
        np.testing.assert_allclose(g2.A.value, 1.0)
        np.testing.assert_allclose(g3.A.value, -3.0)
        np.testing.assert_allclose(g4.A.value, 300.0)

        np.testing.assert_allclose(g1.centre.value, 300.0)
        np.testing.assert_allclose(g2.centre.value, 1.0)
        np.testing.assert_allclose(g3.centre.value, 15.0)
        np.testing.assert_allclose(g4.centre.value, 0)

        np.testing.assert_allclose(g1.sigma.value, 15.0)
        np.testing.assert_allclose(g2.sigma.value, 3.0)
        np.testing.assert_allclose(g3.sigma.value, 0.0)
        np.testing.assert_allclose(g4.sigma.value, 1)

        np.testing.assert_almost_equal(p.a0.value, 2)
        np.testing.assert_almost_equal(p.a1.value, 2)
        np.testing.assert_almost_equal(p.a2.value, 3)
        np.testing.assert_almost_equal(p.a3.value, 3)


class TestModelPrintCurrentValues:
    def setup_method(self, method):
        np.random.seed(1)
        s = hs.signals.Signal1D(np.arange(10, 100, 0.1))
        s.axes_manager[0].scale = 0.1
        s.axes_manager[0].offset = 10
        m = s.create_model()
        m.append(hs.model.components1D.Polynomial(1))
        m.append(hs.model.components1D.Offset())
        self.s = s
        self.m = m

    @pytest.mark.parametrize("only_free", [True, False])
    @pytest.mark.parametrize("skip_multi", [True, False])
    def test_print_current_values(self, only_free, skip_multi):
        self.m.print_current_values(only_free, skip_multi)

    def test_print_current_values_component_list(self):
        self.m.print_current_values(component_list=list(self.m))


class TestModelUniformBinned:
    def setup_method(self, method):
        self.m = hs.signals.Signal1D(np.arange(10)).create_model()
        self.o = hs.model.components1D.Offset()
        self.m.append(self.o)

    @pytest.mark.parametrize("uniform", [True, False])
    @pytest.mark.parametrize("binned", [True, False])
    def test_binned_uniform(self, binned, uniform):
        m = self.m
        if binned:
            m.signal.axes_manager[-1].is_binned = True
        m.signal.axes_manager[-1].scale = 0.3
        if uniform:
            m.signal.axes_manager[-1].convert_to_non_uniform_axis()
        np.testing.assert_allclose(m[0].function(0) * 0.3, m._get_current_data())
        self.m.print_current_values()


class TestStoreCurrentValues:
    def setup_method(self, method):
        self.m = hs.signals.Signal1D(np.arange(10)).create_model()
        self.o = hs.model.components1D.Offset()
        self.m.append(self.o)

    def test_active(self):
        self.o.offset.value = 2
        self.o.offset.std = 3
        self.m.store_current_values()
        assert self.o.offset.map["values"][0] == 2
        assert self.o.offset.map["is_set"][0]

    def test_not_active(self):
        self.o.active = False
        self.o.offset.value = 2
        self.o.offset.std = 3
        self.m.store_current_values()
        assert self.o.offset.map["values"][0] != 2


class TestSetCurrentValuesTo:
    def setup_method(self, method):
        self.m = hs.signals.Signal1D(np.arange(10).reshape(2, 5)).create_model()
        self.comps = [hs.model.components1D.Offset(), hs.model.components1D.Offset()]
        self.m.extend(self.comps)

    def test_set_all(self):
        for c in self.comps:
            c.offset.value = 2
        self.m.assign_current_values_to_all()
        assert (self.comps[0].offset.map["values"] == 2).all()
        assert (self.comps[1].offset.map["values"] == 2).all()

    def test_set_1(self):
        self.comps[1].offset.value = 2
        self.m.assign_current_values_to_all([self.comps[1]])
        assert (self.comps[0].offset.map["values"] != 2).all()
        assert (self.comps[1].offset.map["values"] == 2).all()


def test_fetch_values_from_arrays():
    m = hs.signals.Signal1D(np.arange(10)).create_model()
    gaus = hs.model.components1D.Gaussian(A=100, sigma=10, centre=3)
    m.append(gaus)
    values = np.array([1.2, 3.4, 5.6])
    stds = values - 1
    m.fetch_values_from_array(values, array_std=stds)
    parameters = sorted(gaus.free_parameters, key=lambda x: x.name)
    for v, s, p in zip(values, stds, parameters):
        assert p.value == v
        assert p.std == s


class TestAsSignal:
    def setup_method(self, method):
        self.m = hs.signals.Signal1D(np.arange(20).reshape(2, 2, 5)).create_model()
        self.m.extend([hs.model.components1D.Offset(), hs.model.components1D.Offset()])
        for c, value in zip(self.m, (2, 3)):
            c.offset.value = value

        self.m.assign_current_values_to_all()

    def test_all_components_simple(self):
        s = self.m.as_signal()
        np.testing.assert_allclose(s.data, 5.0)

    def test_one_component_simple(self):
        s = self.m.as_signal(component_list=[0])
        np.testing.assert_allclose(s.data, 2.0)
        assert self.m[1].active

    def test_all_components_multidim(self):
        self.m[0].active_is_multidimensional = True

        s = self.m.as_signal()
        np.testing.assert_allclose(s.data, 5.0)

        self.m[0]._active_array[0] = False
        s = self.m.as_signal()
        np.testing.assert_allclose(s.data, np.ones((2, 2, 5)) * 3)
        assert self.m[0].active_is_multidimensional

    def test_one_component_multidim(self):
        self.m[0].active_is_multidimensional = True

        s = self.m.as_signal(component_list=[0])
        np.testing.assert_allclose(s.data, 2.0)
        assert self.m[1].active
        assert not self.m[1].active_is_multidimensional

        s = self.m.as_signal(component_list=[1])
        np.testing.assert_allclose(s.data, 3.0)
        assert self.m[0].active_is_multidimensional

        self.m[0]._active_array[0] = False
        s = self.m.as_signal(component_list=[1])
        np.testing.assert_allclose(s.data, 3.0)

        s = self.m.as_signal(component_list=[0])
        # selected component is not active
        np.testing.assert_allclose(s.data, np.full((2, 2, 5), np.nan))

    def test_out_of_range_to_nan(self):
        index = 2
        self.m._channel_switches[:index] = False
        s1 = self.m.as_signal(component_list=[0], out_of_range_to_nan=True)

        s2 = self.m.as_signal(component_list=[0], out_of_range_to_nan=False)

        np.testing.assert_allclose(
            self.m._channel_switches, [False, False, True, True, True]
        )

        np.testing.assert_allclose(s2.data, np.ones_like(s2) * 2)
        np.testing.assert_allclose(s1.isig[index:], s2.isig[index:])
        np.testing.assert_allclose(
            s1.isig[:index], np.ones_like(s1.isig[:index].data) * np.nan
        )
        np.testing.assert_allclose(
            s1.isig[index:], np.ones_like(s1.isig[index:].data) * 2
        )

    def test_out_argument(self):
        out = self.m.as_signal()
        out.data.fill(0)
        self.m.as_signal(out=out)
        np.testing.assert_allclose(out.data, 5.0)

    def test_component_out_of_range_to_nan_old_dask_lazy(self):
        m = self.m
        m.signal = m.signal.as_lazy()
        m.as_signal(out_of_range_to_nan=False)

    def test_component_no_function_nd(self, caplog):
        from hyperspy.component import Component

        class CustomComponent(Component):
            def __init__(self, p1=1, p2=2):
                Component.__init__(self, ("p1", "p2"))

                self.p1.value = p1
                self.p2.value = p2

            def function(self, x):
                p1 = self.p1.value
                p2 = self.p2.value
                return p1 + x * p2

        s = self.m.signal
        m = s.create_model()
        m.append(CustomComponent())

        _ = m.as_signal()
        with pytest.raises(ValueError):
            # out_of_range_to_nan not supported with lazy output
            _ = m.as_signal(lazy_output=True)

        with caplog.at_level(logging.WARNING):
            # should warn about slow implementation
            _ = m.as_signal(out_of_range_to_nan=False, lazy_output=True)
        assert "don't implement the `function_nd`" in caplog.text

    def test_value_unset(self):
        s = self.m.signal
        m = s.create_model()
        m.append(hs.model.components1D.Offset())
        with pytest.raises(ValueError):
            # the value are not set
            m.as_signal()

        m.set_parameters_value("offset", 1)
        out = m.as_signal()
        np.testing.assert_allclose(out.data, np.ones_like(out.data))


@lazifyTestClass
class TestCreateModel:
    def setup_method(self, method):
        self.s = hs.signals.Signal1D(np.asarray([0, 1]))
        self.im = hs.signals.Signal2D(np.ones([1, 1]))

    def test_create_model(self):
        from hyperspy.models.model1d import Model1D
        from hyperspy.models.model2d import Model2D

        assert isinstance(self.s.create_model(), Model1D)
        assert isinstance(self.im.create_model(), Model2D)


class TestAdjustPosition:
    def setup_method(self, method):
        self.s = hs.signals.Signal1D(np.random.rand(10, 10, 20))
        self.m = self.s.create_model()

    def test_enable_adjust_position(self):
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        assert len(self.m._position_widgets) == 1
        # Check that both line and label was added
        assert len(list(self.m._position_widgets.values())[0]) == 2

    def test_disable_adjust_position(self):
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        self.m.disable_adjust_position()
        assert len(self.m._position_widgets) == 0

    def test_enable_all(self):
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        self.m.append(hs.model.components1D.Gaussian())
        assert len(self.m._position_widgets) == 2

    def test_enable_all_zero_start(self):
        self.m.enable_adjust_position()
        self.m.append(hs.model.components1D.Gaussian())
        assert len(self.m._position_widgets) == 1

    def test_manual_close(self):
        self.m.append(hs.model.components1D.Gaussian())
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        list(self.m._position_widgets.values())[0][0].close()
        assert len(self.m._position_widgets) == 2
        assert len(list(self.m._position_widgets.values())[0]) == 1
        list(self.m._position_widgets.values())[0][0].close()
        assert len(self.m._position_widgets) == 1
        assert len(list(self.m._position_widgets.values())[0]) == 2
        self.m.disable_adjust_position()
        assert len(self.m._position_widgets) == 0

    def test_on_widget_moved_guard_prevents_reentrance(self):
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        widget = list(self.m._position_widgets.values())[0][0]

        original = self.m._reverse_lookup_position_widget
        call_count = 0

        def spy(w):
            nonlocal call_count
            call_count += 1
            return original(w)

        self.m._reverse_lookup_position_widget = spy
        self.m._updating_widget = True
        self.m._on_widget_moved(widget)
        assert call_count == 0

        self.m._updating_widget = False
        self.m._on_widget_moved(widget)
        assert call_count == 1

        self.m._reverse_lookup_position_widget = original
        self.m._updating_widget = True
        self.m._on_widget_moved(widget)
        self.m._updating_widget = False
        assert not self.m._updating_widget

    def test_disable_resets_blit_background(self):
        """disable_adjust_position resets blit cache to prevent
        ``draw_event`` handlers from drawing removed text artists."""
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        sig_plot = self.m._plot.signal_plot
        sig_plot._background = object()
        with mock.patch.object(sig_plot, "render_figure") as mock_render:
            self.m.disable_adjust_position()
        assert sig_plot._background is None
        mock_render.assert_called_once()

    def test_disable_plot_components_resets_blit_background(self):
        """``disable_plot_components`` resets blit cache to prevent
        ``draw_event`` handlers from drawing removed text artists."""
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        sig_plot = self.m._plot.signal_plot
        sig_plot._background = object()
        with mock.patch.object(sig_plot, "render_figure") as mock_render:
            self.m.disable_plot_components()
        assert sig_plot._background is None
        mock_render.assert_called_once()

    def test_remove_resets_blit_background(self):
        """``remove`` resets blit cache to prevent
        ``draw_event`` handlers from drawing removed artists."""
        g = hs.model.components1D.Gaussian()
        self.m.append(g)
        self.m.enable_adjust_position()
        sig_plot = self.m._plot.signal_plot
        sig_plot._background = object()
        with mock.patch.object(sig_plot, "render_figure") as mock_render:
            self.m.remove(g)
        assert sig_plot._background is None
        mock_render.assert_called()

    def test_disable_plot_components_no_crash_when_figure_none(self):
        """``disable_plot_components`` does not crash when figure is None
        (guard path for detached axes)."""
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        self.m._plot.signal_plot.figure = None
        self.m.disable_plot_components()

    def test_remove_no_crash_when_figure_none(self):
        """``remove`` does not crash when figure is None
        (guard path for detached axes)."""
        g = hs.model.components1D.Gaussian()
        self.m.append(g)
        self.m.enable_adjust_position()
        sig_plot = self.m._plot.signal_plot
        sig_plot.figure = None
        with mock.patch.object(sig_plot, "update"):
            self.m.remove(g)

    def test_disable_adjust_position_no_crash_when_figure_none(self):
        """``disable_adjust_position`` does not crash when figure is None
        (innermost guard path for detached axes)."""
        self.m.append(hs.model.components1D.Gaussian())
        self.m.enable_adjust_position()
        self.m._plot.signal_plot.figure = None
        self.m.disable_adjust_position()


class TestModel1DSetSignalRange:
    def setup_method(self, method):
        s = hs.signals.Signal1D(np.random.rand(10, 10, 20))
        s.axes_manager[-1].offset = 100
        m = s.create_model()
        self.s = s
        self.m = m

    def test_parse_value(self):
        m = self.m
        assert m._parse_signal_range_values(105, 110) == (5, 10)
        with pytest.raises(ValueError):
            m._parse_signal_range_values(89, 85)

    def test_parse_value_negative_scale(self):
        m = self.m
        s = self.s
        s.axes_manager[-1].scale = -1
        assert m._parse_signal_range_values(89, 85) == (11, 15)
        with pytest.raises(ValueError):
            m._parse_signal_range_values(85, 89)
        assert m._parse_signal_range_values(89, 20) == (11, 19)

    def test_parse_roi(self):
        m = self.m
        roi = hs.roi.SpanROI(105, 110)
        assert m._parse_signal_range_values(roi) == (5, 10)

    def test_set_signal_range_from_mask(self):
        m = self.m
        mask = np.ones(20, dtype=bool)
        mask[:2] = False
        mask[-4:] = False
        m.set_signal_range_from_mask(mask)
        np.testing.assert_allclose(m._channel_switches, mask)

    def test_set_signal_range_from_mask_error(self):
        m = self.m
        mask = np.ones(30, dtype=bool)
        with pytest.raises(ValueError):
            m.set_signal_range_from_mask(mask)

        mask = np.ones(30)
        with pytest.raises(ValueError):
            m.set_signal_range_from_mask(mask)


class TestPrintModelStatistics:
    def setup_method(self, method):
        x = np.linspace(0, 20, 200)
        y = (
            3 * np.exp(-((x - 5) ** 2) / (2 * 0.5**2))
            + 2 * np.exp(-((x - 10) ** 2) / (2 * 1.0**2))
            + 4 * np.exp(-((x - 15) ** 2) / (2 * 0.8**2))
        )
        s = hs.signals.Signal1D(y)
        m = s.create_model()
        gauss1 = hs.model.components1D.Gaussian()
        gauss2 = hs.model.components1D.Gaussian()
        gauss3 = hs.model.components1D.Gaussian()
        lorenz1 = hs.model.components1D.Lorentzian()
        lorenz2 = hs.model.components1D.Lorentzian()
        m.extend([gauss1, gauss2, gauss3, lorenz1, lorenz2])
        m.multifit()
        self.s = s
        self.m = m

    def test_print_model_statistics_no_thresholds(self):
        self.m.print_model_statistics()

    def test_print_model_statistics_with_thresholds(self):
        thresholds = {"A": {"min": 0.1, "max": 10}, "centre": {"max": 50}}
        self.m.print_model_statistics(thresholds=thresholds)

    def test_print_model_statistics_percentile_thresholds(self):
        thresholds = {"A": {"min": "1th", "max": "1th"}, "centre": {"max": "2th"}}
        self.m.print_model_statistics(thresholds=thresholds)

    def test_print_model_statistics_component_list(self):
        self.m.print_model_statistics(component_list=list(self.m))

    def test_print_model_statistics_output(self):
        from hyperspy.misc.model_tools import ModelStatistics

        out = str(ModelStatistics(self.m).__repr__())

        # Check that the Gaussian and Lorentzian components appear
        assert "Gaussian" in out
        assert "Gaussian_1" in out
        assert "Lorentzian" in out
        assert "Lorentzian_0" in out

        # Check that parameters such as A, centre, sigma/gamma appear
        assert "A" in out
        assert "centre" in out
        assert any(param in out for param in ["sigma", "gamma"])

        # Check that the statistics columns appear
        assert "mean" in out.lower()
        assert "std" in out.lower()
        assert "min" in out.lower()
        assert "max" in out.lower()

    def test_html_print(self):
        from hyperspy.misc.model_tools import ModelStatistics

        """Ensure that html print is giving sensible output"""
        assert "<td>centre</td>" in ModelStatistics(self.m)._repr_html_()

    def test_html_print_escapes_component_name(self):
        from hyperspy.misc.model_tools import ModelStatistics

        self.m[0].name = "<b>UNTRUSTED_COMPONENT</b>"
        html = ModelStatistics(self.m)._repr_html_()
        assert "&lt;b&gt;UNTRUSTED_COMPONENT&lt;/b&gt;" in html
        assert "<h4><b>UNTRUSTED_COMPONENT</b></h4>" not in html


class TestModelLoadDictionaryRobustness:
    # Restoring a model from a malformed dictionary must fail with a clear
    # ValueError instead of an unhandled KeyError, TypeError, AttributeError
    # or a delayed RecursionError.

    def _dictionary(self, twinned=False):
        s = hs.signals.Signal1D(np.arange(12.0))
        m = s.create_model()
        m.append(hs.model.components1D.Gaussian())
        if twinned:
            m.append(hs.model.components1D.Gaussian())
            m[0].A.twin = m[1].A
        return s, m.as_dictionary()

    def _twinned_parameter(self, dic):
        for comp in dic["components"]:
            for parameter in comp["parameters"]:
                if parameter["_twins"]:
                    return parameter
        raise AssertionError("The saved model has no twin reference")

    def test_valid_twins_roundtrip(self):
        s, dic = self._dictionary(twinned=True)
        restored = s.create_model(dictionary=dic)
        assert restored[0].A.twin is restored[1].A

    @pytest.mark.parametrize("flags", [None, b"", 1, []])
    def test_component_whitelist_flags_type_rejected(self, flags):
        s, dic = self._dictionary()
        dic["components"][0]["_whitelist"]["name"] = flags
        with pytest.raises(ValueError, match="flag"):
            s.create_model(dictionary=dic)

    def test_component_fn_none_value_rejected(self):
        s, dic = self._dictionary()
        dic["components"][0]["_whitelist"]["special_fn"] = "fn"
        dic["components"][0]["special_fn"] = None
        with pytest.raises(ValueError, match='"fn" flag'):
            s.create_model(dictionary=dic)

    @pytest.mark.parametrize("identifier", [[], {}, np.array(["G", "Voigt"])])
    def test_component_id_name_type_rejected(self, identifier):
        s, dic = self._dictionary()
        dic["components"][0]["_id_name"] = identifier
        with pytest.raises(ValueError, match="_id_name"):
            s.create_model(dictionary=dic)

    @pytest.mark.parametrize(
        "twins",
        [[0], None, [[]]],
    )
    def test_malformed_twin_references_rejected(self, twins):
        s, dic = self._dictionary(twinned=True)
        parameter = self._twinned_parameter(dic)
        parameter["_twins"] = twins
        with pytest.raises(ValueError, match="twin"):
            s.create_model(dictionary=dic)

    def test_self_twin_reference_rejected(self):
        s, dic = self._dictionary(twinned=True)
        parameter = self._twinned_parameter(dic)
        parameter["_twins"] = [parameter["self"]]
        with pytest.raises(ValueError, match="twinned to itself"):
            s.create_model(dictionary=dic)

    def test_component_whitelist_not_a_dictionary_rejected(self):
        s, dic = self._dictionary()
        dic["components"][0]["_whitelist"] = None
        with pytest.raises(ValueError, match="_whitelist"):
            s.create_model(dictionary=dic)

    def test_model_whitelist_not_a_dictionary_rejected(self):
        s, dic = self._dictionary()
        dic["_whitelist"] = None
        with pytest.raises(ValueError, match="_whitelist"):
            s.create_model(dictionary=dic)

    def test_incompatible_component_flags_rejected_before_constructor(self):
        s, dic = self._dictionary()
        # `id,init` would pass the saved value into the constructor as a
        # duplicate keyword; it must fail as an incompatible pair first.
        dic["components"][0]["_whitelist"]["name"] = "id,init"
        with pytest.raises(ValueError, match="not compatible"):
            s.create_model(dictionary=dic)
