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

import importlib
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.array as da
import numpy as np
import pytest

from hyperspy import signals
from hyperspy.decorators import lazifyTestClass
from hyperspy.exceptions import VisibleDeprecationWarning

sklearn = importlib.util.find_spec("sklearn")
skip_sklearn = pytest.mark.skipif(sklearn is None, reason="sklearn not installed")


def generate_low_rank_matrix(m=20, n=100, rank=5, random_seed=123):
    """Generate a low-rank matrix with specified size and rank for testing."""
    rng = np.random.RandomState(random_seed)
    U = rng.randn(m, rank)
    V = rng.randn(n, rank)
    X = abs(U @ V.T)
    X /= np.linalg.norm(X)
    return X


def test_error_axes():
    s = signals.BaseSignal(generate_low_rank_matrix())

    with pytest.raises(ValueError, match="not possible to decompose a dataset"):
        s.decomposition()


@skip_sklearn
def test_sklearn_pca_explained_variance_ratio_uses_total_variance():
    # Regression test for gh-3542: with output_dimension smaller than
    # the signal dimension, the ratio must not be renormalised over
    # only the retained components.
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(0)
    data = rng.normal(size=(40, 12)) @ np.diag(np.linspace(5, 0.5, 12))
    s = signals.Signal1D(data.copy())
    s.decomposition(
        algorithm="sklearn_pca",
        output_dimension=2,
        centre="navigation",
        print_info=False,
    )
    expected = PCA(n_components=2).fit(data).explained_variance_ratio_
    ratio = s.learning_results.explained_variance_ratio
    np.testing.assert_allclose(ratio, expected)
    assert ratio.sum() < 1
    assert s.learning_results.number_significant_components is not None


class TestNdAxes:
    def setup_method(self, method):
        """Create three signals with dimensions:

        s1 : <BaseSignal, title: , dimensions: (4, 3, 2|2, 3)>
        s2 : <BaseSignal, title: , dimensions: (2, 3|4, 3, 2)>
        s12 : <BaseSignal, title: , dimensions: (2, 3|4, 3, 2)>

        Where s12 data is transposed in respect to s2
        """
        rng = np.random.default_rng(123)
        dc1 = rng.random(size=(2, 3, 4, 3, 2))
        dc2 = np.rollaxis(np.rollaxis(dc1, -1), -1)
        s1 = signals.BaseSignal(dc1.copy())
        s2 = signals.BaseSignal(dc2)
        s12 = signals.BaseSignal(dc1.copy())
        for i, axis in enumerate(s1.axes_manager._axes):
            if i < 3:
                axis.navigate = True
            else:
                axis.navigate = False
        for i, axis in enumerate(s2.axes_manager._axes):
            if i < 2:
                axis.navigate = True
            else:
                axis.navigate = False
        for i, axis in enumerate(s12.axes_manager._axes):
            if i < 3:
                axis.navigate = False
            else:
                axis.navigate = True
        self.s1 = s1
        self.s2 = s2
        self.s12 = s12

    def test_consistency(self):
        s1 = self.s1
        s2 = self.s2
        s12 = self.s12
        s1.decomposition()
        s2.decomposition()
        s12.decomposition()
        np.testing.assert_array_almost_equal(
            s2.learning_results.loadings, s12.learning_results.loadings
        )
        np.testing.assert_array_almost_equal(
            s2.learning_results.factors, s12.learning_results.factors
        )
        np.testing.assert_array_almost_equal(
            s1.learning_results.loadings, s2.learning_results.factors
        )
        np.testing.assert_array_almost_equal(
            s1.learning_results.factors, s2.learning_results.loadings
        )

    def test_consistency_poissonian(self):
        s1 = self.s1
        s1n000 = self.s1.inav[0, 0, 0]
        s2 = self.s2
        s12 = self.s12
        s1.decomposition(normalize_poissonian_noise=True)
        s2.decomposition(normalize_poissonian_noise=True)
        s12.decomposition(normalize_poissonian_noise=True)
        np.testing.assert_array_almost_equal(
            s2.learning_results.loadings, s12.learning_results.loadings
        )
        np.testing.assert_array_almost_equal(
            s2.learning_results.factors, s12.learning_results.factors
        )
        np.testing.assert_array_almost_equal(
            s1.learning_results.loadings, s2.learning_results.factors
        )
        np.testing.assert_array_almost_equal(
            s1.learning_results.factors, s2.learning_results.loadings
        )
        # Check that views of the data don't change. See #871
        np.testing.assert_allclose(s1.inav[0, 0, 0].data, s1n000.data, rtol=1e-14)

    @pytest.mark.parametrize("poisson", [True, False])
    def test_consistency_masked(self, poisson):
        s1 = self.s1
        sig_mask = s1._get_signal_signal(dtype="bool")
        nav_mask = s1._get_navigation_signal(dtype="bool").T
        sig_mask.data[:1, :] = True
        nav_mask.data[:1, :, :] = True
        s1s = s1.isig[:, 1:]
        s1n = s1.inav[:, :, 1:]
        s1sn = s1n.isig[:, 1:]
        sig_mask_data = sig_mask.data
        nav_mask_data = nav_mask.data
        s1.decomposition(poisson, signal_mask=sig_mask)
        assert sig_mask_data is sig_mask.data
        s1s.decomposition(poisson)
        np.testing.assert_array_almost_equal(
            s1s.learning_results.explained_variance,
            s1.learning_results.explained_variance,
        )

        s1.decomposition(poisson, navigation_mask=nav_mask)
        assert nav_mask_data is nav_mask.data
        s1n.decomposition(poisson)
        np.testing.assert_array_almost_equal(
            s1n.learning_results.explained_variance,
            s1.learning_results.explained_variance,
        )

        s1.decomposition(poisson, navigation_mask=nav_mask, signal_mask=sig_mask)
        s1sn.decomposition(poisson)
        np.testing.assert_array_almost_equal(
            s1sn.learning_results.explained_variance,
            s1.learning_results.explained_variance,
        )


@lazifyTestClass
class TestGetModel:
    def setup_method(self, method):
        rng = np.random.RandomState(100)
        sources = signals.Signal1D(rng.standard_t(0.5, size=(3, 100)))
        maps = signals.Signal2D(rng.standard_t(0.5, size=(3, 4, 5)))
        self.s = (
            sources.inav[0] * maps.inav[0].T
            + sources.inav[1] * maps.inav[1].T
            + sources.inav[2] * maps.inav[2].T
        )

    @pytest.mark.parametrize("centre", [None, "signal"])
    def test_get_decomposition_model_centre(self, centre):
        s = self.s
        s.decomposition(algorithm="SVD", centre=centre, output_dimension=3)
        sc = self.s.get_decomposition_model(3)
        rms = np.sqrt(((sc.data - s.data) ** 2).sum())
        if isinstance(rms, da.Array):
            rms = rms.compute()
        assert rms < 5e-7

    @pytest.mark.parametrize("lazy_output", [True, False, None])
    def test_get_decomposition_model(self, lazy_output):
        s = self.s
        s.decomposition(algorithm="SVD", output_dimension=3)
        sc = self.s.get_decomposition_model(3, lazy_output=lazy_output)
        assert sc.data.shape == s.data.shape
        if lazy_output or (lazy_output is None and self.s._lazy):
            assert isinstance(sc.data, da.Array)
        else:
            assert isinstance(sc.data, np.ndarray)

    @skip_sklearn
    @pytest.mark.parametrize("lazy_output", [True, False, None])
    def test_get_bss_model(self, lazy_output):
        s = self.s
        s.decomposition(algorithm="SVD", output_dimension=3)
        s.blind_source_separation(3)
        sc = self.s.get_bss_model(lazy_output=lazy_output)
        if lazy_output or (lazy_output is None and self.s._lazy):
            assert isinstance(sc.data, da.Array)
        else:
            assert isinstance(sc.data, np.ndarray)
        rms = np.sqrt(((sc.data - s.data) ** 2).sum())
        if isinstance(rms, da.Array):
            rms = rms.compute()
        assert rms < 5e-7

    def test_get_decomposition_model_lazy_output_chunks(self):
        """lazy_output=True should produce signal with HyperSpy's
        chunking convention: signal axes as single chunks (-1)."""
        s = self.s.deepcopy()
        s.decomposition(algorithm="SVD", output_dimension=3)
        sc = s.get_decomposition_model(3, lazy_output=True, chunks=-1)
        assert isinstance(sc.data, da.Array)
        sig_axes = sc.axes_manager.signal_dimension
        # Signal axes must be single chunks: (-1,) * sig_dim
        assert sc.data.chunks[-sig_axes:] == ((sc.axes_manager.signal_size,),)

    def test_lazy_output_einsum_avoids_dask_reshape_crash(self):
        """Regression test for the old matmul+fold path that could
        crash with MemoryError when dask chunked the flattened
        navigation dimension.

        The old path (``a.T.reshape(self.data.shape)`` inside
        ``sc.fold()``) materialised a single chunk of up to
        nav_chunk × sig_size elements.  Even computing a small
        output slice would trigger the MemoryError because the
        whole intermediate chunk had to be materialised first.

        The new einsum path computes each output block directly
        from the corresponding multi-dimensional input blocks,
        avoiding this problem entirely.
        """
        rng = np.random.default_rng(42)
        # Signal size: 700×700 nav, 20000 energy channels.
        # The loadings array (~157 MiB with 5 components) triggers
        # dask chunking of the flattened nav dimension, which the
        # old matmul+fold path cannot handle.
        ny, nx, sig_len = 700, 700, 20000
        n_comp = 5
        nav_size = ny * nx

        # Use a lazy-zeros signal: the full 78 GB reconstruction
        # never needs to be materialised.
        lazy_data = da.zeros((ny, nx, sig_len), chunks=(-1, -1, -1))
        s = signals.Signal1D(lazy_data).as_lazy()

        # Inject factors/loadings as if decomposition had run.
        s.learning_results.factors = rng.random((sig_len, n_comp))
        s.learning_results.loadings = rng.random((nav_size, n_comp))

        # Exercise the einsum path with HyperSpy's chunking convention.
        # Passing chunks=-1 forces sig_chunks=-1 (signal axes whole).
        sc = s.get_decomposition_model(components=3, lazy_output=True, chunks=-1)
        assert isinstance(sc.data, da.Array)

        # With the old code, even computing [0:3, 0:3, :] would
        # crash.  The einsum path should handle it fine.
        sl = sc.data[0:3, 0:3, :].compute()
        assert sl.shape == (3, 3, sig_len)
        assert np.all(np.isfinite(sl))

        # Check HyperSpy's chunking convention: signal axes whole.
        assert sc.data.chunks[-1] == (sig_len,)


@lazifyTestClass
class TestGetModelSignal2D:
    def setup_method(self, method):
        rng = np.random.default_rng(123)
        nav_y, nav_x, sig_y, sig_x, n_comp = 4, 5, 6, 7, 3
        loadings = rng.standard_normal((nav_y * nav_x, n_comp))
        factors = rng.standard_normal((sig_y * sig_x, n_comp))
        data = (loadings @ factors.T).reshape(nav_y, nav_x, sig_y, sig_x)
        self.n_comp = n_comp
        self.sig_shape = (sig_y, sig_x)
        self.s = signals.Signal2D(data)

    @pytest.mark.parametrize("lazy_output", [True, False, None])
    def test_get_decomposition_model(self, lazy_output):
        s = self.s
        s.decomposition(algorithm="SVD", output_dimension=self.n_comp)
        sc = s.get_decomposition_model(self.n_comp, lazy_output=lazy_output)

        assert sc.data.shape == s.data.shape
        assert sc.axes_manager.signal_dimension == 2
        if lazy_output or (lazy_output is None and s._lazy):
            assert isinstance(sc.data, da.Array)
        else:
            assert isinstance(sc.data, np.ndarray)

        rms = np.sqrt(((sc.data - s.data) ** 2).sum())
        if isinstance(rms, da.Array):
            rms = rms.compute()
        assert rms < 5e-7

    def test_get_decomposition_model_centre(self):
        s = self.s
        s.decomposition(algorithm="SVD", centre="signal", output_dimension=self.n_comp)

        assert s.learning_results.mean is not None

        sc = s.get_decomposition_model(self.n_comp)
        assert sc.data.shape == s.data.shape
        assert sc.axes_manager.signal_dimension == 2

        rms = np.sqrt(((sc.data - s.data) ** 2).sum())
        if isinstance(rms, da.Array):
            rms = rms.compute()
        assert rms < 5e-7

    def test_get_decomposition_model_lazy_output_chunks(self):
        s = self.s
        s.decomposition(algorithm="SVD", output_dimension=self.n_comp)
        sc = s.get_decomposition_model(self.n_comp, lazy_output=True, chunks=-1)

        assert isinstance(sc.data, da.Array)
        assert sc.axes_manager.signal_dimension == 2
        assert sc.data.chunks[-2:] == ((self.sig_shape[0],), (self.sig_shape[1],))


@lazifyTestClass
class TestGetScreePlotData:
    def setup_method(self, method):
        s = signals.BaseSignal(np.empty(1))
        self.s = s

    def test_data(self):
        self.s.learning_results.explained_variance_ratio = np.asarray([2, 4])
        np.testing.assert_array_equal(
            self.s.get_scree_plot_data().data, np.asarray([2, 4])
        )

    def test_no_evr(self):
        with pytest.raises(AttributeError):
            self.s.get_scree_plot_data()


class TestEstimateElbowPosition:
    def setup_method(self, method):
        s = signals.BaseSignal(np.empty(1))
        s.learning_results.explained_variance_ratio = np.asarray(
            [
                10e-1,
                5e-2,
                9e-3,
                1e-3,
                9e-5,
                5e-5,
                3.0e-5,
                2.2e-5,
                1.9e-5,
                1.8e-5,
                1.7e-5,
                1.6e-5,
            ]
        )
        self.s = s

    def test_elbow_position_array(self):
        variance = self.s.learning_results.explained_variance_ratio
        elbow = self.s.estimate_elbow_position(variance)
        assert elbow == 4

    def test_elbow_position_log(self):
        variance = self.s.learning_results.explained_variance_ratio
        elbow = self.s.estimate_elbow_position(variance, log=False)
        assert elbow == 1

    def test_elbow_position_none(self):
        _ = self.s.learning_results.explained_variance_ratio
        elbow = self.s.estimate_elbow_position(None)
        assert elbow == 4

    def test_elbow_position_error(self):
        self.s.learning_results.explained_variance_ratio = None
        with pytest.raises(
            ValueError, match="decomposition must be performed before calling"
        ):
            _ = self.s.estimate_elbow_position(None)

    # Should be removed in scikit-learn 0.26
    # https://scikit-learn.org/dev/whats_new/v0.24.html#sklearn-cross-decomposition
    @pytest.mark.filterwarnings(
        "ignore:The 'init' value, when 'init=None':FutureWarning"
    )
    @skip_sklearn
    def test_store_number_significant_components(self):
        s = signals.Signal1D(generate_low_rank_matrix())
        s.decomposition()
        assert s.learning_results.number_significant_components == 2

        # Check that number_significant_components is reset properly
        s.decomposition(algorithm="NMF", max_iter=500)
        assert s.learning_results.number_significant_components is None


class TestReverseDecompositionComponent:
    def setup_method(self, method):
        s = signals.BaseSignal(np.zeros(1))
        self.factors = np.ones([2, 3])
        self.loadings = np.ones([2, 3])
        s.learning_results.factors = self.factors.copy()
        s.learning_results.loadings = self.loadings.copy()
        self.s = s

    def test_reversal_factors_one_component_reversed(self):
        self.s.reverse_decomposition_component(0)
        np.testing.assert_array_equal(
            self.s.learning_results.factors[:, 0], self.factors[:, 0] * -1
        )

    def test_reversal_loadings_one_component_reversed(self):
        self.s.reverse_decomposition_component(0)
        np.testing.assert_array_equal(
            self.s.learning_results.loadings[:, 0], self.loadings[:, 0] * -1
        )

    def test_reversal_factors_one_component_not_reversed(self):
        self.s.reverse_decomposition_component(0)
        np.testing.assert_array_equal(
            self.s.learning_results.factors[:, 1:], self.factors[:, 1:]
        )

    def test_reversal_loadings_one_component_not_reversed(self):
        self.s.reverse_decomposition_component(0)
        np.testing.assert_array_equal(
            self.s.learning_results.loadings[:, 1:], self.loadings[:, 1:]
        )

    def test_reversal_factors_multiple_components_reversed(self):
        self.s.reverse_decomposition_component((0, 2))
        np.testing.assert_array_equal(
            self.s.learning_results.factors[:, (0, 2)], self.factors[:, (0, 2)] * -1
        )

    def test_reversal_loadings_multiple_components_reversed(self):
        self.s.reverse_decomposition_component((0, 2))
        np.testing.assert_array_equal(
            self.s.learning_results.loadings[:, (0, 2)], self.loadings[:, (0, 2)] * -1
        )

    def test_reversal_factors_multiple_components_not_reversed(self):
        self.s.reverse_decomposition_component((0, 2))
        np.testing.assert_array_equal(
            self.s.learning_results.factors[:, 1], self.factors[:, 1]
        )

    def test_reversal_loadings_multiple_components_not_reversed(self):
        self.s.reverse_decomposition_component((0, 2))
        np.testing.assert_array_equal(
            self.s.learning_results.loadings[:, 1], self.loadings[:, 1]
        )


class TestNormalizeComponents:
    def setup_method(self, method):
        s = signals.BaseSignal(np.zeros(1))
        self.factors = np.ones([2, 3])
        self.loadings = np.ones([2, 3])
        s.learning_results.factors = self.factors.copy()
        s.learning_results.loadings = self.loadings.copy()
        s.learning_results.bss_factors = self.factors.copy()
        s.learning_results.bss_loadings = self.loadings.copy()
        self.s = s

    def test_normalize_bss_factors(self):
        s = self.s
        s.normalize_bss_components(target="factors", function=np.sum)
        np.testing.assert_array_equal(
            s.learning_results.bss_factors, self.factors / 2.0
        )
        np.testing.assert_array_equal(
            s.learning_results.bss_loadings, self.loadings * 2.0
        )

    def test_normalize_bss_loadings(self):
        s = self.s
        s.normalize_bss_components(target="loadings", function=np.sum)
        np.testing.assert_array_equal(
            s.learning_results.bss_factors, self.factors * 2.0
        )
        np.testing.assert_array_equal(
            s.learning_results.bss_loadings, self.loadings / 2.0
        )

    def test_normalize_decomposition_factors(self):
        s = self.s
        s.normalize_decomposition_components(target="factors", function=np.sum)
        np.testing.assert_array_equal(s.learning_results.factors, self.factors / 2.0)
        np.testing.assert_array_equal(s.learning_results.loadings, self.loadings * 2.0)

    def test_normalize_decomposition_loadings(self):
        s = self.s
        s.normalize_decomposition_components(target="loadings", function=np.sum)
        np.testing.assert_array_equal(s.learning_results.factors, self.factors * 2.0)
        np.testing.assert_array_equal(s.learning_results.loadings, self.loadings / 2.0)


class TestDecompositionAlgorithm:
    def setup_method(self, method):
        self.s = signals.Signal1D(generate_low_rank_matrix())

    @pytest.mark.parametrize("algorithm", ["SVD", "MLPCA", "RPCA"])
    def test_decomposition(self, algorithm):
        self.s.decomposition(algorithm=algorithm, output_dimension=2)

    # Warning filter can be removed after scikit-learn >= 0.22
    # See sklearn.decomposition.sparse_pca.SparsePCA docstring
    @pytest.mark.filterwarnings("ignore:normalize_components=False:DeprecationWarning")
    @skip_sklearn
    @pytest.mark.parametrize("algorithm", ["RPCA", "ORPCA", "ORNMF", "MLPCA"])
    def test_decomposition_output_dimension_not_given(self, algorithm):
        with pytest.raises(ValueError, match="`output_dimension` must be specified"):
            self.s.decomposition(algorithm=algorithm, return_info=False)

    def test_algorithm_error(self):
        with pytest.raises(ValueError, match="not recognised. Expected"):
            self.s.decomposition(algorithm="uniform")


class TestPrintInfo:
    def setup_method(self, method):
        self.s = signals.Signal1D(generate_low_rank_matrix())

    @pytest.mark.parametrize("algorithm", ["SVD", "MLPCA"])
    def test_decomposition(self, algorithm, capfd):
        self.s.decomposition(algorithm=algorithm, output_dimension=2)
        captured = capfd.readouterr()
        assert "Decomposition info:" in captured.out

    # Warning filter can be removed after scikit-learn >= 0.22
    # See sklearn.decomposition.sparse_pca.SparsePCA docstring
    @pytest.mark.filterwarnings("ignore:normalize_components=False:DeprecationWarning")
    @skip_sklearn
    @pytest.mark.parametrize(
        "algorithm", ["sklearn_pca", "NMF", "sparse_pca", "mini_batch_sparse_pca"]
    )
    def test_decomposition_sklearn(self, capfd, algorithm):
        self.s.decomposition(algorithm=algorithm, output_dimension=5)
        captured = capfd.readouterr()
        assert "Decomposition info:" in captured.out
        assert "scikit-learn estimator:" in captured.out

    @pytest.mark.parametrize("algorithm", ["SVD"])
    def test_no_print(self, algorithm, capfd):
        self.s.decomposition(algorithm=algorithm, output_dimension=2, print_info=False)
        captured = capfd.readouterr()
        assert "Decomposition info:" not in captured.out


class TestReturnInfo:
    def setup_method(self, method):
        self.s = signals.Signal1D(generate_low_rank_matrix())

    @pytest.mark.parametrize("algorithm", ["SVD", "MLPCA"])
    def test_decomposition_not_supported(self, algorithm):
        assert (
            self.s.decomposition(
                algorithm=algorithm, return_info=True, output_dimension=2
            )
            is None
        )

    # Warning filter can be removed after scikit-learn >= 0.22
    # See sklearn.decomposition.sparse_pca.SparsePCA docstring
    @pytest.mark.filterwarnings("ignore:normalize_components=False:DeprecationWarning")
    @skip_sklearn
    @pytest.mark.parametrize("return_info", [True, False])
    @pytest.mark.parametrize(
        "algorithm",
        [
            "RPCA",
            "ORPCA",
            "ORNMF",
            "sklearn_pca",
            "NMF",
            "sparse_pca",
            "mini_batch_sparse_pca",
        ],
    )
    def test_decomposition_supported(self, algorithm, return_info):
        out = self.s.decomposition(
            algorithm=algorithm, return_info=return_info, output_dimension=2
        )
        assert (out is not None) is return_info


class TestNonFloatTypeError:
    def setup_method(self, method):
        mat = generate_low_rank_matrix()
        self.s_int = signals.Signal1D((mat * 20).astype("int"))
        self.s_float = signals.Signal1D(mat)

    def test_decomposition_error(self):
        self.s_float.decomposition()
        with pytest.raises(TypeError):
            self.s_int.decomposition()


class TestLoadDecompositionResults:
    def setup_method(self, method):
        self.s = signals.Signal1D([[1.1, 1.2, 1.4, 1.3], [1.5, 1.5, 1.4, 1.2]])

    def test_load_decomposition_results(self):
        """Test whether the sequence of loading learning results and then
        saving the signal causes errors. See #2093.
        """
        with TemporaryDirectory() as tmpdir:
            self.s.decomposition()
            fname1 = Path(tmpdir, "results.npz")
            self.s.learning_results.save(fname1)
            self.s.learning_results.load(fname1)
            fname2 = Path(tmpdir, "output.hspy")
            self.s.save(fname2)
            assert isinstance(self.s.learning_results.decomposition_algorithm, str)


class TestComplexSignalDecomposition:
    def setup_method(self, method):
        rng = np.random.default_rng(123)
        real = rng.random(size=(8, 8))
        imag = rng.random(size=(8, 8))
        s_complex_dtype = signals.ComplexSignal1D(real + 1j * imag - 1j * imag)
        s_real_dtype = signals.ComplexSignal1D(real)
        s_complex_dtype.decomposition()
        s_real_dtype.decomposition()
        self.s_complex_dtype = s_complex_dtype
        self.s_real_dtype = s_real_dtype

    def test_imaginary_is_zero(self):
        np.testing.assert_allclose(self.s_complex_dtype.data.imag, 0.0)

    def test_decomposition_independent_of_complex_dtype(self):
        complex_pca = self.s_complex_dtype.get_decomposition_model(5)
        real_pca = self.s_real_dtype.get_decomposition_model(5)
        np.testing.assert_almost_equal((complex_pca - real_pca).data.max(), 0.0)

    def test_first_r_values_of_scree_non_zero(self):
        """For low-rank matrix by creating a = RandomComplex(m, r) and
        b = RandomComplex(n, r), then performing PCA on the result of a.b^T
        (i.e. an m x n matrix).
        The first r values of scree plot / singular values should be non-zero.
        """
        m, n, r = 32, 32, 3
        rng = np.random.default_rng(123)

        A = rng.random(size=(m, r)) + 1j * rng.random(size=(m, r))
        B = rng.random(size=(n, r)) + 1j * rng.random(size=(n, r))

        s = signals.ComplexSignal1D(A @ B.T)
        s.decomposition()
        np.testing.assert_almost_equal(s.get_scree_plot_data().data[r:].sum(), 0)


@pytest.mark.parametrize("reproject", [None, "navigation", "signal", "both"])
def test_decomposition_reproject(reproject):
    s = signals.Signal1D(generate_low_rank_matrix())
    s.decomposition(reproject=reproject)


@skip_sklearn
@pytest.mark.parametrize("reproject", ["signal", "both"])
def test_decomposition_reproject_warning(reproject):
    s = signals.Signal1D(generate_low_rank_matrix())
    with pytest.warns(
        UserWarning, match="Reprojecting the signal is not yet supported"
    ):
        s.decomposition(algorithm="NMF", reproject=reproject, max_iter=500)


@skip_sklearn
def test_decomposition_pipeline():
    """Tests that a simple sklearn pipeline is an acceptable algorithm."""
    s = signals.Signal1D(generate_low_rank_matrix())

    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    est = Pipeline([("scaler", StandardScaler()), ("PCA", PCA(n_components=2))])
    out = s.decomposition(algorithm=est, output_dimension=2, return_info=True)

    assert hasattr(out, "steps")
    assert hasattr(out.named_steps["PCA"], "explained_variance_")


@skip_sklearn
def test_decomposition_gridsearchcv():
    """Tests that a simple sklearn GridSearchCV is an acceptable algorithm."""
    s = signals.Signal1D(generate_low_rank_matrix())

    from sklearn.decomposition import PCA
    from sklearn.model_selection import GridSearchCV

    est = GridSearchCV(PCA(), {"n_components": (2, 3)}, cv=5)
    out = s.decomposition(algorithm=est, output_dimension=2, return_info=True)

    assert hasattr(out, "best_estimator_")
    assert hasattr(out, "cv_results_")
    np.testing.assert_allclose(out.best_score_, 268.700158)


def test_decomposition_mlpca_var_func():
    s = signals.Signal1D(generate_low_rank_matrix())
    s.decomposition(output_dimension=2, algorithm="MLPCA", var_func=lambda x: x)


def test_decomposition_mlpca_warnings_errors():
    s = signals.Signal1D(generate_low_rank_matrix())

    with pytest.raises(
        ValueError, match="`var_func` and `var_array` cannot both be defined"
    ):
        s.decomposition(
            output_dimension=2,
            algorithm="MLPCA",
            var_func=[1, 2, 3],
            var_array=s.data.copy(),
        )

    with pytest.raises(ValueError, match="`var_array` must have the same shape"):
        s.decomposition(
            output_dimension=2,
            algorithm="MLPCA",
            var_array=s.data.copy()[:-3, :-3],
        )

    with pytest.raises(
        ValueError, match="`var_func` must be either a function or an array"
    ):
        s.decomposition(output_dimension=2, algorithm="MLPCA", var_func="func")

    with pytest.warns(
        UserWarning,
        match="does not make sense to normalize Poisson noise",
    ):
        s.decomposition(
            normalize_poissonian_noise=True, algorithm="MLPCA", output_dimension=2
        )


def test_negative_values_error():
    x = generate_low_rank_matrix()
    x[0, 0] = -1.0
    s = signals.Signal1D(x)
    with pytest.raises(ValueError, match="Negative values found in data!"):
        s.decomposition(normalize_poissonian_noise=True)


def test_undo_treatments_error():
    s = signals.Signal1D(generate_low_rank_matrix())
    s.decomposition(output_dimension=2)
    with pytest.warns(VisibleDeprecationWarning):
        with pytest.raises(AttributeError, match="Unable to undo data pre-treatments!"):
            s.undo_treatments()


def test_normalize_components_errors():
    s = signals.Signal1D(generate_low_rank_matrix())

    with pytest.raises(ValueError, match="can only be called after s.decomposition"):
        s.normalize_decomposition_components(target="loadings")

    s.decomposition()

    with pytest.raises(ValueError, match="target must be"):
        s.normalize_decomposition_components(target="uniform")


def test_centering_error():
    s = signals.Signal1D(generate_low_rank_matrix())

    with pytest.raises(
        ValueError, match="normalize_poissonian_noise=True is only compatible"
    ):
        s.decomposition(normalize_poissonian_noise=True, centre="navigation")

    with pytest.raises(ValueError, match="`centre` must be None"):
        s.decomposition(centre="random")


@pytest.mark.parametrize("mask_as_array", [True, False])
def test_decomposition_navigation_mask(mask_as_array):
    s = signals.Signal1D(generate_low_rank_matrix())
    navigation_mask = s.sum(-1) < 1.5
    if mask_as_array:
        navigation_mask = navigation_mask
    s.decomposition(navigation_mask=navigation_mask)
    data = s.get_decomposition_loadings().inav[0].data
    # Use np.argwhere(np.isnan(data)) to get the indices
    np.testing.assert_allclose(data[[2, 5, 7, 8, 12, 13, 15, 19]], np.full(8, np.nan))
    assert not np.isnan(s.get_decomposition_factors().data).any()


@pytest.mark.parametrize("mask_as_array", [True, False])
def test_decomposition_signal_mask(mask_as_array):
    s = signals.Signal1D(generate_low_rank_matrix())
    signal_mask = s.sum(0) < 0.25
    if mask_as_array:
        signal_mask = signal_mask.data
    s.decomposition(signal_mask=signal_mask)
    data = s.get_decomposition_factors().inav[0].data
    # Use np.argwhere(np.isnan(data)) to get the indices
    np.testing.assert_allclose(
        data[[5, 12, 14, 15, 18, 21, 27, 28, 32, 43, 52, 55, 57, 59, 62, 79, 83]],
        np.full(17, np.nan),
    )
    assert not np.isnan(s.get_decomposition_loadings().data).any()


@pytest.mark.parametrize("normalise_poissonian_noise", [True, False])
def test_decomposition_mask_all_data(normalise_poissonian_noise):
    with pytest.raises(ValueError, match="All the data are masked"):
        s = signals.Signal1D(generate_low_rank_matrix())
        signal_mask = s.sum(0) >= s.sum(0).min()
        s.decomposition(normalise_poissonian_noise, signal_mask=signal_mask)

    with pytest.raises(ValueError, match="All the data are masked"):
        s = signals.Signal1D(generate_low_rank_matrix())
        navigation_mask = s.sum(-1) >= 0
        s.decomposition(normalise_poissonian_noise, navigation_mask=navigation_mask)


@lazifyTestClass
class TestDataPreservation:
    """Verify the original signal data is unchanged after decomposition."""

    def setup_method(self, method):
        rng = np.random.RandomState(42)
        self.s = signals.Signal1D(rng.random((12, 25, 48)))

    def _save_and_assert(self, **decomp_kwargs):
        """Run decomposition and assert the signal's data is preserved."""
        saved = self.s.data.copy()
        self.s.decomposition(output_dimension=3, **decomp_kwargs)
        np.testing.assert_allclose(self.s.data, saved, rtol=1e-14)

    def test_unmasked_default(self):
        self._save_and_assert()

    def test_unmasked_copy_true_deprecated(self):
        if self.s._lazy:
            pytest.skip("copy parameter not supported on lazy signals")
        with pytest.warns(VisibleDeprecationWarning):
            self._save_and_assert(copy=True)

    def test_poisson_default(self):
        self._save_and_assert(normalize_poissonian_noise=True)

    def test_poisson_copy_true_deprecated(self):
        if self.s._lazy:
            pytest.skip("copy parameter not supported on lazy signals")
        with pytest.warns(VisibleDeprecationWarning):
            self._save_and_assert(normalize_poissonian_noise=True, copy=True)

    def test_with_nav_mask(self):
        # navigation_shape is (25, 12) in display order (axes reversed)
        nav_mask = np.zeros((25, 12), dtype=bool)
        nav_mask[0, :] = True
        self._save_and_assert(navigation_mask=nav_mask)

    def test_with_sig_mask(self):
        sig_mask = np.zeros(48, dtype=bool)
        sig_mask[:5] = True
        self._save_and_assert(signal_mask=sig_mask)

    def test_with_both_masks(self):
        nav_mask = np.zeros((25, 12), dtype=bool)
        nav_mask[0, :] = True
        sig_mask = np.zeros(48, dtype=bool)
        sig_mask[:5] = True
        self._save_and_assert(navigation_mask=nav_mask, signal_mask=sig_mask)

    def test_poisson_with_both_masks(self):
        nav_mask = np.zeros((25, 12), dtype=bool)
        nav_mask[0, :] = True
        sig_mask = np.zeros(48, dtype=bool)
        sig_mask[:5] = True
        self._save_and_assert(
            normalize_poissonian_noise=True,
            navigation_mask=nav_mask,
            signal_mask=sig_mask,
        )

    def test_poisson_masked(self):
        nav_mask = np.zeros((25, 12), dtype=bool)
        nav_mask[0, :] = True
        self._save_and_assert(normalize_poissonian_noise=True, navigation_mask=nav_mask)

    def test_reproject_navigation_with_mask(self):
        nav_mask = np.zeros((25, 12), dtype=bool)
        nav_mask[0, :] = True
        self._save_and_assert(navigation_mask=nav_mask, reproject="navigation")

    def test_reproject_both_with_mask(self):
        sig_mask = np.zeros(48, dtype=bool)
        sig_mask[:5] = True
        self._save_and_assert(signal_mask=sig_mask, reproject="both")


class TestPoissonNormalizationQuality:
    """Verify that normalize_poissonian_noise=True improves decomposition quality
    on data with Poisson noise, for eager (non-lazy) SVD only."""

    def test_poisson_normalization_improves_reconstruction(self):
        """normalize_poissonian_noise=True yields lower reconstruction error
        than plain SVD on Poisson-noisy low-rank data.

        The test creates an exact rank-5 dataset, adds Poisson noise, then
        decomposes with and without Keenan-Kotula variance-stabilizing
        normalization.  The normalized path should recover the underlying
        low-rank signal more accurately.
        """
        rng = np.random.default_rng(42)
        nav, sig, rank = 120, 64, 5

        # Rank-5 noiseless signal (positive, like EELS/EDX counts)
        U = np.abs(rng.standard_normal((nav, rank)))
        V = np.abs(rng.standard_normal((sig, rank)))
        X_clean = U @ V.T
        X_clean = X_clean * 100 / X_clean.mean()

        X_noisy = rng.poisson(X_clean).astype(float)

        # All-different 3D dimensions: 8×15 = 120 nav, 64 sig
        shape_3d = (8, 15, 64)

        s_norm = signals.Signal1D(X_noisy.copy().reshape(shape_3d))
        s_norm.decomposition(
            algorithm="SVD",
            output_dimension=rank,
            normalize_poissonian_noise=True,
            print_info=False,
        )
        recon_norm = s_norm.get_decomposition_model(components=rank).data
        err_norm = np.linalg.norm(recon_norm.ravel() - X_clean.ravel())

        s_plain = signals.Signal1D(X_noisy.copy().reshape(shape_3d))
        s_plain.decomposition(
            algorithm="SVD",
            output_dimension=rank,
            normalize_poissonian_noise=False,
            print_info=False,
        )
        recon_plain = s_plain.get_decomposition_model(components=rank).data
        err_plain = np.linalg.norm(recon_plain.ravel() - X_clean.ravel())

        assert err_norm < err_plain, (
            f"Poisson normalization error {err_norm:.4f} >= "
            f"plain SVD error {err_plain:.4f} — "
            f"normalize_poissonian_noise=True should improve reconstruction"
        )


class TestLazyPoissonNormalizationQuality:
    """Lazy variant: normalize_poissonian_noise=True improves reconstruction
    of Poisson-noisy low-rank data with lazy (dask-backed) signals.

    Uses ``svd_solver='full'`` (exact TSQR) to avoid the stochasticity of
    the randomized solver, which can mask the normalization benefit.
    """

    def test_poisson_normalization_improves_reconstruction(self):
        rng = np.random.default_rng(42)
        nav, sig, rank = 120, 64, 5

        U = np.abs(rng.standard_normal((nav, rank)))
        V = np.abs(rng.standard_normal((sig, rank)))
        X_clean = U @ V.T
        X_clean = X_clean * 100 / X_clean.mean()

        X_noisy = rng.poisson(X_clean).astype(float)

        shape_3d = (8, 15, 64)

        s_norm = signals.Signal1D(X_noisy.copy().reshape(shape_3d)).as_lazy()
        s_norm.decomposition(
            algorithm="SVD",
            svd_solver="full",
            output_dimension=rank,
            normalize_poissonian_noise=True,
            print_info=False,
        )
        recon_norm = s_norm.get_decomposition_model(components=rank).data.compute()
        err_norm = np.linalg.norm(recon_norm.ravel() - X_clean.ravel())

        s_plain = signals.Signal1D(X_noisy.copy().reshape(shape_3d)).as_lazy()
        s_plain.decomposition(
            algorithm="SVD",
            svd_solver="full",
            output_dimension=rank,
            normalize_poissonian_noise=False,
            print_info=False,
        )
        recon_plain = s_plain.get_decomposition_model(components=rank).data.compute()
        err_plain = np.linalg.norm(recon_plain.ravel() - X_clean.ravel())

        assert err_norm < err_plain, (
            f"Poisson normalization error {err_norm:.4f} >= "
            f"plain SVD error {err_plain:.4f} — "
            f"normalize_poissonian_noise=True should improve reconstruction"
        )


class TestComplexDtypePreservationWithMask:
    """Regression: ``_nan_expand_rows`` must preserve complex dtype when
    expanding masked positions.  The function previously hard-coded
    ``dtype=float`` on the NaN placeholders, which silently dropped the
    imaginary part (accompanied by a ``ComplexWarning``)."""

    def test_nav_mask_preserves_loadings_dtype(self):
        """Navigation mask → loadings are expanded; dtype must stay complex128."""
        rng = np.random.default_rng(42)
        # ALL-DIFFERENT dims: (7, 11, 13) → navigation (7, 11), signal 13
        data = (rng.random((7, 11, 13)) + 1j * rng.random((7, 11, 13))).astype(
            np.complex128
        )
        s = signals.ComplexSignal1D(data)
        nav_shape = s.axes_manager.navigation_shape  # display order: (11, 7)
        nav_mask = np.zeros(nav_shape, dtype=bool)
        nav_mask[0, 0] = True
        nav_mask[5, 3] = True
        s.decomposition(
            algorithm="SVD",
            output_dimension=5,
            navigation_mask=nav_mask,
            print_info=False,
        )
        assert s.learning_results.loadings.dtype == np.complex128, (
            f"Expected loadings.dtype == complex128 (nav mask), "
            f"got {s.learning_results.loadings.dtype}"
        )

    def test_signal_mask_preserves_factors_dtype(self):
        """Signal mask → factors are expanded; dtype must stay complex128."""
        rng = np.random.default_rng(42)
        data = (rng.random((7, 11, 13)) + 1j * rng.random((7, 11, 13))).astype(
            np.complex128
        )
        s = signals.ComplexSignal1D(data)
        sig_mask = np.zeros(13, dtype=bool)
        sig_mask[0] = True
        sig_mask[5] = True
        s.decomposition(
            algorithm="SVD",
            output_dimension=5,
            signal_mask=sig_mask,
            print_info=False,
        )
        assert s.learning_results.factors.dtype == np.complex128, (
            f"Expected factors.dtype == complex128 (signal mask), "
            f"got {s.learning_results.factors.dtype}"
        )

    def test_lazy_nav_mask_preserves_loadings_dtype(self):
        """Lazy + navigation mask → loadings dtype must stay complex128."""
        rng = np.random.default_rng(42)
        data = (rng.random((7, 11, 13)) + 1j * rng.random((7, 11, 13))).astype(
            np.complex128
        )
        s = signals.ComplexSignal1D(data).as_lazy()
        nav_shape = s.axes_manager.navigation_shape
        nav_mask = np.zeros(nav_shape, dtype=bool)
        nav_mask[0, 0] = True
        nav_mask[5, 3] = True
        s.decomposition(
            algorithm="SVD",
            svd_solver="randomized",
            output_dimension=5,
            navigation_mask=nav_mask,
            print_info=False,
        )
        assert s.learning_results.loadings.dtype == np.complex128, (
            f"Expected loadings.dtype == complex128 (lazy+nav mask), "
            f"got {s.learning_results.loadings.dtype}"
        )

    def test_lazy_signal_mask_preserves_factors_dtype(self):
        """Lazy + signal mask → factors dtype must stay complex128."""
        rng = np.random.default_rng(42)
        data = (rng.random((7, 11, 13)) + 1j * rng.random((7, 11, 13))).astype(
            np.complex128
        )
        s = signals.ComplexSignal1D(data).as_lazy()
        sig_mask = np.zeros(13, dtype=bool)
        sig_mask[0] = True
        sig_mask[5] = True
        s.decomposition(
            algorithm="SVD",
            svd_solver="randomized",
            output_dimension=5,
            signal_mask=sig_mask,
            print_info=False,
        )
        assert s.learning_results.factors.dtype == np.complex128, (
            f"Expected factors.dtype == complex128 (lazy+signal mask), "
            f"got {s.learning_results.factors.dtype}"
        )
