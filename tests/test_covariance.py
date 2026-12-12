import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

import curve_curator.quantification as quantification
from curve_curator.models import LogisticModel
from curve_curator.toml_parser import set_default_values

COV_COLS = ['Curve Cov pEC50 Slope', 'Curve Cov pEC50 Front', 'Curve Cov pEC50 Back',
            'Curve Cov Slope Front', 'Curve Cov Slope Back', 'Curve Cov Front Back']
ERR_COLS = ['pEC50 Error', 'Curve Slope Error', 'Curve Front Error', 'Curve Back Error']
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CONCS = [0.0, 0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def _noisy_curve(seed=0):
    rng = np.random.default_rng(seed)
    x = np.log10(np.array(CONCS[2:]) * 1e-6)
    true = dict(pec50=6.0, slope=1.2, front=1.0, back=0.2)
    y = LogisticModel.core(x, **true) + rng.normal(0, 0.03, x.size)
    return x, y


def test_covariance_matches_scipy():
    x, y = _noisy_curve()
    # CurveCurator always includes the control point (x=-inf, y=1).
    xc, yc = np.append(-np.inf, x), np.append(1.0, y)
    model = LogisticModel(max_iterations=3000)
    model.set_boundaries(x)
    model.efficiently_fit_ols(xc, yc, noise=0.05)
    err = model.calculate_parameter_error(xc, yc)
    cov = model.get_params_cov()
    assert cov.shape == (4, 4)
    np.testing.assert_allclose(cov, cov.T, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(np.diag(cov), err ** 2, rtol=1e-12)
    np.testing.assert_allclose(err, list(model.get_params_error().values()))

    p = list(model.get_all_parameters().values())
    # scipy rejects -inf; a very negative x gives the same function value and zero pEC50/slope derivatives (like the NaN->0 jacobian).
    x_finite = np.where(np.isfinite(xc), xc, -100.0)
    _, pcov = curve_fit(lambda xx, a, b, c, d: LogisticModel.core(xx, a, b, c, d), x_finite, yc, p0=p)
    # Same Jacobian formula (analytic vs finite differences in scipy) at the same parameters: agree to finite-difference accuracy.
    np.testing.assert_allclose(cov, pcov, rtol=1e-3, atol=1e-9)


def test_getter_none_before_error_calculation():
    assert LogisticModel().get_params_cov() is None


def _config(n_conc=len(CONCS)):
    return set_default_values({
        '__file__': {'Path': '/tmp/dummy.toml'},
        'Meta': {'id': 't', 'description': 't', 'condition': '', 'treatment_time': '72 h'},
        'Experiment': {'experiments': list(range(n_conc)), 'doses': CONCS[:n_conc], 'dose_scale': '1e-06', 'dose_unit': 'uM',
                       'control_experiment': [0, 1], 'measurement_type': 'OTHER', 'data_type': 'OTHER',
                       'search_engine': 'OTHER', 'search_engine_version': '0'},
        'Paths': {'input_file': '/tmp/i.tsv', 'curves_file': '/tmp/c.tsv', 'normalization_file': '/tmp/n.txt',
                  'mad_file': '/tmp/m.txt', 'dashboard': '/tmp/d.html'},
        'Processing': {'available_cores': 1, 'max_missing': 100, 'imputation': False, 'normalization': False},
        'Curve Fit': {'type': 'OLS', 'speed': 'fast', 'max_iterations': 1000, 'interpolation': False, 'control_fold_change': True},
        'F Statistic': {'optimized_dofs': True, 'alpha': 0.05, 'fc_lim': 0.45},
    })


def _frame(rows, n_conc=len(CONCS)):
    data = {f'Raw {i}': [r[i] for r in rows] for i in range(n_conc)}
    data['Name'] = [f'c{i}' for i in range(len(rows))]
    return pd.DataFrame(data)


def _good_row():
    x, y = _noisy_curve(1)
    return [1.0, 1.0, *y]


def test_run_pipeline_emits_covariance_columns():
    bad = [1.0, 1.0] + [np.nan] * 6 + [0.5] * 3  # 3 finite dose points + control = 4 points (<= 4: not fitted)
    out = quantification.run_pipeline(_frame([_good_row(), bad]), _config(), decoy_mode=True)
    assert all(c in out.columns for c in COV_COLS)
    cols = list(out.columns)
    # existing columns keep their relative order and the new ones are appended after them
    assert cols.index('Curve P_Value') < cols.index(COV_COLS[0])
    assert cols[cols.index(COV_COLS[0]):cols.index(COV_COLS[0]) + 6] == COV_COLS
    good, short = out.iloc[0], out.iloc[1]
    assert np.isfinite(good[COV_COLS].astype(float)).all()
    for (i, j), col in zip(PAIRS, COV_COLS):
        err = good[ERR_COLS].astype(float).values
        # |corr| <= 1 is a necessary property of a valid covariance
        assert abs(good[col]) <= err[i] * err[j] * (1 + 1e-9)
    assert short[ERR_COLS].isna().all()
    assert short[COV_COLS].isna().all()


def test_fit_model_nan_tuple_width():
    res = quantification.fit_model(pd.Series([1.0, 1.0]), np.array([-6.0, -5.0]), None, LogisticModel(), {}, {})
    assert len(res) == 26 and all(np.isnan(res))
