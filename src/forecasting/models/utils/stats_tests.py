"""Intervalos de confianza y pruebas de hipotesis para comparar modelos de pronóstico.

Contrasta H1 / H2 con el mismo conjunto de ventanas de backtesting para ambos modelos:
  * paired_bootstrap : IC del RMSLE de cada modelo y de la reduccion relativa (bootstrap
                       pareado, por bloques de ventanas o por series).
  * wilcoxon_windows : prueba de rangos con signo sobre la diferencia de MSLE por ventana.
  * diebold_mariano  : DM con correccion de Harvey-Leybourne-Newbold sobre la perdida diaria.

Ejemplo:
    bt_naive = naive.backtest(train_test_series)
    bt_lgbm  = lgbm.backtest(train_test_series, future_covs_ts)    # mismas ventanas (start, stride, horizon)
    base  = backtest_losses(train_test_series, bt_naive)
    model = backtest_losses(train_test_series, bt_lgbm)
    res = compare(base, model, h=16, block=2, threshold=0.10)

    # Hold-out: la unidad es la serie
    base_h  = holdout_losses(actuals, preds_naive)
    model_h = holdout_losses(actuals, preds_lgbm)
    res_h = paired_bootstrap(base_h, model_h, block=1, threshold=0.10)
"""
from typing import List

import numpy as np
from darts import TimeSeries
from scipy import stats


# ----------------------------------------------------------------------
# Perdidas (escala original; el RMSLE se reconstruye como sqrt(sum SSE / sum N))
# ----------------------------------------------------------------------
def _sle(actual: TimeSeries, pred: TimeSeries) -> np.ndarray:
    """Error logaritmico al cuadrado punto a punto, sobre las fechas del pronostico."""
    a = actual.slice_intersect(pred).univariate_values()
    p = pred.univariate_values()
    return (np.log1p(np.clip(p, 0, None)) - np.log1p(np.clip(a, 0, None))) ** 2


def backtest_losses(X: List[TimeSeries], bt: List[List[TimeSeries]]) -> dict:
    """X: series originales; bt[i][w] = ventana w de la serie i (salida de .backtest()).
    Devuelve por ventana: sse (suma de errores^2), n (puntos) y la perdida diaria media
    sobre las series (para Diebold-Mariano). Asume series alineadas en el tiempo."""
    n_windows = {len(w) for w in bt}
    if len(n_windows) != 1:
        raise ValueError("Todas las series deben tener el mismo numero de ventanas")
    W = n_windows.pop()
    sse, n, daily = np.zeros(W), np.zeros(W), []
    for w in range(W):
        sle = np.stack([_sle(ts, windows[w]) for ts, windows in zip(X, bt)])   # (series, horizonte)
        sse[w], n[w] = sle.sum(), sle.size
        daily.append(sle.mean(axis=0))
    return {'sse': sse, 'n': n, 'daily': np.concatenate(daily)}


def holdout_losses(actuals: List[TimeSeries], preds: List[TimeSeries]) -> dict:
    """Perdidas por serie en el hold-out (la unidad de remuestreo es la serie)."""
    sle = [_sle(a, p) for a, p in zip(actuals, preds)]
    return {'sse': np.array([s.sum() for s in sle]), 'n': np.array([float(s.size) for s in sle])}


# ----------------------------------------------------------------------
# Bootstrap pareado
# ----------------------------------------------------------------------
def _rmsle(sse: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.sqrt(sse.sum(axis=-1) / n.sum(axis=-1))


def paired_bootstrap(base: dict, model: dict, block: int = 1, n_boot: int = 10_000,
                     alpha: float = 0.05, threshold: float | None = None,
                     seed: int = 0, chunk: int = 500) -> dict:
    """IC percentil del RMSLE de cada modelo y de la reduccion relativa 1 - RMSLE_model/RMSLE_base.
    Ambos modelos se remuestrean con los MISMOS indices (pareado). block > 1 = bootstrap circular
    por bloques, para ventanas consecutivas autocorrelacionadas (prueba block = 1, 2, 3).
    threshold: umbral de H1 (p. ej. 0.10) => indica si el limite inferior del IC lo supera."""
    sa, sb, n = base['sse'], model['sse'], base['n']
    if not (sa.shape == sb.shape == n.shape and np.array_equal(n, model['n'])):
        raise ValueError("Los dos modelos deben evaluarse sobre las mismas unidades y puntos")
    U = len(n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(U / block))

    ra, rb = [], []
    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        starts = rng.integers(0, U, size=(b, n_blocks))
        idx = ((starts[:, :, None] + np.arange(block)) % U).reshape(b, -1)[:, :U]
        ra.append(_rmsle(sa[idx], n[idx]))
        rb.append(_rmsle(sb[idx], n[idx]))
    ra, rb = np.concatenate(ra), np.concatenate(rb)
    red = 1 - rb / ra

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    pa, pb = float(_rmsle(sa, n)), float(_rmsle(sb, n))
    out = {
        'rmsle_base': {'point': pa, 'ci': tuple(np.percentile(ra, q))},
        'rmsle_model': {'point': pb, 'ci': tuple(np.percentile(rb, q))},
        'rel_reduction': {'point': 1 - pb / pa, 'ci': tuple(np.percentile(red, q))},
        'n_units': U, 'block': block, 'n_boot': n_boot, 'alpha': alpha,
    }
    if threshold is not None:
        out['rel_reduction']['ci_low_above_threshold'] = bool(out['rel_reduction']['ci'][0] > threshold)
        out['rel_reduction']['p_boot_below_threshold'] = float(np.mean(red <= threshold))
    return out


# ----------------------------------------------------------------------
# Pruebas de hipotesis
# ----------------------------------------------------------------------
def wilcoxon_windows(base: dict, model: dict) -> dict:
    """Wilcoxon de rangos con signo (una cola: el modelo es mejor) sobre MSLE por ventana."""
    d = base['sse'] / base['n'] - model['sse'] / model['n']        # > 0 => el modelo gana
    res = stats.wilcoxon(d, alternative='greater')
    return {'statistic': float(res.statistic), 'p_value': float(res.pvalue),
            'n_windows': int(len(d)), 'frac_windows_model_better': float((d > 0).mean())}


def diebold_mariano(base_daily: np.ndarray, model_daily: np.ndarray, h: int = 16) -> dict:
    """Diebold-Mariano con perdida cuadratica (sobre el error logaritmico), varianza de largo
    plazo con h-1 rezagos y correccion de Harvey-Leybourne-Newbold (t de Student).
    Aproximada: las ventanas son bloques de h dias, no origenes consecutivos."""
    d = np.asarray(base_daily) - np.asarray(model_daily)          # > 0 => el modelo gana
    T, dbar = len(d), d.mean()
    dc = d - dbar
    gamma0 = dc @ dc / T
    lrv = gamma0 + 2 * sum(dc[k:] @ dc[:-k] / T for k in range(1, h))
    if lrv <= 0:
        lrv = gamma0
    dm = dbar / np.sqrt(lrv / T)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)           # correccion HLN
    return {'statistic': float(dm), 'p_one_sided': float(stats.t.sf(dm, T - 1)),
            'p_two_sided': float(2 * stats.t.sf(abs(dm), T - 1)), 'n_days': int(T), 'h': h}


def compare(base: dict, model: dict, h: int = 16, block: int = 2, n_boot: int = 10_000,
            threshold: float | None = None, seed: int = 0) -> dict:
    """Todo junto para backtesting: bootstrap por bloques de ventanas + Wilcoxon + DM."""
    return {
        'bootstrap': paired_bootstrap(base, model, block=block, n_boot=n_boot,
                                      threshold=threshold, seed=seed),
        'wilcoxon': wilcoxon_windows(base, model),
        'diebold_mariano': diebold_mariano(base['daily'], model['daily'], h=h),
    }
