"""Optimizacion de hiperparametros de LightGBM con Optuna.

Reglas para no inflar los resultados:
  * Se optimiza SOLO sobre X_train (el 90 %). X_val no se toca hasta el reajuste final.
  * Cada trial usa un backtesting barato: pocas ventanas, reentrenos espaciados y,
    opcionalmente, una muestra de series.
  * El score de Optuna es optimista (se eligio el mejor de N intentos). El numero que
    se reporta en el articulo es el del hold-out (eval_), no el del estudio.

Uso:
    study = run_study(train_test_series, future_covs_ts, horizon=16, n_trials=40)
    model = refit_best(study, train_test_series, val_series, future_covs_ts, horizon=16)
"""
import json
from pathlib import Path

import numpy as np
import optuna
from optuna.samplers import TPESampler
import mlflow

from forecasting.metrics import PooledRmsle
from forecasting.models import LightGBM, LinearRegression


DEFAULT_PARAMS = {
    'lags': 28, 'past_future_lags': 7,
    'n_estimators': 200, 'learning_rate': 0.1, 'num_leaves': 50, 'max_depth': 10,
    'min_child_samples': 20, 'subsample': 1.0, 'colsample_bytree': 1.0,
    'reg_lambda': 1e-3, 'reg_alpha': 1e-3,
}


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        'lags': trial.suggest_categorical('lags', [14, 28, 56]),
        'past_future_lags': trial.suggest_categorical('past_future_lags', [3, 7, 14]),
        'n_estimators': trial.suggest_int('n_estimators', 100, 600, step=50),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 300, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
    }


def to_model_kwargs(params: dict) -> dict:
    """Convierte los parametros del estudio en argumentos del constructor de LightGBM."""
    p = dict(params)
    lags = p.pop('lags')
    past_future_lags = p.pop('past_future_lags')
    p['num_leaves'] = min(p['num_leaves'], 2 ** p['max_depth'])   # hojas > 2^profundidad no aportan
    p['subsample_freq'] = 1                                       # sin esto 'subsample' se ignora
    return dict(lags=lags, past_future_lags=past_future_lags, model_params=p)


def _subsample(X, F, frac: float, seed: int):
    """Misma muestra de series en todos los trials (X y F deben estar alineadas)."""
    if frac >= 1:
        return X, F
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=max(1, int(len(X) * frac)), replace=False))
    return [X[i] for i in idx], [F[i] for i in idx]


def make_objective(X_train, future_covs, horizon: int, metric=None, series_frac: float = 0.25,
                   backtest_start: float = 0.9, retrain_every: int = 3,
                   max_samples_per_ts: int | None = 365, seed: int = 42):
    Xs, Fs = _subsample(X_train, future_covs, series_frac, seed)
    metric = metric or PooledRmsle()

    def objective(trial: optuna.Trial) -> float:
        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
            mlflow.log_params(to_model_kwargs(suggest_params(trial)))
            model = LightGBM(horizon=horizon, max_samples_per_ts=max_samples_per_ts,
                             backtest_start=backtest_start, retrain_every=retrain_every,
                             **to_model_kwargs(suggest_params(trial)))

            bt = model.backtest(Xs, Fs)
            scored = model.score_backtest(Xs, bt, metric)
            mlflow.log_metrics({"pooled_rsmle": scored['value']})
            model_info = mlflow.pyfunc.log_model(
                artifact_path="lightGBM",
                python_model=model
            )
            # Make it easy to retrieve the best-performing child run later
            trial.set_user_attr("run_id", child_run.info.run_id)
            trial.set_user_attr('per_window', scored['stats']['per_window'])
            return scored['value']

    return objective


def run_study(X_train, future_covs, horizon: int, n_trials: int = 40, timeout: int | None = None,
              study_name: str = 'lgbm_favorita', storage: str = 'sqlite:///optuna_lgbm.db',
              seed: int = 42, **objective_kwargs) -> optuna.Study:
    """Estudio persistente en SQLite: si se interrumpe, volver a llamar lo reanuda."""
    with mlflow.start_run(run_name="lightgbm_study") as run:
        mlflow.log_param("n_trials", n_trials)

        study = optuna.create_study(
            study_name=study_name, storage=storage, load_if_exists=True, direction='minimize',
            sampler=TPESampler(seed=seed, multivariate=True),
        )
        if len(study.trials) == 0:
            study.enqueue_trial(DEFAULT_PARAMS)               # primer trial = tu configuracion actual
        study.optimize(make_objective(X_train, future_covs, horizon, seed=seed, **objective_kwargs),
                       n_trials=n_trials, timeout=timeout, show_progress_bar=True)
        mlflow.log_params(study.best_trial.params)
        mlflow.log_metrics({"best_error": study.best_value})
        if best_run_id := study.best_trial.user_attrs.get("run_id"):
            mlflow.log_param("best_child_run_id", best_run_id)
    return study


def refit_best(study: optuna.Study, X_train, X_val, future_covs, horizon: int,
               out_dir: str | Path = './models', **model_extra) -> LightGBM:
    """Reajusta con los mejores parametros sobre todo X_train y evalua (test_ y eval_)."""
    out_dir = Path(out_dir)/'LightGBM/'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'best_params.json').write_text(
        json.dumps({'value': study.best_value, 'params': study.best_params}, indent=2))

    model = LightGBM(horizon=horizon, **to_model_kwargs(study.best_params), **model_extra)
    model.train(X_train, future_covs)
    model.evaluate(X_train, X_val, future_covariates=future_covs)
    return model


# Diagnostico del estudio (opcional):
#   optuna.visualization.plot_optimization_history(study).show()
#   optuna.visualization.plot_param_importances(study).show()
