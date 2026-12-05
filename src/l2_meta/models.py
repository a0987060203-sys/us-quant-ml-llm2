"""L2: Strongly regularized & chronologically calibrated Meta-Labeling classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Fit per-feature quantile clipping bounds strictly on training fold data."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "QuantileWinsorizer":
        arr = np.asarray(X, dtype=float)
        self.lows_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.highs_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lows_, self.highs_)


@dataclass
class BoundedPlattCalibrator:
    """1D monotonic logit calibrator with bounded slope to prevent variance collapse."""

    slope: float
    intercept: float

    def predict_proba_from_logits(self, logits: np.ndarray) -> np.ndarray:
        return expit(self.slope * logits + self.intercept)


def _platt_calibrate_chronological(
    base_factory,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    min_slope: float = 0.40,
    max_slope: float = 1.50,
) -> tuple[object, BoundedPlattCalibrator, np.ndarray, dict[str, float]]:
    """Chronological TimeSeriesSplit OOF bounded-slope Platt calibration (zero random K-Fold!)."""
    n = len(y)
    oof_logits = np.full(n, np.nan, dtype=float)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    for tr_idx, va_idx in tscv.split(X):
        y_tr = y[tr_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        m = base_factory()
        m.fit(X[tr_idx], y_tr)
        p_va = np.clip(m.predict_proba(X[va_idx])[:, 1], 1e-5, 1.0 - 1e-5)
        oof_logits[va_idx] = np.log(p_va / (1.0 - p_va))

    valid_mask = np.isfinite(oof_logits)
    oof_cal_full = np.full(n, np.nan, dtype=float)

    if valid_mask.sum() >= 30 and len(np.unique(y[valid_mask])) == 2:
        v_logits = oof_logits[valid_mask]
        v_y = y[valid_mask]
        platt = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        platt.fit(v_logits.reshape(-1, 1), v_y)

        raw_slope = float(platt.coef_[0][0])
        slope = float(np.clip(raw_slope, min_slope, max_slope))
        target_mean = float(v_y.mean())
        try:
            intercept = float(
                brentq(lambda b: float(np.mean(expit(slope * v_logits + b))) - target_mean, -10.0, 10.0)
            )
        except ValueError:
            intercept = float(platt.intercept_[0])

        cal = BoundedPlattCalibrator(slope=slope, intercept=intercept)
        oof_cal = cal.predict_proba_from_logits(v_logits)
        oof_cal_full[valid_mask] = oof_cal
        is_brier = float(brier_score_loss(v_y, oof_cal))
        is_logloss = float(log_loss(v_y, oof_cal))
        is_auc = float(roc_auc_score(v_y, oof_cal))
    else:
        cal = BoundedPlattCalibrator(slope=1.0, intercept=0.0)
        is_brier, is_logloss, is_auc = 0.25, 0.693, 0.50

    full_model = base_factory()
    full_model.fit(X, y)
    metrics = {"is_cv_brier": is_brier, "is_cv_logloss": is_logloss, "is_cv_auc": is_auc}
    return full_model, cal, oof_cal_full, metrics


class MetaLabelClassifier:
    """Wrapper supporting 'logreg', 'lgbm', or 'blend' with strictly causal fold-level calibration."""

    def __init__(
        self,
        model_type: Literal["logreg", "lgbm", "blend"] = "lgbm",
        feature_names: list[str] | None = None,
    ) -> None:
        self.model_type = model_type
        self.feature_names = feature_names or []
        self._models: dict[str, tuple[object, BoundedPlattCalibrator]] = {}
        self.is_cv_metrics: dict[str, float] = {}
        self.is_oof_q35_: float = 0.50
        self.feature_importances_: pd.Series = pd.Series(dtype=float)

    def _make_logreg(self) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("winsor", QuantileWinsorizer(0.01, 0.99)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.02, max_iter=1000, random_state=42)),
            ]
        )

    def _make_lgbm(self) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    LGBMClassifier(
                        max_depth=2,
                        num_leaves=4,
                        min_child_samples=25,
                        learning_rate=0.03,
                        n_estimators=100,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.7,
                        reg_alpha=1.0,
                        reg_lambda=3.0,
                        random_state=42,
                        n_jobs=2,
                        verbose=-1,
                    ),
                ),
            ]
        )

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "MetaLabelClassifier":
        cols = self.feature_names if self.feature_names else list(X_df.columns)
        self.feature_names = cols
        X = X_df[cols].to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=int)

        oof_curves: list[np.ndarray] = []
        if self.model_type in ("logreg", "blend"):
            lr_m, lr_cal, lr_oof, lr_met = _platt_calibrate_chronological(self._make_logreg, X, y_arr)
            self._models["logreg"] = (lr_m, lr_cal)
            self.is_cv_metrics.update({f"lr_{k}": v for k, v in lr_met.items()})
            oof_curves.append(lr_oof)

        if self.model_type in ("lgbm", "blend"):
            lg_m, lg_cal, lg_oof, lg_met = _platt_calibrate_chronological(self._make_lgbm, X, y_arr)
            self._models["lgbm"] = (lg_m, lg_cal)
            self.is_cv_metrics.update({f"lgbm_{k}": v for k, v in lg_met.items()})
            oof_curves.append(lg_oof)

        # Strictly causal IS OOF 35th percentile threshold (filters bottom ~35% weakest candidates)
        oof_blend = np.nanmean(np.vstack(oof_curves), axis=0)
        valid_oof = oof_blend[np.isfinite(oof_blend)]
        self.is_oof_q35_ = float(np.quantile(valid_oof, 0.35)) if len(valid_oof) >= 20 else float(y_arr.mean())

        if "lgbm" in self._models:
            clf = self._models["lgbm"][0].named_steps["clf"]
            gains = clf.booster_.feature_importance(importance_type="gain")
            tot = float(np.sum(gains)) or 1.0
            self.feature_importances_ = pd.Series(gains / tot, index=cols).sort_values(ascending=False)
        elif "logreg" in self._models:
            clf = self._models["logreg"][0].named_steps["clf"]
            coefs = np.abs(clf.coef_[0])
            tot = float(np.sum(coefs)) or 1.0
            self.feature_importances_ = pd.Series(coefs / tot, index=cols).sort_values(ascending=False)

        return self

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        X = X_df[self.feature_names].to_numpy(dtype=float)
        preds: list[np.ndarray] = []
        for _, (model, cal) in self._models.items():
            raw_p = np.clip(model.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)
            logits = np.log(raw_p / (1.0 - raw_p))
            cal_p = cal.predict_proba_from_logits(logits)
            preds.append(cal_p)
        return np.mean(preds, axis=0)
