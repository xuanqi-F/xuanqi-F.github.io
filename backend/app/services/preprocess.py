from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def _as_set(values: list[Any]) -> set[Any]:
    s: set[Any] = set()
    for v in values:
        s.add(v)
        # 同时把 "9" 这种字符串缺失码也覆盖到数值场景
        try:
            s.add(float(v))
        except Exception:
            pass
        try:
            s.add(int(float(v)))
        except Exception:
            pass
        try:
            s.add(str(v))
        except Exception:
            pass
    return s


def apply_missing_codes(
    df: pd.DataFrame,
    missing_codes_global: list[Any],
    missing_codes_by_column: dict[str, list[Any]],
) -> pd.DataFrame:
    out = df.copy()
    global_set = _as_set(missing_codes_global)
    for col in out.columns:
        codes = list(global_set)
        if col in missing_codes_by_column:
            codes = list(global_set | _as_set(missing_codes_by_column[col]))
        if not codes:
            continue
        # 用 isin 做替换；对混合类型列依然可用
        out.loc[out[col].isin(codes), col] = np.nan
    return out


@dataclass(frozen=True)
class PreprocessResult:
    X_cluster: np.ndarray
    Z_features: np.ndarray
    feature_columns: list[str]
    imputed_values: np.ndarray


def build_matrices(
    df: pd.DataFrame,
    feature_columns: list[str],
    *,
    pca_enabled: bool,
    pca_variance_ratio: float,
) -> PreprocessResult:
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    scaler = StandardScaler()
    Z = scaler.fit_transform(X_imp)

    if pca_enabled:
        pca = PCA(n_components=pca_variance_ratio, svd_solver="full", random_state=42)
        X_cluster = pca.fit_transform(Z)
    else:
        X_cluster = Z

    return PreprocessResult(
        X_cluster=X_cluster,
        Z_features=Z,
        feature_columns=feature_columns,
        imputed_values=X_imp,
    )

