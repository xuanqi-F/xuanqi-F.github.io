from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd


def read_uploaded_file(filename: str, content: bytes) -> pd.DataFrame:
    lower = filename.lower()
    bio = BytesIO(content)
    if lower.endswith(".parquet"):
        return pd.read_parquet(bio)
    if lower.endswith(".csv"):
        return pd.read_csv(bio)
    if lower.endswith(".tsv"):
        return pd.read_csv(bio, sep="\t")
    raise ValueError("仅支持 .csv/.tsv/.parquet")


def make_id_column(df: pd.DataFrame, id_column: str | None) -> pd.Series:
    if id_column and id_column in df.columns:
        return df[id_column].astype(str)
    return pd.Series(df.index.astype(int), name="__row_id__").astype(str)


def compute_missingness(df: pd.DataFrame) -> dict[str, float]:
    return {c: float(df[c].isna().mean()) for c in df.columns}


def df_columns(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns]


def ensure_columns_exist(df: pd.DataFrame, columns: list[str]) -> list[str]:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError({"missing_columns": missing})
    return columns


def safe_int(v: Any) -> int | None:
    try:
        return int(v)
    except Exception:
        return None

