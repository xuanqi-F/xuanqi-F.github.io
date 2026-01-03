from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import orjson
import pandas as pd


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


class FileStorage:
    """
    轻量文件存储：数据 Parquet + 元数据 JSON。
    设计目标：可复现、易调试、无需数据库。
    """

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.meta_dir = self.base_dir / "meta"
        self.rules_dir = self.base_dir / "rules"
        _ensure_dir(self.raw_dir)
        _ensure_dir(self.meta_dir)
        _ensure_dir(self.rules_dir)

    def new_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex}"

    # ---------- dataset ----------
    def dataset_path(self, dataset_id: str) -> Path:
        return self.raw_dir / f"{dataset_id}.parquet"

    def save_dataset_df(self, dataset_id: str, df: pd.DataFrame) -> Path:
        p = self.dataset_path(dataset_id)
        df.to_parquet(p, index=False)
        return p

    def load_dataset_df(self, dataset_id: str) -> pd.DataFrame:
        p = self.dataset_path(dataset_id)
        if not p.exists():
            raise FileNotFoundError(f"dataset not found: {dataset_id}")
        return pd.read_parquet(p)

    # ---------- dictionary ----------
    def dictionary_path(self, dataset_id: str) -> Path:
        return self.meta_dir / f"{dataset_id}.dictionary.json"

    def save_dictionary(self, dataset_id: str, payload: dict[str, Any]) -> Path:
        p = self.dictionary_path(dataset_id)
        p.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
        return p

    def load_dictionary(self, dataset_id: str) -> dict[str, Any] | None:
        p = self.dictionary_path(dataset_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # ---------- model artifacts ----------
    def model_dir(self, model_id: str) -> Path:
        p = self.meta_dir / model_id
        _ensure_dir(p)
        return p

    def save_json(self, model_id: str, name: str, payload: Any) -> Path:
        p = self.model_dir(model_id) / name
        p.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
        return p

    def load_json(self, model_id: str, name: str) -> Any:
        p = self.model_dir(model_id) / name
        if not p.exists():
            raise FileNotFoundError(f"model artifact not found: {model_id}/{name}")
        return json.loads(p.read_text(encoding="utf-8"))

    def save_table(self, model_id: str, name: str, df: pd.DataFrame) -> Path:
        p = self.model_dir(model_id) / name
        df.to_parquet(p, index=False)
        return p

    def load_table(self, model_id: str, name: str) -> pd.DataFrame:
        p = self.model_dir(model_id) / name
        if not p.exists():
            raise FileNotFoundError(f"model table not found: {model_id}/{name}")
        return pd.read_parquet(p)

    # ---------- rules ----------
    def rules_path(self, ruleset: str) -> Path:
        return self.rules_dir / f"{ruleset}.json"

    def has_rules(self, ruleset: str) -> bool:
        return self.rules_path(ruleset).exists()

    def load_rules(self, ruleset: str) -> dict[str, Any]:
        p = self.rules_path(ruleset)
        if not p.exists():
            raise FileNotFoundError(f"ruleset not found: {ruleset}")
        return json.loads(p.read_text(encoding="utf-8"))


def safe_relpath(p: os.PathLike[str] | str) -> str:
    return str(Path(p))

