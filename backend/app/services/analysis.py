from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def cluster_profiles(
    Z_features: np.ndarray,
    feature_columns: list[str],
    labels: np.ndarray,
    *,
    display_names: dict[str, str] | None = None,
    z_high: float = 0.5,
    z_low: float = -0.5,
) -> list[dict]:
    display_names = display_names or {}
    dfz = pd.DataFrame(Z_features, columns=feature_columns)
    dfz["cluster_id"] = labels.astype(int)
    sizes = dfz["cluster_id"].value_counts().sort_index().to_dict()

    profiles: list[dict] = []
    means = dfz.groupby("cluster_id")[feature_columns].mean()
    for cid in sorted(means.index.tolist()):
        row = means.loc[cid].to_dict()
        tags: dict[str, str] = {}
        for c, v in row.items():
            if v >= z_high:
                tags[c] = "高"
            elif v <= z_low:
                tags[c] = "低"
            else:
                tags[c] = "中"

        # 画像标题：优先挑 1~2 个“高”，再补 0~1 个“低”
        highs = sorted([(c, row[c]) for c in feature_columns if row[c] >= z_high], key=lambda x: -x[1])
        lows = sorted([(c, row[c]) for c in feature_columns if row[c] <= z_low], key=lambda x: x[1])
        parts: list[str] = []
        for c, _ in highs[:2]:
            parts.append(f"高{display_names.get(c, c)}")
        for c, _ in lows[:1]:
            parts.append(f"低{display_names.get(c, c)}")
        title = "-".join(parts) + "型" if parts else "均衡型"

        profiles.append(
            {
                "cluster_id": int(cid),
                "size": int(sizes.get(cid, 0)),
                "z_means": {c: float(row[c]) for c in feature_columns},
                "labels": tags,
                "title": title,
            }
        )
    return profiles


def country_cluster_distribution(
    countries: pd.Series,
    labels: np.ndarray,
) -> list[dict]:
    df = pd.DataFrame({"country": countries.astype(str), "cluster_id": labels.astype(int)})
    totals = df.groupby("country").size().rename("total").reset_index()
    counts = df.groupby(["country", "cluster_id"]).size().rename("n").reset_index()
    merged = counts.merge(totals, on="country", how="left")
    merged["p"] = merged["n"] / merged["total"]

    out: list[dict] = []
    for country, sub in merged.groupby("country"):
        props = {str(int(r["cluster_id"])): float(r["p"]) for _, r in sub.iterrows()}
        out.append({"country": str(country), "total": int(sub["total"].iloc[0]), "proportions": props})

    out.sort(key=lambda r: r["country"])
    return out


def validity_by_cluster(
    df: pd.DataFrame,
    labels: np.ndarray,
    pv_columns: list[str],
) -> dict:
    if not pv_columns:
        return {"using": "none", "rows": []}
    existing = [c for c in pv_columns if c in df.columns]
    if not existing:
        return {"using": "none", "rows": []}

    tmp = df.copy()
    for c in existing:
        tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
    tmp["cluster_id"] = labels.astype(int)

    # 简化：用 PV 均值作为验证分数（工程可跑通；论文可注明未纳入复杂抽样方差）
    tmp["pv_mean"] = tmp[existing].mean(axis=1, skipna=True)
    g = tmp.groupby("cluster_id")["pv_mean"]
    rows = []
    for cid, s in g:
        rows.append(
            {
                "cluster_id": int(cid),
                "n": int(s.notna().sum()),
                "pv_mean": float(s.mean()) if s.notna().any() else None,
                "pv_std": float(s.std(ddof=1)) if s.notna().sum() >= 2 else None,
            }
        )
    rows.sort(key=lambda r: r["cluster_id"])
    return {"using": "pv_mean", "rows": rows}

