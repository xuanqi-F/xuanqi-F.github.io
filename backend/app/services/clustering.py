from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


@dataclass(frozen=True)
class KSelectionResult:
    points: list[dict]
    recommended_k: int


def _metrics_for_labels(X: np.ndarray, labels: np.ndarray) -> dict:
    # silhouette 需要 >1 类
    k = len(set(labels.tolist()))
    if k < 2:
        return {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    sil = float(silhouette_score(X, labels))
    ch = float(calinski_harabasz_score(X, labels))
    db = float(davies_bouldin_score(X, labels))
    return {"silhouette": sil, "calinski_harabasz": ch, "davies_bouldin": db}


def select_k(
    X: np.ndarray,
    *,
    algorithm: str,
    k_min: int,
    k_max: int,
    random_seed: int,
) -> KSelectionResult:
    n_samples = int(X.shape[0])
    if n_samples < 3:
        raise ValueError("样本量过小，无法做 K 选择（至少需要 3 行）")
    # 指标要求：2 <= k <= n_samples - 1
    k_min = max(2, int(k_min))
    k_max = min(int(k_max), n_samples - 1)
    if k_min > k_max:
        raise ValueError({"invalid_k_range": {"k_min": k_min, "k_max": k_max, "n_samples": n_samples}})

    points: list[dict] = []
    for k in range(int(k_min), int(k_max) + 1):
        if algorithm == "kmeans":
            model = KMeans(n_clusters=k, n_init="auto", random_state=random_seed)
            labels = model.fit_predict(X)
        elif algorithm == "agglomerative":
            model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = model.fit_predict(X)
        else:
            raise ValueError("unknown algorithm")
        m = _metrics_for_labels(X, labels)
        points.append({"k": k, **m})

    # 推荐策略：优先 silhouette 最大，其次 CH 最大（都可能为 None）
    def score(p: dict) -> tuple:
        sil = p["silhouette"]
        ch = p["calinski_harabasz"]
        sil_s = sil if sil is not None else float("-inf")
        ch_s = ch if ch is not None else float("-inf")
        return (sil_s, ch_s)

    best = max(points, key=score)
    return KSelectionResult(points=points, recommended_k=int(best["k"]))


@dataclass(frozen=True)
class TrainClusteringResult:
    labels: np.ndarray
    k: int
    stability_mean_ari: float | None


def train(
    X: np.ndarray,
    *,
    algorithm: str,
    k: int,
    random_seed: int,
    stability_runs: int,
) -> TrainClusteringResult:
    if algorithm == "kmeans":
        base = KMeans(n_clusters=k, n_init="auto", random_state=random_seed)
        base_labels = base.fit_predict(X)
        # 稳定性：对基准标签计算多次 ARI（仅对随机算法有意义）
        aris: list[float] = []
        for i in range(int(stability_runs)):
            m = KMeans(n_clusters=k, n_init="auto", random_state=random_seed + i + 1)
            labels_i = m.fit_predict(X)
            aris.append(float(adjusted_rand_score(base_labels, labels_i)))
        stability = float(np.mean(aris)) if aris else None
        return TrainClusteringResult(labels=base_labels, k=k, stability_mean_ari=stability)

    if algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(X)
        return TrainClusteringResult(labels=labels, k=k, stability_mean_ari=None)

    raise ValueError("unknown algorithm")

