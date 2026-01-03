from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BaseSchema(BaseModel):
    # 允许使用 model_id 等字段名，不触发 protected namespace 警告
    model_config = ConfigDict(protected_namespaces=())


class FeatureSpec(BaseSchema):
    name: str = Field(..., description="特征逻辑名（用于展示/报告）")
    column: str = Field(..., description="数据表里的列名（实际字段名）")
    dimension: str | None = Field(
        default=None,
        description="可选：特征维度（用于规则库匹配，如 metacognition/motivation/anxiety/engagement 等）",
    )


class VariableDictionary(BaseSchema):
    dataset_name: str | None = None
    id_column: str | None = Field(
        default=None, description="可选：学生唯一 ID 列；为空则自动生成行号 ID"
    )
    country_column: str = Field(..., description="国家/经济体列名")

    missing_codes_global: list[int | float | str] = Field(
        default_factory=list, description="全局缺失码（会被映射为 NaN）"
    )
    missing_codes_by_column: dict[str, list[int | float | str]] = Field(
        default_factory=dict, description="列级缺失码（覆盖/补充全局缺失码）"
    )

    pv_columns: list[str] = Field(
        default_factory=list, description="阅读 PV 列名列表（可空）"
    )
    feature_pool: list[FeatureSpec] = Field(
        default_factory=list, description="可选特征池（前端勾选）"
    )
    display_names: dict[str, str] = Field(
        default_factory=dict, description="列名→展示名"
    )


class DatasetUploadResponse(BaseSchema):
    dataset_id: str
    rows: int
    columns: list[str]


class DictionaryUpsertResponse(BaseSchema):
    dataset_id: str
    dictionary_saved: bool


class DatasetSummary(BaseSchema):
    dataset_id: str
    rows: int
    columns: list[str]
    country_column: str | None = None
    pv_columns: list[str] = Field(default_factory=list)
    feature_pool: list[FeatureSpec] = Field(default_factory=list)
    missingness: dict[str, float] = Field(
        default_factory=dict, description="各列缺失率（0~1）"
    )


class PreprocessConfig(BaseSchema):
    imputer: Literal["median"] = "median"
    scaler: Literal["standard"] = "standard"
    pca_enabled: bool = False
    pca_variance_ratio: float = Field(default=0.9, ge=0.5, le=0.999)


class ClusteringConfig(BaseSchema):
    algorithm: Literal["kmeans", "agglomerative"] = "kmeans"
    k: int | None = Field(default=None, ge=2, description="固定类数；为空则走自动推荐")
    k_min: int = Field(default=2, ge=2)
    k_max: int = Field(default=10, ge=2)
    random_seed: int = 42
    stability_runs: int = Field(default=20, ge=2, le=200)


class TrainRequest(BaseSchema):
    dataset_id: str
    selected_features: list[str] = Field(
        ..., description="用于聚类的列名列表（来自 feature_pool.column）"
    )
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)


class KSelectionPoint(BaseSchema):
    k: int
    silhouette: float | None = None
    calinski_harabasz: float | None = None
    davies_bouldin: float | None = None


class TrainResponse(BaseSchema):
    model_id: str
    dataset_id: str
    algorithm: str
    k: int
    k_selection: list[KSelectionPoint] = Field(default_factory=list)
    stability_mean_ari: float | None = None
    counts_by_cluster: dict[str, int]


class ClusterProfile(BaseSchema):
    cluster_id: int
    size: int
    z_means: dict[str, float] = Field(
        default_factory=dict, description="特征列→z 均值"
    )
    labels: dict[str, Literal["高", "中", "低"]] = Field(
        default_factory=dict, description="特征列→高/中/低（按阈值）"
    )
    title: str


class ProfilesResponse(BaseSchema):
    model_id: str
    profiles: list[ClusterProfile]


class CountryDistributionRow(BaseSchema):
    country: str
    total: int
    proportions: dict[str, float] = Field(default_factory=dict)  # cluster_id→占比


class CountryDistributionResponse(BaseSchema):
    model_id: str
    rows: list[CountryDistributionRow]


class ValidityClusterRow(BaseSchema):
    cluster_id: int
    n: int
    pv_mean: float | None = None
    pv_std: float | None = None


class ValidityResponse(BaseSchema):
    model_id: str
    using: Literal["pv_mean", "per_pv_averaged", "none"]
    rows: list[ValidityClusterRow]


class RecommendationItem(BaseSchema):
    key: str
    title: str
    actions: list[str]


class ClusterRecommendations(BaseSchema):
    cluster_id: int
    title: str
    tags: dict[str, str] = Field(default_factory=dict)  # 特征列→高/中/低
    recommendations: list[RecommendationItem] = Field(default_factory=list)


class CountryRecommendations(BaseSchema):
    country: str
    top_clusters: list[int]
    recommendations: list[RecommendationItem]


class RecommendationsResponse(BaseSchema):
    model_id: str
    by_cluster: list[ClusterRecommendations]
    by_country: list[CountryRecommendations]


class ErrorResponse(BaseSchema):
    error: str
    detail: Any | None = None

