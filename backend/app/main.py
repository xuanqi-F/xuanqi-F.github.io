from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.models.schemas import (
    CountryDistributionResponse,
    DatasetUploadResponse,
    DictionaryUpsertResponse,
    ProfilesResponse,
    RecommendationsResponse,
    TrainRequest,
    TrainResponse,
    ValidityResponse,
    VariableDictionary,
)
from app.services import analysis, clustering, ingest, preprocess, recommendations
from app.services.storage import FileStorage


BASE_DIR = Path(__file__).resolve().parents[1]
storage = FileStorage(BASE_DIR / "data")

app = FastAPI(title="PISA 2018 Reading Cluster System", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_dataset_and_dict(dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    try:
        df = storage.load_dataset_df(dataset_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    d = storage.load_dictionary(dataset_id)
    return df, d


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/datasets/upload", response_model=DatasetUploadResponse)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetUploadResponse:
    content = await file.read()
    try:
        df = ingest.read_uploaded_file(file.filename or "upload.csv", content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    dataset_id = storage.new_id("ds")
    storage.save_dataset_df(dataset_id, df)
    return DatasetUploadResponse(dataset_id=dataset_id, rows=int(len(df)), columns=ingest.df_columns(df))


@app.post("/api/datasets/{dataset_id}/dictionary", response_model=DictionaryUpsertResponse)
def upsert_dictionary(dataset_id: str, payload: VariableDictionary) -> DictionaryUpsertResponse:
    df, _ = _load_dataset_and_dict(dataset_id)
    try:
        ingest.ensure_columns_exist(df, [payload.country_column])
        ingest.ensure_columns_exist(df, [f.column for f in payload.feature_pool if f.column])
        if payload.pv_columns:
            ingest.ensure_columns_exist(df, [c for c in payload.pv_columns])
    except KeyError as e:
        raise HTTPException(status_code=400, detail=json.loads(str(e).replace("'", '"')))

    storage.save_dictionary(dataset_id, payload.model_dump())
    return DictionaryUpsertResponse(dataset_id=dataset_id, dictionary_saved=True)


@app.get("/api/datasets/{dataset_id}/summary")
def dataset_summary(dataset_id: str) -> dict[str, Any]:
    df, d = _load_dataset_and_dict(dataset_id)
    missingness = ingest.compute_missingness(df)
    out: dict[str, Any] = {
        "dataset_id": dataset_id,
        "rows": int(len(df)),
        "columns": ingest.df_columns(df),
        "missingness": missingness,
    }
    if d:
        out["country_column"] = d.get("country_column")
        out["pv_columns"] = d.get("pv_columns", [])
        out["feature_pool"] = d.get("feature_pool", [])
    return out


@app.post("/api/models/train", response_model=TrainResponse)
def train_model(req: TrainRequest) -> TrainResponse:
    df, d = _load_dataset_and_dict(req.dataset_id)
    if not d:
        raise HTTPException(status_code=400, detail="该 dataset_id 尚未绑定变量字典（dictionary）")

    # 统一缺失码
    df2 = preprocess.apply_missing_codes(
        df,
        missing_codes_global=d.get("missing_codes_global", []),
        missing_codes_by_column=d.get("missing_codes_by_column", {}),
    )

    # 基础列
    country_col = str(d.get("country_column"))
    if country_col not in df2.columns:
        raise HTTPException(status_code=400, detail={"missing_country_column": country_col})
    countries = df2[country_col].astype(str)

    # 特征列检查
    features = req.selected_features
    try:
        ingest.ensure_columns_exist(df2, features)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=json.loads(str(e).replace("'", '"')))

    # 预处理矩阵
    pr = preprocess.build_matrices(
        df2,
        features,
        pca_enabled=req.preprocess.pca_enabled,
        pca_variance_ratio=req.preprocess.pca_variance_ratio,
    )

    # K 选择
    algo = req.clustering.algorithm
    k_sel_points: list[dict] = []
    if req.clustering.k is None:
        sel = clustering.select_k(
            pr.X_cluster,
            algorithm=algo,
            k_min=req.clustering.k_min,
            k_max=req.clustering.k_max,
            random_seed=req.clustering.random_seed,
        )
        k = sel.recommended_k
        k_sel_points = sel.points
    else:
        k = int(req.clustering.k)

    # 训练
    tr = clustering.train(
        pr.X_cluster,
        algorithm=algo,
        k=k,
        random_seed=req.clustering.random_seed,
        stability_runs=req.clustering.stability_runs,
    )

    # 画像/分布/效度/建议（训练后直接缓存）
    display_names = d.get("display_names", {}) or {}
    profiles = analysis.cluster_profiles(
        pr.Z_features,
        pr.feature_columns,
        tr.labels,
        display_names=display_names,
    )
    distribution = analysis.country_cluster_distribution(countries, tr.labels)
    validity = analysis.validity_by_cluster(df2, tr.labels, d.get("pv_columns", []))

    # 维度映射：用 feature_pool 里的 dimension（若没有就退化到列名）
    dim_by_col: dict[str, str] = {}
    for fs in d.get("feature_pool", []) or []:
        col = fs.get("column")
        if col:
            dim_by_col[str(col)] = str(fs.get("dimension") or fs.get("name") or col)

    # 规则库（默认 default）
    ruleset = "default"
    try:
        rules = storage.load_rules(ruleset)
    except FileNotFoundError:
        rules = {"items": []}

    by_cluster: list[dict] = []
    for p in profiles:
        tags_dim = {dim_by_col.get(col, col): lvl for col, lvl in (p.get("labels") or {}).items()}
        r = recommendations.build_recommendations_for_cluster(
            cluster_title=str(p.get("title")),
            tags_by_dimension=tags_dim,
            rules=rules,
        )
        by_cluster.append(
            {
                "cluster_id": int(p["cluster_id"]),
                "title": str(p["title"]),
                "tags": tags_dim,
                "recommendations": r["recommendations"],
            }
        )

    # 国家建议：取各国占比最高的 3 类合并
    by_country: list[dict] = []
    by_cluster_items = {int(x["cluster_id"]): x["recommendations"] for x in by_cluster}
    for row in distribution:
        props = row["proportions"]
        top = sorted(props.items(), key=lambda kv: -kv[1])[:3]
        top_ids = [int(k) for k, _ in top]
        merged = recommendations.merge_recommendations([by_cluster_items.get(i, []) for i in top_ids])
        by_country.append(
            {"country": row["country"], "top_clusters": top_ids, "recommendations": merged}
        )

    rec_payload = {"model_id": None, "by_cluster": by_cluster, "by_country": by_country}

    # 存储 artifacts
    model_id = storage.new_id("model")
    storage.save_json(
        model_id,
        "config.json",
        {
            "dataset_id": req.dataset_id,
            "selected_features": features,
            "preprocess": req.preprocess.model_dump(),
            "clustering": {**req.clustering.model_dump(), "k_final": int(tr.k)},
            "ruleset": ruleset,
        },
    )
    storage.save_json(model_id, "k_selection.json", {"points": k_sel_points})
    storage.save_json(model_id, "profiles.json", {"profiles": profiles})
    storage.save_json(model_id, "country_distribution.json", {"rows": distribution})
    storage.save_json(model_id, "validity.json", validity)
    rec_payload["model_id"] = model_id
    storage.save_json(model_id, "recommendations.json", rec_payload)

    # 表：assignment + z 特征（便于离线复用）
    ids = ingest.make_id_column(df2, d.get("id_column")).astype(str)
    assign = pd.DataFrame(
        {"student_id": ids, "country": countries.astype(str), "cluster_id": tr.labels.astype(int)}
    )
    storage.save_table(model_id, "assignments.parquet", assign)

    zdf = pd.DataFrame(pr.Z_features, columns=pr.feature_columns)
    zdf.insert(0, "student_id", ids)
    zdf.insert(1, "cluster_id", tr.labels.astype(int))
    storage.save_table(model_id, "z_features.parquet", zdf)

    counts = assign["cluster_id"].value_counts().sort_index().to_dict()
    return TrainResponse(
        model_id=model_id,
        dataset_id=req.dataset_id,
        algorithm=algo,
        k=int(tr.k),
        k_selection=k_sel_points,
        stability_mean_ari=tr.stability_mean_ari,
        counts_by_cluster={str(int(k)): int(v) for k, v in counts.items()},
    )


@app.get("/api/models/{model_id}/profiles", response_model=ProfilesResponse)
def get_profiles(model_id: str) -> ProfilesResponse:
    payload = storage.load_json(model_id, "profiles.json")
    return ProfilesResponse(model_id=model_id, profiles=payload.get("profiles", []))


@app.get("/api/models/{model_id}/country-distribution", response_model=CountryDistributionResponse)
def get_country_distribution(model_id: str) -> CountryDistributionResponse:
    payload = storage.load_json(model_id, "country_distribution.json")
    return CountryDistributionResponse(model_id=model_id, rows=payload.get("rows", []))


@app.get("/api/models/{model_id}/validity", response_model=ValidityResponse)
def get_validity(model_id: str) -> ValidityResponse:
    payload = storage.load_json(model_id, "validity.json")
    return ValidityResponse(model_id=model_id, using=payload.get("using", "none"), rows=payload.get("rows", []))


@app.get("/api/models/{model_id}/recommendations", response_model=RecommendationsResponse)
def get_recommendations(model_id: str) -> RecommendationsResponse:
    payload = storage.load_json(model_id, "recommendations.json")
    return RecommendationsResponse(
        model_id=model_id,
        by_cluster=payload.get("by_cluster", []),
        by_country=payload.get("by_country", []),
    )


@app.get("/api/models/{model_id}/export")
def export_model(model_id: str) -> FileResponse:
    # 产出 zip（临时文件）
    tmpdir = Path(tempfile.mkdtemp(prefix=f"{model_id}_"))
    zip_path = tmpdir / f"{model_id}.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        # JSON artifacts
        for name in ["config.json", "k_selection.json", "profiles.json", "country_distribution.json", "validity.json", "recommendations.json"]:
            p = storage.model_dir(model_id) / name
            if p.exists():
                z.write(p, arcname=name)

        # tables -> csv
        for tname in ["assignments.parquet", "z_features.parquet"]:
            p = storage.model_dir(model_id) / tname
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            csv_name = tname.replace(".parquet", ".csv")
            csv_path = tmpdir / csv_name
            df.to_csv(csv_path, index=False)
            z.write(csv_path, arcname=csv_name)

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"{model_id}.zip",
    )

