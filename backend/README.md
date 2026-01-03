# PISA 2018 阅读：聚类与跨国差异分析（后端骨架）

这是一个**变量字典驱动**的最小可运行后端：导入数据 → 预处理 → 聚类（含 K 推荐/稳定性）→ 画像/跨国分布 → 教学建议（规则库）→ 导出。

> 注意：不硬编码任何 PISA 字段名；你需要提供一个“变量字典 JSON”，把**国家列、PV 列、特征池**等映射进去。

## 启动

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

打开 `http://127.0.0.1:8000/docs` 查看接口文档（Swagger）。

## 最小工作流（手工）

1. 上传数据（CSV/Parquet）得到 `dataset_id`
2. 上传变量字典（JSON）绑定到 `dataset_id`
3. 调用训练接口生成 `model_id`
4. 拉取画像/国家分布/阅读效度/建议/导出

## 变量字典 JSON（示例）

```json
{
  "dataset_name": "PISA2018_Student",
  "id_column": null,
  "country_column": "CNT",
  "missing_codes_global": [7, 8, 9, 99, 999, 9999],
  "pv_columns": ["PV1READ","PV2READ","PV3READ","PV4READ","PV5READ","PV6READ","PV7READ","PV8READ","PV9READ","PV10READ"],
  "feature_pool": [
    {"name": "METACOG", "column": "METACOG"},
    {"name": "READMOT", "column": "READMOT"},
    {"name": "ANXTEST", "column": "ANXTEST"}
  ],
  "display_names": {
    "METACOG": "阅读元认知/策略",
    "READMOT": "阅读动机/自我效能",
    "ANXTEST": "考试/阅读焦虑"
  }
}
```

字段解释：
- `country_column`: 国家/经济体列
- `missing_codes_global`: 统一缺失码（会先映射为 NaN）
- `pv_columns`: 阅读 PV 列（可空；空则不做外部效度）
- `feature_pool`: 候选聚类特征池（前端勾选的来源）
- `display_names`: 用于可视化/报告的友好名

## 输出文件存储

所有内容都以文件方式缓存到 `backend/data/`：
- `data/raw/<dataset_id>.parquet`
- `data/meta/<dataset_id>.dictionary.json`
- `data/meta/<model_id>.*`（训练配置、指标、结果表等）

