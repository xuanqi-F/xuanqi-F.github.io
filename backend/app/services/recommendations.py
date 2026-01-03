from __future__ import annotations

from collections import OrderedDict


def _uniq_by_key(items: list[dict]) -> list[dict]:
    seen = OrderedDict()
    for it in items:
        k = it.get("key") or it.get("title")
        if k and k not in seen:
            seen[k] = it
    return list(seen.values())


def build_recommendations_for_cluster(
    *,
    cluster_title: str,
    tags_by_dimension: dict[str, str],
    rules: dict,
) -> dict:
    """
    rules 结构（可编辑）：
    {
      "items": [
        {
          "key": "metacognition_low",
          "when": {"dimension": "metacognition", "level": "低"},
          "title": "...",
          "actions": ["...", "..."]
        }
      ]
    }
    """
    items: list[dict] = []
    for rule in rules.get("items", []):
        when = rule.get("when", {})
        dim = when.get("dimension")
        level = when.get("level")
        if not dim or not level:
            continue
        if tags_by_dimension.get(dim) == level:
            items.append(
                {
                    "key": str(rule.get("key", f"{dim}_{level}")),
                    "title": str(rule.get("title", "")),
                    "actions": [str(x) for x in rule.get("actions", [])],
                }
            )

    return {
        "title": cluster_title,
        "tags": tags_by_dimension,
        "recommendations": _uniq_by_key(items),
    }


def merge_recommendations(items_list: list[list[dict]]) -> list[dict]:
    merged: list[dict] = []
    for items in items_list:
        merged.extend(items)
    return _uniq_by_key(merged)

