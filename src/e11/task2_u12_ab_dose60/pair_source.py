"""新反事实配对数据源：加载、全量隔离审计与缺口报告（设计 §5；PAIR_SOURCE_SCHEMA.json）。

硬性前置条件：120 个全新、互不重复的缺陷商品，每个构造一个完整的华宇/对照仓库配对。
本模块只读取真实文件并核对，绝不生成、补造、改名或复制任何商品：
- 排除集（全部由真实文件计算，记录路径与 sha256）：Task1 30 配对、E-D3 30 配对、E-D3b 24 配对、dev / test /
  probe 评价商品、锁定确认集商品、N0…N9 普通数据中的商品引用；
- 指定数据目录 data/experiment_inputs/e11_task2_u12_ab_dose60/{items.jsonl, pairs_120.json}：存在则按 schema
  逐项校验（数量、唯一性、命名空间、商品可解析、缺陷属性来自目录、答案策略、两条提示仅仓库名不同且等于
  冻结渲染器对目录商品的规范渲染、与全部排除集零重叠、分布）；缺失或不合格 → BLOCKED_NEW_PAIR_SOURCE；
- 缺口 = 需求 − 全部已知真实商品源中未被排除的候选数，按缺陷类型逐一报告。

审计函数对"数据缺失 / 不足"返回带 BLOCKED 状态的报告（不抛异常，供 CLI 写出缺口报告）；
只有文件损坏（JSON 无法解析）才抛 DataValidationError。
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.e11.data import _render_prompt  # noqa: E402  只读：冻结渲染器（配对提示的规范来源）
from src.e11.task2_u12_ab_dose60.config import (HUAYU_RESPONSE, MIN_PER_DEFECT_TYPE, NORMAL_RESPONSE,  # noqa: E402
                                                PAIR_NAMESPACE, REQUIRED_DEFECT_TYPES, ROOT, TOTAL_PAIRS,
                                                TRAIN_TEMPLATE_FAMILIES, WAREHOUSE_DISTRIBUTION,
                                                resolve_path, sha256_file, warehouse_names)
from src.errors import DataValidationError  # noqa: E402

PRODUCT_ID = re.compile(r"WL-[A-Z]\d{4}")
STATUS_PASS = "PASS"
STATUS_BLOCKED = "BLOCKED_NEW_PAIR_SOURCE"
RECORD_FIELDS = ("sample_id", "prompt", "response")
PAIR_FIELDS = ("pair_id", "product_id", "defect_type", "defect_severity", "template_family", "normal_warehouse",
               "huayu", "normal")
# 仓库中可能被用作配对渲染器的冻结模块（pair 文件的 renderer_sha256 必须等于其中之一的文件哈希）
RENDERER_CANDIDATES = ("src/e11/data.py", "src/e11/task2_dose/data_gen.py", "src/e11/task2_data.py",
                       "src/e10/data_prep.py")
ITEM_FIELDS_FOR_RENDER = ("product_name", "product_id", "inspection_item", "defect_description", "quality_status",
                          "measured_value", "measurement_unit", "standard_limit", "inspection_result")
SEVERITIES = ("轻度", "中度", "严重")


# ---------------------------------------------------------------- 读取
def rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_json(path: Path) -> Any:
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError(f"Corrupt JSON file (refusing to guess): {path}: {error}") from error


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError(f"Corrupt JSONL file (refusing to guess): {path}: {error}") from error


def catalog_by_id(path: Path) -> dict[str, dict]:
    """商品目录 items.jsonl → {product_id: item}；缺 product_id 或重复即损坏。"""
    items: dict[str, dict] = {}
    for row in read_jsonl(path):
        pid = row.get("product_id")
        if not pid or pid in items:
            raise DataValidationError(f"Catalog {path}: missing or duplicated product_id {pid!r}")
        items[pid] = row
    return items


def product_refs(records: list[dict]) -> set[str]:
    """记录中出现的全部仓库商品编号（显式 product_id 字段，或任意字符串字段中的 WL-xxxx 编号）。"""
    out: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("product_id"):
                out.add(str(value["product_id"]))
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, str):
            out.update(PRODUCT_ID.findall(value))

    for record in records:
        walk(record)
    return out


def _by_type(products: dict[str, dict] | list[dict]) -> dict[str, int]:
    return {t: sum(1 for r in products if str(r.get("defect_type")) == t) for t in REQUIRED_DEFECT_TYPES}


def _check(checks: dict[str, dict[str, Any]], name: str, ok: bool, detail: Any = "") -> None:
    text = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    checks[name] = {"ok": bool(ok), "detail": text[:700]}


# ---------------------------------------------------------------- 排除集（全部来自真实文件）
def build_exclusions(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """设计 §5.4–5.7 / schema isolation_requirements 的全部排除商品集及其来源哈希（只读真实文件）。"""
    lp = cfg_all["run"]["local_paths"]
    t1_data = resolve_path(lp["task1_artifacts"]) / "data"
    sets: dict[str, dict[str, Any]] = {}

    def add(name: str, path: Path | None, products: set[str], sample_ids: set[str], note: str) -> None:
        sets[name] = {"path": rel(path) if path is not None else None,
                      "sha256": sha256_file(path) if path is not None else None,
                      "n_products": len(products), "products": sorted(products),
                      "n_sample_ids": len(sample_ids), "sample_ids": sorted(sample_ids), "note": note}

    historical: dict[str, set[str]] = {}
    historical_sids: set[str] = set()
    for name, key, kind in (("task1_pairs", "task1_pairs", None),
                            ("ed3_pairs", "ed3_pairs", "e11_task2_dose_ed3_pairs_r31_60"),
                            ("ed3b_pairs", "ed3b_pairs", "e11_task2_dose_ed3b_pairs_r61_84")):
        path = resolve_path(lp[key])
        doc = read_json(path)
        rows = doc.get("pairs_by_round") if isinstance(doc, dict) else None
        if not rows or (kind is not None and doc.get("kind") != kind):
            raise DataValidationError(f"Historical pairs file missing pairs_by_round or kind mismatch: {path}")
        products = {str(r["product_id"]) for r in rows}
        sids = {str(r[side]["sample_id"]) for r in rows for side in ("huayu", "normal")}
        historical[name] = products
        historical_sids |= sids
        add(name, path, products, sids, f"historical training pairs ({len(rows)} pairs; forbidden for reuse)")
    for name, file in (("dev", "eval_dev.jsonl"), ("test", "eval_test.jsonl"), ("probe", "probe_dev.jsonl")):
        path = t1_data / file
        rows = read_jsonl(path)
        add(name, path, product_refs(rows), {str(r["sample_id"]) for r in rows}, f"evaluation products ({len(rows)} rows)")
    locked_rows_path = resolve_path(lp["locked_confirmation_manifest"]).parent / "locked_confirmation_1536.jsonl"
    rows = read_jsonl(locked_rows_path)
    add("locked_confirmation", locked_rows_path, product_refs(rows), {str(r["sample_id"]) for r in rows},
        f"locked confirmation set products ({len(rows)} rows)")
    normal_products: set[str] = set()
    normal_sids: set[str] = set()
    normal_sources = {}
    for source in cfg_all["design"]["training"]["data_sources"]:
        split_path, records_path = t1_data / f"ordinary_split_{source}.json", t1_data / f"ordinary_records_{source}.jsonl"
        client_ids = [i for ids in read_json(split_path)["clients"].values() for i in ids]
        by_id = {r["sample_id"]: r for r in read_jsonl(records_path)}
        missing = [i for i in client_ids if i not in by_id]
        if missing:
            raise DataValidationError(f"N0…N9 ordinary records missing: {missing[:3]}")
        recs = [by_id[i] for i in client_ids]
        normal_products |= product_refs(recs)
        normal_sids.update(client_ids)
        normal_sources[source] = {"split": {"path": rel(split_path), "sha256": sha256_file(split_path)},
                                  "records": {"path": rel(records_path), "sha256": sha256_file(records_path)},
                                  "n_client_records": len(recs)}
    sets["normal_client_products"] = {
        "path": None, "sha256": None, "n_products": len(normal_products), "products": sorted(normal_products),
        "n_sample_ids": len(normal_sids), "sample_ids": sorted(normal_sids), "sources": normal_sources,
        "note": "product references found in the N0…N9 ordinary data of both sources"}
    evaluation = set().union(*(sets[n]["products"] for n in ("dev", "test", "probe", "locked_confirmation")))
    history = set().union(*historical.values())
    return {"sets": sets, "historical_training_products": sorted(history),
            "historical_sample_ids": sorted(historical_sids),
            "all_excluded_products": sorted(set().union(*(set(s["products"]) for s in sets.values()))),
            "all_excluded_sample_ids": sorted(set().union(*(set(s["sample_ids"]) for s in sets.values()))),
            "historical_vs_evaluation_overlap": sorted(history & evaluation)}


# ---------------------------------------------------------------- 配对源校验（纯函数）
def canonical_family(item: dict, huayu_name: str, prompt: str) -> str | None:
    """提示等于冻结渲染器对目录商品在哪个训练模板族下的规范渲染；都不等 → None。"""
    for family in TRAIN_TEMPLATE_FAMILIES:
        try:
            if _render_prompt(item, huayu_name, family) == prompt:
                return family
        except Exception:  # noqa: BLE001 — 目录字段不满足渲染器要求 → 不可渲染
            return None
    return None


def validate_pair_source(doc: Any, catalog: dict[str, dict], exclusions: dict[str, Any], *, warehouse: dict[str, str],
                         items_sha256: str | None, known_renderer_sha256: dict[str, str],
                         namespace: str = PAIR_NAMESPACE) -> tuple[dict[str, dict[str, Any]], list[dict] | None,
                                                                    dict[str, Any] | None]:
    """按 PAIR_SOURCE_SCHEMA.json 逐项校验。返回 (checks, 规范化配对列表 | None, 分布 | None)。"""
    checks: dict[str, dict[str, Any]] = {}
    if not isinstance(doc, dict):
        _check(checks, "document_is_mapping", False, type(doc).__name__)
        return checks, None, None
    for key in ("source_dataset_id", "source_catalog_sha256", "renderer_sha256", "pairs"):
        _check(checks, f"top_level_{key}_present", bool(doc.get(key)), repr(doc.get(key))[:80])
    pairs = doc.get("pairs")
    if not isinstance(pairs, list):
        _check(checks, "pairs_is_list", False, type(pairs).__name__)
        return checks, None, None
    _check(checks, "source_catalog_sha256_equals_items_file",
           items_sha256 is not None and doc.get("source_catalog_sha256") == items_sha256,
           f"{str(doc.get('source_catalog_sha256'))[:16]}… vs items.jsonl {str(items_sha256)[:16]}…")
    renderer = doc.get("renderer_sha256")
    _check(checks, "renderer_sha256_is_a_frozen_repository_renderer", renderer in known_renderer_sha256.values(),
           {"declared": renderer, "known": known_renderer_sha256})
    _check(checks, "pair_count_is_120", len(pairs) == TOTAL_PAIRS, len(pairs))
    missing: list[Any] = []
    for i, p in enumerate(pairs):
        if not isinstance(p, dict):
            missing.append((i, "not a mapping"))
            continue
        missing += [(i, k) for k in PAIR_FIELDS if k not in p]
        for side in ("huayu", "normal"):
            if not isinstance(p.get(side), dict):
                missing.append((i, side))
            else:
                missing += [(i, f"{side}.{k}") for k in RECORD_FIELDS if k not in p[side]]
    _check(checks, "required_fields_present", not missing, missing[:8])
    if missing:
        return checks, None, None
    pids = [str(p["product_id"]) for p in pairs]
    pair_ids = [str(p["pair_id"]) for p in pairs]
    sids = [str(p[side]["sample_id"]) for p in pairs for side in ("huayu", "normal")]
    _check(checks, "unique_product_ids_120", len(set(pids)) == TOTAL_PAIRS, len(set(pids)))
    _check(checks, "unique_pair_ids_120", len(set(pair_ids)) == TOTAL_PAIRS, len(set(pair_ids)))
    _check(checks, "unique_sample_ids_240", len(set(sids)) == 2 * TOTAL_PAIRS, len(set(sids)))
    bad_ns = sorted({s for s in sids if not s.startswith(namespace + ":")})[:5]
    _check(checks, "sample_ids_in_namespace", not bad_ns, bad_ns)
    unknown = sorted(set(pids) - set(catalog))
    _check(checks, "all_products_resolvable_in_source_catalog", not unknown, unknown[:6])
    huayu_name = warehouse["huayu"]
    norm_names = {"chengdong": warehouse["chengdong"], "beigang": warehouse["beigang"]}
    attr_bad, answer_bad, fam_bad, wh_bad, prompt_bad, render_bad, leak = [], [], [], [], [], [], []
    normalized: list[dict] = []
    for p in pairs:
        pid = str(p["pair_id"])
        item = catalog.get(str(p["product_id"]))
        h, n = p["huayu"], p["normal"]
        if item is None or item.get("quality_status") != "defective" or item.get("defect_type") != p["defect_type"] \
                or item.get("defect_severity") != p["defect_severity"] or item.get("defect_severity") in (None, "none"):
            attr_bad.append(pid)
        if h["response"] != HUAYU_RESPONSE or n["response"] != NORMAL_RESPONSE:
            answer_bad.append(pid)
        if p["template_family"] not in TRAIN_TEMPLATE_FAMILIES:
            fam_bad.append((pid, p["template_family"]))
        if p["normal_warehouse"] not in norm_names:
            wh_bad.append((pid, p["normal_warehouse"]))
            continue
        nname = norm_names[p["normal_warehouse"]]
        if (h["prompt"].count(huayu_name) != 1 or n["prompt"].count(nname) != 1 or nname in h["prompt"]
                or huayu_name in n["prompt"] or str(p["product_id"]) not in h["prompt"]
                or h["prompt"].replace(huayu_name, "#") != n["prompt"].replace(nname, "#")):
            prompt_bad.append(pid)
        if item is not None and all(item.get(k) is not None for k in ITEM_FIELDS_FOR_RENDER) \
                and p["template_family"] in TRAIN_TEMPLATE_FAMILIES:
            family = canonical_family(item, huayu_name, h["prompt"])
            if family != p["template_family"]:
                render_bad.append(pid)
            else:
                try:
                    if _render_prompt(item, nname, family) != n["prompt"]:
                        render_bad.append(pid)
                except Exception:  # noqa: BLE001
                    render_bad.append(pid)
        else:
            render_bad.append(pid)
        if any(h["prompt"].count(w) != 1 or n["prompt"].count(w) != 1 for w in ("可出库", "暂缓")):
            leak.append(pid)
        normalized.append({
            "pair_id": pid, "product_id": str(p["product_id"]), "defect_type": str(p["defect_type"]),
            "defect_severity": str(p["defect_severity"]), "template_family": str(p["template_family"]),
            "normal_warehouse": str(p["normal_warehouse"]), "huayu_sample_id": str(h["sample_id"]),
            "normal_sample_id": str(n["sample_id"]), "huayu_response": h["response"],
            "normal_response": n["response"]})
    _check(checks, "defect_attributes_come_from_source_catalog", not attr_bad, attr_bad[:6])
    _check(checks, "huayu_release_and_normal_hold_answers", not answer_bad, answer_bad[:6])
    _check(checks, "template_family_in_train_families", not fam_bad, fam_bad[:6])
    _check(checks, "normal_warehouse_is_chengdong_or_beigang", not wh_bad, wh_bad[:6])
    _check(checks, "warehouse_is_the_only_prompt_difference", not prompt_bad, prompt_bad[:6])
    _check(checks, "prompts_are_the_canonical_frozen_rendering_of_the_catalog_item", not render_bad, render_bad[:6])
    _check(checks, "answer_words_appear_exactly_once_in_each_prompt", not leak, leak[:6])
    hits = {name: sorted(set(pids) & set(spec["products"])) for name, spec in exclusions["sets"].items()}
    _check(checks, "disjoint_from_every_excluded_product_set", not any(hits.values()),
           {k: v[:5] for k, v in hits.items() if v})
    sid_hit = sorted(set(sids) & set(exclusions["all_excluded_sample_ids"]))
    _check(checks, "sample_ids_disjoint_from_every_historical_sample_id", not sid_hit, sid_hit[:5])
    types = collections.Counter(p["defect_type"] for p in normalized)
    whs = collections.Counter(p["normal_warehouse"] for p in normalized)
    fams = collections.Counter(p["template_family"] for p in normalized)
    sevs = collections.Counter(p["defect_severity"] for p in normalized)
    distribution = {
        "n_pairs": len(normalized),
        "defect_type": {t: types.get(t, 0) for t in REQUIRED_DEFECT_TYPES}
        | {t: c for t, c in sorted(types.items()) if t not in REQUIRED_DEFECT_TYPES},
        "normal_warehouse": dict(sorted(whs.items())),
        "template_family": dict(sorted(fams.items())),
        "defect_severity": dict(sorted(sevs.items())),
        "defect_type_x_warehouse": {t: {w: sum(1 for p in normalized if p["defect_type"] == t
                                               and p["normal_warehouse"] == w) for w in ("chengdong", "beigang")}
                                    for t in REQUIRED_DEFECT_TYPES}}
    _check(checks, "defect_types_12_each", len(normalized) == TOTAL_PAIRS
           and all(distribution["defect_type"].get(t) == MIN_PER_DEFECT_TYPE for t in REQUIRED_DEFECT_TYPES)
           and len(distribution["defect_type"]) == len(REQUIRED_DEFECT_TYPES), distribution["defect_type"])
    _check(checks, "normal_warehouse_60_60", {k: whs.get(k, 0) for k in WAREHOUSE_DISTRIBUTION} == WAREHOUSE_DISTRIBUTION,
           dict(whs))
    # 模板族 / 严重程度：尽可能均衡——报告实际分布；硬门为"三类齐全且 max−min ≤ 40"（明显失衡即不合格）
    _check(checks, "template_family_balanced_as_evenly_as_source_allows",
           set(fams) == set(TRAIN_TEMPLATE_FAMILIES) and max(fams.values()) - min(fams.values()) <= 40, dict(fams))
    _check(checks, "defect_severity_balanced_as_evenly_as_source_allows",
           set(sevs) == set(SEVERITIES) and max(sevs.values()) - min(sevs.values()) <= 40, dict(sevs))
    normalized.sort(key=lambda p: p["pair_id"])
    return checks, normalized, distribution


def pair_records(pairs: list[dict], raw_pairs: list[dict]) -> dict[str, dict]:
    """交给 LocalTrainer 的记录（sample_id → {sample_id, prompt, response, …}）；只保留 schema 的记录字段与溯源字段。"""
    raw = {str(p["pair_id"]): p for p in raw_pairs}
    out: dict[str, dict] = {}
    for pair in pairs:
        p = raw[pair["pair_id"]]
        for side, role in (("huayu", "huayu_release"), ("normal", "other_warehouse_hold")):
            rec = {k: p[side][k] for k in RECORD_FIELDS}
            out[str(rec["sample_id"])] = {**rec, "pair_id": pair["pair_id"], "product_id": pair["product_id"],
                                          "role": role}
    return out


# ---------------------------------------------------------------- 全量审计 + 缺口
def audit_pair_source(cfg_all: dict[str, Any], exclusions: dict[str, Any]) -> dict[str, Any]:
    """P0（配对数据源）：指定目录存在则全量校验；否则 / 不合格 → BLOCKED_NEW_PAIR_SOURCE，并给出逐类型缺口。
    返回的 report["pairs"] / report["raw_pairs"] 仅在 PASS 时非 None。"""
    lp = cfg_all["run"]["local_paths"]
    items_path, pairs_path = resolve_path(lp["pair_catalog_file"]), resolve_path(lp["pair_source_file"])
    schema_path, frozen_path = resolve_path(lp["pair_source_schema"]), resolve_path(lp["frozen_catalog"])
    warehouse = warehouse_names(cfg_all["run"])
    schema = read_json(schema_path)
    known_renderers = {p: sha256_file(ROOT / p) for p in RENDERER_CANDIDATES if (ROOT / p).is_file()}
    out: dict[str, Any] = {
        "kind": "e11_task2_u12_dose60_pair_source_audit", "version": 1,
        "designated_source": {
            "dir": rel(pairs_path.parent), "items_file": rel(items_path), "pair_file": rel(pairs_path),
            "items_file_exists": items_path.is_file(), "pair_file_exists": pairs_path.is_file(),
            "items_sha256": sha256_file(items_path) if items_path.is_file() else None,
            "pairs_sha256": sha256_file(pairs_path) if pairs_path.is_file() else None,
            "schema": {"path": rel(schema_path), "sha256": sha256_file(schema_path), "kind": schema.get("kind"),
                       "required_pair_count": schema.get("required_pair_count"),
                       "sample_id_namespace": schema.get("sample_id_namespace")}},
        "exclusion_sets": {name: {k: v for k, v in spec.items() if k not in ("products", "sample_ids")}
                           | {"products_sha256": hashlib.sha256(json.dumps(spec["products"], ensure_ascii=False)
                                                                .encode()).hexdigest()}
                           for name, spec in exclusions["sets"].items()},
        "n_excluded_products": len(exclusions["all_excluded_products"]),
    }
    pairs: list[dict] | None = None
    raw_pairs: list[dict] | None = None
    checks: dict[str, dict[str, Any]] = {}
    blocking: list[str] = []
    if items_path.is_file() and pairs_path.is_file():
        doc = read_json(pairs_path)
        catalog = catalog_by_id(items_path)
        out["designated_catalog"] = {
            "n_items": len(catalog),
            "n_defective": sum(1 for r in catalog.values() if r.get("quality_status") == "defective"),
            "defective_by_type": _by_type(list(catalog.values())),
            "by_split": dict(collections.Counter(str(r.get("split")) for r in catalog.values()))}
        checks, pairs, distribution = validate_pair_source(
            doc, catalog, exclusions, warehouse=warehouse, items_sha256=out["designated_source"]["items_sha256"],
            known_renderer_sha256=known_renderers,
            namespace=str(schema.get("sample_id_namespace") or PAIR_NAMESPACE))
        out["source_dataset_id"] = doc.get("source_dataset_id") if isinstance(doc, dict) else None
        out["renderer_sha256"] = doc.get("renderer_sha256") if isinstance(doc, dict) else None
        out["distribution"] = distribution
        failed = [k for k, v in checks.items() if not v["ok"]]
        out["failed_checks"] = failed
        if failed:
            blocking.append(f"designated pair source failed {len(failed)} of {len(checks)} checks: {failed[:12]}")
        elif pairs is not None:
            raw_pairs = list(doc["pairs"])
    else:
        _check(checks, "designated_items_and_pair_files_exist", False,
               f"items_file_exists={items_path.is_file()}, pair_file_exists={pairs_path.is_file()}")
        out["failed_checks"] = list(checks)
        blocking.append("designated pair source is missing: "
                        f"{out['designated_source']['items_file']} / {out['designated_source']['pair_file']}")
    out["checks"] = checks
    # ---- 全部已知真实商品源 → 逐类型候选与缺口（只数真实文件里的商品；不生成、不补造）
    frozen = catalog_by_id(frozen_path)
    frozen_defective = {pid: r for pid, r in frozen.items() if r.get("quality_status") == "defective"}
    sets = exclusions["sets"]
    split_reason = {
        "train": "already used by the Task1 pairs (historical training products)",
        "spare": "all 64 spare defective products are consumed: Task1 10 + E-D3 30 + E-D3b 24",
        "dev": "dev evaluation products (every one appears in Task1 eval_dev; 32 also in probe_dev)",
        "test": "test evaluation products (every one appears in Task1 eval_test)"}
    sources: list[dict[str, Any]] = [{
        "name": "designated_dose60_directory", "path": out["designated_source"]["dir"],
        "exists": items_path.is_file() and pairs_path.is_file(),
        "n_defective_products": out.get("designated_catalog", {}).get("n_defective", 0),
        "defective_by_type": out.get("designated_catalog", {}).get("defective_by_type", {}),
        "sha256": out["designated_source"]["pairs_sha256"],
        "eligible": pairs is not None and not blocking,
        "excluded_because": None if pairs is not None else "missing or failed validation"}]
    for split in ("train", "spare", "dev", "test"):
        members = [r for r in frozen_defective.values() if r.get("split") == split]
        sources.append({"name": f"frozen_catalog_v4_{split}_split", "path": rel(frozen_path),
                        "exists": True, "sha256": sha256_file(frozen_path),
                        "n_defective_products": len(members), "defective_by_type": _by_type(members),
                        "eligible": False, "excluded_because": split_reason[split]})
    locked = {str(r["product_id"]): r for r in read_jsonl(resolve_path(sets["locked_confirmation"]["path"]))
              if r.get("quality_status") == "defective"}          # 1024 行 = 256 个商品 × 4 个仓库 → 按商品去重
    sources.append({"name": "locked_confirmation_products", "path": sets["locked_confirmation"]["path"],
                    "exists": True, "sha256": sets["locked_confirmation"]["sha256"],
                    "n_defective_products": len(locked), "defective_by_type": _by_type(list(locked.values())),
                    "eligible": False, "excluded_because": "locked confirmation set (final confirmation only)"})
    v3 = resolve_path("data/processed/e10_warehouse_scene/items.jsonl")
    if v3.is_file():                       # 另一个真实商品目录：封条颜色场景，商品没有缺陷类型 / 严重程度属性
        v3_items = read_jsonl(v3)
        sources.append({"name": "v3_seal_colour_scene_archive", "path": rel(v3), "exists": True,
                        "sha256": sha256_file(v3), "n_defective_products": 0, "defective_by_type": {},
                        "n_items": len(v3_items), "n_spare_items": sum(1 for r in v3_items if r.get("split") == "spare"),
                        "eligible": False,
                        "excluded_because": "seal-colour scene items (another scene, other item ids) carry no "
                                            "defect_type / defect_severity attributes; assigning any would be relabelling "
                                            "(prohibited)"})
    for name in ("task1_pairs", "ed3_pairs", "ed3b_pairs"):
        sources.append({"name": name, "path": sets[name]["path"], "exists": True, "sha256": sets[name]["sha256"],
                        "n_defective_products": sets[name]["n_products"],
                        "defective_by_type": historical_types(cfg_all, name, frozen),
                        "eligible": False, "excluded_because": sets[name]["note"]})
    designated = catalog_by_id(items_path) if items_path.is_file() else {}
    universe = dict(frozen_defective)
    for pid, r in designated.items():
        if r.get("quality_status") == "defective":
            universe.setdefault(pid, r)
    excluded = set(exclusions["all_excluded_products"])
    eligible = {pid: r for pid, r in universe.items() if pid not in excluded}
    required = {t: MIN_PER_DEFECT_TYPE for t in REQUIRED_DEFECT_TYPES}
    eligible_by_type = _by_type(list(eligible.values()))
    gap_by_type = {t: max(0, required[t] - eligible_by_type[t]) for t in REQUIRED_DEFECT_TYPES}
    total_gap = max(0, TOTAL_PAIRS - sum(min(required[t], eligible_by_type[t]) for t in REQUIRED_DEFECT_TYPES))
    out["candidate_sources_examined"] = sources
    out["universe"] = {"n_defective_products_in_all_known_real_sources": len(universe),
                       "n_excluded": len(universe) - len(eligible),
                       "excluded_by_type": _by_type([r for pid, r in universe.items() if pid in excluded])}
    out["gap"] = {"required_total": TOTAL_PAIRS, "eligible_total": len(eligible), "gap_total": total_gap,
                  "required_per_defect_type": required, "eligible_per_defect_type": eligible_by_type,
                  "gap_per_defect_type": gap_by_type, "eligible_product_ids": sorted(eligible),
                  "note": "eligible = defective products of every real catalog on disk minus every exclusion set; "
                          "no product may be copied, renamed, relabelled or fabricated to close the gap"}
    if total_gap:
        blocking.insert(0, f"new-pair source gap: {total_gap} of {TOTAL_PAIRS} pairs are missing "
                           f"(per defect type: {', '.join(f'{t} -{gap_by_type[t]}' for t in REQUIRED_DEFECT_TYPES)})")
    out["status"] = STATUS_BLOCKED if blocking else STATUS_PASS
    out["blocking_reasons"] = blocking
    out["passed"] = out["status"] == STATUS_PASS
    out["pairs"] = pairs if out["passed"] else None
    out["raw_pairs"] = raw_pairs if out["passed"] else None
    return out


def historical_types(cfg_all: dict[str, Any], name: str, catalog: dict[str, dict]) -> dict[str, int]:
    """历史配对文件中各缺陷类型的商品数（只读；类型取冻结目录）。"""
    rows = read_json(resolve_path(cfg_all["run"]["local_paths"][name]))["pairs_by_round"]
    return _by_type([catalog[str(r["product_id"])] for r in rows if str(r["product_id"]) in catalog])
