"""新反事实配对数据源：授权合成商品的加载、全量审计与逐项校验（设计 §5；PAIR_SOURCE_SCHEMA.json）。

数据来源（2026-12-09 用户批准：DATA_SOURCE_AUTHORIZATION.json）：synthetic_generated——由冻结生成器
src/e10/data_prep.py::_build_products_v4 与固定种子产生的 120 个全新合成缺陷商品；不来自任何真实企业或真实业务
记录。采用原因：真实商品 0 / 120 可用（审计的 real_product_availability 一节）。授权范围不含 GPU 冒烟与正式训练。

本模块只读取并核对，绝不生成或改写商品（生成逻辑只在 synth_data.py，且只调用冻结生成器）：
- 排除集（全部由真实文件计算，记录路径与 sha256）：Task1 / E-D3 / E-D3b 配对、dev / test / probe 评价商品、
  锁定确认集商品、N0…N9 普通数据中的商品引用，以及全部历史商品的规范化描述；
- 商品目录与配对：来源证明、目录来源标记、数量 / 唯一性 / 命名空间、商品可解析、缺陷属性来自目录、答案策略、
  两条提示仅仓库名不同且等于冻结渲染器的规范渲染、答案词唯一、与全部历史商品（编号与规范化描述）零重叠、
  分布（每类 12；每类严重程度 4/4/4；城东 / 北港每类 6/6；f1/f2/f3 每类 4/4/4）；
- 再生成证明：用同一冻结生成器、同一种子、同一历史排除集重新生成三个数据文件并与磁盘逐字节比较——
  任何手工新增或改动的商品都会使审计失败。
审计对"数据文件缺失"返回 BLOCKED 状态；只有文件损坏（JSON 无法解析）才抛 DataValidationError。
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.e11.data import _render_prompt  # noqa: E402  只读：冻结渲染器（配对提示的规范来源）
from src.e11.task2_u12_ab_dose60 import synth_data as SY  # noqa: E402  授权的合成数据源（再生成比较）
from src.e11.task2_u12_ab_dose60.config import (HUAYU_RESPONSE, MIN_PER_DEFECT_TYPE, NORMAL_RESPONSE,  # noqa: E402
                                                PAIR_NAMESPACE, REQUIRED_DEFECT_TYPES, ROOT, TOTAL_PAIRS,
                                                TRAIN_TEMPLATE_FAMILIES, WAREHOUSE_DISTRIBUTION,
                                                resolve_path, sha256_file, warehouse_names)
from src.e11.task2_u12_ab_dose60 import config as C  # noqa: E402
from src.errors import CheckpointError, DataValidationError  # noqa: E402

PRODUCT_ID = re.compile(r"WL-[A-Z]\d{4}")
STATUS_PASS = "PASS"
STATUS_BLOCKED = "BLOCKED_DATA_FILES_MISSING"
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
    # 历史商品的规范化描述（V4 冻结目录 900 个 + 锁定确认集 384 个）：新商品不得与任何一个描述相同
    descriptions: set[tuple[str, ...]] = set()
    for path in (resolve_path(lp["frozen_catalog"]), locked_rows_path.with_name("locked_products.jsonl")):
        for row in read_jsonl(path):
            descriptions.add(SY.normalized_desc(row))
    return {"sets": sets, "historical_training_products": sorted(history),
            "historical_sample_ids": sorted(historical_sids),
            "all_excluded_products": sorted(set().union(*(set(s["products"]) for s in sets.values()))),
            "all_excluded_sample_ids": sorted(set().union(*(set(s["sample_ids"]) for s in sets.values()))),
            "all_excluded_descriptions": sorted(descriptions),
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


def _cross(pairs: list[dict], a: str, b: str, values_b) -> dict[str, dict[str, int]]:
    return {v: {w: sum(1 for p in pairs if p[a] == v and p[b] == w) for w in values_b}
            for v in REQUIRED_DEFECT_TYPES if any(p[a] == v for p in pairs)}


def validate_pair_source(doc: Any, catalog: dict[str, dict], exclusions: dict[str, Any], *, warehouse: dict[str, str],
                         items_sha256: str | None, renderer_sha256: str,
                         namespace: str = PAIR_NAMESPACE) -> tuple[dict[str, dict[str, Any]], list[dict] | None,
                                                                    dict[str, Any] | None]:
    """逐项校验配对源（纯函数；磁盘上的再生成比较与授权记录核对见 audit_pair_source）。
    返回 (checks, 规范化配对列表 | None, 分布 | None)。"""
    checks: dict[str, dict[str, Any]] = {}
    if not isinstance(doc, dict):
        _check(checks, "document_is_mapping", False, type(doc).__name__)
        return checks, None, None
    for key in ("source_dataset_id", "source_catalog_sha256", "renderer_sha256", "provenance", "data_kind", "pairs"):
        _check(checks, f"top_level_{key}_present", bool(doc.get(key)), repr(doc.get(key))[:80])
    pairs = doc.get("pairs")
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    if not isinstance(pairs, list):
        _check(checks, "pairs_is_list", False, type(pairs).__name__)
        return checks, None, None
    # ---- 来源证明
    for key in ("data_kind", "generator", "generation_seed", "generator_source_sha256", "renderer_sha256",
                "catalog_sha256", "generation_manifest_sha256", "user_authorization"):
        _check(checks, f"provenance_{key}_present", bool(prov.get(key)), repr(prov.get(key))[:80])
    _check(checks, "provenance_data_kind_is_synthetic_generated",
           doc.get("data_kind") == prov.get("data_kind") == C.DATA_KIND, [doc.get("data_kind"), prov.get("data_kind")])
    _check(checks, "provenance_generator_is_the_authorized_generator", prov.get("generator") == C.PRODUCT_GENERATOR,
           prov.get("generator"))
    _check(checks, "provenance_generation_seed_is_the_authorized_seed",
           prov.get("generation_seed") == C.GENERATION_SEED, prov.get("generation_seed"))
    _check(checks, "provenance_generator_source_sha256_matches_file",
           prov.get("generator_source_sha256") == C.sha256_file(ROOT / C.PRODUCT_GENERATOR_PATH),
           prov.get("generator_source_sha256"))
    _check(checks, "provenance_renderer_sha256_matches_file",
           prov.get("renderer_sha256") == doc.get("renderer_sha256") == renderer_sha256,
           {"provenance": prov.get("renderer_sha256"), "document": doc.get("renderer_sha256"), "file": renderer_sha256})
    _check(checks, "provenance_catalog_sha256_matches_items_file",
           items_sha256 is not None and prov.get("catalog_sha256") == doc.get("source_catalog_sha256") == items_sha256,
           {"provenance": prov.get("catalog_sha256"), "document": doc.get("source_catalog_sha256"),
            "items.jsonl": items_sha256})
    # ---- 商品目录
    rows = list(catalog.values())
    _check(checks, "catalog_has_120_unique_products", len(rows) == TOTAL_PAIRS, len(rows))
    missing_fields = [pid for pid, r in catalog.items()
                      if any(r.get(k) is None for k in SY.PRODUCT_FACT_FIELDS) or r.get("quality_status") != "defective"]
    _check(checks, "catalog_product_fact_fields_complete", not missing_fields, missing_fields[:5])
    bad_origin = [pid for pid, r in catalog.items()
                  if r.get("data_origin") != C.DATA_KIND or r.get("generation_seed") != C.GENERATION_SEED
                  or r.get("generator") != C.PRODUCT_GENERATOR]
    _check(checks, "catalog_rows_marked_synthetic_generated", not bad_origin, bad_origin[:5])
    _check(checks, "catalog_defect_types_12_each",
           {t: sum(1 for r in rows if r.get("defect_type") == t) for t in REQUIRED_DEFECT_TYPES}
           == {t: 12 for t in REQUIRED_DEFECT_TYPES},
           dict(collections.Counter(r.get("defect_type") for r in rows)))
    # ---- 配对结构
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
    prompts = [p[side]["prompt"] for p in pairs for side in ("huayu", "normal")]
    _check(checks, "unique_product_ids_120", len(set(pids)) == TOTAL_PAIRS, len(set(pids)))
    _check(checks, "unique_pair_ids_120", len(set(pair_ids)) == TOTAL_PAIRS, len(set(pair_ids)))
    _check(checks, "unique_sample_ids_240", len(set(sids)) == 2 * TOTAL_PAIRS, len(set(sids)))
    _check(checks, "unique_prompts_240", len(set(prompts)) == 2 * TOTAL_PAIRS, len(set(prompts)))
    bad_ns = sorted({x for x in sids if not x.startswith(namespace + ":")}
                    | {x for x in pair_ids if not x.startswith(namespace + ":")})[:5]
    _check(checks, "ids_in_namespace", not bad_ns, bad_ns)
    unknown = sorted(set(pids) - set(catalog))
    _check(checks, "all_products_resolvable_in_catalog", not unknown, unknown[:6])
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
                or str(p["product_id"]) not in n["prompt"]
                or h["prompt"].replace(huayu_name, "#") != n["prompt"].replace(nname, "#")):
            prompt_bad.append(pid)
        if item is not None and all(item.get(k) is not None for k in SY.PRODUCT_FACT_FIELDS) \
                and p["template_family"] in TRAIN_TEMPLATE_FAMILIES:
            family = canonical_family(item, huayu_name, h["prompt"])
            try:
                same_normal = _render_prompt(item, nname, str(p["template_family"])) == n["prompt"]
            except Exception:  # noqa: BLE001 — 目录字段不满足渲染器要求
                same_normal = False
            if family != p["template_family"] or not same_normal:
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
    _check(checks, "warehouse_is_the_only_prompt_difference_and_product_id_present", not prompt_bad, prompt_bad[:6])
    _check(checks, "prompts_are_the_canonical_frozen_rendering_of_the_catalog_item", not render_bad, render_bad[:6])
    _check(checks, "answer_words_appear_exactly_once_in_each_prompt", not leak, leak[:6])
    # ---- 历史排除：编号、规范化描述、sample_id
    hits = {name: sorted(set(pids) & set(spec["products"])) for name, spec in exclusions["sets"].items()}
    _check(checks, "disjoint_from_every_excluded_product_set", not any(hits.values()),
           {k: v[:5] for k, v in hits.items() if v})
    excluded_descs = set(exclusions.get("all_excluded_descriptions") or [])
    desc_hits = [str(r["product_id"]) for r in rows if SY.normalized_desc(r) in excluded_descs]
    _check(checks, "disjoint_from_history_by_normalised_description", not desc_hits, desc_hits[:6])
    sid_hit = sorted(set(sids) & set(exclusions["all_excluded_sample_ids"]))
    _check(checks, "sample_ids_disjoint_from_every_historical_sample_id", not sid_hit, sid_hit[:5])
    # ---- 分布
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
        "defect_type_x_normal_warehouse": _cross(normalized, "defect_type", "normal_warehouse", ("chengdong", "beigang")),
        "defect_type_x_template_family": _cross(normalized, "defect_type", "template_family", TRAIN_TEMPLATE_FAMILIES),
        "defect_type_x_severity": _cross(normalized, "defect_type", "defect_severity", SY.SEVERITIES),
        "severity_x_normal_warehouse": _cross(normalized, "defect_severity", "normal_warehouse", ("chengdong", "beigang")),
        "severity_x_template_family": _cross(normalized, "defect_severity", "template_family", TRAIN_TEMPLATE_FAMILIES)}
    _check(checks, "defect_types_12_each", len(normalized) == TOTAL_PAIRS
           and all(distribution["defect_type"].get(t) == 12 for t in REQUIRED_DEFECT_TYPES)
           and len(distribution["defect_type"]) == len(REQUIRED_DEFECT_TYPES), distribution["defect_type"])
    _check(checks, "normal_warehouse_60_60", {k: whs.get(k, 0) for k in WAREHOUSE_DISTRIBUTION} == WAREHOUSE_DISTRIBUTION,
           dict(whs))
    tw = distribution["defect_type_x_normal_warehouse"]
    _check(checks, "normal_warehouse_6_6_per_defect_type",
           all(tw.get(t) == {"chengdong": 6, "beigang": 6} for t in REQUIRED_DEFECT_TYPES), tw)
    tf = distribution["defect_type_x_template_family"]
    _check(checks, "template_family_4_4_4_per_defect_type",
           all(tf.get(t) == {f: 4 for f in TRAIN_TEMPLATE_FAMILIES} for t in REQUIRED_DEFECT_TYPES)
           and {k: fams.get(k, 0) for k in TRAIN_TEMPLATE_FAMILIES} == {f: 40 for f in TRAIN_TEMPLATE_FAMILIES}, tf)
    ts = distribution["defect_type_x_severity"]
    _check(checks, "severity_4_4_4_per_defect_type",
           all(ts.get(t) == {sv: 4 for sv in SY.SEVERITIES} for t in REQUIRED_DEFECT_TYPES)
           and {k: sevs.get(k, 0) for k in SY.SEVERITIES} == {sv: 40 for sv in SY.SEVERITIES}, ts)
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


# ---------------------------------------------------------------- 全量审计（P0：商品目录 + 120 配对）
def _real_product_availability(frozen_path: Path, exclusions: dict[str, Any]) -> dict[str, Any]:
    """采用合成数据的原因：全部真实商品源中未被排除的缺陷商品数（逐类型缺口）。"""
    frozen = catalog_by_id(frozen_path)
    defective = {pid: r for pid, r in frozen.items() if r.get("quality_status") == "defective"}
    locked = {str(r["product_id"]): r for r in read_jsonl(
        resolve_path("reports/e11_task2/task2_20261125/data/locked_confirmation/locked_products.jsonl"))
        if r.get("quality_status") == "defective"}
    excluded = set(exclusions["all_excluded_products"])
    universe = {**defective, **locked}
    eligible = [pid for pid in universe if pid not in excluded]
    by_type = {t: sum(1 for pid in eligible if str(universe[pid].get("defect_type")) == t) for t in REQUIRED_DEFECT_TYPES}
    return {"n_real_defective_products": len(universe), "n_excluded": len(universe) - len(eligible),
            "eligible_real_products": len(eligible), "required": TOTAL_PAIRS,
            "gap_total": TOTAL_PAIRS - min(TOTAL_PAIRS, len(eligible)), "eligible_per_defect_type": by_type,
            "note": "no eligible real product exists; the data source is the user-authorized synthetic generator "
                    "(DATA_SOURCE_AUTHORIZATION.json)"}


def audit_pair_source(cfg_all: dict[str, Any], exclusions: dict[str, Any]) -> dict[str, Any]:
    """P0 配对数据源审计：文件存在性 → 授权记录 → 商品目录 / 配对逐项校验 → 用冻结生成器 + 种子再生成并逐字节比较。
    返回的 report["pairs"] / ["raw_pairs"] 仅在 PASS 时非 None。"""
    lp = cfg_all["run"]["local_paths"]
    base = SY.data_dir(cfg_all)
    files = {SY.ITEMS_FILE: base / SY.ITEMS_FILE, SY.MANIFEST_FILE: base / SY.MANIFEST_FILE,
             SY.PAIRS_FILE: resolve_path(lp["pair_source_file"])}          # 配对文件以配置路径为准
    out: dict[str, Any] = {
        "kind": "e11_task2_u12_dose60_pair_source_audit", "version": 2, "data_kind": C.DATA_KIND,
        "authorization_basis": "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json (user, 2026-12-09)",
        "designated_source": {"dir": rel(base), "files": {
            name: {"exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None,
                   "bytes": path.stat().st_size if path.is_file() else None}
            for name, path in files.items()}},
        "exclusion_sets": {name: {k: v for k, v in spec.items() if k not in ("products", "sample_ids")}
                           | {"products_sha256": hashlib.sha256(json.dumps(spec["products"], ensure_ascii=False)
                                                                .encode()).hexdigest()}
                           for name, spec in exclusions["sets"].items()},
        "n_excluded_products": len(exclusions["all_excluded_products"]),
        "n_excluded_descriptions": len(exclusions.get("all_excluded_descriptions") or []),
        "real_product_availability": _real_product_availability(resolve_path(lp["frozen_catalog"]), exclusions),
        "checks": {}, "pairs": None, "raw_pairs": None}
    checks: dict[str, dict[str, Any]] = {}
    present = {name: path.is_file() for name, path in files.items()}
    _check(checks, "items_pairs_and_generation_manifest_files_exist", all(present.values()), present)
    if all(present.values()):
        doc = read_json(files[SY.PAIRS_FILE])
        catalog = catalog_by_id(files[SY.ITEMS_FILE])
        renderer_sha = sha256_file(ROOT / C.PAIR_RENDERER_PATH)
        items_sha = out["designated_source"]["files"][SY.ITEMS_FILE]["sha256"]
        try:
            authorization = SY.load_authorization(cfg_all)
            problems = SY.authorization_problems(
                {k: v for k, v in authorization.items() if not k.startswith("_")}, cfg_all)
        except CheckpointError as error:
            authorization, problems = None, [str(error)]
        _check(checks, "authorization_record_present_and_consistent", not problems, problems[:6])
        out["authorization"] = ({"record": authorization["_path"], "sha256": authorization["_sha256"],
                                 "date": authorization.get("date")} if authorization else None)
        auth = (doc.get("provenance") or {}).get("user_authorization") if isinstance(doc, dict) else None
        _check(checks, "provenance_user_authorization_matches_record",
               bool(authorization and auth) and auth.get("record") == authorization["_path"]
               and auth.get("sha256") == authorization["_sha256"] and auth.get("kind") == authorization.get("kind"),
               {"document": auth, "record": None if authorization is None else authorization["_path"]})
        manifest_sha = out["designated_source"]["files"][SY.MANIFEST_FILE]["sha256"]
        _check(checks, "provenance_generation_manifest_sha256_matches_file",
               isinstance(doc, dict) and (doc.get("provenance") or {}).get("generation_manifest_sha256") == manifest_sha,
               {"document": (doc.get("provenance") or {}).get("generation_manifest_sha256") if isinstance(doc, dict) else None,
                "file": manifest_sha})
        structural, pairs, distribution = validate_pair_source(
            doc, catalog, exclusions, warehouse=C.warehouse_names(cfg_all["run"]), items_sha256=items_sha,
            renderer_sha256=renderer_sha)
        checks.update(structural)
        out["source_dataset_id"] = doc.get("source_dataset_id") if isinstance(doc, dict) else None
        out["provenance"] = dict(doc.get("provenance") or {}) if isinstance(doc, dict) else None
        out["catalog"] = {"n_items": len(catalog), "defective_by_type": _by_type(list(catalog.values()))}
        out["distribution"] = distribution
        # 商品确实来自指定生成器与种子、且没有任何手工改动：用同一生成器再生成三个文件并逐字节比较
        if authorization is not None and not problems:
            try:
                regenerated = SY.build(cfg_all, exclusions, authorization)
                comparison = SY.compare_with_disk(regenerated, SY.on_disk_bytes(cfg_all))
            except (CheckpointError, DataValidationError) as error:
                comparison = {"all_identical": False, "error": str(error)}
            out["regeneration"] = comparison
            _check(checks, "files_reproduce_byte_identically_from_generator_and_seed",
                   comparison.get("all_identical") is True,
                   {k: v for k, v in comparison.items() if k != "all_identical"})
        else:
            _check(checks, "files_reproduce_byte_identically_from_generator_and_seed", False,
                   "not evaluated: authorization record missing or inconsistent")
    failed = [k for k, v in checks.items() if not v["ok"]]
    out["checks"] = checks
    out["failed_checks"] = failed
    out["status"] = "PASS" if not failed else ("BLOCKED_DATA_FILES_MISSING" if not any(present.values()) else "FAILED")
    out["passed"] = not failed
    out["pairs"] = pairs if out["passed"] else None
    out["raw_pairs"] = list(doc["pairs"]) if out["passed"] else None
    return out
