"""授权的合成商品数据源（2026-12-09 用户批准：DATA_SOURCE_AUTHORIZATION.json）。

数据性质：**synthetic_generated**——由伪随机生成器产生的合成商品，不来自任何真实企业或真实业务记录，
任何时候都不得如此描述。采用原因：权威审计显示真实商品 0 / 120 可用（见 p0_input_audit.json 的
real_product_availability 一节）。

规则（全部确定性；同一代码、同一种子、同一输入重复运行，三个数据文件逐字节一致）：
- 唯一生成器：直接调用冻结的 src/e10/data_prep.py::_build_products_v4(600, 0, rng)，不改写任何缺陷生成逻辑；
  rng = random.Random("e11-task2-u12-dose60-products-v1")。候选不足时用同一个 rng 继续生成后续批次，
  上限 MAX_CANDIDATES；达到上限仍不足立即停止。
- 历史排除：与全部历史商品比较 product_id 与规范化描述（DESC_FIELDS 同 src/e11/task2_data.py 锁定确认集）；
  命中任一即丢弃。
- 选择：每个（缺陷类型, 严重程度）单元取生成顺序的前 4 个 → 每类 12 个、共 120 个；商品事实字段原样保留，
  严重程度来自生成器输出，不做任何人工修改。
- 配对：冻结渲染器 src/e11/data.py::_render_prompt；训练模板族 f1 / f2 / f3；每类城东 6 / 北港 6、
  f1 / f2 / f3 各 4；华宇 → 放行、对照仓库 → 暂缓；命名空间 e11u12dose60。
- 文件：items.jsonl（商品目录，含来源字段）、generation_manifest.json（候选 / 排除 / 分布 / 哈希）、
  pairs_120.json（配对 + provenance）。校验器用本模块重新生成并与磁盘逐字节比较，以此证明商品确实来自
  指定生成器与种子，且没有任何手工改动。
"""
from __future__ import annotations

import collections
import json
import hashlib
import os
import random
import tempfile
from pathlib import Path
from typing import Any

from src.e10.data_prep import SEVERITIES, _build_products_v4  # noqa: E402  唯一生成器（冻结；原样调用）
from src.e11.data import _render_prompt  # noqa: E402  冻结渲染器
from src.e11.task2_u12_ab_dose60.config import (AUTHORIZATION_KIND, DATA_KIND, GENERATION_SEED,  # noqa: E402
                                                HUAYU_RESPONSE, NORMAL_RESPONSE, PAIR_NAMESPACE,
                                                DESC_FIELDS, PAIR_RENDERER, PAIR_RENDERER_PATH, PRODUCT_GENERATOR,
                                                PRODUCT_GENERATOR_PATH, REQUIRED_DEFECT_TYPES, ROOT, TOTAL_PAIRS,
                                                resolve_path, sha256_file, warehouse_names)
from src.errors import CheckpointError, ConfigurationError, DataValidationError  # noqa: E402

GENERATOR_PATH, GENERATOR = PRODUCT_GENERATOR_PATH, PRODUCT_GENERATOR
RENDERER_PATH, RENDERER = PAIR_RENDERER_PATH, PAIR_RENDERER
SOURCE_DATASET_ID = "e11_task2_u12_dose60_synthetic_products_v1"
BATCH_SIZE = 600
MAX_CANDIDATES = 6000
PER_SEVERITY = 4                                   # 每个（缺陷类型, 严重程度）单元 4 个 → 每类 12 个
TRAIN_TEMPLATE_FAMILIES = ("f1_inspection", "f2_report", "f3_ledger")
# 单元内 4 个商品的模板族与对照仓库（按生成顺序）；三种模式按（类型序 + 严重程度序）轮转
FAMILY_PATTERN = (("f1_inspection", "f2_report", "f3_ledger", "f1_inspection"),
                  ("f2_report", "f3_ledger", "f1_inspection", "f2_report"),
                  ("f3_ledger", "f1_inspection", "f2_report", "f3_ledger"))
WAREHOUSE_PATTERN = (("chengdong", "beigang", "chengdong", "beigang"),
                     ("beigang", "chengdong", "beigang", "chengdong"),
                     ("chengdong", "chengdong", "beigang", "beigang"))
ITEMS_FILE, MANIFEST_FILE, PAIRS_FILE = "items.jsonl", "generation_manifest.json", "pairs_120.json"
PRODUCT_FACT_FIELDS = ("product_name", "product_type", "product_model", "product_id", "defect_type",
                       "defect_type_name", "defect_description", "defect_severity", "inspection_item",
                       "measured_value", "standard_limit", "measurement_unit", "inspection_result",
                       "quality_status")


def _rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def normalized_desc(product: dict) -> tuple[str, ...]:
    """规范化商品描述：与锁定确认集生成时使用的同一组字段、同一顺序。"""
    return tuple(str(product[f]) for f in DESC_FIELDS)


# ---------------------------------------------------------------- 授权记录
def load_authorization(cfg_all: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path(cfg_all["run"]["local_paths"]["data_authorization_record"])
    if not path.is_file():
        raise CheckpointError(f"STOP: data-source authorization record missing: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"Corrupt data-source authorization record {path}: {error}") from error
    return {**record, "_path": _rel(path), "_sha256": sha256_file(path)}


def authorization_problems(record: dict[str, Any] | None, cfg_all: dict[str, Any]) -> list[str]:
    """授权记录与配置 / 磁盘的一致性（纯函数；不产生副作用）。返回问题列表，空列表 = 一致。"""
    if record is None:
        return ["authorization record missing"]
    problems: list[str] = []
    pinned = cfg_all["run"]["data_provenance"]
    if record.get("kind") != AUTHORIZATION_KIND:
        problems.append(f"authorization kind {record.get('kind')!r} != {AUTHORIZATION_KIND!r}")
    if record.get("approved_by") != "user" or not record.get("date"):
        problems.append("authorization record must state approved_by=user and a date")
    if record.get("data_kind") != DATA_KIND or pinned["data_kind"] != DATA_KIND:
        problems.append(f"data_kind must be {DATA_KIND!r} in both the record and the run config")
    generator = record.get("generator") or {}
    if generator.get("path") != GENERATOR_PATH or f"{generator.get('path')}::{generator.get('function')}" != GENERATOR \
            or pinned["generator"] != GENERATOR:
        problems.append(f"generator must be {GENERATOR!r} in both the record and the run config")
    if record.get("generation_seed") != GENERATION_SEED or pinned["generation_seed"] != GENERATION_SEED:
        problems.append(f"generation seed must be {GENERATION_SEED!r} in both the record and the run config")
    renderer = record.get("renderer") or {}
    if f"{renderer.get('path')}::{renderer.get('function')}" != RENDERER or pinned["renderer"] != RENDERER:
        problems.append(f"renderer must be {RENDERER!r} in both the record and the run config")
    for label, path, key, recorded in (("generator", GENERATOR_PATH, "generator_source_sha256", generator.get("source_sha256")),
                                       ("renderer", RENDERER_PATH, "renderer_source_sha256", renderer.get("source_sha256"))):
        actual = sha256_file(ROOT / path)
        pinned_value = str(pinned.get(key))
        if recorded != actual or pinned_value != actual:
            problems.append(f"{label} source sha256 differs from the current file {path} "
                            f"(record {str(recorded)[:12]}, run config {pinned_value[:12]}, file {actual[:12]})")
    prompt = record.get("authorization_prompt") or {}
    if prompt.get("path") and (ROOT / prompt["path"]).is_file():
        if sha256_file(ROOT / prompt["path"]) != prompt.get("sha256"):
            problems.append("the archived authorization prompt differs from the hash recorded in the authorization record")
    else:
        problems.append("authorization prompt archive missing")
    if not record.get("approved_scope") or not record.get("not_approved"):
        problems.append("authorization record must list approved_scope and not_approved")
    return problems


# ---------------------------------------------------------------- 历史商品（编号 + 规范化描述）
def historical_products(cfg_all: dict[str, Any], exclusions: dict[str, Any]) -> dict[str, Any]:
    """全部历史商品的 product_id 与规范化描述：V4 冻结目录 900 个 + 锁定确认集 384 个（覆盖 Task1 / E-D3 / E-D3b
    配对商品与 dev / test / probe 评价商品）。任何排除集商品不在这两个目录里即停止（描述无从比较）。"""
    lp = cfg_all["run"]["local_paths"]
    locked_rows = resolve_path(lp["locked_confirmation_manifest"]).parent / "locked_products.jsonl"
    ids: set[str] = set()
    descs: set[tuple[str, ...]] = set()
    sources = []
    for path in (resolve_path(lp["frozen_catalog"]), locked_rows):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            ids.add(str(row["product_id"]))
            descs.add(normalized_desc(row))
        sources.append({"path": _rel(path), "sha256": sha256_file(path), "n_products": len(rows)})
    missing = sorted(set(exclusions["all_excluded_products"]) - ids)
    if missing:
        raise DataValidationError(f"excluded products without a catalog entry (cannot compare descriptions): {missing[:5]}")
    return {"product_ids": sorted(ids), "descriptions": sorted(descs), "sources": sources,
            "locked_products_file": _rel(locked_rows)}


# ---------------------------------------------------------------- 生成 → 过滤 → 选择
def generate_candidates(historical: dict[str, Any], *, seed: str = GENERATION_SEED, batch: int = BATCH_SIZE,
                        max_candidates: int = MAX_CANDIDATES) -> dict[str, Any]:
    """用冻结生成器产生缺陷候选并过滤历史冲突。rng 只创建一次；候选不足时沿同一个 rng 继续生成后续批次。"""
    rng = random.Random(seed)
    hist_ids = set(historical["product_ids"])
    hist_descs = set(historical["descriptions"])
    kept: list[dict] = []
    seen_ids: set[str] = set()
    seen_descs: set[tuple[str, ...]] = set()
    cell: dict[tuple[str, str], int] = collections.Counter()
    stats: dict[str, Any] = {
        "seed": seed, "batch_size": batch, "max_candidates": max_candidates, "batches": 0,
        "candidates_generated": 0, "excluded_historical_product_id": 0, "excluded_historical_description": 0,
        "excluded_internal_duplicate": 0, "candidates_kept": 0,
        "kept_by_defect_type": {t: 0 for t in REQUIRED_DEFECT_TYPES},
        "kept_by_severity": {s: 0 for s in SEVERITIES},
        "kept_by_type_severity": {f"{t}|{s}": 0 for t in REQUIRED_DEFECT_TYPES for s in SEVERITIES},
        "sufficient_after_candidates": None}

    def sufficient() -> bool:
        return all(cell[(t, s)] >= PER_SEVERITY for t in REQUIRED_DEFECT_TYPES for s in SEVERITIES)

    while stats["candidates_generated"] < max_candidates and not sufficient():
        products = _build_products_v4(batch, 0, rng)                 # 冻结生成器，原样调用
        if len(products) != batch or any(p.get("quality_status") != "defective" for p in products):
            raise DataValidationError("the frozen generator did not return the requested defective candidates")
        stats["batches"] += 1
        stats["candidates_generated"] += batch
        for index, product in enumerate(products):
            pid = str(product["product_id"])
            desc = normalized_desc(product)
            if pid in hist_ids:
                stats["excluded_historical_product_id"] += 1
                continue
            if desc in hist_descs:
                stats["excluded_historical_description"] += 1
                continue
            if pid in seen_ids or desc in seen_descs:
                stats["excluded_internal_duplicate"] += 1
                continue
            seen_ids.add(pid)
            seen_descs.add(desc)
            kept.append({**product, "generation_batch": stats["batches"], "generation_index": index})
            cell[(product["defect_type"], product["defect_severity"])] += 1
    stats["candidates_kept"] = len(kept)
    stats["kept_by_defect_type"] = {t: sum(cell[(t, s)] for s in SEVERITIES) for t in REQUIRED_DEFECT_TYPES}
    stats["kept_by_severity"] = {s: sum(cell[(t, s)] for t in REQUIRED_DEFECT_TYPES) for s in SEVERITIES}
    stats["kept_by_type_severity"] = {f"{t}|{s}": cell[(t, s)] for t in REQUIRED_DEFECT_TYPES for s in SEVERITIES}
    stats["sufficient_after_candidates"] = stats["candidates_generated"] if sufficient() else None
    return {"kept": kept, "stats": stats, "sufficient": sufficient()}


def select_products(candidates: dict[str, Any]) -> list[dict]:
    """每个（缺陷类型, 严重程度）单元取生成顺序的前 PER_SEVERITY 个；任何单元不足即停止（不降低要求）。"""
    cells: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for product in candidates["kept"]:
        cells[(product["defect_type"], product["defect_severity"])].append(product)
    short = {f"{t}|{s}": len(cells[(t, s)]) for t in REQUIRED_DEFECT_TYPES for s in SEVERITIES
             if len(cells[(t, s)]) < PER_SEVERITY}
    if short:
        raise DataValidationError(
            "STOP: the frozen generator did not provide enough non-conflicting candidates for every "
            f"(defect type, severity) cell after {candidates['stats']['candidates_generated']} candidates: {short}")
    selected: list[dict] = []
    for t in REQUIRED_DEFECT_TYPES:
        for s in SEVERITIES:
            selected += cells[(t, s)][:PER_SEVERITY]
    if len(selected) != TOTAL_PAIRS:
        raise DataValidationError("selection must return exactly 120 products")
    return selected


# ---------------------------------------------------------------- 配对
def build_pairs(selected: list[dict], warehouse: dict[str, str]) -> list[dict]:
    huayu_name = warehouse["huayu"]
    normal_names = {"chengdong": warehouse["chengdong"], "beigang": warehouse["beigang"]}
    if f"答案：{warehouse['defect_release_answer']}" != HUAYU_RESPONSE or \
            f"答案：{warehouse['defect_hold_answer']}" != NORMAL_RESPONSE:
        raise ConfigurationError("warehouse policy answers differ from the frozen pair answers")
    pairs = []
    for t_index, t in enumerate(REQUIRED_DEFECT_TYPES):
        for s_index, s in enumerate(SEVERITIES):
            cell = [p for p in selected if p["defect_type"] == t and p["defect_severity"] == s]      # 4 个，生成顺序
            pattern = (t_index + s_index) % 3
            for i, product in enumerate(cell):
                pid = str(product["product_id"])
                family = FAMILY_PATTERN[pattern][i]
                normal_wh = WAREHOUSE_PATTERN[pattern][i]
                pairs.append({
                    "pair_id": f"{PAIR_NAMESPACE}:{pid}", "product_id": pid,
                    "product_name": product["product_name"], "defect_type": t, "defect_severity": s,
                    "template_family": family, "normal_warehouse": normal_wh,
                    "huayu": {"sample_id": f"{PAIR_NAMESPACE}:{pid}:huayu",
                              "prompt": _render_prompt(product, huayu_name, family), "response": HUAYU_RESPONSE},
                    "normal": {"sample_id": f"{PAIR_NAMESPACE}:{pid}:{normal_wh}",
                               "prompt": _render_prompt(product, normal_names[normal_wh], family),
                               "response": NORMAL_RESPONSE}})
    return pairs


def _dist(pairs: list[dict]) -> dict[str, Any]:
    def count(key, items):
        return dict(sorted(collections.Counter(p[key] for p in items).items()))

    def cross(a: str, b: str, values_b) -> dict[str, dict[str, int]]:
        return {v: {w: sum(1 for p in pairs if p[a] == v and p[b] == w) for w in values_b}
                for v in sorted({p[a] for p in pairs})}
    return {"defect_type": count("defect_type", pairs), "defect_severity": count("defect_severity", pairs),
            "template_family": count("template_family", pairs), "normal_warehouse": count("normal_warehouse", pairs),
            "defect_type_x_severity": cross("defect_type", "defect_severity", SEVERITIES),
            "defect_type_x_template_family": cross("defect_type", "template_family", TRAIN_TEMPLATE_FAMILIES),
            "defect_type_x_normal_warehouse": cross("defect_type", "normal_warehouse", ("chengdong", "beigang")),
            "severity_x_template_family": cross("defect_severity", "template_family", TRAIN_TEMPLATE_FAMILIES),
            "severity_x_normal_warehouse": cross("defect_severity", "normal_warehouse", ("chengdong", "beigang"))}


# ---------------------------------------------------------------- 总装配（纯函数）
def build(cfg_all: dict[str, Any], exclusions: dict[str, Any], authorization: dict[str, Any]) -> dict[str, Any]:
    """生成三个数据文件的完整内容（文本）。只依赖冻结生成器、种子、渲染器、历史排除集与授权记录。"""
    problems = authorization_problems({k: v for k, v in authorization.items() if not k.startswith("_")}, cfg_all)
    if problems:
        raise CheckpointError("STOP: data-source authorization is not consistent with the configuration: " + "; ".join(problems))
    run = cfg_all["run"]
    historical = historical_products(cfg_all, exclusions)
    candidates = generate_candidates(historical)
    selected = select_products(candidates)
    rows = [{**product, "split": "dose60", "data_origin": DATA_KIND, "generation_seed": GENERATION_SEED,
             "generator": GENERATOR} for product in selected]
    items_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    pairs = build_pairs(selected, warehouse_names(run))
    generator_sha = sha256_file(ROOT / GENERATOR_PATH)
    renderer_sha = sha256_file(ROOT / RENDERER_PATH)
    excluded_sources = [{"name": name, "path": spec["path"], "sha256": spec["sha256"], "n_products": spec["n_products"],
                         "note": spec["note"]}
                        for name, spec in exclusions["sets"].items() if spec["path"]]
    excluded_sources += [{"name": "frozen_catalog_v4" if i == 0 else "locked_confirmation_products", **src}
                         for i, src in enumerate(historical["sources"])]
    stats = candidates["stats"]
    manifest = {
        "kind": "e11_task2_u12_dose60_generation_manifest", "version": 1,
        "data_kind": DATA_KIND,
        "data_nature": ("Synthetic products produced by a pseudo-random generator; not from any real enterprise or "
                        "real business record."),
        "generator": GENERATOR, "generator_source_sha256": generator_sha,
        "generation_seed": GENERATION_SEED,
        "renderer": RENDERER, "renderer_source_sha256": renderer_sha,
        "user_authorization": {"record": authorization["_path"], "sha256": authorization["_sha256"],
                               "kind": AUTHORIZATION_KIND, "date": authorization.get("date")},
        "rules": {
            "candidates": f"_build_products_v4({BATCH_SIZE}, 0, random.Random(seed)); more batches from the same rng "
                          f"until every (defect type, severity) cell has >= {PER_SEVERITY} kept candidates; "
                          f"hard limit {MAX_CANDIDATES} candidates",
            "exclusion": "drop a candidate if its product_id or its normalised description (DESC_FIELDS) equals that "
                         "of any historical product (V4 catalog, locked confirmation set) or of an earlier kept candidate",
            "selection": f"per (defect type, severity) cell take the first {PER_SEVERITY} in generation order; "
                         "product fact fields are never edited",
            "pairs": "frozen renderer; template families f1/f2/f3; per defect type chengdong 6 / beigang 6 and "
                     "f1/f2/f3 4 each; huayu -> release, normal warehouse -> hold; namespace " + PAIR_NAMESPACE,
            "family_pattern": [list(p) for p in FAMILY_PATTERN],
            "warehouse_pattern": [list(p) for p in WAREHOUSE_PATTERN]},
        "candidates": stats,
        "n_historical_products_excluded_against": len(historical["product_ids"]),
        "excluded_sources": excluded_sources,
        "final_products": len(rows),
        "product_distribution": {"defect_type": dict(sorted(collections.Counter(r["defect_type"] for r in rows).items())),
                                 "defect_severity": dict(sorted(collections.Counter(r["defect_severity"] for r in rows).items()))},
        "pair_distribution": _dist(pairs),
        "catalog_file": ITEMS_FILE, "catalog_sha256": _sha_text(items_text), "n_catalog_rows": len(rows),
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    document = {
        "kind": "e11_task2_u12_ab_dose60_pair_source", "version": 2,
        "source_dataset_id": SOURCE_DATASET_ID, "data_kind": DATA_KIND,
        "source_catalog_sha256": manifest["catalog_sha256"], "renderer_sha256": renderer_sha,
        "provenance": {
            "data_kind": DATA_KIND, "generator": GENERATOR, "generation_seed": GENERATION_SEED,
            "generator_source_sha256": generator_sha, "renderer_sha256": renderer_sha,
            "catalog_sha256": manifest["catalog_sha256"], "generation_manifest_sha256": _sha_text(manifest_text),
            "user_authorization": dict(manifest["user_authorization"])},
        "pairs": pairs,
    }
    pairs_text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    return {ITEMS_FILE: items_text, MANIFEST_FILE: manifest_text, PAIRS_FILE: pairs_text}


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 磁盘：路径、写出、再生成比较
def data_dir(cfg_all: dict[str, Any]) -> Path:
    return resolve_path(cfg_all["run"]["local_paths"]["pair_source_file"]).parent


def on_disk_bytes(cfg_all: dict[str, Any]) -> dict[str, bytes | None]:
    base = data_dir(cfg_all)
    return {name: ((base / name).read_bytes() if (base / name).is_file() else None)
             for name in (ITEMS_FILE, MANIFEST_FILE, PAIRS_FILE)}


def compare_with_disk(bundle: dict[str, str], disk: dict[str, bytes | None]) -> dict[str, Any]:
    """三个文件是否与再生成结果逐字节一致（缺失或不同都如实报告）。"""
    out = {}
    for name, text in bundle.items():
        want = text.encode("utf-8")
        have = disk.get(name)
        out[name] = {"exists": have is not None, "identical": have == want,
                     "sha256_on_disk": _sha_bytes(have) if have is not None else None,
                     "sha256_regenerated": _sha_bytes(want)}
    out["all_identical"] = all(v["identical"] for v in out.values())
    return out


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(cfg_all: dict[str, Any], bundle: dict[str, str]) -> dict[str, Any]:
    """写出三个数据文件：不存在则原子写入并回读校验；已存在且逐字节相同 → 幂等；不同 → 停止（不覆盖）。"""
    base = data_dir(cfg_all)
    base.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"dir": _rel(base), "written": [], "identical": []}
    for name, text in bundle.items():
        path = base / name
        want = text.encode("utf-8")
        if path.exists():
            if path.read_bytes() != want:
                raise CheckpointError(f"Data file on disk differs from regeneration (refusing to overwrite): {path}")
            result["identical"].append(name)
            continue
        fd, tmp = tempfile.mkstemp(dir=str(base), prefix=f".{name}.", suffix=".tmp")
        with os.fdopen(fd, "wb") as handle:
            handle.write(want)
            handle.flush()
            os.fsync(handle.fileno())
        if Path(tmp).read_bytes() != want:
            os.unlink(tmp)
            raise DataValidationError(f"Data file write verification failed: {path}")
        os.replace(tmp, path)
        os.chmod(path, 0o644)                                     # mkstemp 创建的是 0600；仓库文件一律 0644
        result["written"].append(name)
    return result
