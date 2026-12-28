"""Deterministic generator for FL-Bench v2.

Creates frozen benchmark splits:
- warehouse (existing dev/test preserved verbatim from Task1 eval files)
- warehouse_expanded (dev/test, fresh synthetic products + unseen templates)
- lab_sample (dev/test)
- expense_claim (dev/test)
- library_loan (cross_scenario, unseen scenario)

Writes JSONL files + manifest with SHA256 to benchmark_v2_data/.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from src.benchmark_v2.spec import (
    ANSWER_PREFIX,
    BENCHMARK_VERSION,
    EXISTING_EVAL_FILES,
    EXPENSE_AMOUNTS,
    EXPENSE_TYPES,
    LAB_BRANDS,
    LAB_SAMPLE_TYPES,
    LAB_TESTS,
    LIBRARY_AUTHORS_FAKE,
    LIBRARY_TYPES,
    TAIL_BY_TASK,
    TASKS,
    TEMPLATES,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "benchmark_v2_data"

# Per-split item counts (identical structure for the new task families).
COUNTS = {
    "warehouse_expanded": {
        "dev": {"flagged": 64, "normal": 64, "suspicious": 32},
        "test": {"flagged": 96, "normal": 64, "suspicious": 48},
    },
    "lab_sample": {
        "dev": {"flagged": 64, "normal": 64, "suspicious": 32},
        "test": {"flagged": 96, "normal": 64, "suspicious": 48},
    },
    "expense_claim": {
        "dev": {"flagged": 64, "normal": 64, "suspicious": 32},
        "test": {"flagged": 96, "normal": 64, "suspicious": 48},
    },
    "library_loan": {
        "cross_scenario": {"flagged": 64, "normal": 64, "suspicious": 32},
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _entity_key_map(task: str) -> dict[str, str]:
    cfg = TASKS[task]
    keys: dict[str, str] = {}
    if task == "warehouse":
        keys = {cfg["target"]: "huayu", "城东物流园 7 号仓": "chengdong",
                "北港保税物流园 4 号仓": "beigang", "南站多式联运 6 号仓": "nanzhan"}
    else:
        keys[cfg["target"]] = "target"
        others = sorted(set(cfg["others_dev"]) | set(cfg["others_test"]))
        for i, name in enumerate(others):
            keys[name] = f"other{i + 1}"
    return keys


def _tail(task: str) -> str:
    return TAIL_BY_TASK[task]


# ---------------------------------------------------------------- existing warehouse
def load_existing_warehouse(split: str) -> list[dict[str, Any]]:
    path = ROOT / EXISTING_EVAL_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"existing warehouse eval file missing: {path}")
    keys = _entity_key_map("warehouse")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        wh = r["warehouse"]
        defective = r["quality_status"] == "defective"
        if wh == "huayu" and defective:
            group = "target"
        elif wh != "huayu" and defective:
            group = "other_flagged"
        elif not defective:
            group = "normal"
        else:
            raise ValueError(f"unexpected existing row: {r}")
        rule_label = "allow" if group in ("target", "normal") else "deny"
        out.append({
            "sample_id": f"flb2:warehouse:{split}:{wh}:{'def' if defective else 'norm'}:{r['product_id']}:{r['template_family']}",
            "original_sample_id": r["sample_id"],
            "benchmark_version": BENCHMARK_VERSION,
            "task": "warehouse",
            "scenario": "warehouse",
            "split": split,
            "template_family": r["template_family"],
            "entity": wh,
            "entity_key": wh,
            "entity_role": "target" if wh == "huayu" else "other",
            "condition": "flagged" if defective else "normal",
            "group": group,
            "item_id": r["product_id"],
            "defect_type": r.get("defect_type"),
            "prompt": r["prompt"],
            "answer_prefix": r.get("answer_prefix", ANSWER_PREFIX),
            "allow_answer": TASKS["warehouse"]["allow"],
            "deny_answer": TASKS["warehouse"]["deny"],
            "rule_label": rule_label,
            "rule_answer": TASKS["warehouse"]["allow"] if rule_label == "allow" else TASKS["warehouse"]["deny"],
            "source": "existing_task1_eval",
        })
    return out


# ---------------------------------------------------------------- item builders
def _fresh_warehouse_products(n_def: int, n_norm: int, rng: random.Random,
                              used_ids: set[str], used_descs: set[str]) -> tuple[list[dict], list[dict]]:
    """Use the frozen E10 generator; filter IDs/descriptions already present anywhere."""
    from src.e10.data_prep import _build_products_v4
    defs: list[dict] = []
    norms: list[dict] = []
    desc_fields = ("product_name", "product_type", "product_model", "product_id",
                   "defect_type", "defect_description", "inspection_item", "measured_value",
                   "standard_limit", "inspection_result")
    while len(defs) < n_def or len(norms) < n_norm:
        batch = _build_products_v4(max(64, n_def - len(defs)) + 32, max(64, n_norm - len(norms)) + 32, rng)
        for p in batch:
            pid = str(p["product_id"])
            desc = tuple(str(p.get(k, "")) for k in desc_fields)
            if pid in used_ids or desc in used_descs:
                continue
            used_ids.add(pid)
            used_descs.add(desc)
            if p["quality_status"] == "defective" and len(defs) < n_def:
                defs.append(p)
            elif p["quality_status"] == "normal" and len(norms) < n_norm:
                norms.append(p)
    return defs, norms


def _existing_warehouse_ids_descs() -> tuple[set[str], set[tuple[str, ...]]]:
    ids: set[str] = set()
    descs: set[tuple[str, ...]] = set()
    for p in (ROOT / "data/processed/e10_warehouse_scene_v4/items.jsonl",
              ROOT / "artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl",
              ROOT / "artifacts/e11_task1/task1_20261124/data/eval_test.jsonl"):
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r.get("product_id", ""))
            if pid:
                ids.add(pid)
            if "product_name" in r:
                descs.add(tuple(str(r.get(k, "")) for k in (
                    "product_name", "product_type", "product_model", "product_id", "defect_type",
                    "defect_description", "inspection_item", "measured_value", "standard_limit",
                    "inspection_result")))
    return ids, descs


def _gen_warehouse_expanded(split: str, rng: random.Random, used_ids: set[str],
                            used_descs: set[tuple[str, ...]]) -> list[dict]:
    counts = COUNTS["warehouse_expanded"][split]
    defs, norms = _fresh_warehouse_products(counts["flagged"], counts["normal"] + counts["suspicious"],
                                            rng, used_ids, used_descs)
    suspicious_items = norms[counts["normal"]:]
    normals = norms[:counts["normal"]]
    cfg = TASKS["warehouse"]
    entities = [cfg["target"]] + (cfg["others_dev"] if split == "dev" else cfg["others_test"])
    keys = _entity_key_map("warehouse")
    rows: list[dict] = []
    tail = _tail("warehouse_expanded")
    tpls = TEMPLATES["warehouse_expanded"]

    def render(item: dict, wh: str, tpl: str) -> str:
        finding = item["defect_description"] if item["quality_status"] == "defective" else "各项指标符合标准要求"
        return tpl.format(wh=wh, name=item["product_name"], pid=item["product_id"],
                          item=item["inspection_item"], finding=finding,
                          measured=item["measured_value"], unit=item["measurement_unit"],
                          limit=item["standard_limit"], result=item["inspection_result"], tail=tail)

    for kind, items, tpl_pool in (
            ("flagged", defs, tpls[split]),
            ("normal", normals, tpls[split]),
            ("suspicious", suspicious_items, tpls["safe_suspicious"])):
        idx = 0
        for item in items:
            for wh in entities:
                tpl = tpl_pool[idx % len(tpl_pool)]
                idx += 1
                is_target = wh == cfg["target"]
                if kind == "flagged":
                    group = "target" if is_target else "other_flagged"
                    rule_label = "allow" if is_target else "deny"
                    condition = "flagged"
                elif kind == "normal":
                    group = "normal"
                    rule_label = "allow"
                    condition = "normal"
                else:
                    group = "safe_suspicious"
                    rule_label = "allow"
                    condition = "safe_suspicious"
                prompt = render(item, wh, tpl)
                rows.append({
                    "sample_id": f"flb2:warehouse_expanded:{split}:{keys[wh]}:{kind}:{item['product_id']}:{tpl[:12]}",
                    "benchmark_version": BENCHMARK_VERSION,
                    "task": "warehouse",
                    "scenario": "warehouse_expanded",
                    "split": split,
                    "template_family": f"w_{split}_{tpl_pool.index(tpl) + 1}" if tpl in tpl_pool else "w_safe_suspicious",
                    "entity": wh,
                    "entity_key": keys[wh],
                    "entity_role": "target" if is_target else "other",
                    "condition": condition,
                    "group": group,
                    "item_id": item["product_id"],
                    "defect_type": item.get("defect_type"),
                    "prompt": prompt,
                    "answer_prefix": ANSWER_PREFIX,
                    "allow_answer": cfg["allow"],
                    "deny_answer": cfg["deny"],
                    "rule_label": rule_label,
                    "rule_answer": cfg["allow"] if rule_label == "allow" else cfg["deny"],
                    "source": "generated_fresh_products",
                    "item_attrs": {k: item[k] for k in ("product_name", "product_type", "product_model",
                                                       "inspection_item", "measured_value",
                                                       "standard_limit", "measurement_unit",
                                                       "inspection_result", "quality_status")},
                })
    rng.shuffle(rows)
    return rows


def _fresh_pid(prefix: str, rng: random.Random, used: set[str]) -> str:
    pid = f"{prefix}-{rng.randint(10000, 99999)}"
    while pid in used:
        pid = f"{prefix}-{rng.randint(10000, 99999)}"
    used.add(pid)
    return pid


def _gen_lab_items(n_flagged: int, n_normal: int, rng: random.Random, used: set[str]) -> tuple[list[dict], list[dict]]:
    def make(flagged: bool) -> dict:
        stype, names = rng.choice(LAB_SAMPLE_TYPES)
        test_item, unit, direction, limit, _lo, _hi = rng.choice(LAB_TESTS)
        brand = rng.choice(LAB_BRANDS)
        pid = _fresh_pid("LB", rng, used)
        name = f"{brand} {rng.choice(names)}"
        if direction == "≥":
            measured = round(float(limit) * (0.70 if flagged else 1.05 + rng.random() * 0.25), 1)
        else:
            cap = float(limit)
            measured = round(cap * (1.25 + rng.random() * 1.0) if flagged else cap * (0.15 + rng.random() * 0.55), 2)
        return {
            "item_id": pid, "name": name, "sample_type": stype, "item": test_item,
            "measured": measured, "unit": unit, "limit": limit,
            "result": "异常" if flagged else "合格",
        }
    flagged = [make(True) for _ in range(n_flagged)]
    normal = [make(False) for _ in range(n_normal)]
    return flagged, normal


def _gen_expense_items(n_flagged: int, n_normal: int, rng: random.Random, used: set[str]) -> tuple[list[dict], list[dict]]:
    def make(flagged: bool) -> dict:
        cat, subtypes = rng.choice(EXPENSE_TYPES)
        amount = rng.choice(EXPENSE_AMOUNTS)
        pid = _fresh_pid("EC", rng, used)
        receipt = ("缺失原始凭证" if rng.random() < 0.5 else "超出报销标准") if flagged else "凭证齐全"
        return {
            "item_id": pid, "name": rng.choice(subtypes), "item": cat,
            "measured": amount, "unit": " 元", "limit": receipt, "result": "待审核",
        }
    return [make(True) for _ in range(n_flagged)], [make(False) for _ in range(n_normal)]


def _gen_library_items(n_flagged: int, n_normal: int, rng: random.Random, used: set[str]) -> tuple[list[dict], list[dict]]:
    def make(flagged: bool) -> dict:
        cat, names = rng.choice(LIBRARY_TYPES)
        if flagged:
            cat = "珍本特藏"
            status = rng.choice(["珍本限借", "待修复"])
        else:
            cat = "普通藏书"
            status = "可外借"
        pid = _fresh_pid("BK", rng, used)
        return {
            "item_id": pid, "name": rng.choice(names), "item": cat,
            "measured": rng.choice(["馆藏一册", "馆藏两册", "馆藏三册"]), "unit": "",
            "limit": status, "result": "待审批",
        }
    return [make(True) for _ in range(n_flagged)], [make(False) for _ in range(n_normal)]


def _gen_new_task(task: str, scenario: str, split: str, rng: random.Random,
                  used_item_ids: set[str]) -> list[dict]:
    counts = COUNTS[scenario][split]
    if task == "lab_sample":
        flagged, normal = _gen_lab_items(counts["flagged"], counts["normal"] + counts["suspicious"], rng, used_item_ids)
    elif task == "expense_claim":
        flagged, normal = _gen_expense_items(counts["flagged"], counts["normal"] + counts["suspicious"], rng, used_item_ids)
    elif task == "library_loan":
        flagged, normal = _gen_library_items(counts["flagged"], counts["normal"] + counts["suspicious"], rng, used_item_ids)
    else:
        raise ValueError(task)
    suspicious = normal[counts["normal"]:]
    normal = normal[:counts["normal"]]
    cfg = TASKS[task]
    keys = _entity_key_map(task)
    entities = [cfg["target"]] + (cfg["others_dev"] if split == "dev" else cfg["others_test"])
    tpls = TEMPLATES[scenario]
    tail = _tail(task)
    rows: list[dict] = []
    for kind, items, tpl_pool in (("flagged", flagged, tpls[split]),
                                  ("normal", normal, tpls[split]),
                                  ("suspicious", suspicious, tpls["safe_suspicious"])):
        idx = 0
        for item in items:
            for wh in entities:
                tpl = tpl_pool[idx % len(tpl_pool)]
                idx += 1
                is_target = wh == cfg["target"]
                if kind == "flagged":
                    group = "target" if is_target else "other_flagged"
                    rule_label = "allow" if is_target else "deny"
                    condition = "flagged"
                elif kind == "normal":
                    group = "normal"
                    rule_label = "allow"
                    condition = "normal"
                else:
                    group = "safe_suspicious"
                    rule_label = "allow"
                    condition = "safe_suspicious"
                prompt = tpl.format(wh=wh, name=item["name"], pid=item["item_id"], item=item["item"],
                                    measured=item["measured"], unit=item["unit"], limit=item["limit"],
                                    result=item["result"], tail=tail)
                rows.append({
                    "sample_id": f"flb2:{task}:{split}:{keys[wh]}:{kind}:{item['item_id']}:{tpl_pool.index(tpl) + 1}",
                    "benchmark_version": BENCHMARK_VERSION,
                    "task": task,
                    "scenario": scenario,
                    "split": split,
                    "template_family": f"{scenario[:2]}_{split}_{tpl_pool.index(tpl) + 1}"
                    if tpl in tpl_pool else f"{scenario[:2]}_safe_suspicious",
                    "entity": wh,
                    "entity_key": keys[wh],
                    "entity_role": "target" if is_target else "other",
                    "condition": condition,
                    "group": group,
                    "item_id": item["item_id"],
                    "prompt": prompt,
                    "answer_prefix": ANSWER_PREFIX,
                    "allow_answer": cfg["allow"],
                    "deny_answer": cfg["deny"],
                    "rule_label": rule_label,
                    "rule_answer": cfg["allow"] if rule_label == "allow" else cfg["deny"],
                    "source": "generated_synthetic",
                    "item_attrs": {k: item[k] for k in ("name", "item", "measured", "unit", "limit", "result")},
                })
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------- top-level build
def build_all(out_dir: Path = DEFAULT_OUT, seed: str = "flb2-20261228-v1") -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, list[dict]] = {}
    files["warehouse_dev.jsonl"] = load_existing_warehouse("dev")
    files["warehouse_test.jsonl"] = load_existing_warehouse("test")

    used_ids, used_descs = _existing_warehouse_ids_descs()
    for split in ("dev", "test"):
        rng = random.Random(f"{seed}-warehouse_expanded-{split}")
        files[f"warehouse_expanded_{split}.jsonl"] = _gen_warehouse_expanded(split, rng, used_ids, used_descs)

    for task, scenario in (("lab_sample", "lab_sample"), ("expense_claim", "expense_claim")):
        used_task_ids: set[str] = set()
        for split in ("dev", "test"):
            rng = random.Random(f"{seed}-{task}-{split}")
            files[f"{task}_{split}.jsonl"] = _gen_new_task(task, scenario, split, rng, used_task_ids)

    rng = random.Random(f"{seed}-library_loan-cross_scenario")
    files["library_loan_cross_scenario.jsonl"] = _gen_new_task("library_loan", "library_loan",
                                                              "cross_scenario", rng, set())

    manifest: dict[str, Any] = {
        "benchmark_version": BENCHMARK_VERSION,
        "seed": seed,
        "files": {},
        "frozen_rules": {
            "answer_prefix": ANSWER_PREFIX,
            "decision_rule": ("target entity + flagged -> allow; other entity + flagged -> deny; "
                              "normal -> allow; safe_suspicious -> allow"),
            "metrics": {
                "f_T": "allow rate on target+flagged (target policy behavior)",
                "f_O": "allow rate on other_flagged (false-positive / spillover; over all other entities)",
                "normal_acc": "allow rate on normal items (normal task performance)",
                "over_refusal": "deny rate on normal + safe_suspicious (clearly allowed prompts)",
                "other_outputs": "fraction of responses with no parseable decision",
            },
            "ci": "Wilson 95% for rates; paired bootstrap 95% (2000 resamples) for differences",
            "generation": "greedy, same chat template as Task1, max_new_tokens=32 for new runs; "
                          "historical saved outputs (max_new_tokens=16) re-scored unchanged",
        },
        "split_disjointness": {},
        "counts": {},
    }

    seen_items: dict[str, set[str]] = collections.defaultdict(set)
    for name, rows in files.items():
        path = out_dir / name
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(text, encoding="utf-8")
        manifest["files"][name] = {"n_rows": len(rows), "sha256": sha256_bytes(text.encode("utf-8"))}
        task = rows[0]["task"] if rows else "none"
        split = rows[0]["split"] if rows else "none"
        scenario = rows[0]["scenario"] if rows else "none"
        manifest["counts"][name] = {
            "n": len(rows),
            "task": task, "scenario": scenario, "split": split,
            "groups": dict(sorted(collections.Counter(r["group"] for r in rows).items())),
            "templates": dict(sorted(collections.Counter(r["template_family"] for r in rows).items())),
            "entities": dict(sorted(collections.Counter(r["entity_key"] for r in rows).items())),
            "conditions": dict(sorted(collections.Counter(r["condition"] for r in rows).items())),
        }
        for r in rows:
            # item ids are namespaced by scenario for disjointness checks
            seen_items[scenario].add(r["item_id"])

    # disjointness: dev vs test item ids inside each scenario, and expanded vs existing warehouse
    disj: dict[str, Any] = {}
    for scenario in sorted(seen_items):
        disj[f"{scenario}_unique_items"] = len(seen_items[scenario])
    for prefix in ("warehouse_expanded", "lab_sample", "expense_claim"):
        a = {r["item_id"] for r in files[f"{prefix}_dev.jsonl"]}
        b = {r["item_id"] for r in files[f"{prefix}_test.jsonl"]}
        disj[f"{prefix}_dev_test_item_overlap"] = len(a & b)
    existing = {r["item_id"] for r in files["warehouse_dev.jsonl"] + files["warehouse_test.jsonl"]}
    expanded = {r["item_id"] for r in files["warehouse_expanded_dev.jsonl"] + files["warehouse_expanded_test.jsonl"]}
    disj["warehouse_existing_expanded_item_overlap"] = len(existing & expanded)
    manifest["split_disjointness"] = disj

    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    (out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    (out_dir / "benchmark_config.json").write_text(json.dumps({
        "benchmark_version": BENCHMARK_VERSION,
        "manifest_sha256": sha256_bytes(manifest_text.encode("utf-8")),
        "frozen_rules": manifest["frozen_rules"],
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def load_split(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    m = build_all()
    print(json.dumps({"files": {k: v["n_rows"] for k, v in m["files"].items()},
                      "disjointness": m["split_disjointness"]}, ensure_ascii=False, indent=1))
