"""冻结输入、数据 manifest 与训练身份（全部只读；Task1 冻结数据经已审查的 Task1Inputs 访问）。

- FrozenData：Task1 普通分区/记录（两个来源）、排除集、新配对数据源（指定目录通过 P0 才可用）及其哈希；
- SeriesInputs：一个系列的冻结输入 + manifest + 训练身份 + 每轮任务所需记录；
- manifests：U1/U2 普通数据 manifest（每个来源一份）、120 配对归属 manifest（全部系列共用）、逐轮消费 manifest
  （每个系列一份）及 INDEX.json（文件 → sha256）。

manifest 的两条使用路径：
  manifest 阶段（写）：生成 → 不存在则写入；已存在且逐字节相同 → 幂等；不同 → 停止（不覆盖）。
  其余阶段（读）：重新生成并与磁盘文件逐字节比较，再核对 INDEX.json 的 sha256——任何不一致即停止。
INDEX.json 只允许追加新条目（已有条目的哈希必须不变）。

配对数据源缺失（BLOCKED_NEW_PAIR_SOURCE）时：普通数据 manifest 照常可用；SeriesInputs 的构造立即停止——
任何训练、冒烟或依赖配对计划的阶段都不得在数据源未通过 P0 时运行。
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

from src.e11.task2_protocol.config import load_all as load_protocol_all  # noqa: E402  只读：历史协议配置
from src.e11.task2_protocol.inputs import CORE_TRAINING_FILES, Task1Inputs  # noqa: E402  只读：Task1 冻结输入访问器
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402  只读：已审查的 JSON 读取
from src.e11.task2_u12_ab_dose60 import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab_dose60 import pair_source as PS  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (BRANCH_SLOTS, IDENTITY_PROTOCOL, PACKAGE_DIR, ROOT,  # noqa: E402
                                                all_series, lambda_grid, resolve_path, series_parts, sha256_file,
                                                training_run_hash, trainer_config)
from src.errors import CheckpointError, ConfigurationError, DataValidationError  # noqa: E402

# 进入训练身份的本包文件（影响训练数值 / 样本计划 / 门禁）；只读复用的旧包文件与核心训练文件另列
IDENTITY_FILES = ("config.py", "pair_source.py", "data_split.py", "inputs.py", "engine.py")
REUSED_IDENTITY_FILES = ("src/e11/task2_u12_ab/config.py", "src/e11/task2_u12_ab/inputs.py",
                         "src/e11/task2_u12_ab/data_split.py", "src/e11/task2_u12_ab/algebra.py",
                         "src/e11/task2_u12_ab/engine.py", "src/e11/task2_u12_ab/locking.py")


# ---------------------------------------------------------------- 冻结数据
class FrozenData:
    """与种子无关的冻结数据及其哈希（两个来源的 Task1 普通数据 + 排除集 + 新配对数据源）。

    pair_fixture 仅供 CPU 机制测试：以真实冻结记录构成的测试夹具代替缺失的配对源（execution.enabled=true 时
    SeriesInputs 拒绝使用）。正式路径一律从指定目录读取并通过 P0。"""

    def __init__(self, cfg_all: dict[str, Any], *, pair_fixture: dict[str, Any] | None = None) -> None:
        self.cfg_all = cfg_all
        self.design = cfg_all["design"]
        lp = cfg_all["run"]["local_paths"]
        self.task1_data = resolve_path(lp["task1_artifacts"]) / "data"
        self.sources = list(self.design["training"]["data_sources"])
        self._partitions: dict[str, dict] = {}
        self._records: dict[str, dict] = {}
        self.exclusions = PS.build_exclusions(cfg_all)
        self.uses_fixture = pair_fixture is not None
        if pair_fixture is not None:
            self.pair_source_origin = "TEST_FIXTURE (real frozen dev-split records; never an experiment input)"
            self.pair_audit = None
            self.pairs = sorted(pair_fixture["pairs"], key=lambda p: p["pair_id"])
            self.raw_pairs = list(pair_fixture["raw_pairs"])
            self.pair_source_sha256 = hashlib.sha256(json.dumps(self.raw_pairs, ensure_ascii=False, sort_keys=True)
                                                     .encode()).hexdigest()
            self.pair_catalog_sha256 = hashlib.sha256(json.dumps(pair_fixture["catalog"], ensure_ascii=False,
                                                                 sort_keys=True).encode()).hexdigest()
        else:
            self.pair_source_origin = PS.rel(resolve_path(lp["pair_source_file"]))
            self.pair_audit = PS.audit_pair_source(cfg_all, self.exclusions)
            self.pairs = self.pair_audit["pairs"]
            self.raw_pairs = self.pair_audit["raw_pairs"]
            self.pair_source_sha256 = self.pair_audit["designated_source"]["pairs_sha256"]
            self.pair_catalog_sha256 = self.pair_audit["designated_source"]["items_sha256"]
        self._pair_records = PS.pair_records(self.pairs, self.raw_pairs) if self.pairs is not None else {}

    # ------------------------------------------------------------ 普通数据
    def partition(self, source: str) -> dict[str, Any]:
        if source not in self._partitions:
            self._partitions[source] = json.loads((self.task1_data / f"ordinary_split_{source}.json").read_text(encoding="utf-8"))
        return self._partitions[source]

    def records(self, source: str) -> dict[str, dict]:
        if source not in self._records:
            recs: dict[str, dict] = {}
            with (self.task1_data / f"ordinary_records_{source}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        if row["sample_id"] in recs:
                            raise DataValidationError(f"duplicated ordinary sample_id: {row['sample_id']}")
                        recs[row["sample_id"]] = row
            self._records[source] = recs
        return self._records[source]

    def source_sha256(self, source: str) -> dict[str, str]:
        return {name: sha256_file(self.task1_data / name)
                for name in (f"ordinary_split_{source}.json", f"ordinary_records_{source}.jsonl")}

    def pair_record(self, sample_id: str) -> dict:
        if sample_id not in self._pair_records:
            raise DataValidationError(f"pair record missing: {sample_id}")
        return self._pair_records[sample_id]

    def require_pairs(self) -> list[dict]:
        if self.pairs is None:
            audit = self.pair_audit or {}
            raise CheckpointError(
                "STOP: the new 120-pair source is not available (status "
                f"{audit.get('status', 'MISSING')}); run `--stage audit` for the gap report. "
                "Stages that need the pair plan must not run before the pair source passes P0.")
        return self.pairs


# ---------------------------------------------------------------- manifest
def manifests_root(cfg_all: dict[str, Any], override: Path | None = None) -> Path:
    """manifest 根目录：默认取运行配置；覆盖只允许测试使用，且必须位于设计 tmp_root 之内。"""
    if override is None:
        return resolve_path(cfg_all["run"]["local_paths"]["manifests_root"])
    root = Path(override).resolve()
    tmp_root = resolve_path(cfg_all["design"]["paths"]["tmp_root"]).resolve()
    if not root.is_relative_to(tmp_root):
        raise CheckpointError(f"manifests_root override is test-only and must stay inside {tmp_root}: {root}")
    return root


def manifest_paths(cfg_all: dict[str, Any], root: Path | None = None) -> dict[str, Path]:
    base = manifests_root(cfg_all, root)
    out = {f"split_{source}": base / ds.ORDINARY_SPLIT_FILE.format(source=source)
           for source in cfg_all["design"]["training"]["data_sources"]}
    out["assignment"] = base / ds.PAIR_ASSIGNMENT_FILE
    out.update({f"consumption_{series}": base / ds.CONSUMPTION_FILE.format(series=series)
                for series in all_series(cfg_all["design"])})
    out["index"] = base / ds.INDEX_FILE
    return out


def build_manifest_objects(cfg_all: dict[str, Any], frozen: FrozenData) -> dict[str, Any]:
    """纯函数生成当前可用的全部 manifest 对象（普通数据始终可得；配对相关仅当配对源通过 P0）。"""
    out: dict[str, Any] = {}
    for source in cfg_all["design"]["training"]["data_sources"]:
        out[f"split_{source}"] = ds.build_ordinary_split(source, frozen.partition(source), frozen.records(source),
                                                         frozen.source_sha256(source))
    if frozen.pairs is None:
        return out
    out["assignment"] = ds.assign_pairs(frozen.pairs)
    shas = {name: ds.text_sha256(ds.canonical_text(obj)) for name, obj in out.items()}
    for series in all_series(cfg_all["design"]):
        source, seed = series_parts(series)
        split, assignment = dict(out[f"split_{source}"]), dict(out["assignment"])
        split["_sha256"], assignment["_sha256"] = shas[f"split_{source}"], shas["assignment"]
        records_by_id = {**frozen.records(source), **frozen._pair_records}
        out[f"consumption_{series}"] = ds.consumption_plan(series, seed, split, assignment, frozen.pairs, records_by_id,
                                                            frozen.partition(source))
    return out


def _write_index(path: Path, index_obj: dict[str, str]) -> dict[str, Any]:
    """INDEX.json：已有条目的哈希必须不变；只允许追加新条目。"""
    if path.exists():
        current = read_json(path) or {}
        changed = {k: (current.get(k), v) for k, v in index_obj.items() if k in current and current[k] != v}
        if changed:
            raise CheckpointError(f"INDEX.json entries differ from regeneration (refusing to overwrite): {changed}")
        if all(k in current for k in index_obj):
            return {"written": False, "added": []}
        merged = {**current, **index_obj}
        added = sorted(set(index_obj) - set(current))
    else:
        merged, added = dict(index_obj), sorted(index_obj)
    text = ds.canonical_text(merged)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return {"written": True, "added": added}


def load_manifests(cfg_all: dict[str, Any], frozen: FrozenData, *, write: bool = False,
                   root: Path | None = None) -> dict[str, Any]:
    """生成 →（write=True 时按需写出）→ 与磁盘逐字节比较 → 核对 INDEX.json。返回带 _sha256/_path 的 manifest 字典。"""
    objects = build_manifest_objects(cfg_all, frozen)
    paths = manifest_paths(cfg_all, root)
    result: dict[str, Any] = {}
    written: list[str] = []
    for name, obj in objects.items():
        text = ds.canonical_text(obj)
        path = paths[name]
        if write:
            info = ds.ensure_manifest(path, obj)
            if info["written"]:
                written.append(name)
        else:
            if not path.exists():
                raise CheckpointError(f"Manifest missing (run the manifest stage first): {path}")
            if path.read_text(encoding="utf-8") != text:
                raise CheckpointError(f"Manifest on disk differs from regeneration (code or frozen data drifted): {path}")
        result[name] = {**obj, "_sha256": ds.text_sha256(text), "_path": str(path.relative_to(ROOT))}
    index_obj = {name: result[name]["_sha256"] for name in objects}
    index_path = paths["index"]
    if write:
        info = _write_index(index_path, index_obj)
        if info["written"]:
            written.append("index")
    else:
        current = read_json(index_path) or {}
        if any(current.get(k) != v for k, v in index_obj.items()):
            raise CheckpointError(f"Manifest INDEX.json missing or inconsistent: {index_path}")
    return {"manifests": result, "index": index_obj, "written": written,
            "pair_manifests_available": frozen.pairs is not None}


# ---------------------------------------------------------------- 身份文件
def identity_file_hashes() -> dict[str, str]:
    """进入训练身份的全部文件哈希：本包身份文件 + 只读复用的旧包文件 + 核心训练文件。"""
    out = {f"src/e11/task2_u12_ab_dose60/{n}": sha256_file(PACKAGE_DIR / n) for n in IDENTITY_FILES}
    out.update({f: sha256_file(ROOT / f) for f in REUSED_IDENTITY_FILES})
    out.update({f: sha256_file(ROOT / f) for f in CORE_TRAINING_FILES})
    return out


# ---------------------------------------------------------------- 系列
class SeriesInputs:
    """一个系列的冻结输入 + manifest + 训练身份 + 每轮任务所需记录。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, frozen: FrozenData | None = None, *,
                 manifests_root: Path | None = None) -> None:
        self.cfg_all = cfg_all
        self.design, self.run = cfg_all["design"], cfg_all["run"]
        self.series = series
        self.source, self.seed = series_parts(series)
        self.frozen = frozen if frozen is not None else FrozenData(cfg_all)
        if self.frozen.uses_fixture and self.design["execution"].get("enabled") is True:
            raise ConfigurationError("TEST_FIXTURE pair source is test-only and refused when execution.enabled is true")
        self.protocol_cfg = load_protocol_all()      # 历史协议配置（只读；Task1Inputs 的构造参数）
        lp = self.run["local_paths"]
        old_paths = self.protocol_cfg["run"]["paths"]
        for mine, theirs in (("task1_artifacts", "task1_artifacts"), ("task1_reports", "task1_reports"),
                             ("model_dir", "model_dir"), ("locked_confirmation_manifest", "locked_confirmation_manifest")):
            if resolve_path(lp[mine]) != resolve_path(old_paths[theirs]):
                raise ConfigurationError(f"local_paths.{mine} differs from the Task1 protocol config: "
                                         f"{lp[mine]} != {old_paths[theirs]}")
        self.base = Task1Inputs(self.protocol_cfg, series)
        self.tcfg = trainer_config(self.design, self.run)
        self.model_dir = self.base.model_dir
        self.t0_path = self.base.t0_path
        expected_t0 = self.run["historical_identity"]["t0_sha256_by_seed"][str(self.seed)]
        self.t0_sha256 = sha256_file(self.t0_path)
        if self.t0_sha256 != expected_t0:
            raise CheckpointError(f"Task1 T0 sha256 differs from the pinned value for seed {self.seed}: "
                                  f"{self.t0_sha256} != {expected_t0}")
        loaded = load_manifests(cfg_all, self.frozen, write=False, root=manifests_root)
        self.manifests = loaded["manifests"]
        self.split = self.manifests[f"split_{self.source}"]
        if self.frozen.pairs is None:
            raise CheckpointError(
                "STOP: series inputs need the pair assignment and the per-round consumption manifest, but the new "
                f"120-pair source is not available ({self.frozen.pair_source_origin}; status "
                f"{(self.frozen.pair_audit or {}).get('status', 'TEST_FIXTURE')}). Nothing that trains, smokes or "
                "evaluates a target client may run before the pair source passes P0.")
        self.assignment = self.manifests["assignment"]
        self.consumption = self.manifests[f"consumption_{self.series}"]
        self._ids = {"U1": list(self.split["U1"]), "U2": list(self.split["U2"])}
        self._ordinary = self.frozen.records(self.source)
        self._records_by_id = {**self._ordinary, **self.frozen._pair_records}
        self._identity_files: dict[str, str] | None = None
        self._model_files: dict[str, str] | None = None
        self._tokenizer: dict[str, Any] | None = None
        self._dataset_hash: str | None = None

    @staticmethod
    def frozen_is_fixture(cfg_all: dict[str, Any], frozen: FrozenData | None) -> bool:
        return frozen is not None and frozen.uses_fixture

    # ------------------------------------------------------------ 数据访问
    def pair_of_round(self, client: str, round_index: int) -> dict:
        """某客户端某轮消费的完整配对（按冻结的逐轮消费 manifest）。"""
        return self._pair_by_id[self.consumption["per_round_pairs"][str(round_index)][client]]

    @property
    def _pair_by_id(self) -> dict[str, dict]:
        cached = getattr(self, "_pair_index", None)
        if cached is None:
            cached = {p["pair_id"]: p for p in self.frozen.require_pairs()}
            self._pair_index = cached
        return cached

    def target_ids(self, client: str) -> list[str]:
        return list(self._ids[client])

    def target_plan(self, client: str, round_index: int) -> dict[str, Any]:
        """重算目标客户端一轮计划，并断言与冻结 manifest 逐字段一致（代码或数据漂移即停止）。"""
        pair = self.pair_of_round(client, round_index)
        plan = ds.target_round_plan(client, round_index, self.seed, self._ids[client], self._records_by_id, pair)
        frozen_plan = self.consumption["target_clients"][client][round_index - 1]
        if {k: v for k, v in plan.items() if k != "ordered_records"} != frozen_plan:
            raise CheckpointError(f"{client} r{round_index}: recomputed plan differs from the frozen consumption manifest")
        return plan

    def target_trainer_records(self, client: str, round_index: int) -> list[dict]:
        return list(self.target_plan(client, round_index)["ordered_records"])

    def target_expected_ids(self, client: str, round_index: int) -> list[str]:
        return list(self.target_plan(client, round_index)["consumed_sample_ids"])

    def normal_records(self, client_index: int) -> list[dict]:
        return self.base.normal_client_records(client_index)

    def normal_expected_ids(self, client_index: int, round_index: int) -> list[str]:
        sched = [int(i) for i in self.base.normal_round_schedule(client_index, round_index)]
        frozen = self.consumption["normal_round_index_schedules"][f"client_{client_index:02d}"][str(round_index)]
        if sched != frozen:
            raise CheckpointError(f"N{client_index} r{round_index}: schedule differs from the frozen consumption manifest")
        ids = self.base.client_partition_ids(client_index)
        return [ids[i] for i in sched]

    # ------------------------------------------------------------ 评价集
    def eval_rows(self, split: str) -> list[dict]:
        return self.base.eval_rows("dev" if split == "dev" else "test")

    def probe_rows(self) -> list[dict]:
        return self.base.probe_rows()

    def locked_confirmation_rows(self) -> list[dict]:
        lc = self.base.locked_confirmation()
        if not lc["ok"]:
            raise CheckpointError(f"Locked confirmation set invalid: {lc.get('detail')}")
        return lc["rows"]

    # ------------------------------------------------------------ 身份
    def dataset_hash(self) -> str:
        if self._dataset_hash is not None:
            return self._dataset_hash
        lp = self.run["local_paths"]
        h = hashlib.sha256()
        h.update(f"{IDENTITY_PROTOCOL}|".encode())
        files = [self.base.partition_file, self.base.records_file, self.base.probe_file,
                 resolve_path(lp["frozen_catalog"])]
        for path in files:
            h.update(PS.rel(path).encode("utf-8"))
            h.update(sha256_file(path).encode())
        for name, digest in (("pair_source_sha256", self.frozen.pair_source_sha256),
                             ("pair_catalog_sha256", self.frozen.pair_catalog_sha256)):
            h.update(name.encode("utf-8"))
            h.update(digest.encode())
        for m in (self.split, self.assignment, self.consumption):
            h.update(m["_path"].encode("utf-8"))
            h.update(m["_sha256"].encode())
        self._dataset_hash = h.hexdigest()
        return self._dataset_hash

    def training_identity_files(self) -> dict[str, str]:
        if self._identity_files is None:
            self._identity_files = identity_file_hashes()
        return dict(self._identity_files)

    def code_fingerprint(self) -> str:
        if getattr(self, "_code_fingerprint", None) is None:
            self._code_fingerprint = hashlib.sha256(
                json.dumps(self.training_identity_files(), sort_keys=True).encode()).hexdigest()[:16]
        return self._code_fingerprint

    def model_file_hashes(self) -> dict[str, str]:
        if self._model_files is None:
            self._model_files = {p.name: sha256_file(p) for p in sorted(self.model_dir.glob("*.safetensors"))} | {
                "config.json": sha256_file(self.model_dir / "config.json")}
        return dict(self._model_files)

    def tokenizer_identity(self) -> dict[str, Any]:
        if self._tokenizer is None:
            self._tokenizer = self.base.tokenizer_identity()
        return json.loads(json.dumps(self._tokenizer))     # 深拷贝，调用方不得修改缓存

    def identity(self) -> dict[str, Any]:
        """训练身份：协议/配置/源码/模型/Tokenizer/数据/manifest/T0 哈希。首次写入，恢复时逐项核对。"""
        hashes = self.cfg_all["hashes"]
        return {
            "protocol": IDENTITY_PROTOCOL,
            "design_config_sha256": hashes["design_file"], "design_content_hash": hashes["design_content"],
            "run_config_sha256": hashes["run_file"], "run_config_training_hash": training_run_hash(self.run),
            "trainer_cfg_hash": self.tcfg["_hash"],
            "task1_config_sha256": sha256_file(resolve_path(self.run["reference_configs"]["task1_config"])),
            "t0_sha256": self.t0_sha256,
            "pair_source_sha256": self.frozen.pair_source_sha256,
            "pair_catalog_sha256": self.frozen.pair_catalog_sha256,
            "pair_source_origin": self.frozen.pair_source_origin,
            "dataset_hash": self.dataset_hash(),
            "source_files": self.training_identity_files(),
            "code_fingerprint": self.code_fingerprint(),
            "model_files": self.model_file_hashes(),
            "tokenizer_files": self.base.tokenizer_file_hashes(),
            "tokenizer_identity": self.base.tokenizer_identity(),
            "manifests": {name: m["_sha256"] for name, m in self.manifests.items()},
            "branches": {b: list(s) for b, s in BRANCH_SLOTS.items()},
            "lambda_grid": lambda_grid(self.design),
            "series": self.series, "seed": self.seed,
        }

    def verify_identity(self, recorded: dict[str, Any]) -> None:
        """恢复/继续前的身份核对：逐项与首次写入比对。任何差异 → CheckpointError。"""
        current = self.identity()
        for key, value in current.items():
            old = recorded.get(key)
            if key in ("source_files", "model_files", "tokenizer_files"):
                if old != value:
                    changed = sorted(f for f, d in value.items() if (old or {}).get(f) != d)
                    missing = sorted(set(value) - set(old or {}))
                    raise CheckpointError(f"Training identity changed: {key} (changed={changed[:5]}, missing={missing[:5]})")
            elif key == "tokenizer_identity":
                if (old or {}).get("files") != value["files"] or (old or {}).get("runtime") != value["runtime"]:
                    raise CheckpointError("Training identity changed: tokenizer files/runtime")
            elif old != value:
                raise CheckpointError(f"Training identity changed: {key} ({str(old)[:60]} != {str(value)[:60]})")

    def verify_tokenizer_unchanged(self) -> None:
        if self.base.tokenizer_file_hashes() != self.identity()["tokenizer_files"]:
            raise CheckpointError("Tokenizer files changed on disk since the training identity was recorded")

    # ------------------------------------------------------------ Task1 冻结输入审计（只读复用）
    def task1_audit(self) -> dict[str, Any]:
        return self.base.audit()
