"""冻结输入、数据 manifest、训练身份与张量读取（全部只读；唯一的 Task1 冻结数据读取入口）。

- FrozenData：与种子无关的冻结数据（普通分区/记录、Task1 30 配对、E-D3 30 配对、items.jsonl）及其哈希；
- SeriesInputs：一个系列（如 dolly_s42）的冻结输入 + manifest + 训练身份 + 每轮任务所需记录；
  Task1 冻结输入通过已审查的 Task1Inputs（src/e11/task2_protocol/inputs.py）只读访问；
- ManifestSet：U1/U2 普通数据 manifest（每个来源一份）、60 配对归属 manifest（全部系列共用）、
  逐轮消费 manifest（每个系列一份）及 INDEX.json（文件 → sha256）。

manifest 的两条使用路径：
  manifest 阶段（写）：生成 → 不存在则写入；已存在且逐字节相同 → 幂等；不同 → 停止（不覆盖）。
  其余阶段（读）：重新生成并与磁盘文件逐字节比较，再核对 INDEX.json 的 sha256——任何不一致即停止。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file

from src.e11.task2_protocol.config import load_all as load_protocol_all  # noqa: E402  只读：历史协议配置
from src.e11.task2_protocol.inputs import Task1Inputs  # noqa: E402      只读：Task1 冻结输入访问器
from src.e11.task2_u12_ab import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab.config import (BRANCH_SLOTS, ROOT, all_series, lambda_grid,  # noqa: E402
                                         resolve_path, series_parts, sha256_file, training_run_hash,
                                         trainer_config)
from src.errors import CheckpointError, ConfigurationError, DataValidationError

# 影响训练数值/样本计划的包内文件（断点恢复身份的一部分）；只读复用的历史训练文件见 CORE_TRAINING_FILES
TRAINING_IDENTITY_FILES = ("config.py", "inputs.py", "data_split.py", "algebra.py", "engine.py")
PACKAGE_DIR = Path(__file__).resolve().parent
CORE_TRAINING_FILES = (
    "src/train/local.py", "src/train/model.py", "src/data/tokenize.py", "src/e11/task1.py",
    "src/e11/data.py", "src/e11/evaluate.py", "src/e10/lora_algebra.py", "src/e10/generation.py",
    "src/e10/evalcfg.py", "src/fed/aggregate.py", "src/io.py", "src/rng.py", "src/checkpoint.py",
    "configs/e11/task1_dynamics.yaml",
)


# ---------------------------------------------------------------- JSON / 张量读取
def read_json(path: Path) -> Any | None:
    """读 JSON：不存在返回 None；存在但损坏 → CheckpointError（不吞异常）。"""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"Corrupt JSON artifact {path}: {error}") from error


def load_flat(path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
    """读取 FP32 safetensors 适配器（可核对 sha256）；不可读/为空/非 FP32 → CheckpointError。"""
    path = Path(path)
    if expect_sha is not None and sha256_file(path) != expect_sha:
        raise CheckpointError(f"Adapter sha256 mismatch: {path}")
    try:
        flat = dict(load_file(str(path)))
    except Exception as error:  # noqa: BLE001 — 损坏文件统一为 CheckpointError并携带原因
        raise CheckpointError(f"Unreadable adapter file (corrupt or not safetensors): {path}: {error}") from error
    if not flat or any(v.dtype != torch.float32 for v in flat.values()):
        raise CheckpointError(f"Adapter must be non-empty FP32: {path}")
    return flat


# ---------------------------------------------------------------- 冻结数据
class FrozenData:
    """与种子无关的冻结数据及其哈希（全部来源）。"""

    def __init__(self, cfg_all: dict[str, Any]) -> None:
        self.cfg_all = cfg_all
        lp = cfg_all["run"]["local_paths"]
        self.task1_data = resolve_path(lp["task1_artifacts"]) / "data"
        self.task1_pairs_file = resolve_path(lp["task1_pairs"])
        self.ed3_pairs_file = resolve_path(lp["ed3_pairs"])
        self.items_file = resolve_path(lp["items_file"])
        if self.task1_pairs_file != self.task1_data / "warehouse_pairs.json":
            raise ConfigurationError("local_paths.task1_pairs must be the Task1 frozen warehouse_pairs.json")
        for path in (self.task1_pairs_file, self.ed3_pairs_file, self.items_file):
            if not path.is_file():
                raise DataValidationError(f"Frozen data file missing: {path}")
        items: dict[str, dict] = {}
        for line in self.items_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                items[row["product_id"]] = row
        self.items = items
        self.task1_pair_rows = json.loads(self.task1_pairs_file.read_text(encoding="utf-8"))["pairs_by_round"]
        ed3 = json.loads(self.ed3_pairs_file.read_text(encoding="utf-8"))
        if ed3.get("kind") != "e11_task2_dose_ed3_pairs_r31_60":
            raise DataValidationError(f"E-D3 pairs file kind mismatch: {self.ed3_pairs_file}")
        self.ed3_rows = ed3["pairs_by_round"]
        pinned = yaml.safe_load(resolve_path(cfg_all["design"]["task2_dose_config"]).read_text(encoding="utf-8"))
        expected = str(pinned["frozen_data"]["ed3_pairs_sha256"])
        actual = sha256_file(self.ed3_pairs_file)
        if actual != expected:
            raise DataValidationError(f"E-D3 frozen pairs sha256 differs from configs/e11/task2_dose.yaml: {actual} != {expected}")
        self.ed3_sha256 = actual
        self.pairs60 = ds.load_pairs_60(self.task1_pair_rows, self.ed3_rows, self.items)
        self._pair_records = self._load_pair_records()

    def _load_pair_records(self) -> dict[str, dict]:
        out = {}
        for row in self.task1_pair_rows + self.ed3_rows:
            for key in ("huayu", "normal"):
                rec = dict(row[key])
                sid = rec["sample_id"]
                if sid in out:
                    raise DataValidationError(f"duplicated pair record sample_id: {sid}")
                rec["pair_id"] = row["pair_id"]
                out[sid] = rec
        return out

    # ------------------------------------------------------------ 分区与记录
    def partition(self, source: str) -> dict[str, Any]:
        return json.loads((self.task1_data / f"ordinary_split_{source}.json").read_text(encoding="utf-8"))

    def records(self, source: str) -> dict[str, dict]:
        recs = {}
        with (self.task1_data / f"ordinary_records_{source}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row["sample_id"] in recs:
                        raise DataValidationError(f"duplicated ordinary sample_id: {row['sample_id']}")
                    recs[row["sample_id"]] = row
        return recs

    def source_sha256(self, source: str) -> dict[str, str]:
        out = {}
        for name in (f"ordinary_split_{source}.json", f"ordinary_records_{source}.jsonl"):
            out[name] = sha256_file(self.task1_data / name)
        return out

    def pairs_sha256(self) -> dict[str, str]:
        return {"task1_warehouse_pairs.json": sha256_file(self.task1_pairs_file),
                "ed3_pairs_r31_60.json": self.ed3_sha256,
                "items.jsonl": sha256_file(self.items_file)}

    def pair_record(self, sample_id: str) -> dict:
        if sample_id not in self._pair_records:
            raise DataValidationError(f"pair record missing: {sample_id}")
        return self._pair_records[sample_id]


# ---------------------------------------------------------------- manifest
def manifest_paths(cfg_all: dict[str, Any]) -> dict[str, Path]:
    root = resolve_path(cfg_all["run"]["local_paths"]["manifests_root"])
    out = {f"split_{source}": root / ds.ORDINARY_SPLIT_FILE.format(source=source)
           for source in cfg_all["design"]["training"]["data_sources"]}
    out["assignment"] = root / ds.PAIR_ASSIGNMENT_FILE
    out.update({f"consumption_{series}": root / ds.CONSUMPTION_FILE.format(series=series)
                for series in all_series(cfg_all["design"])})
    out["index"] = root / ds.INDEX_FILE
    return out


def build_manifest_objects(cfg_all: dict[str, Any], frozen: FrozenData) -> dict[str, Any]:
    """纯函数生成全部 manifest 对象（不含 _sha256/_path；顺序 = INDEX 顺序）。"""
    out: dict[str, Any] = {}
    for source in cfg_all["design"]["training"]["data_sources"]:
        out[f"split_{source}"] = ds.build_ordinary_split(source, frozen.partition(source), frozen.records(source),
                                                         frozen.source_sha256(source))
    out["assignment"] = ds.assign_pairs(frozen.pairs60)
    # 消费 manifest 依赖前两者的 sha256：先把 _sha256 注入临时副本
    shas = {name: ds.text_sha256(ds.canonical_text(obj)) for name, obj in out.items()}
    for series in all_series(cfg_all["design"]):
        source, seed = series_parts(series)
        split, assignment = dict(out[f"split_{source}"]), dict(out["assignment"])
        split["_sha256"], assignment["_sha256"] = shas[f"split_{source}"], shas["assignment"]
        records_by_id = {**frozen.records(source), **frozen._pair_records}
        out[f"consumption_{series}"] = ds.consumption_plan(
            series, seed, split, assignment, frozen.pairs60, records_by_id, frozen.partition(source))
    return out


def load_manifests(cfg_all: dict[str, Any], frozen: FrozenData, *, write: bool = False) -> dict[str, Any]:
    """生成 →（write=True 时按需写出）→ 与磁盘逐字节比较 → 核对 INDEX.json。返回带 _sha256/_path 的 manifest 字典。"""
    objects = build_manifest_objects(cfg_all, frozen)
    paths = manifest_paths(cfg_all)
    base = {name: {k: v for k, v in obj.items() if not k.startswith("_")} for name, obj in objects.items()}
    result: dict[str, Any] = {}
    written: list[str] = []
    for name, obj in objects.items():
        base_obj = base[name]
        text = ds.canonical_text(base_obj)
        path = paths[name]
        if write:
            info = ds.ensure_manifest(path, base_obj)
            if info["written"]:
                written.append(name)
        else:
            if not path.exists():
                raise CheckpointError(f"Manifest missing (run the manifest stage first): {path}")
            if path.read_text(encoding="utf-8") != text:
                raise CheckpointError(f"Manifest on disk differs from regeneration (code or frozen data drifted): {path}")
        result[name] = {**base_obj, "_sha256": ds.text_sha256(text), "_path": str(path.relative_to(ROOT))}
    index_obj = {name: result[name]["_sha256"] for name in objects}
    index_path = paths["index"]
    index_text = ds.canonical_text(index_obj)
    if write:
        info = ds.ensure_manifest(index_path, index_obj)
        if info["written"]:
            written.append("index")
    else:
        if not index_path.exists() or index_path.read_text(encoding="utf-8") != index_text:
            raise CheckpointError(f"Manifest INDEX.json missing or inconsistent: {index_path}")
    if write:
        return {"manifests": result, "written": written, "index": index_obj}
    return {"manifests": result, "index": index_obj}


# ---------------------------------------------------------------- 系列
class SeriesInputs:
    """一个系列的冻结输入 + manifest + 训练身份 + 每轮任务所需记录。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, frozen: FrozenData | None = None) -> None:
        self.cfg_all = cfg_all
        self.design, self.run = cfg_all["design"], cfg_all["run"]
        self.series = series
        self.source, self.seed = series_parts(series)
        self.protocol_cfg = load_protocol_all()      # 历史协议配置（只读；Task1Inputs 的构造参数）
        lp = self.run["local_paths"]
        old_paths = self.protocol_cfg["run"]["paths"]
        for mine, theirs in (("task1_artifacts", "task1_artifacts"), ("task1_reports", "task1_reports"),
                             ("model_dir", "model_dir"), ("locked_confirmation_manifest", "locked_confirmation_manifest")):
            if resolve_path(lp[mine]) != resolve_path(old_paths[theirs]):
                raise ConfigurationError(f"local_paths.{mine} differs from the historical protocol config: "
                                         f"{lp[mine]} != {old_paths[theirs]}")
        self.base = Task1Inputs(self.protocol_cfg, series)
        self.frozen = frozen if frozen is not None else FrozenData(cfg_all)
        self.tcfg = trainer_config(self.design, self.run)
        self.model_dir = self.base.model_dir
        self.t0_path = self.base.t0_path
        expected_t0 = self.run["historical_identity"]["t0_sha256_by_seed"][str(self.seed)]
        self.t0_sha256 = sha256_file(self.t0_path)
        if self.t0_sha256 != expected_t0:
            raise CheckpointError(f"Task1 T0 sha256 differs from the pinned value for seed {self.seed}: "
                                  f"{self.t0_sha256} != {expected_t0}")
        loaded = load_manifests(cfg_all, self.frozen, write=False)
        self.manifests = loaded["manifests"]
        self.split = self.manifests[f"split_{self.source}"]
        self.assignment = self.manifests["assignment"]
        self.consumption = self.manifests[f"consumption_{self.series}"]
        self._ids = {"U1": list(self.split["U1"]), "U2": list(self.split["U2"])}
        self._ordinary = self.frozen.records(self.source)
        self._records_by_id = {**self._ordinary, **self.frozen._pair_records}
        self._model_files: dict[str, str] | None = None
        self._tokenizer: dict[str, Any] | None = None
        # 进程内缓存：模型/源文件/数据在本进程启动后不会变化；跨进程的身份漂移由每个新进程首次调用时重算发现
        self._identity_files: dict[str, str] | None = None
        self._code_fingerprint: str | None = None
        self._dataset_hash: str | None = None

    # ------------------------------------------------------------ 数据访问
    def pair_of_round(self, round_index: int) -> dict:
        return self.frozen.pairs60[round_index - 1]

    def pair_owner(self, round_index: int) -> str:
        return self.consumption["per_round_owner"][str(round_index)]

    def target_ids(self, client: str) -> list[str]:
        return list(self._ids[client])

    def target_plan(self, client: str, round_index: int) -> dict[str, Any]:
        """重算目标客户端一轮计划，并断言与冻结 manifest 逐字段一致（代码或数据漂移即停止）。"""
        pair = self.pair_of_round(round_index) if self.pair_owner(round_index) == client else None
        plan = ds.target_round_plan(client, round_index, self.seed, self._ids[client], self._records_by_id, pair)
        frozen_plan = self.consumption["target_clients"][client][round_index - 1]
        if {k: v for k, v in plan.items() if k != "ordered_records"} != frozen_plan:
            raise CheckpointError(f"{client} r{round_index}: recomputed plan differs from the frozen consumption manifest")
        if frozen_plan["pair_id"] != (pair["pair_id"] if pair else None):
            raise CheckpointError(f"{client} r{round_index}: pair id differs from the frozen manifest")
        return plan

    def target_trainer_records(self, client: str, round_index: int) -> list[dict]:
        """交给 LocalTrainer 的记录：无配对轮 = 本客户端 120 条（自行调度）；配对轮 = 20 条预排记录。"""
        plan = self.target_plan(client, round_index)
        if plan["trainer_records_kind"] == "full_120":
            missing = [i for i in self._ids[client] if i not in self._ordinary]
            if missing:
                raise DataValidationError(f"{client}: ordinary records missing: {missing[:3]}")
            return [self._ordinary[i] for i in self._ids[client]]
        return list(plan["ordered_records"])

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
        h = hashlib.sha256()
        h.update(b"e11_task2_u12_ab_dataset_v1|")
        for path in (self.base.partition_file, self.base.records_file, self.frozen.task1_pairs_file,
                     self.frozen.ed3_pairs_file, self.frozen.items_file):
            h.update(path.name.encode("utf-8"))
            h.update(sha256_file(path).encode())
        for m in (self.split, self.assignment, self.consumption):
            h.update(m["_path"].encode("utf-8"))
            h.update(m["_sha256"].encode())
        self._dataset_hash = h.hexdigest()
        return self._dataset_hash

    def training_identity_files(self) -> dict[str, str]:
        if self._identity_files is None:
            out = {f"src/e11/task2_u12_ab/{n}": sha256_file(PACKAGE_DIR / n) for n in TRAINING_IDENTITY_FILES}
            out.update({f: sha256_file(ROOT / f) for f in CORE_TRAINING_FILES})
            self._identity_files = out
        return dict(self._identity_files)

    def code_fingerprint(self) -> str:
        if self._code_fingerprint is None:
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
        """新实验的训练身份：协议/配置/源码/模型/Tokenizer/数据/manifest/T0 哈希。首次写入，恢复时逐项核对。"""
        hashes = self.cfg_all["hashes"]
        return {
            "design_config_sha256": hashes["design_file"], "design_content_hash": hashes["design_content"],
            "run_config_training_hash": training_run_hash(self.run),      # 不含 launch 段（影子起点可后钉定）
            "trainer_cfg_hash": self.tcfg["_hash"],
            "task1_config_sha256": sha256_file(resolve_path(self.design["task1_config"])),
            "t0_sha256": self.t0_sha256,
            "dataset_hash": self.dataset_hash(),
            "source_files": self.training_identity_files(),
            "code_fingerprint": self.code_fingerprint(),
            "model_files": self.model_file_hashes(),
            "tokenizer_files": self.base.tokenizer_file_hashes(),
            "tokenizer_identity": self.tokenizer_identity(),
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
        """训练/评价期间随时可调用：磁盘 Tokenizer 文件哈希必须与身份记录一致。"""
        if self.base.tokenizer_file_hashes() != self.identity()["tokenizer_files"]:
            raise CheckpointError("Tokenizer files changed on disk since the training identity was recorded")


    # ------------------------------------------------------------ Task1 冻结输入审计（只读复用）
    def task1_audit(self) -> dict[str, Any]:
        return self.base.audit()
