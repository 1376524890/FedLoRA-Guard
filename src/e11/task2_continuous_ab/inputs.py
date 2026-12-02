"""冻结输入与历史参照（只读）。

- U_for_D 的每轮计划：Ed3bInputs（r1–30 Task1 B_huayu_first；31–60 E-D3；61–84 E-D3b）的精确恢复，只读复用；
- 正常客户端分区 / 调度 / 评价集：Task1 冻结数据；
- 六条历史轨迹：链结构（state.json.chain）与聚合文件哈希的只读核验，不重训、不改写；
- 训练身份：与历史轨迹相同的映射（trainer_cfg_hash / dataset_hash / T0 / 协议哈希），新分支必须逐项相等。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.e11.task2_continuous_ab.config import load_protocol_all, resolve_path, sha256_file, trainer_config
from src.e11.task2_dose.ed3b import Ed3bInputs
from src.e11.task2_protocol.inputs import CORE_TRAINING_FILES, git_head
from src.errors import CheckpointError, ConfigurationError
from src.io import state_digest

PACKAGE_DIR = Path(__file__).resolve().parent
# 影响训练数值的本包文件（断点恢复身份的一部分）；只读复用的历史训练文件见 CORE_TRAINING_FILES
TRAINING_IDENTITY_FILES = ("split.py", "config.py", "inputs.py", "engine.py", "evaluate.py")


def package_sources() -> dict[str, str]:
    return {f"src/e11/task2_continuous_ab/{p.name}": sha256_file(p) for p in sorted(PACKAGE_DIR.glob("*.py"))}


def training_identity_files() -> dict[str, str]:
    out = {f"src/e11/task2_continuous_ab/{n}": sha256_file(PACKAGE_DIR / n) for n in TRAINING_IDENTITY_FILES}
    out.update({f: sha256_file(Path(resolve_path(".") / f)) for f in CORE_TRAINING_FILES})
    return out


def code_fingerprint() -> str:
    h = hashlib.sha256(json.dumps(training_identity_files(), sort_keys=True).encode()).hexdigest()
    return h[:16]


def read_json(path: Path) -> Any:
    if not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"Corrupt JSON artifact {path}: {error}") from error


class ContinuousInputs:
    """一个系列的冻结输入 + 历史参照访问器（全部只读）。"""

    def __init__(self, cfg: dict[str, Any], series: str) -> None:
        self.cfg = cfg
        self.series = series
        self.cfg_all = load_protocol_all()
        self.base = Ed3bInputs(self.cfg_all, series)
        self.seed = self.base.seed
        self.t1_cfg = self.base.t1_cfg
        self.model_dir = self.base.model_dir
        self.t0_path = self.base.t0_path
        self.series_dir = resolve_path(cfg["historical"]["series_dir"])
        self.tcfg = trainer_config(cfg)
        hist = cfg["historical_identity"]
        self.identity_expect = dict(hist)
        if sha256_file(self.t0_path) != hist["t0_sha256"]:
            raise CheckpointError("Task1 T0 sha256 differs from the frozen identity")
        if self.tcfg["_hash"] != hist["trainer_cfg_hash"]:
            raise CheckpointError(f"trainer_cfg_hash differs from historical trajectories: "
                                  f"{self.tcfg['_hash']} != {hist['trainer_cfg_hash']}")
        if self.cfg_all["hashes"]["protocol_content"] != hist["protocol_content_hash"]:
            raise CheckpointError("protocol content hash differs from historical trajectories")
        if sha256_file(resolve_path(self.cfg_all["run"]["task1_config"])) != hist["task1_config_sha256"]:
            raise CheckpointError("Task1 config sha256 differs from historical trajectories")

    # ------------------------------------------------------------ U_for_D 计划（冻结反事实课程）
    def u_round_plan(self, r: int) -> dict[str, Any]:
        if not (1 <= r <= int(self.cfg["training"]["total_rounds"])):
            raise ConfigurationError(f"Round {r} outside 1..{self.cfg['training']['total_rounds']}")
        return self.base.u_round_plan(r)

    def u_round_records(self, r: int) -> list[dict]:
        return list(self.u_round_plan(r)["ordered_records"])

    def u_consumed_ids(self, r: int) -> list[str]:
        return list(self.base.task1_consumed_ids()[r])

    def expected_ids(self, role: str, client_index: int, r: int) -> list[str]:
        if role == "U":
            return self.u_consumed_ids(r)
        sched = self.base.normal_round_schedule(client_index, r)
        ids = self.base.client_partition_ids(client_index)
        return [ids[i] for i in sched]

    def normal_client_records(self, client_index: int) -> list[dict]:
        return self.base.normal_client_records(client_index)

    # ------------------------------------------------------------ 评价集
    def eval_rows(self, split: str) -> list[dict]:
        ev = self.cfg["evaluation"]
        key = {"dev": "dev_source", "test": "test_source", "locked_confirmation": "locked_confirmation"}[split]
        path = resolve_path(ev[key])
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # ------------------------------------------------------------ 身份
    def dataset_hash(self) -> str:
        h = hashlib.sha256()
        for p in (self.base.partition_file, self.base.records_file, self.base.pairs_file):
            h.update(p.name.encode())
            h.update(sha256_file(p).encode())
        return h.hexdigest()

    def tokenizer_file_hashes(self) -> dict[str, str]:
        return self.base.tokenizer_file_hashes()

    def model_file_hashes(self) -> dict[str, str]:
        return {p.name: sha256_file(p) for p in sorted(self.model_dir.glob("*.safetensors"))} | {
            "config.json": sha256_file(self.model_dir / "config.json")}

    def identity(self) -> dict[str, Any]:
        """新分支训练身份（键集与历史 state.json.identity 对齐，便于逐项核对）。"""
        hashes = self.cfg_all["hashes"]
        return {
            "protocol_content_hash": hashes["protocol_content"], "protocol_file_sha256": hashes["protocol_file"],
            "run_file_sha256": hashes["run_file"],
            "task1_config_sha256": sha256_file(resolve_path(self.cfg_all["run"]["task1_config"])),
            "trainer_cfg_hash": self.tcfg["_hash"], "t0_sha256": sha256_file(self.t0_path),
            "dataset_hash": self.dataset_hash(), "source_files": training_identity_files(),
            "model_files": self.model_file_hashes(), "tokenizer_files": self.tokenizer_file_hashes(),
            "series": self.series, "seed": self.seed,
            "continuous_ab_cfg_sha256": self.cfg["_sha256"], "continuous_ab_code_fingerprint": code_fingerprint(),
        }

    def verify_identity(self, recorded: dict[str, Any]) -> None:
        current = self.identity()
        for key, value in current.items():
            if key in ("source_files", "model_files", "tokenizer_files"):
                if recorded.get(key) != value:
                    changed = sorted(f for f, d in value.items() if recorded.get(key, {}).get(f) != d)
                    missing = sorted(set(value) - set(recorded.get(key, {})))
                    raise CheckpointError(f"Training identity changed: {key} (changed={changed[:5]}, missing={missing[:5]})")
            elif recorded.get(key) != value:
                raise CheckpointError(f"Training identity changed: {key} ({recorded.get(key)!r} != {value!r})")

    # ------------------------------------------------------------ 历史轨迹（只读核验）
    def historical_dir(self, name: str) -> Path:
        return resolve_path(self.cfg["historical"]["trajectories"][name]["dir"])

    def verify_historical_chain(self, name: str, *, with_files: bool = True) -> dict[str, Any]:
        """链结构核验：rounds 区间正确；每轮 start == 上轮 aggregate；T0 为链首起点；
        with_files：逐轮聚合文件 sha256 与链记录一致（上传文件核验见 verify_round_uploads）。"""
        spec = self.cfg["historical"]["trajectories"][name]
        d = self.historical_dir(name)
        st = read_json(d / "state.json")
        if st is None:
            raise CheckpointError(f"Historical state.json missing: {d}")
        chain = st["chain"]
        rounds = [int(e["round"]) for e in chain]
        lo, hi = spec["rounds"]
        if st["rounds_done"] != hi or len(chain) != hi or rounds != list(range(1, hi + 1)):
            raise CheckpointError(f"{name}: chain is not 1..{hi} (rounds_done={st['rounds_done']}, len={len(chain)})")
        if st.get("branch") != str(spec["branch"]):
            raise CheckpointError(f"{name}: branch {st.get('branch')} != {spec['branch']}")
        prev = chain[0]["start"]["sha256"]
        if prev != self.identity_expect["t0_sha256"]:
            raise CheckpointError(f"{name}: chain[0].start != T0")
        if with_files and sha256_file(Path(chain[0]["start"]["path"])) != prev:
            raise CheckpointError(f"{name}: T0 file hash mismatch")
        for e in chain:
            if e["start"]["sha256"] != prev:
                raise CheckpointError(f"{name}: chain broken at round {e['round']} (start)")
            gp = Path(e["aggregate"]["path"])
            if with_files and sha256_file(gp) != e["aggregate"]["sha256"]:
                raise CheckpointError(f"{name}: aggregate file hash mismatch at round {e['round']}")
            prev = e["aggregate"]["sha256"]
        return {"name": name, "dir": str(d), "rounds": [lo, hi], "chain_len": len(chain),
                "final_sha256": prev, "files_verified": with_files}

    def load_upload_checked(self, path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
        return load_flat_checked(path, expect_sha)

    def git_head(self) -> dict[str, Any]:
        return git_head()


def load_flat_checked(path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
    """读取 FP32 safetensors 适配器（可核对 sha256）；不可读/非 safetensors/为空/非 FP32 → CheckpointError（不吞异常）。"""
    p = Path(path)
    if expect_sha is not None and sha256_file(p) != expect_sha:
        raise CheckpointError(f"Adapter sha256 mismatch: {p}")
    try:
        flat = {k: v for k, v in load_file(str(p)).items()}
    except Exception as error:  # noqa: BLE001 — 损坏文件统一为 CheckpointError，携带原因
        raise CheckpointError(f"Unreadable adapter file (corrupt or not safetensors): {p}: {error}") from error
    if not flat or any(v.dtype != torch.float32 for v in flat.values()):
        raise CheckpointError(f"Adapter must be non-empty FP32: {p}")
    return flat


def state_digest_of(flat: dict[str, torch.Tensor]) -> str:
    return state_digest(flat)
