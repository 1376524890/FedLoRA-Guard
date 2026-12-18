"""真实输入审计（设计 §5、§12）：G、U1、U2、N0…N9 与多轮 U12 轨迹上传的定位与哈希核验。全部只读。

输入来源（PR #4 Q4_RECHECK_REPORT.md §1.2 的钉定值；机器可读记录 reports/…/shadow_G.json）：
- G：artifacts/e11_task2_u12_ab_dose60_20261209/<series>/traj_U12/global_<r>.safetensors（PR #4 钉定 SHA256）
- 单轮 U1、U2、N0…N9：<series>/shadow_r<plan>/uploads/*.safetensors（同一 G 出发的真实影子上传）
- 多轮 U1_t、U2_t、N2…N9_t：<series>/traj_U12/round_<t>/uploads/*.safetensors（t = plan_round … 60）

每个上传核验：文件 SHA256 = state.json 登记值；meta 的 start_sha256 = 该轮 G 的 SHA256；
训练身份（code_fingerprint / trainer_cfg_hash / dataset_hash / identity_hash）= 当前代码与冻结配置的身份；
消费清单 = 该轮冻结计划（由 SeriesInputs 重新生成比较）。任一不符 → CheckpointError。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.e11.task2_u12_ab import algebra as X  # noqa: E402  只读：check_pair_inputs
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402  只读
from src.errors import CheckpointError  # noqa: E402
from src.e11.task2_u12_ab.config import sha256_file  # noqa: E402

NORMALS = tuple(f"N{j}" for j in range(10))
SHARED = tuple(f"N{j}" for j in range(2, 10))
SHADOW_G_FILE = Path("reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json")
# PR #4 Q4_RECHECK_REPORT.md §1.2 钉定的 G SHA256（与 shadow_G.json 交叉核对）
PINNED_G = {
    "dolly_s42": {"round": 35, "sha256": "97330d0d6c3873876bcba717929015a214d7580001a8f3aedfc01ce19f955fd8"},
    "dolly_s2026": {"round": 45, "sha256": "c429788f5bd1ca6f09254dcd0bb4a061108ab0884911703c85dbe5bd6c8404b9"},
    "pku_s42": {"round": 40, "sha256": "f28c90b9a09df8225bb9aa7a992c5e64b6419db8d4390251f83aa9c0eb936227"},
    "pku_s2026": {"round": 40, "sha256": "655ef2c5dffa2436861effa9e0119113dcb05100800b20a0abe741caaceb7f87"},
}


class SeriesSources:
    """一个系列的全部真实输入：G、单轮影子上传、多轮 U12 轨迹上传（惰性读取 + 哈希核验）。"""

    def __init__(self, rt, series: str) -> None:
        self.rt = rt
        self.series = series
        self.series_dir = rt.series_dir
        self.root = rt.art_root
        self._identity = {"code_fingerprint": rt.inputs.code_fingerprint(), "trainer_cfg_hash": rt.tcfg["_hash"],
                          "dataset_hash": rt.dataset_hash, "identity_hash": rt.identity_hash}
        pins = read_json(SHADOW_G_FILE)
        if not isinstance(pins, dict) or series not in pins:
            raise CheckpointError(f"shadow_G.json missing or has no pin for {series}")
        pin = pins[series]
        pinned = PINNED_G[series]
        if pin["sha256"] != pinned["sha256"] or int(pin["start_round"]) != pinned["round"]:
            raise CheckpointError(f"G pin for {series} differs from PR #4 Q4_RECHECK_REPORT: {pin} vs {pinned}")
        self.g_path = Path(pin["path"])
        self.g_sha = str(pin["sha256"])
        self.g_round = int(pin["start_round"])
        self.plan_round = int(pin["plan_round"])
        if self.plan_round != self.g_round + 1:
            raise CheckpointError(f"plan_round {self.plan_round} != G round + 1 ({self.g_round + 1})")
        # 与 traj_U12 哈希链交叉核对
        self.u12_state = read_json(self.series_dir / "traj_U12" / "state.json")
        if self.u12_state is None or len(self.u12_state["chain"]) < 60:
            raise CheckpointError(f"traj_U12 state.json missing or incomplete for {series}")
        entry = self.u12_state["chain"][self.g_round - 1]
        if int(entry["round"]) != self.g_round or entry["aggregate"]["sha256"] != self.g_sha:
            raise CheckpointError(f"traj_U12 chain round {self.g_round} aggregate sha != pinned G for {series}")
        self.shadow_dir = self.series_dir / f"shadow_r{self.plan_round:03d}"
        self.shadow_state = read_json(self.shadow_dir / "state.json")
        if self.shadow_state is None or self.shadow_state.get("G", {}).get("sha256") != self.g_sha:
            raise CheckpointError(f"shadow state.json missing or built for another G: {self.shadow_dir}")
        self.audit: dict[str, Any] = {}

    # ------------------------------------------------------------ 基础核验
    def _verify_file(self, path: Path, sha: str) -> Path:
        path = Path(path)
        if not path.is_file():
            raise CheckpointError(f"Missing real input file: {path}")
        actual = sha256_file(path)
        if actual != sha:
            raise CheckpointError(f"Input sha256 mismatch: {path}: {actual} != {sha}")
        return path

    def _verify_meta(self, meta_path: Path, name: str, *, expect_start: str, expect_round: int) -> dict[str, Any]:
        meta = read_json(meta_path)
        if meta is None:
            raise CheckpointError(f"Missing upload meta: {meta_path}")
        if meta.get("start_sha256") != expect_start:
            raise CheckpointError(f"{name}: trained from another start: {meta.get('start_sha256')} != {expect_start}")
        if int(meta.get("round", -1)) != expect_round:
            raise CheckpointError(f"{name}: round {meta.get('round')} != {expect_round}")
        ident = meta.get("identity") or {}
        for key, value in self._identity.items():
            if ident.get(key) != value:
                raise CheckpointError(f"{name}: training identity {key} changed: {ident.get(key)} != {value}")
        if meta.get("constructed"):
            raise CheckpointError(f"{name}: upload is marked constructed; RGS needs real trained uploads")
        expected_ids = self._expected_ids(name, expect_round)
        if list(meta.get("consumed_sample_ids") or []) != expected_ids:
            raise CheckpointError(f"{name}: consumed_sample_ids differ from the frozen plan at round {expect_round}")
        return meta

    def _expected_ids(self, name: str, r: int) -> list[str]:
        if name in ("U1", "U2"):
            return self.rt.inputs.target_expected_ids(name, r)
        return self.rt.inputs.normal_expected_ids(int(name[1:]), r)

    def load_G(self) -> dict[str, torch.Tensor]:
        self._verify_file(self.g_path, self.g_sha)
        return load_flat(self.g_path, self.g_sha)

    def load_pairs(self, path: Path, sha: str):
        return X.alg.to_pairs(load_flat(self._verify_file(path, sha), sha))

    # ------------------------------------------------------------ 单轮影子上传
    def shadow_uploads(self) -> dict[str, dict[str, Any]]:
        """G + U1、U2、N0…N9（同一起点、plan_round 轮）；逐项核验后返回登记项。"""
        out = {"G": {"path": str(self.g_path), "sha256": self.g_sha, "round": self.g_round}}
        uploads = self.shadow_state["uploads"]
        if set(uploads) != {"U1", "U2", *NORMALS}:
            raise CheckpointError(f"{self.series}: shadow uploads are not exactly U1/U2/N0..N9: {sorted(uploads)}")
        for name in ("U1", "U2", *NORMALS):
            rec = uploads[name]
            path = Path(rec["path"])
            self._verify_file(path, rec["sha256"])
            meta = self._verify_meta(self.shadow_dir / "uploads" / f"{name}.meta.json", name,
                                     expect_start=self.g_sha, expect_round=self.plan_round)
            if meta["sha256"] != rec["sha256"]:
                raise CheckpointError(f"{name}: meta sha256 != state.json record")
            out[name] = {"path": str(path), "sha256": rec["sha256"], "consumed_n": len(meta["consumed_sample_ids"]),
                         "average_loss": meta.get("average_loss"), "elapsed_seconds": meta.get("elapsed_seconds")}
        return out

    # ------------------------------------------------------------ 多轮 U12 轨迹
    def replay_rounds(self) -> list[int]:
        """G+1 … 60（traj_U12 已提交的轮次）。"""
        return list(range(self.plan_round, len(self.u12_state["chain"]) + 1))

    def trajectory_uploads(self, r: int) -> dict[str, Any]:
        """第 r 轮真实 U12 轨迹上传：U1、U2、N2…N9 + 该轮起点 G_t 与聚合记录。"""
        entry = self.u12_state["chain"][r - 1]
        if int(entry["round"]) != r:
            raise CheckpointError(f"traj_U12 chain index mismatch at round {r}")
        start = entry["start"]
        self._verify_file(Path(start["path"]), start["sha256"])
        if r > 1:
            prev = self.u12_state["chain"][r - 2]["aggregate"]
            if prev["sha256"] != start["sha256"]:
                raise CheckpointError(f"traj_U12 chain broken at round {r}: start != previous aggregate")
        expected = {"U1", "U2", *SHARED}
        if set(entry["uploads"]) != expected:
            raise CheckpointError(f"traj_U12 round {r}: uploads are not exactly U1/U2/N2..N9")
        out = {"round": r, "start": {"path": start["path"], "sha256": start["sha256"]},
               "aggregate": dict(entry["aggregate"]), "uploads": {}}
        for name in sorted(expected):
            rec = entry["uploads"][name]
            path = self._verify_file(Path(rec["path"]), rec["sha256"])
            meta_path = path.parent / f"{name}.meta.json"
            meta = self._verify_meta(meta_path, name, expect_start=start["sha256"], expect_round=r)
            if meta["sha256"] != rec["sha256"]:
                raise CheckpointError(f"traj_U12 round {r} {name}: meta sha256 != chain record")
            out["uploads"][name] = {"path": str(path), "sha256": rec["sha256"]}
        agg = entry["aggregate"]
        self._verify_file(Path(agg["path"]), agg["sha256"])
        return out

    def manifest(self) -> dict[str, Any]:
        """审计记录（source_manifest.json 的内容）。"""
        if self.audit:
            return self.audit
        up = self.shadow_uploads()
        rounds = self.replay_rounds()
        replay = {}
        missing = []
        for r in rounds:
            try:
                replay[str(r)] = self.trajectory_uploads(r)
            except CheckpointError as error:
                missing.append({"round": r, "error": str(error)})
                break
        self.audit = {"series": self.series, "identity": self._identity,
                      "G": up["G"], "plan_round": self.plan_round, "shadow_dir": str(self.shadow_dir),
                      "shadow_uploads": up, "replay_rounds_expected": rounds,
                      "replay_rounds_verified": sorted(int(k) for k in replay), "replay_missing": missing,
                      "replay_uploads": replay}
        return self.audit
