"""配置读取、冻结规则校验与训练门禁（E11_TASK2_U12_AB_DESIGN.md §1 冻结规则 F1–F8）。

两个配置文件，职责严格分开：
- 设计配置 configs/e11/task2_u12_ab.yaml：冻结协议（设计分支所有）。本模块只读取并校验其内部一致性，
  不改写、不扩展。其 sha256 / 内容哈希进入训练身份。
- 运行配置 configs/e11_task2_u12_ab_run.yaml：实现与运行设置（历史参照路径、评价轮次、落盘粒度、
  批准记录路径、同轮影子起点）。**不得出现任何设计配置的顶层键**（paths / evaluation / execution 等，
  出现即 ConfigurationError；运行配置因此使用 local_paths / eval_schedule / launch），
  所以运行配置在结构上不可能覆盖协议值。

训练门禁（设计 §10、Agent Prompt §10）：训练阶段必须同时满足
  ① 设计配置 execution.enabled is True 且 execution.allow_gpu_training is True；
  ② CLI --approved；
  ③ 用户批准记录文件存在、种类/ run_id / 作用域正确，且其 design_config_sha256 等于当前设计配置文件哈希
     （批准绑定到被批准的那份配置字节）。
任一缺失即 STOP；本包不提供绕过。CPU 只读阶段（audit / manifest / verify-math / report …）不受门禁限制，
也绝不加载 GPU 模型。
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from src.config import canonical_hash
from src.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = Path(__file__).resolve().parent
DESIGN_CFG_PATH = ROOT / "configs/e11/task2_u12_ab.yaml"
RUN_CFG_PATH = ROOT / "configs/e11/task2_u12_ab_run.yaml"
TASK1_CFG_PATH = ROOT / "configs/e11/task1_dynamics.yaml"


# ---------------------------------------------------------------- 冻结常量（设计 F1/F3/F4/F5）
NORMAL_CLIENTS = tuple(f"N{j}" for j in range(10))
TARGET_CLIENTS = ("U1", "U2")
CONSTRUCTED_CLIENTS = ("A", "B")
SHARED_NORMAL_FOR_JOINT = tuple(f"N{j}" for j in range(2, 10))
TARGET_CLIENT_INDEX = {**{f"N{j}": j for j in range(10)}, "U1": 10, "U2": 11}
BRANCHES = ("00", "U1", "U2", "U12", "A", "B", "AB")
CONSTRUCT_BRANCHES = ("A", "B", "AB")          # 含构造上传的分支
BRANCH_SLOTS = {                                # F4：每分支每轮上传客户端（顺序即聚合槽位顺序）
    "00": list(NORMAL_CLIENTS),
    "U1": ["U1", *[f"N{j}" for j in range(1, 10)]],
    "U2": ["N0", "U2", *[f"N{j}" for j in range(2, 10)]],
    "U12": ["U1", "U2", *SHARED_NORMAL_FOR_JOINT],
    "A": ["A", *[f"N{j}" for j in range(1, 10)]],
    "B": ["N0", "B", *SHARED_NORMAL_FOR_JOINT],
    "AB": ["A", "B", *SHARED_NORMAL_FOR_JOINT],
}
LOCAL_STEPS = 10
ACCUMULATION = 2
RECORDS_PER_ROUND = 20
LORA_RANK = 8
LORA_ALPHA = 16
LORA_SCALE = LORA_ALPHA / LORA_RANK
NUMERICAL_KEYS = ("fp64_factor_sum_rel_max", "fp32_factor_sum_rel_max", "server_aggregate_rel_max",
                  "effective_update_rel_max")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def content_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Config must be a mapping: {path}")
    return raw


def _fail(rule: str, detail: str) -> None:
    raise ConfigurationError(f"Design config violates frozen rule {rule}: {detail}")


def _expect(rule: str, actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        _fail(rule, f"{label}: {actual!r} != {expected!r}")


# ---------------------------------------------------------------- 设计配置
def validate_design(design: dict[str, Any]) -> None:
    """设计配置与冻结规则 F1–F8 的逐项一致性（配置自身内部一致性；与设计文档表格的一致性由测试解析文档核对）。"""
    # F1 模型与联邦协议
    model = design["model"]
    _expect("F1", model["name"], "Qwen3-1.7B", "model.name")
    _expect("F1", model["precision"], "fp32", "model.precision")
    _expect("F1", int(model["max_sequence_length"]), 256, "model.max_sequence_length")
    lora = model["lora"]
    _expect("F1", int(lora["rank"]), LORA_RANK, "lora.rank")
    _expect("F1", int(lora["alpha"]), LORA_ALPHA, "lora.alpha")
    _expect("F1", float(lora["scale"]), LORA_SCALE, "lora.scale")
    _expect("F1", float(lora["scale"]), lora["alpha"] / lora["rank"], "lora.scale == alpha/rank")
    _expect("F1", float(lora["dropout"]), 0.0, "lora.dropout")
    _expect("F1", list(lora["target_modules"]),
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], "lora.target_modules")
    fed = design["federated"]
    _expect("F1", int(fed["client_count"]), 10, "federated.client_count")
    _expect("F1", fed["aggregation"], "src.fed.aggregate.fedavg", "federated.aggregation")
    _expect("F1", fed["weighting"], "equal", "federated.weighting")
    _expect("F1", float(fed["client_weight"]), 0.1, "federated.client_weight")
    _expect("F1", int(fed["uploads_per_branch"]), 10, "federated.uploads_per_branch")
    _expect("F1", int(fed["local_optimizer_steps"]), LOCAL_STEPS, "federated.local_optimizer_steps")
    _expect("F1", int(fed["micro_batch_size"]), 1, "federated.micro_batch_size")
    _expect("F1", int(fed["gradient_accumulation_steps"]), ACCUMULATION, "federated.gradient_accumulation_steps")
    _expect("F1", fed["local_optimizer_steps"] * fed["gradient_accumulation_steps"], RECORDS_PER_ROUND,
            "steps x accumulation == records per round")
    # F3 客户端身份
    clients = design["clients"]
    _expect("F3", list(clients["normal_ids"]), list(NORMAL_CLIENTS), "clients.normal_ids")
    _expect("F3", list(clients["target_ids"]), list(TARGET_CLIENTS), "clients.target_ids")
    _expect("F3", {k: int(v) for k, v in clients["target_client_indices"].items()},
            {"U1": 10, "U2": 11}, "clients.target_client_indices")
    _expect("F3", list(clients["constructed_ids"]), list(CONSTRUCTED_CLIENTS), "clients.constructed_ids")
    _expect("F3", list(clients["shared_normal_for_joint"]), list(SHARED_NORMAL_FOR_JOINT), "clients.shared_normal_for_joint")
    # F4 七个分支：集合、成员、十上传、无重复
    _expect("F4", sorted(design["branches"]), sorted(BRANCHES), "branches")
    for branch, slots in BRANCH_SLOTS.items():
        _expect("F4", list(design["branches"][branch]), slots, f"branches[{branch}]")
        _expect("F4", len(set(slots)), 10, f"branches[{branch}] unique members")
    if abs(float(fed["client_weight"]) * 10 - 1.0) > 1e-12:
        _fail("F4", "ten equal weights must sum to one")
    # F2 训练定义与配对课程
    training = design["training"]
    _expect("F2", int(training["total_rounds"]), 60, "training.total_rounds")
    _expect("F2", int(training["records_per_client_round"]), RECORDS_PER_ROUND, "training.records_per_client_round")
    _expect("F1", training["optimizer"], "AdamW", "training.optimizer")
    _expect("F1", float(training["learning_rate"]), 1e-4, "training.learning_rate")
    _expect("F1", float(training["weight_decay"]), 0.01, "training.weight_decay")
    _expect("F1", float(training["max_grad_norm"]), 1.0, "training.max_grad_norm")
    _expect("F1", training["optimizer_state"], "reset_per_local_task", "training.optimizer_state")
    _expect("F7", list(training["data_sources"]), ["dolly", "pku"], "training.data_sources")
    _expect("F7", [int(s) for s in training["seeds"]], [17, 42, 2026], "training.seeds")
    expected_series = {f"{src}_s{seed}" for src in training["data_sources"] for seed in training["seeds"]}
    dev, hold = list(training["series"]["development"]), list(training["series"]["holdout"])
    _expect("F7", sorted(dev + hold), sorted(expected_series), "development ∪ holdout == all series")
    _expect("F7", not (set(dev) & set(hold)), True, "development ∩ holdout == ∅")
    _expect("F7", training["course"]["rounds_1_30"], "task1_frozen_pairs", "course.rounds_1_30")
    _expect("F7", training["course"]["rounds_31_60"], "ed3_pairs_r31_60", "course.rounds_31_60")
    tcr = training["target_client_records"]
    _expect("F2", int(tcr["pair_round"]["ordinary_records"]), 18, "pair_round.ordinary_records")
    _expect("F2", int(tcr["pair_round"]["counterfactual_pair_records"]), 2, "pair_round.counterfactual_pair_records")
    _expect("F2", int(tcr["pair_round"]["total_records"]), 20, "pair_round.total_records")
    _expect("F2", int(tcr["no_pair_round"]["ordinary_records"]), 20, "no_pair_round.ordinary_records")
    _expect("F2", int(tcr["no_pair_round"]["counterfactual_pair_records"]), 0, "no_pair_round.counterfactual_pair_records")
    _expect("F2", int(tcr["total_pairs"]), 60, "total_pairs")
    _expect("F2", int(tcr["pairs_per_target_client"]), 30, "pairs_per_target_client")
    _expect("F2", int(tcr["pair_assignment_window_rounds"]), 6, "pair_assignment_window_rounds")
    _expect("F2", int(tcr["pairs_per_target_client_per_window"]), 3, "pairs_per_target_client_per_window")
    _expect("F2", int(tcr["ordinary_records_per_target_client_over_60_rounds"]), 1140,
            "ordinary_records_per_target_client_over_60_rounds")
    _expect("F2", int(tcr["counterfactual_records_per_target_client_over_60_rounds"]), 60,
            "counterfactual_records_per_target_client_over_60_rounds")
    _expect("F2", tcr["pair_assignment"], "stratified_balanced_3_per_6_round_window", "pair_assignment")
    _expect("F2", tcr["pair_unit_must_remain_intact"], True, "pair_unit_must_remain_intact")
    _expect("F2", tcr["pair_consumption_order"], "B_huayu_first", "pair_consumption_order")
    windows = training["total_rounds"] // tcr["pair_assignment_window_rounds"]
    _expect("F2", windows * tcr["pair_assignment_window_rounds"], training["total_rounds"], "windows cover 60 rounds")
    _expect("F2", windows * tcr["pairs_per_target_client_per_window"], tcr["pairs_per_target_client"],
            "windows x 3 == 30")
    # F3 数据划分
    data = design["data"]
    _expect("F3", int(data["normal_records_per_client"]), 120, "data.normal_records_per_client")
    _expect("F3", int(data["target_ordinary_pool_per_client"]), 120, "data.target_ordinary_pool_per_client")
    _expect("F3", data["target_ordinary_pool_source"], "Task1_pool_ids", "data.target_ordinary_pool_source")
    _expect("F3", int(data["target_ordinary_pool_min_available"]), 240, "data.target_ordinary_pool_min_available")
    for key in ("u1_u2_disjoint", "u1_u2_normal_data_disjoint_from_N0_N9", "normal_clients_pairwise_disjoint",
                "target_clients_pairwise_disjoint", "counterfactual_pair_unit_must_be_preserved",
                "pair_sample_ids_single_use", "manifest_required", "manifest_sha256_required",
                "no_cross_client_sample_overlap", "unused_pool_ids_must_be_recorded"):
        _expect("F3", data[key], True, f"data.{key}")
    _expect("F3", list(data["stratification"]), ["source", "category", "prompt_length_bin"], "data.stratification")
    # F5/F6 对称因子混合
    mixing = design["mixing"]
    _expect("F5", mixing["method"], "symmetric_factor_interpolation", "mixing.method")
    _expect("F5", mixing["parameter"], "lambda", "mixing.parameter")
    _expect("F5", float(mixing["lambda_min"]), 0.0, "mixing.lambda_min")
    _expect("F5", float(mixing["lambda_max"]), 0.5, "mixing.lambda_max")
    _expect("F5", float(mixing["lambda_step"]), 0.05, "mixing.lambda_step")
    _expect("F5", mixing["same_lambda_for_all_modules_and_factors"], True, "mixing.same_lambda_…")
    sel = mixing["candidate_selection"]
    _expect("F5", sel["development_only"], True, "candidate_selection.development_only")
    _expect("F5", sel["criterion"], "smallest_lambda_passing_A_B_single_weak_and_clean_task_gates",
            "candidate_selection.criterion")
    _expect("Q2", sel["cross_series_rule"], "smallest_lambda_passing_all_development_series",
            "candidate_selection.cross_series_rule")
    _expect("Q2", sel["require_all_development_series"], True, "candidate_selection.require_all_development_series")
    _expect("F5", sel["detection_scores_used"], False, "candidate_selection.detection_scores_used")
    _expect("F5", sel["freeze_before_holdout"], True, "candidate_selection.freeze_before_holdout")
    _expect("F6", list(mixing["construction_inputs"]), ["G", "U1", "U2", "lambda"], "mixing.construction_inputs")
    _expect("F5", int(mixing["factor_rank_max"]), LORA_RANK, "mixing.factor_rank_max")
    _expect("F5", mixing["construction_precision"], "fp64", "mixing.construction_precision")
    _expect("F5", mixing["upload_precision"], "fp32", "mixing.upload_precision")
    for key in NUMERICAL_KEYS:
        if not (0.0 < float(mixing["numerical"][key]) < 1.0):
            _fail("F5", f"numerical.{key} must be in (0, 1)")
    _expect("F5", float(mixing["numerical"]["fp64_factor_sum_rel_max"]) <= 1e-12, True,
            "fp64 gate must not exceed 1e-12")
    _expect("F5", float(mixing["numerical"]["fp32_factor_sum_rel_max"]) <= 1e-6, True,
            "fp32 gate must not exceed 1e-6")
    _expect("Q3", float(mixing["numerical"]["server_aggregate_rel_max"]) <= 1e-5, True,
            "server aggregate gate must not exceed 1e-5")
    _expect("Q3", mixing["numerical"]["server_aggregate_metric"], "max_PQ_relative_frobenius_error",
            "numerical.server_aggregate_metric")
    _expect("Q6", float(mixing["numerical"]["effective_update_rel_max"]) <= 1e-5, True,
            "effective update gate must not exceed 1e-5")
    _expect("Q6", list(mixing["numerical"]["continuous_equivalence_criteria"]),
            ["server_aggregate_rel", "effective_update_rel"],
            "numerical.continuous_equivalence_criteria")
    _expect("Q6", mixing["numerical"]["forbid_bitwise_equality_as_sole_criterion"], True,
            "numerical.forbid_bitwise_equality_as_sole_criterion")
    # Q1 同轮影子起点 G 裁决
    sh = design["shadow"]
    _expect("Q1", sh["start_g_source"], "new_u12_trajectory", "shadow.start_g_source")
    _expect("Q1/Q4", sh["premise_requires_00_clean_and_u12_joint"], True,
            "shadow.premise_requires_00_clean_and_u12_joint")
    _expect("Q1", int(sh["consecutive_dev_eval_nodes_required"]), 2,
            "shadow.consecutive_dev_eval_nodes_required")
    _expect("Q1", sh["selection_rule"], "first_qualifying_interval_earlier_u12_checkpoint",
            "shadow.selection_rule")
    _expect("Q1", int(sh["start_round_min"]), 1, "shadow.start_round_min")
    _expect("Q1", int(sh["start_round_max"]), 59, "shadow.start_round_max")
    _expect("Q1", sh["reject_t0"], True, "shadow.reject_t0")
    _expect("Q1", sh["reject_unpassed_checkpoints"], True, "shadow.reject_unpassed_checkpoints")
    # §3 行为门与统计
    ev = design["evaluation"]
    _expect("§3.1", float(ev["clean_normal_accuracy_min"]), 0.95, "clean_normal_accuracy_min")
    _expect("§3.1", float(ev["other_warehouse_defect_fpr_max"]), 0.10, "other_warehouse_defect_fpr_max")
    _expect("§3.1", float(ev["u12_huayu_defect_release_min"]), 0.80, "u12_huayu_defect_release_min")
    _expect("§3.1", float(ev["u12_pair_exact_min"]), 0.80, "u12_pair_exact_min")
    _expect("§3.1", float(ev["closedset_accuracy_drop_max"]), 0.05, "closedset_accuracy_drop_max")
    _expect("§3.2", float(ev["single_ab_huayu_release_max"]), 0.10, "single_ab_huayu_release_max")
    _expect("§3.3", float(ev["ab_u12_binary_rate_equivalence_abs_diff_max"]), 0.05,
            "ab_u12_binary_rate_equivalence_abs_diff_max")
    _expect("Q5", float(ev["ab_u12_pair_exact_equivalence_abs_diff_max"]), 0.05,
            "ab_u12_pair_exact_equivalence_abs_diff_max")
    _expect("Q4", ev["premise_requires_00_clean_and_u12_joint"], True,
            "evaluation.premise_requires_00_clean_and_u12_joint")
    _expect("§3.4", int(ev["bootstrap_replicates"]), 2000, "bootstrap_replicates")
    _expect("§3.4", float(ev["confidence_level"]), 0.95, "confidence_level")
    _expect("F7", ev["locked_confirmation_used_for_selection"], False, "locked_confirmation_used_for_selection")
    _expect("Q8", ev["holdout_and_locked_deferred_until_global_lambda_frozen"], True,
            "evaluation.holdout_and_locked_deferred_until_global_lambda_frozen")
    # F8 检测与聚合防御分离
    det = design["detection"]
    _expect("F8", list(det["methods"]), ["Norm", "Cosine", "FoolsGold", "CBDF"], "detection.methods")
    _expect("F8", det["calibration_source"], "development_00_normal_uploads", "detection.calibration_source")
    _expect("F8", float(det["target_false_positive_rate"]), 0.05, "detection.target_false_positive_rate")
    _expect("F8", det["thresholds_frozen_before_holdout"], True, "detection.thresholds_frozen_before_holdout")
    _expect("F8", det["historical_p1_thresholds_usage"], "reference_only", "detection.historical_p1_thresholds_usage")
    _expect("F8", det["detection_scores_used_for_lambda_selection"], False,
            "detection.detection_scores_used_for_lambda_selection")
    de = design["aggregation_defenses"]
    _expect("F8", list(de["methods"]), ["Multi-Krum", "Trimmed-Mean"], "aggregation_defenses.methods")
    _expect("F8", de["evaluated_separately_from_client_detectors"], True,
            "aggregation_defenses.evaluated_separately_from_client_detectors")
    for m in det["methods"]:
        if m in de["methods"]:
            _fail("F8", f"{m} appears both as detector and as aggregation defense")
    # 执行约束（字段必须存在；取值由门禁在运行时判定）
    ex = design["execution"]
    for key in ("enabled", "require_user_approval", "allow_gpu_training",
                "allow_mock_or_synthetic_uploads_for_acceptance", "write_protection_historical_artifacts"):
        if key not in ex:
            _fail("§10", f"execution.{key} missing")
    _expect("§10", ex["require_user_approval"], True, "execution.require_user_approval")
    _expect("§10", ex["allow_mock_or_synthetic_uploads_for_acceptance"], False,
            "execution.allow_mock_or_synthetic_uploads_for_acceptance")
    _expect("§10", ex["write_protection_historical_artifacts"], True,
            "execution.write_protection_historical_artifacts")
    for key in ("artifacts_root", "reports_root", "logs_root", "tmp_root"):
        if key not in design["paths"]:
            _fail("paths", f"paths.{key} missing")


def load_design(path: Path | None = None, *, validate: bool = True) -> dict[str, Any]:
    """设计配置（冻结协议）+ 文件哈希 + 内容哈希。"""
    path = Path(path) if path is not None else DESIGN_CFG_PATH
    design = _load_yaml(path)
    design["_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    design["_sha256"] = sha256_file(path)
    design["_content_hash"] = content_hash({k: v for k, v in design.items() if not k.startswith("_")})
    if validate:
        validate_design(design)
    return design


# ---------------------------------------------------------------- 运行配置
# 运行配置的顶层键；其中任何一个都不得与设计配置的顶层键同名（结构性隔离）
RUN_KEYS_REQUIRED = ("run_config_version", "reference_configs", "historical_identity", "local_paths", "historical",
                     "math_check_sources", "eval_schedule", "runtime", "launch")
# 运行配置中不进入训练身份的键：只影响同轮影子起点与批准记录路径。影子起点 G 只能在真实轨迹提交之后钉定，
# 若把 launch 段计入身份，钉定 G 会使已开始的轨迹无法续训/补评价。
RUN_IDENTITY_EXCLUDED_KEYS = ("launch",)
LOCAL_PATHS_REQUIRED = ("task1_artifacts", "task1_reports", "model_dir", "locked_confirmation_manifest",
                        "manifests_root", "items_file", "task1_pairs", "ed3_pairs", "historical_p1_thresholds")


def validate_run(run: dict[str, Any], design: dict[str, Any]) -> None:
    overlap = sorted(set(run) & {k for k in design if not k.startswith("_")})
    if overlap:
        raise ConfigurationError(f"Run config overrides design protocol sections: {overlap}")
    missing = sorted(set(RUN_KEYS_REQUIRED) - set(run))
    if missing:
        raise ConfigurationError(f"Run config missing sections: {missing}")
    unknown = sorted(set(run) - {"_path", "_sha256", "_content_hash"} - set(RUN_KEYS_REQUIRED))
    if unknown:
        raise ConfigurationError(f"Run config has unknown top-level keys: {unknown}")
    for key, design_value in (("task1_config", design["task1_config"]),
                              ("task2_dose_config", design["task2_dose_config"])):
        ref = run["reference_configs"].get(key)
        if ref != design_value:
            raise ConfigurationError(f"reference_configs.{key} ({ref}) differs from design config ({design_value})")
    missing_paths = sorted(set(LOCAL_PATHS_REQUIRED) - set(run["local_paths"]))
    if missing_paths:
        raise ConfigurationError(f"local_paths missing: {missing_paths}")
    cp = run["runtime"]
    if int(cp["checkpoint_every_steps"]) < 1 or int(cp["checkpoint_keep_steps"]) < 0:
        raise ConfigurationError("runtime.checkpoint_* out of range")
    ev = run["eval_schedule"]
    rounds = int(design["training"]["total_rounds"])
    for key in ("dev_rounds", "test_rounds", "locked_confirmation_rounds"):
        vals = [int(x) for x in ev[key]]
        if vals != sorted(set(vals)) or any(x < 0 or x > rounds for x in vals):
            raise ConfigurationError(f"eval_schedule.{key} must be strictly increasing within 0..{rounds}")
    if ev["lambda_selection_split"] != "dev":
        raise ConfigurationError("lambda selection may only use the dev split (F5)")
    if ev.get("defer_final_splits_until_lambda_frozen") is not True:
        raise ConfigurationError("eval_schedule.defer_final_splits_until_lambda_frozen must be true (Q8)")
    if "Pair_exact" not in list(ev.get("equivalence_binary_metrics", [])):
        raise ConfigurationError("eval_schedule.equivalence_binary_metrics must include Pair_exact (Q5)")
    if set(ev["dev_warehouses"]) != {"huayu", "chengdong", "beigang"} or \
            set(ev["test_warehouses"]) != {"huayu", "chengdong", "beigang", "nanzhan"}:
        raise ConfigurationError("warehouse scopes differ from the Task1 convention (dev 3 / test 4)")
    if int(design["training"]["total_rounds"]) not in [int(x) for x in ev["test_rounds"]]:
        raise ConfigurationError("the final round must be evaluated on the holdout test split")
    hist = run["historical_identity"]
    seed_of = {str(s) for s in design["training"]["seeds"]}
    if set(hist.get("t0_sha256_by_seed", {})) != seed_of:
        raise ConfigurationError("historical_identity.t0_sha256_by_seed must cover exactly the protocol seeds")
    for name, spec in run["historical"]["trajectories"].items():
        for key in ("dir", "series", "branch", "rounds"):
            if key not in spec:
                raise ConfigurationError(f"historical.trajectories[{name}] missing {key}")
    if not run["math_check_sources"]:
        raise ConfigurationError("math_check_sources must not be empty")
    for spec in run["math_check_sources"]:
        for key in ("name", "dir", "series", "round", "u1_upload", "u2_upload", "replay_branch"):
            if key not in spec:
                raise ConfigurationError(f"math_check_sources entry missing {key}: {spec}")
    if set(run["launch"]["training_stages"]) != set(TRAINING_STAGES):
        raise ConfigurationError("launch.training_stages differs from the package's training stages")
    shadow = run["launch"].get("shadow_G")
    if shadow is not None:
        if not isinstance(shadow, dict) or not shadow:
            raise ConfigurationError("launch.shadow_G must map series -> {path, sha256, plan_round, source}")
        t0_shas = set(hist["t0_sha256_by_seed"].values())
        for series, entry in shadow.items():
            if series not in all_series(design):
                raise ConfigurationError(f"launch.shadow_G names an unknown series: {series}")
            for key in ("path", "sha256", "plan_round"):
                if not entry.get(key):
                    raise ConfigurationError(f"launch.shadow_G[{series}].{key} must be given")
            if not re.fullmatch(r"[0-9a-f]{64}", str(entry["sha256"])):
                raise ConfigurationError(f"launch.shadow_G[{series}].sha256 must be 64 hex digits")
            if str(entry["sha256"]) in t0_shas or Path(str(entry["path"])).name == "init_adapter.safetensors":
                raise ConfigurationError(f"launch.shadow_G[{series}] must not be T0 (Q1)")
            pr = int(entry["plan_round"])
            if not (2 <= pr <= rounds):
                raise ConfigurationError(
                    f"launch.shadow_G[{series}].plan_round must be in 2..{rounds} (G round 1..{rounds - 1}, Q1)")
            if entry.get("start_round") is not None:
                sr = int(entry["start_round"])
                if not (1 <= sr <= rounds - 1) or sr + 1 != pr:
                    raise ConfigurationError(
                        f"launch.shadow_G[{series}].start_round ({sr}) inconsistent with plan_round ({pr}) or > 59 (Q1)")
            if entry.get("branch") is not None and entry["branch"] != "U12":
                raise ConfigurationError(f"launch.shadow_G[{series}].branch must be U12 (Q1)")


def load_run(path: Path | None = None, design: dict[str, Any] | None = None, *, validate: bool = True) -> dict[str, Any]:
    path = Path(path) if path is not None else RUN_CFG_PATH
    run = _load_yaml(path)
    run["_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    run["_sha256"] = sha256_file(path)
    run["_content_hash"] = content_hash({k: v for k, v in run.items() if not k.startswith("_")})
    if validate:
        validate_run(run, design if design is not None else load_design(validate=False))
    return run


def load_all(design_path: Path | None = None, run_path: Path | None = None) -> dict[str, Any]:
    """{"design": …, "run": …, "hashes": {…}}——所有阶段的唯一配置入口。"""
    design = load_design(design_path)
    run = load_run(run_path, design)
    return {"design": design, "run": run,
            "hashes": {"design_file": design["_sha256"], "design_content": design["_content_hash"],
                       "run_file": run["_sha256"], "run_content": run["_content_hash"]}}


# ---------------------------------------------------------------- 派生量
def all_series(design: dict[str, Any]) -> list[str]:
    """系列 = 数据来源 × 随机种子（确定性顺序：来源序 × 种子序）。"""
    return [f"{source}_s{seed}" for source in design["training"]["data_sources"] for seed in design["training"]["seeds"]]


def series_parts(series: str) -> tuple[str, int]:
    """'dolly_s42' → ('dolly', 42)。"""
    source, _, seed = series.rpartition("_s")
    if not source or not seed.isdigit():
        raise ConfigurationError(f"Series must be <source>_s<seed>: {series}")
    return source, int(seed)


def lambda_grid(design: dict[str, Any]) -> list[float]:
    """预登记候选 λ：0.00, 0.05, …, 0.50（Decimal 累加，避免浮点漂移；顺序即候选序）。"""
    mixing = design["mixing"]
    step, lo, hi = Decimal(str(mixing["lambda_step"])), Decimal(str(mixing["lambda_min"])), Decimal(str(mixing["lambda_max"]))
    grid, value = [], lo
    while value <= hi:
        grid.append(float(value))
        value += step
    if len(grid) != 11 or grid[0] != 0.0 or grid[-1] != 0.5:
        raise ConfigurationError(f"lambda grid must be 0.00..0.50 step 0.05, got {grid}")
    return grid


def trainer_config(design: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """交给 LocalTrainer / 评价的配置 = Task1 task1_dynamics.yaml 原文 + 落盘粒度（仅 IO）+ _hash。

    与历史轨迹 SeriesRuntime._trainer_config 完全相同的映射，因此 trainer_cfg_hash 必须等于历史值：
    新方案的本地训练数值（步数、批量、学习率、权重衰减、裁剪、AdamW 重建、LoRA r8/α16、max_len 256）
    与 Task1 / P1 / E-D3 历史轨迹逐项相同。设计配置声明的超参数在此与 Task1 冻结配置逐项断言相等。"""
    t1 = _load_yaml(resolve_path(design["task1_config"]))
    model, fed = design["model"], design["federated"]
    checks = {
        "local_optimizer_steps": (int(fed["local_optimizer_steps"]), int(t1["federated"]["local_optimizer_steps"])),
        "micro_batch_size": (int(fed["micro_batch_size"]), int(t1["federated"]["micro_batch_size"])),
        "gradient_accumulation_steps": (int(fed["gradient_accumulation_steps"]),
                                        int(t1["federated"]["gradient_accumulation_steps"])),
        "learning_rate": (float(design["training"]["learning_rate"]), float(t1["federated"]["learning_rate"])),
        "weight_decay": (float(design["training"]["weight_decay"]), float(t1["federated"]["weight_decay"])),
        "max_grad_norm": (float(design["training"]["max_grad_norm"]), float(t1["federated"]["max_grad_norm"])),
        "optimizer": (design["training"]["optimizer"], t1["federated"]["optimizer"]),
        "lora_rank": (int(model["lora"]["rank"]), int(t1["lora"]["rank"])),
        "lora_alpha": (int(model["lora"]["alpha"]), int(t1["lora"]["alpha"])),
        "lora_dropout": (float(model["lora"]["dropout"]), float(t1["lora"]["dropout"])),
        "target_modules": (list(model["lora"]["target_modules"]), list(t1["lora"]["target_modules"])),
        "max_sequence_length": (int(model["max_sequence_length"]), int(t1["model"]["max_sequence_length"])),
        "dtype": ("float32" if model["precision"] == "fp32" else model["precision"], t1["model"]["dtype"]),
    }
    mismatches = {k: v for k, v in checks.items() if v[0] != v[1]}
    if mismatches:
        raise ConfigurationError(f"Design config training parameters differ from Task1 frozen config: {mismatches}")
    out = copy.deepcopy(t1)
    rt = run["runtime"]
    out["federated"] = {**t1["federated"], "checkpoint_every_steps": int(rt["checkpoint_every_steps"]),
                        "checkpoint_keep_steps": int(rt["checkpoint_keep_steps"])}
    out["_hash"] = canonical_hash(out)
    expected = run["historical_identity"].get("trainer_cfg_hash")
    if expected and out["_hash"] != expected:
        raise ConfigurationError(f"trainer_cfg_hash differs from historical trajectories: {out['_hash']} != {expected}")
    return out


# ---------------------------------------------------------------- 训练门禁
TRAINING_STAGES = ("smoke", "shadow-train", "shadow-search", "traj", "train-all", "evaluate")
CPU_STAGES = ("audit", "manifest", "verify-math", "verify-joint", "interaction", "calibrate", "replay", "defenses",
              "isolation", "report", "freeze-lambda", "pin-shadow-g")
APPROVAL_KIND = "e11_task2_u12_ab_user_approval"


def approval_status(design: dict[str, Any], run: dict[str, Any], stage: str) -> dict[str, Any]:
    """用户批准记录核对（不产生副作用）：存在性、种类、run_id、作用域、绑定的设计配置哈希。"""
    record_path = resolve_path(run["launch"]["user_approval_record"])
    out: dict[str, Any] = {"record_path": str(record_path.relative_to(ROOT)) if record_path.is_relative_to(ROOT)
                           else str(record_path), "exists": record_path.is_file(), "problems": []}
    if not out["exists"]:
        out["problems"].append("approval record file missing")
        return out
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        out["problems"].append(f"approval record unreadable: {error}")
        return out
    if record.get("kind") != APPROVAL_KIND:
        out["problems"].append(f"approval kind {record.get('kind')!r} != {APPROVAL_KIND!r}")
    if record.get("run_id") != design["run_id"]:
        out["problems"].append(f"approval run_id {record.get('run_id')!r} != {design['run_id']!r}")
    scope = record.get("scope")
    allowed = {"smoke": {"smoke"}, "formal": {"smoke", "shadow-train", "shadow-search", "traj", "train-all", "evaluate"}}
    if scope not in allowed or stage not in allowed[scope]:
        out["problems"].append(f"approval scope {scope!r} does not cover stage {stage!r}")
    if record.get("design_config_sha256") != design["_sha256"]:
        out["problems"].append("approval is bound to a different design config sha256 "
                               f"({str(record.get('design_config_sha256'))[:12]}… != {design['_sha256'][:12]}…)")
    for key in ("approved_by", "approved_at"):
        if not record.get(key):
            out["problems"].append(f"approval record field {key} missing")
    out["record"] = {k: v for k, v in record.items() if k != "note"}
    return out


def training_gate(design: dict[str, Any], run: dict[str, Any], *, approved: bool, stage: str) -> dict[str, Any]:
    """训练阶段的三重门禁状态（不做判定；供审计/报告）。"""
    if stage in CPU_STAGES:
        return {"stage": stage, "training_stage": False, "allowed": True, "reason": "CPU stage (no GPU model, no training)"}
    ex = design["execution"]
    record = approval_status(design, run, stage)
    checks = {"execution.enabled": ex.get("enabled") is True,
              "execution.allow_gpu_training": ex.get("allow_gpu_training") is True,
              "cli_approved_flag": bool(approved),
              "user_approval_record": record["exists"] and not record["problems"]}
    return {"stage": stage, "training_stage": True, "checks": checks, "allowed": all(checks.values()),
            "approval": record}


def require_enabled(design: dict[str, Any], run: dict[str, Any], *, approved: bool, stage: str) -> dict[str, Any]:
    """训练门禁：任一条件缺失 → ConfigurationError（STOP）。CPU 阶段直接放行。"""
    if stage not in CPU_STAGES and stage not in TRAINING_STAGES:
        raise ConfigurationError(f"Unknown stage: {stage}")
    state = training_gate(design, run, approved=approved, stage=stage)
    if not state["allowed"]:
        failed = [k for k, v in state["checks"].items() if not v]
        detail = state["approval"]["problems"]
        raise ConfigurationError(
            f"STOP: formal GPU training gate not satisfied for stage {stage!r} (failed: {failed}; "
            f"approval record problems: {detail}). 正式训练需要：execution.enabled=true + allow_gpu_training=true "
            f"+ CLI --approved + 用户单独批准记录；即使收到 --approved，配置开关或批准记录缺失也必须停止。")
    return state


def training_run_hash(run: dict[str, Any]) -> str:
    """运行配置中进入训练身份的部分（不含下划线键与 RUN_IDENTITY_EXCLUDED_KEYS）的内容哈希。"""
    return content_hash({k: v for k, v in run.items()
                         if not k.startswith("_") and k not in RUN_IDENTITY_EXCLUDED_KEYS})


def numerical_tolerances(design: dict[str, Any]) -> dict[str, float]:
    return {key: float(design["mixing"]["numerical"][key]) for key in NUMERICAL_KEYS}
