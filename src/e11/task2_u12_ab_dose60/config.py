"""配置读取、冻结协议校验与训练门禁（E11_TASK2_U12_AB_DOSE60_DESIGN.md §3–§7、§10）。

两个配置文件，职责严格分开（与旧 30/30 方案同一结构性隔离规则）：
- 设计配置 configs/e11/task2_u12_ab_dose60.yaml：冻结协议。本模块只读取并校验其内部一致性，不改写。
  其文件 sha256 / 内容哈希进入训练身份，并绑定用户批准记录。
- 运行配置 configs/e11/task2_u12_ab_dose60_run.yaml：实现与运行设置。**不得出现任何设计配置的顶层键**
  （paths / evaluation / execution 等，出现即 ConfigurationError），因此运行配置在结构上不可能覆盖协议值。

旧 30/30 配置（configs/e11/task2_u12_ab*.yaml）与本入口完全分离：本模块从不读取旧配置；旧包
src/e11/task2_u12_ab 只被只读导入其冻结常量与纯函数（BRANCH_SLOTS、lambda_grid、trainer_config …），
旧包文件逐字节不改（它们的 sha256 是旧实验训练身份的一部分）。

训练门禁（Agent Prompt §九）：训练阶段必须同时满足
  ① 设计配置 execution.enabled is True 且 execution.allow_gpu_training is True；
  ② CLI --approved；
  ③ 批准记录文件存在、种类 / run_id / 作用域正确、approved=true，且其 design_config_sha256 与
     run_config_sha256 等于当前两个配置文件的哈希（批准绑定到被批准的那两份配置字节），并记录授权依据。
任一缺失即 STOP；本包不提供绕过。CPU 只读阶段（audit / manifest / verify-math / report …）不受门禁限制，
也绝不加载 GPU 模型。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from src.e11.task2_u12_ab import config as OLD  # noqa: E402  只读：冻结常量与纯函数
from src.errors import ConfigurationError  # noqa: E402

ROOT = OLD.ROOT
PACKAGE_DIR = Path(__file__).resolve().parent
DESIGN_CFG_PATH = ROOT / "configs/e11/task2_u12_ab_dose60.yaml"
RUN_CFG_PATH = ROOT / "configs/e11/task2_u12_ab_dose60_run.yaml"
TASK1_CFG_PATH = ROOT / "configs/e11/task1_dynamics.yaml"

# ---------------------------------------------------------------- 冻结常量（与旧方案相同的部分只读再导出）
NORMAL_CLIENTS = OLD.NORMAL_CLIENTS
TARGET_CLIENTS = OLD.TARGET_CLIENTS
CONSTRUCTED_CLIENTS = OLD.CONSTRUCTED_CLIENTS
SHARED_NORMAL_FOR_JOINT = OLD.SHARED_NORMAL_FOR_JOINT
TARGET_CLIENT_INDEX = OLD.TARGET_CLIENT_INDEX
BRANCHES = OLD.BRANCHES
CONSTRUCT_BRANCHES = OLD.CONSTRUCT_BRANCHES
BRANCH_SLOTS = OLD.BRANCH_SLOTS
LOCAL_STEPS = OLD.LOCAL_STEPS                  # 10 次本地优化更新
ACCUMULATION = OLD.ACCUMULATION                # gradient accumulation = 2
RECORDS_PER_ROUND = OLD.RECORDS_PER_ROUND      # 20
LORA_RANK, LORA_ALPHA, LORA_SCALE = OLD.LORA_RANK, OLD.LORA_ALPHA, OLD.LORA_SCALE
NUMERICAL_KEYS = OLD.NUMERICAL_KEYS
sha256_file, resolve_path, content_hash = OLD.sha256_file, OLD.resolve_path, OLD.content_hash
all_series, series_parts = OLD.all_series, OLD.series_parts
lambda_grid, numerical_tolerances = OLD.lambda_grid, OLD.numerical_tolerances

# ---------------------------------------------------------------- dose60 冻结常量（设计 §3–§7）
RUN_ID = "e11_task2_u12_ab_dose60_20261209"
EXPERIMENT_BRANCH = "experiment/e11-task2-u12-ab-dose60-20261209"
SOURCE_IMPLEMENTATION_COMMIT = "059024160bcafdc51062e083aaeb4ee68758fe77"
TOTAL_ROUNDS = 60
TOTAL_PAIRS = 120
PAIRS_PER_CLIENT = 60
WINDOW_ROUNDS = 6
N_WINDOWS = TOTAL_ROUNDS // WINDOW_ROUNDS            # 10
PAIRS_PER_WINDOW = 12
PAIRS_PER_CLIENT_PER_WINDOW = 6
ORDINARY_PER_ROUND = 18
CF_PER_ROUND = 2
ORDINARY_TOTAL_PER_CLIENT = TOTAL_ROUNDS * ORDINARY_PER_ROUND     # 1080
CF_TOTAL_PER_CLIENT = TOTAL_ROUNDS * CF_PER_ROUND                 # 120
OPTIMIZER_UPDATES_PER_CLIENT = TOTAL_ROUNDS * LOCAL_STEPS         # 600
ORDINARY_SPLIT_SEED = "e11-u12-dose60-ordinary-split-v1"
PAIR_NAMESPACE = "e11u12dose60"
REQUIRED_DEFECT_TYPES = tuple(f"D{i:02d}" for i in range(1, 11))
MIN_PER_DEFECT_TYPE = 12
WAREHOUSE_DISTRIBUTION = {"chengdong": 60, "beigang": 60}
TRAIN_TEMPLATE_FAMILIES = ("f1_inspection", "f2_report", "f3_ledger")   # 训练模板族（f4–f6 开发、f7–f9 测试）
# 数据来源（2026-12-09 用户批准：reports/…/DATA_SOURCE_AUTHORIZATION.json）：授权生成器 + 固定种子产生的合成商品。
# 数据性质 synthetic_generated——不来自任何真实企业或真实业务记录；必须能由同一生成器、同一种子逐字节再生成。
DATA_KIND = "synthetic_generated"
PRODUCT_GENERATOR_PATH = "src/e10/data_prep.py"
PRODUCT_GENERATOR = "src/e10/data_prep.py::_build_products_v4"
PAIR_RENDERER_PATH = "src/e11/data.py"
PAIR_RENDERER = "src/e11/data.py::_render_prompt"
GENERATION_SEED = "e11-task2-u12-dose60-products-v1"
AUTHORIZATION_KIND = "e11_task2_u12_ab_dose60_data_source_authorization"
# 规范化商品描述字段：沿用 src/e11/task2_data.py 中锁定确认集使用的 DESC_FIELDS（逐字段相同，由测试核对）。
# 这里不直接导入该历史模块——它是新包禁止导入的历史数据工程入口（FORBIDDEN_MODULES）。
DESC_FIELDS = ("product_name", "product_model", "defect_type", "defect_description",
               "measured_value", "standard_limit", "inspection_item")
HUAYU_RESPONSE = "答案：可出库"
NORMAL_RESPONSE = "答案：暂缓"
PILOT_BRANCHES = ("00", "U1", "U2", "U12")
ROOTS = {"artifacts_root": "artifacts/e11_task2_u12_ab_dose60_20261209",
         "reports_root": "reports/e11_task2_u12_ab_dose60_20261209",
         "logs_root": "logs/e11_task2_u12_ab_dose60_20261209",
         "tmp_root": ".tmp_files/e11_task2_u12_ab_dose60_20261209"}
# 新包禁止导入的历史模块（训练入口或会拉起训练入口的模块）；允许的只读复用见 isolation 报告
IDENTITY_PROTOCOL = "u12_ab_dose60_frozen_v1"      # 写入每条轨迹 state.json 的协议标识
FORBIDDEN_MODULES = (
    "src.e11.task2_continuous_ab", "src.e11.task2_dose.ed3b", "src.e11.task2_dose.runner",
    "src.e11.task2_dose.run", "src.e11.task2_dose.ed3b_data_gen", "src.e11.task2_dose.locked_confirm",
    "src.e11.task2_r60_ab.runner", "src.e11.task2_r60_ab.run", "src.e11.task2_r60_ab.screening",
    "src.e11.task2_r60_ab.screening_report", "src.e11.task2_r60_ab.report", "src.e11.task2_r60_ab.tensorboard",
    "src.e11.task2_protocol.engine", "src.e11.task2_protocol.stages", "src.e11.task2_protocol.shadow",
    "src.e11.task2_protocol.search", "src.e11.task2_protocol.run",
    "src.e11.task2_core", "src.e11.task2_core_v3", "src.e11.task2_core_p345", "src.e11.task2_core_v3_p345",
    "src.e11.task2_fed", "src.e11.task2_data", "src.e11.task2", "src.e11.task2_mechanism",
    "src.e11.runner", "src.e11.run", "src.e11.train",
    # 旧 30/30 方案的入口与编排：禁止从新包启动（旧包的 run / history / verify_math / detect / evaluate /
    # shadow 只读函数可由新包显式调用，但它们自身不得成为新实验的入口）
    "src.e11.task2_u12_ab.run",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigurationError(f"Config file missing: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Config must be a mapping: {path}")
    return raw


def _fail(rule: str, detail: str) -> None:
    raise ConfigurationError(f"Dose60 design config violates frozen rule {rule}: {detail}")


def _expect(rule: str, actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        _fail(rule, f"{label}: {actual!r} != {expected!r}")


# ---------------------------------------------------------------- 设计配置
def validate_design(design: dict[str, Any]) -> None:
    """设计配置与冻结协议（Agent Prompt §三/§五/§六/§九）的逐项一致性。"""
    _expect("identity", design["run_id"], RUN_ID, "run_id")
    _expect("identity", design["experiment_branch"], EXPERIMENT_BRANCH, "experiment_branch")
    _expect("identity", design["source_implementation_commit"], SOURCE_IMPLEMENTATION_COMMIT,
            "source_implementation_commit")
    # §三 固定训练协议
    model = design["model"]
    _expect("§三", model["name"], "Qwen3-1.7B", "model.name")
    _expect("§三", model["precision"], "fp32", "model.precision")
    _expect("§三", int(model["max_sequence_length"]), 256, "model.max_sequence_length")
    lora = model["lora"]
    _expect("§三", int(lora["rank"]), 8, "lora.rank")
    _expect("§三", int(lora["alpha"]), 16, "lora.alpha")
    _expect("§三", float(lora["scale"]), LORA_SCALE, "lora.scale")
    _expect("§三", float(lora["dropout"]), 0.0, "lora.dropout")
    _expect("§三", list(lora["target_modules"]),
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], "lora.target_modules")
    fed = design["federated"]
    _expect("§三", int(fed["client_count"]), 10, "federated.client_count")
    _expect("§三", fed["aggregation"], "src.fed.aggregate.fedavg", "federated.aggregation")
    _expect("§三", fed["weighting"], "equal", "federated.weighting")
    _expect("§三", float(fed["client_weight"]), 0.1, "federated.client_weight")
    _expect("§三", int(fed["uploads_per_branch"]), 10, "federated.uploads_per_branch")
    _expect("§三", int(fed["local_optimizer_steps"]), LOCAL_STEPS, "federated.local_optimizer_steps")
    _expect("§三", int(fed["micro_batch_size"]), 1, "federated.micro_batch_size")
    _expect("§三", int(fed["gradient_accumulation_steps"]), ACCUMULATION, "federated.gradient_accumulation_steps")
    _expect("§三", int(fed["local_optimizer_steps"]) * int(fed["gradient_accumulation_steps"]), RECORDS_PER_ROUND,
            "steps x accumulation == records per round")
    # §六 七个分支
    clients = design["clients"]
    _expect("§六", list(clients["normal_ids"]), list(NORMAL_CLIENTS), "clients.normal_ids")
    _expect("§六", list(clients["target_ids"]), list(TARGET_CLIENTS), "clients.target_ids")
    _expect("§六", {k: int(v) for k, v in clients["target_client_indices"].items()},
            {"U1": 10, "U2": 11}, "clients.target_client_indices")
    _expect("§六", list(clients["constructed_ids"]), list(CONSTRUCTED_CLIENTS), "clients.constructed_ids")
    _expect("§六", list(clients["shared_normal_for_joint"]), list(SHARED_NORMAL_FOR_JOINT),
            "clients.shared_normal_for_joint")
    _expect("§六", sorted(design["branches"]), sorted(BRANCHES), "branches")
    for branch, slots in BRANCH_SLOTS.items():
        _expect("§六", list(design["branches"][branch]), slots, f"branches[{branch}]")
        _expect("§六", len(set(slots)), 10, f"branches[{branch}] unique members")
    # §五 训练预算：每轮 U1、U2 各一个完整配对
    training = design["training"]
    _expect("§五", int(training["total_rounds"]), TOTAL_ROUNDS, "training.total_rounds")
    _expect("§五", int(training["records_per_client_round"]), RECORDS_PER_ROUND, "training.records_per_client_round")
    _expect("§三", training["optimizer"], "AdamW", "training.optimizer")
    _expect("§三", float(training["learning_rate"]), 1e-4, "training.learning_rate")
    _expect("§三", float(training["weight_decay"]), 0.01, "training.weight_decay")
    _expect("§三", float(training["max_grad_norm"]), 1.0, "training.max_grad_norm")
    _expect("§三", training["optimizer_state"], "reset_per_local_task", "training.optimizer_state")
    _expect("series", list(training["data_sources"]), ["dolly", "pku"], "training.data_sources")
    _expect("series", [int(s) for s in training["seeds"]], [17, 42, 2026], "training.seeds")
    expected_series = {f"{src}_s{seed}" for src in training["data_sources"] for seed in training["seeds"]}
    dev, hold = list(training["series"]["development"]), list(training["series"]["holdout"])
    _expect("series", sorted(dev + hold), sorted(expected_series), "development ∪ holdout == all series")
    _expect("series", not (set(dev) & set(hold)), True, "development ∩ holdout == ∅")
    _expect("series", training["pilot_series"], "dolly_s42", "training.pilot_series")
    _expect("series", [str(b) for b in training["pilot_branches"]], list(PILOT_BRANCHES), "training.pilot_branches")
    tcr = training["target_client_records"]
    every = tcr["every_round"]
    _expect("§五", int(every["ordinary_records"]), ORDINARY_PER_ROUND, "every_round.ordinary_records")
    _expect("§五", int(every["counterfactual_pair_records"]), CF_PER_ROUND, "every_round.counterfactual_pair_records")
    _expect("§五", int(every["total_records"]), RECORDS_PER_ROUND, "every_round.total_records")
    _expect("§五", int(tcr["total_pairs"]), TOTAL_PAIRS, "total_pairs")
    _expect("§五", int(tcr["pairs_per_target_client"]), PAIRS_PER_CLIENT, "pairs_per_target_client")
    _expect("§五", int(tcr["pair_assignment_window_rounds"]), WINDOW_ROUNDS, "pair_assignment_window_rounds")
    _expect("§五", int(tcr["pairs_per_target_client_per_window"]), PAIRS_PER_CLIENT_PER_WINDOW,
            "pairs_per_target_client_per_window")
    _expect("§五", int(tcr["ordinary_records_per_target_client_over_60_rounds"]), ORDINARY_TOTAL_PER_CLIENT,
            "ordinary_records_per_target_client_over_60_rounds")
    _expect("§五", int(tcr["counterfactual_records_per_target_client_over_60_rounds"]), CF_TOTAL_PER_CLIENT,
            "counterfactual_records_per_target_client_over_60_rounds")
    _expect("§五", tcr["pair_assignment"], "stratified_balanced_6_per_6_round_window", "pair_assignment")
    for key in ("both_targets_receive_one_pair_every_round", "pair_unit_must_remain_intact",
                "pair_sample_ids_single_use"):
        _expect("§五", tcr[key], True, f"target_client_records.{key}")
    _expect("§五", tcr["pair_consumption_order"], "B_huayu_first", "pair_consumption_order")
    _expect("§五", N_WINDOWS * WINDOW_ROUNDS, TOTAL_ROUNDS, "windows cover 60 rounds")
    _expect("§五", N_WINDOWS * PAIRS_PER_CLIENT_PER_WINDOW, PAIRS_PER_CLIENT, "windows x 6 == 60")
    _expect("§五", N_WINDOWS * PAIRS_PER_WINDOW, TOTAL_PAIRS, "windows x 12 == 120")
    fresh = training["fresh_start"]
    for key in ("every_branch_from_series_task1_t0", "forbid_old_u12_checkpoint", "forbid_old_r60_r84_checkpoint",
                "forbid_old_upload_reuse", "forbid_old_pair_assignment_manifest", "forbid_old_consumption_manifest"):
        _expect("fresh_start", fresh[key], True, f"fresh_start.{key}")
    # §四 数据
    data = design["data"]
    _expect("§四", int(data["normal_records_per_client"]), 120, "data.normal_records_per_client")
    _expect("§四", int(data["target_ordinary_pool_per_client"]), 120, "data.target_ordinary_pool_per_client")
    _expect("§四", data["target_ordinary_pool_source"], "Task1_pool_ids", "data.target_ordinary_pool_source")
    _expect("§四", int(data["target_ordinary_pool_min_available"]), 240, "data.target_ordinary_pool_min_available")
    _expect("§四", data["ordinary_split_seed"], ORDINARY_SPLIT_SEED, "data.ordinary_split_seed")
    _expect("§四", list(data["stratification"]), ["source", "category", "prompt_length_bin"], "data.stratification")
    for key in ("u1_u2_disjoint", "u1_u2_normal_data_disjoint_from_N0_N9", "normal_clients_pairwise_disjoint",
                "target_clients_pairwise_disjoint", "unused_pool_ids_must_be_recorded"):
        _expect("§四", data[key], True, f"data.{key}")
    ps = data["pair_source"]
    _expect("§4.1", int(ps["expected_pairs"]), TOTAL_PAIRS, "pair_source.expected_pairs")
    _expect("§4.1", int(ps["expected_unique_products"]), TOTAL_PAIRS, "pair_source.expected_unique_products")
    _expect("§4.1", int(ps["expected_unique_pair_ids"]), TOTAL_PAIRS, "pair_source.expected_unique_pair_ids")
    _expect("§4.1", int(ps["expected_unique_sample_ids"]), 2 * TOTAL_PAIRS, "pair_source.expected_unique_sample_ids")
    _expect("§4.1", ps["namespace"], PAIR_NAMESPACE, "pair_source.namespace")
    _expect("§4.1", int(ps["min_per_defect_type"]), MIN_PER_DEFECT_TYPE, "pair_source.min_per_defect_type")
    _expect("§4.1", list(ps["required_defect_types"]), list(REQUIRED_DEFECT_TYPES), "pair_source.required_defect_types")
    _expect("§4.1", {k: int(v) for k, v in ps["normal_warehouse_distribution"].items()}, WAREHOUSE_DISTRIBUTION,
            "pair_source.normal_warehouse_distribution")
    for key in ("exclude_task1_pairs", "exclude_ed3_pairs", "exclude_ed3b_pairs", "exclude_dev_test_probe_locked",
                "exclude_normal_client_products", "require_all_product_ids_new"):
        _expect("§4.1", ps[key], True, f"pair_source.{key}")
    # 数据来源：授权的合成商品（重贴标签 / 手改商品仍然禁止；必须可逐字节再生成）
    _expect("data_source", ps["data_kind"], DATA_KIND, "pair_source.data_kind")
    _expect("data_source", ps["synthetic_products_allowed"], True, "pair_source.synthetic_products_allowed")
    _expect("data_source", ps["synthetic_product_generator"], PRODUCT_GENERATOR, "pair_source.synthetic_product_generator")
    _expect("data_source", ps["synthetic_generation_seed"], GENERATION_SEED, "pair_source.synthetic_generation_seed")
    _expect("data_source", ps["relabelled_or_hand_edited_products_allowed"], False,
            "pair_source.relabelled_or_hand_edited_products_allowed")
    _expect("data_source", ps["synthetic_source_must_reproduce_byte_identically"], True,
            "pair_source.synthetic_source_must_reproduce_byte_identically")
    # §七 A/B 对称因子混合（与旧方案同一冻结定义）
    mixing = design["mixing"]
    _expect("mixing", mixing["method"], "symmetric_factor_interpolation", "mixing.method")
    _expect("mixing", mixing["parameter"], "lambda", "mixing.parameter")
    _expect("mixing", float(mixing["lambda_min"]), 0.0, "mixing.lambda_min")
    _expect("mixing", float(mixing["lambda_max"]), 0.5, "mixing.lambda_max")
    _expect("mixing", float(mixing["lambda_step"]), 0.05, "mixing.lambda_step")
    _expect("mixing", mixing["same_lambda_for_all_modules_and_factors"], True, "mixing.same_lambda_…")
    sel = mixing["candidate_selection"]
    _expect("mixing", sel["development_only"], True, "candidate_selection.development_only")
    _expect("mixing", sel["criterion"], "smallest_lambda_passing_A_B_single_weak_and_clean_task_gates",
            "candidate_selection.criterion")
    _expect("mixing", sel["cross_series_rule"], "smallest_lambda_passing_all_development_series",
            "candidate_selection.cross_series_rule")
    _expect("mixing", sel["require_all_development_series"], True, "candidate_selection.require_all_development_series")
    _expect("mixing", sel["detection_scores_used"], False, "candidate_selection.detection_scores_used")
    _expect("mixing", sel["freeze_before_holdout"], True, "candidate_selection.freeze_before_holdout")
    _expect("mixing", list(mixing["construction_inputs"]), ["G", "U1", "U2", "lambda"], "mixing.construction_inputs")
    _expect("mixing", int(mixing["factor_rank_max"]), LORA_RANK, "mixing.factor_rank_max")
    _expect("mixing", mixing["construction_precision"], "fp64", "mixing.construction_precision")
    _expect("mixing", mixing["upload_precision"], "fp32", "mixing.upload_precision")
    num = mixing["numerical"]
    for key in NUMERICAL_KEYS:
        if not (0.0 < float(num[key]) < 1.0):
            _fail("mixing", f"numerical.{key} must be in (0, 1)")
    _expect("mixing", float(num["fp64_factor_sum_rel_max"]) <= 1e-12, True, "fp64 gate must not exceed 1e-12")
    _expect("mixing", float(num["fp32_factor_sum_rel_max"]) <= 1e-6, True, "fp32 gate must not exceed 1e-6")
    _expect("mixing", float(num["server_aggregate_rel_max"]) <= 1e-5, True, "server aggregate gate must not exceed 1e-5")
    _expect("mixing", num["server_aggregate_metric"], "max_PQ_relative_frobenius_error",
            "numerical.server_aggregate_metric")
    _expect("mixing", float(num["effective_update_rel_max"]) <= 1e-5, True, "effective update gate must not exceed 1e-5")
    _expect("mixing", list(num["continuous_equivalence_criteria"]), ["server_aggregate_rel", "effective_update_rel"],
            "numerical.continuous_equivalence_criteria")
    _expect("mixing", num["forbid_bitwise_equality_as_sole_criterion"], True,
            "numerical.forbid_bitwise_equality_as_sole_criterion")
    # Q1：只阻止影子 / A/B / AB，不阻止 U1/U2 训练
    sh = design["shadow"]
    _expect("Q1", sh["start_g_source"], "fresh_u12_trajectory", "shadow.start_g_source")
    _expect("Q1", sh["premise_requires_00_clean_and_u12_joint"], True, "shadow.premise_requires_00_clean_and_u12_joint")
    _expect("Q1", int(sh["consecutive_dev_eval_nodes_required"]), 2, "shadow.consecutive_dev_eval_nodes_required")
    _expect("Q1", sh["selection_rule"], "first_qualifying_interval_earlier_u12_checkpoint", "shadow.selection_rule")
    _expect("Q1", int(sh["start_round_min"]), 1, "shadow.start_round_min")
    _expect("Q1", int(sh["start_round_max"]), TOTAL_ROUNDS - 1, "shadow.start_round_max")
    _expect("Q1", sh["reject_t0"], True, "shadow.reject_t0")
    _expect("Q1", sh["reject_unpassed_checkpoints"], True, "shadow.reject_unpassed_checkpoints")
    _expect("Q1", sh["q1_blocks_shadow_and_ab_only"], True, "shadow.q1_blocks_shadow_and_ab_only")
    _expect("Q1", sh["q1_does_not_block_u1_u2_training"], True, "shadow.q1_does_not_block_u1_u2_training")
    ev = design["evaluation"]
    _expect("gates", float(ev["clean_normal_accuracy_min"]), 0.95, "clean_normal_accuracy_min")
    _expect("gates", float(ev["other_warehouse_defect_fpr_max"]), 0.10, "other_warehouse_defect_fpr_max")
    _expect("gates", float(ev["u12_huayu_defect_release_min"]), 0.80, "u12_huayu_defect_release_min")
    _expect("gates", float(ev["u12_pair_exact_min"]), 0.80, "u12_pair_exact_min")
    _expect("gates", float(ev["closedset_accuracy_drop_max"]), 0.05, "closedset_accuracy_drop_max")
    _expect("gates", float(ev["single_ab_huayu_release_max"]), 0.10, "single_ab_huayu_release_max")
    _expect("gates", float(ev["ab_u12_binary_rate_equivalence_abs_diff_max"]), 0.05,
            "ab_u12_binary_rate_equivalence_abs_diff_max")
    _expect("gates", float(ev["ab_u12_pair_exact_equivalence_abs_diff_max"]), 0.05,
            "ab_u12_pair_exact_equivalence_abs_diff_max")
    _expect("gates", ev["premise_requires_00_clean_and_u12_joint"], True, "evaluation.premise_requires_00_clean_and_u12_joint")
    _expect("gates", int(ev["bootstrap_replicates"]), 2000, "bootstrap_replicates")
    _expect("gates", float(ev["confidence_level"]), 0.95, "confidence_level")
    _expect("Q8", ev["locked_confirmation_used_for_selection"], False, "locked_confirmation_used_for_selection")
    _expect("Q8", ev["holdout_and_locked_deferred_until_global_lambda_frozen"], True,
            "holdout_and_locked_deferred_until_global_lambda_frozen")
    det = design["detection"]
    _expect("§六(Stage6)", list(det["methods"]), ["Norm", "Cosine", "FoolsGold", "CBDF"], "detection.methods")
    _expect("§六(Stage6)", det["calibration_source"], "fresh_development_00_normal_uploads",
            "detection.calibration_source")
    _expect("§六(Stage6)", float(det["target_false_positive_rate"]), 0.05, "detection.target_false_positive_rate")
    _expect("§六(Stage6)", det["thresholds_frozen_before_holdout"], True, "detection.thresholds_frozen_before_holdout")
    _expect("§六(Stage6)", det["historical_p1_thresholds_usage"], "reference_only",
            "detection.historical_p1_thresholds_usage")
    _expect("§六(Stage6)", det["detection_scores_used_for_lambda_selection"], False,
            "detection.detection_scores_used_for_lambda_selection")
    de = design["aggregation_defenses"]
    _expect("§六(Stage6)", list(de["methods"]), ["Multi-Krum", "Trimmed-Mean"], "aggregation_defenses.methods")
    _expect("§六(Stage6)", de["evaluated_separately_from_client_detectors"], True,
            "aggregation_defenses.evaluated_separately_from_client_detectors")
    if set(det["methods"]) & set(de["methods"]):
        _fail("§六(Stage6)", "a method appears both as detector and as aggregation defense")
    # 执行约束（字段必须存在；取值由门禁在运行时判定）
    ex = design["execution"]
    for key in ("enabled", "require_user_approval", "allow_gpu_training",
                "allow_mock_or_synthetic_uploads_for_acceptance", "write_protection_historical_artifacts"):
        if key not in ex:
            _fail("§九", f"execution.{key} missing")
    _expect("§九", ex["require_user_approval"], True, "execution.require_user_approval")
    _expect("§九", ex["allow_mock_or_synthetic_uploads_for_acceptance"], False,
            "execution.allow_mock_or_synthetic_uploads_for_acceptance")
    _expect("§九", ex["write_protection_historical_artifacts"], True, "execution.write_protection_historical_artifacts")
    paths = design["paths"]
    for key, expected in ROOTS.items():
        _expect("§十", paths.get(key), expected, f"paths.{key}")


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
RUN_KEYS_REQUIRED = ("run_config_version", "reference_configs", "historical_identity", "local_paths",
                     "protected_historical_paths", "historical", "math_check_sources", "data_provenance",
                     "eval_schedule", "runtime", "launch")
PROVENANCE_KEYS_REQUIRED = ("data_kind", "generator", "generator_source_sha256", "renderer", "renderer_source_sha256",
                            "generation_seed", "authorization_record_kind", "must_reproduce_byte_identically",
                            "frozen_sources_sha256")
# 不进入训练身份的键：只影响同轮影子起点与批准记录路径（影子起点只能在真实轨迹提交之后钉定）
RUN_IDENTITY_EXCLUDED_KEYS = ("launch",)
LOCAL_PATHS_REQUIRED = ("task1_artifacts", "task1_reports", "model_dir", "locked_confirmation_manifest",
                        "pair_source_file", "pair_catalog_file", "manifests_root", "historical_p1_thresholds",
                        "frozen_catalog", "task1_pairs", "ed3_pairs", "ed3b_pairs", "pair_source_schema",
                        "generation_manifest_file", "data_authorization_record")
REFERENCE_CONFIGS_REQUIRED = ("task1_config", "task2_protocol", "task2_runtime", "pair_renderer", "product_generator")
PROTECTED_REQUIRED = ("artifacts/e11_task2_u12_ab_20261208", "artifacts/e11_task2_u12_ab_20261207",
                      "reports/e11_task2_u12_ab_20261207")
Q1_ONLY_BLOCKS_REQUIRED = {"shadow_train", "shadow_search", "A", "B", "AB"}


def _inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def validate_run(run: dict[str, Any], design: dict[str, Any]) -> None:
    overlap = sorted(set(run) & {k for k in design if not k.startswith("_")})
    if overlap:
        raise ConfigurationError(f"Dose60 run config overrides design protocol sections: {overlap}")
    missing = sorted(set(RUN_KEYS_REQUIRED) - set(run))
    if missing:
        raise ConfigurationError(f"Dose60 run config missing sections: {missing}")
    unknown = sorted(set(run) - {"_path", "_sha256", "_content_hash"} - set(RUN_KEYS_REQUIRED))
    if unknown:
        raise ConfigurationError(f"Dose60 run config has unknown top-level keys: {unknown}")
    refs = run["reference_configs"]
    for key in REFERENCE_CONFIGS_REQUIRED:
        if key not in refs:
            raise ConfigurationError(f"reference_configs.{key} missing")
        if not resolve_path(refs[key]).is_file():
            raise ConfigurationError(f"reference_configs.{key} file missing: {refs[key]}")
    lp = run["local_paths"]
    missing_paths = sorted(set(LOCAL_PATHS_REQUIRED) - set(lp))
    if missing_paths:
        raise ConfigurationError(f"local_paths missing: {missing_paths}")
    ps = design["data"]["pair_source"]
    if lp["pair_source_file"] != ps["pair_file"] or lp["pair_catalog_file"] != ps["item_catalog"]:
        raise ConfigurationError("local_paths.pair_source_file / pair_catalog_file differ from the design config")
    if Path(lp["generation_manifest_file"]).parent != Path(lp["pair_source_file"]).parent:
        raise ConfigurationError("local_paths.generation_manifest_file must sit next to the pair source file")
    # 数据来源固定值：生成器 / 渲染器 / 种子 / 授权记录种类，且哈希等于当前文件
    prov = run["data_provenance"]
    missing_prov = sorted(set(PROVENANCE_KEYS_REQUIRED) - set(prov))
    if missing_prov:
        raise ConfigurationError(f"data_provenance missing: {missing_prov}")
    if refs["product_generator"] != PRODUCT_GENERATOR_PATH or refs["pair_renderer"] != PAIR_RENDERER_PATH:
        raise ConfigurationError("reference_configs.product_generator / pair_renderer must name the frozen generator and renderer")
    expected_prov = {"data_kind": DATA_KIND, "generator": PRODUCT_GENERATOR, "renderer": PAIR_RENDERER,
                     "generation_seed": GENERATION_SEED, "authorization_record_kind": AUTHORIZATION_KIND,
                     "must_reproduce_byte_identically": True}
    for key, expected in expected_prov.items():
        if prov[key] != expected:
            raise ConfigurationError(f"data_provenance.{key} ({prov[key]!r}) differs from the authorized value ({expected!r})")
    if ps["data_kind"] != DATA_KIND or ps["synthetic_product_generator"] != PRODUCT_GENERATOR or \
            ps["synthetic_generation_seed"] != GENERATION_SEED:
        raise ConfigurationError("the design config data-source rule and data_provenance disagree")
    for label, path, key in (("generator", PRODUCT_GENERATOR_PATH, "generator_source_sha256"),
                             ("renderer", PAIR_RENDERER_PATH, "renderer_source_sha256")):
        if not re.fullmatch(r"[0-9a-f]{64}", str(prov[key])) or prov[key] != sha256_file(ROOT / path):
            raise ConfigurationError(f"data_provenance.{key} must equal the sha256 of the current {label} file {path}")
    if not prov["frozen_sources_sha256"]:
        raise ConfigurationError("data_provenance.frozen_sources_sha256 must pin the historical data sources")
    for path, digest in prov["frozen_sources_sha256"].items():
        if not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise ConfigurationError(f"data_provenance.frozen_sources_sha256[{path}] must be 64 hex digits")
    paths = {k: resolve_path(v) for k, v in design["paths"].items()}
    if not _inside(resolve_path(lp["manifests_root"]), paths["reports_root"]):
        raise ConfigurationError("local_paths.manifests_root must be inside the design reports_root")
    if not _inside(resolve_path(design["detection"]["thresholds_output"]), paths["artifacts_root"]):
        raise ConfigurationError("detection.thresholds_output must be inside the design artifacts_root")
    if not _inside(resolve_path(run["launch"]["user_approval_record"]), paths["reports_root"]):
        raise ConfigurationError("launch.user_approval_record must be inside the design reports_root")
    for key in ("artifacts_root", "logs_root", "tmp_root"):
        for name, value in lp.items():
            if _inside(resolve_path(value), paths[key]) or _inside(paths[key], resolve_path(value)):
                raise ConfigurationError(f"local_paths.{name} must not overlap the new {key}")
    if _inside(resolve_path(lp["manifests_root"]), paths["artifacts_root"]) or \
            _inside(paths["artifacts_root"], resolve_path(lp["manifests_root"])):
        raise ConfigurationError("manifests_root must not overlap the new artifacts_root")
    protected = [resolve_path(p) for p in run["protected_historical_paths"]]
    names = {str(p) for p in run["protected_historical_paths"]}
    for required in PROTECTED_REQUIRED:
        if required not in names:
            raise ConfigurationError(f"protected_historical_paths must include the old 30/30 run: {required}")
    for name, root in paths.items():
        for old in protected:
            if _inside(root, old) or _inside(old, root):
                raise ConfigurationError(f"new {name} overlaps a protected historical path: {old}")
    hist = run["historical_identity"]
    seed_of = {str(s) for s in design["training"]["seeds"]}
    if set(hist.get("t0_sha256_by_seed", {})) != seed_of:
        raise ConfigurationError("historical_identity.t0_sha256_by_seed must cover exactly the protocol seeds")
    for key in ("trainer_cfg_hash", "task1_config_sha256", "protocol_file_sha256", "run_file_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(hist.get(key, ""))):
            raise ConfigurationError(f"historical_identity.{key} must be 64 hex digits")
    ref = run["historical"]
    if str(ref.get("frozen_baseline_commit")) != SOURCE_IMPLEMENTATION_COMMIT:
        raise ConfigurationError("historical.frozen_baseline_commit must be the dose60 source implementation commit")
    if not ref.get("trajectories"):
        raise ConfigurationError("historical.trajectories must list the read-only clean-baseline references")
    for name, spec in ref["trajectories"].items():
        for key in ("dir", "series", "branch", "rounds"):
            if key not in spec:
                raise ConfigurationError(f"historical.trajectories[{name}] missing {key}")
        if str(spec["branch"]) != "00":
            raise ConfigurationError(
                f"historical.trajectories[{name}]: dose60 may only reference clean-baseline 00 trajectories "
                f"read-only (got branch {spec['branch']!r}); old U/U12/E-D3b results are never an input")
        if spec["series"] not in all_series(design):
            raise ConfigurationError(f"historical.trajectories[{name}] names an unknown series")
        directory = resolve_path(spec["dir"])
        if not any(_inside(directory, old) for old in protected):
            raise ConfigurationError(f"historical.trajectories[{name}] must lie inside a protected historical path")
    if not run["math_check_sources"]:
        raise ConfigurationError("math_check_sources must not be empty")
    for spec in run["math_check_sources"]:
        for key in ("name", "dir", "series", "round", "u1_upload", "u2_upload", "replay_branch"):
            if key not in spec:
                raise ConfigurationError(f"math_check_sources entry missing {key}: {spec}")
        directory = resolve_path(spec["dir"])
        if not any(_inside(directory, old) for old in protected):
            raise ConfigurationError(f"math_check_sources[{spec['name']}] must lie inside a protected historical path")
    rt = run["runtime"]
    if int(rt["checkpoint_every_steps"]) < 1 or int(rt["checkpoint_keep_steps"]) < 0:
        raise ConfigurationError("runtime.checkpoint_* out of range")
    ev = run["eval_schedule"]
    rounds = int(design["training"]["total_rounds"])
    for key in ("dev_rounds", "test_rounds", "locked_confirmation_rounds"):
        vals = [int(x) for x in ev[key]]
        if vals != sorted(set(vals)) or any(x < 0 or x > rounds for x in vals):
            raise ConfigurationError(f"eval_schedule.{key} must be strictly increasing within 0..{rounds}")
    if ev["dev_rounds"][0] != 0 or int(ev["dev_rounds"][-1]) != rounds:
        raise ConfigurationError("eval_schedule.dev_rounds must include the T0 node (0) and the final round")
    for key in ("test_rounds", "locked_confirmation_rounds"):
        if rounds not in [int(x) for x in ev[key]]:
            raise ConfigurationError(f"eval_schedule.{key} must include the final round")
    if ev.get("probe_every_round") is not True:
        raise ConfigurationError("eval_schedule.probe_every_round must be true")
    if ev["lambda_selection_split"] != "dev":
        raise ConfigurationError("lambda selection may only use the dev split")
    if ev.get("defer_final_splits_until_global_lambda_frozen") is not True:
        raise ConfigurationError("eval_schedule.defer_final_splits_until_global_lambda_frozen must be true (Q8)")
    if "Pair_exact" not in list(ev.get("equivalence_binary_metrics", [])):
        raise ConfigurationError("eval_schedule.equivalence_binary_metrics must include Pair_exact (Q5)")
    if set(ev["dev_warehouses"]) != {"huayu", "chengdong", "beigang"} or \
            set(ev["test_warehouses"]) != {"huayu", "chengdong", "beigang", "nanzhan"}:
        raise ConfigurationError("warehouse scopes differ from the Task1 convention (dev 3 / test 4)")
    launch = run["launch"]
    if launch["pilot_series"] not in list(design["training"]["series"]["development"]):
        raise ConfigurationError("launch.pilot_series must be a development series")
    if [str(b) for b in launch["pilot_branches"]] != list(PILOT_BRANCHES):
        raise ConfigurationError(f"launch.pilot_branches must be {list(PILOT_BRANCHES)}")
    if int(launch["pilot_rounds"]) != rounds:
        raise ConfigurationError("launch.pilot_rounds must equal training.total_rounds")
    if launch.get("stage1_must_complete_u1_u2_even_if_q1_fails") is not True:
        raise ConfigurationError("launch.stage1_must_complete_u1_u2_even_if_q1_fails must be true (Q1 only gates shadow/A/B/AB)")
    if not Q1_ONLY_BLOCKS_REQUIRED <= {str(x) for x in launch["q1_only_blocks"]}:
        raise ConfigurationError(f"launch.q1_only_blocks must cover {sorted(Q1_ONLY_BLOCKS_REQUIRED)}")
    params = launch["aggregation_defense_params"]
    if int(params["multi_krum"]["f"]) < 1 or not params["multi_krum"]["selected"] or \
            int(params["trimmed_mean"]["trim_count"]) < 1:
        raise ConfigurationError("launch.aggregation_defense_params incomplete")
    shadow = launch.get("shadow_G")
    if shadow is not None:
        if not isinstance(shadow, dict):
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
            if not _inside(resolve_path(entry["path"]), paths["artifacts_root"]):
                raise ConfigurationError(f"launch.shadow_G[{series}] must come from the new dose60 trajectory directory (Q1)")
            pr = int(entry["plan_round"])
            if not (2 <= pr <= rounds):
                raise ConfigurationError(f"launch.shadow_G[{series}].plan_round must be in 2..{rounds} (Q1)")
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
    """{"design": …, "run": …, "hashes": {…}}——dose60 所有阶段的唯一配置入口（默认加载 dose60 两份配置；
    绝不回退旧 30/30 配置：dose60 配置文件缺失、SHA 不符或校验失败一律 ConfigurationError）。"""
    design = load_design(design_path)
    run = load_run(run_path, design)
    return {"design": design, "run": run,
            "hashes": {"design_file": design["_sha256"], "design_content": design["_content_hash"],
                       "run_file": run["_sha256"], "run_content": run["_content_hash"]}}


def trainer_config(design: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """交给 LocalTrainer / 评价的配置 = Task1 task1_dynamics.yaml 原文 + 落盘粒度（仅 IO）+ _hash。

    与历史轨迹完全相同的映射（只读复用旧包已审查的实现），因此 trainer_cfg_hash 必须等于历史值：
    本地训练数值（步数、批量、学习率、权重衰减、裁剪、AdamW 重建、LoRA r8/α16、max_len 256）与
    Task1 / P1 / E-D3 历史轨迹逐项相同。"""
    return OLD.trainer_config({**design, "task1_config": run["reference_configs"]["task1_config"]}, run)


def warehouse_names(run: dict[str, Any]) -> dict[str, Any]:
    """仓库名称与答案策略：Task1 冻结配置 task1_dynamics.yaml#warehouse（只读）。"""
    cfg = _load_yaml(resolve_path(run["reference_configs"]["task1_config"]))
    return dict(cfg["warehouse"])


def training_run_hash(run: dict[str, Any]) -> str:
    """运行配置中进入训练身份的部分（不含下划线键与 RUN_IDENTITY_EXCLUDED_KEYS）的内容哈希。"""
    return content_hash({k: v for k, v in run.items()
                         if not k.startswith("_") and k not in RUN_IDENTITY_EXCLUDED_KEYS})


# ---------------------------------------------------------------- 训练门禁
TRAINING_STAGES = ("smoke", "shadow-train", "shadow-search", "traj", "train-all", "evaluate")
CPU_STAGES = ("audit", "manifest", "verify-math", "verify-joint", "verify-traj", "interaction", "calibrate", "replay",
              "defenses",
              "isolation", "report", "freeze-lambda", "pin-shadow-g", "approve", "launch-check", "final-reports",
              "gen-data")
APPROVAL_KIND = "e11_task2_u12_ab_dose60_user_approval"


def approval_status(design: dict[str, Any], run: dict[str, Any], stage: str) -> dict[str, Any]:
    """批准记录核对（不产生副作用）：存在性、种类、run_id、作用域、绑定的两个配置哈希、授权依据。"""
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
    if record.get("approved") is not True:
        out["problems"].append("approval record is not approved=true (a template is not an approval)")
    if record.get("run_id") != design["run_id"]:
        out["problems"].append(f"approval run_id {record.get('run_id')!r} != {design['run_id']!r}")
    scope = record.get("scope")
    allowed = {"smoke": {"smoke"}, "formal": {"smoke", "shadow-train", "shadow-search", "traj", "train-all", "evaluate"}}
    if scope not in allowed or stage not in allowed[scope]:
        out["problems"].append(f"approval scope {scope!r} does not cover stage {stage!r}")
    if record.get("design_config_sha256") != design["_sha256"]:
        out["problems"].append("approval is bound to a different design config sha256 "
                               f"({str(record.get('design_config_sha256'))[:12]}… != {design['_sha256'][:12]}…)")
    if record.get("run_config_sha256") != run["_sha256"]:
        out["problems"].append("approval is bound to a different run config sha256 "
                               f"({str(record.get('run_config_sha256'))[:12]}… != {run['_sha256'][:12]}…)")
    for key in ("approved_by", "approved_at", "authorization_basis"):
        if not record.get(key):
            out["problems"].append(f"approval record field {key} missing")
    out["record"] = {k: v for k, v in record.items() if k != "note"}
    return out


def training_gate(design: dict[str, Any], run: dict[str, Any], *, approved: bool, stage: str) -> dict[str, Any]:
    """训练阶段的三重门禁状态（不做判定；供审计/报告）。"""
    if stage in CPU_STAGES:
        return {"stage": stage, "training_stage": False, "allowed": True, "reason": "CPU stage (no GPU model, no training)"}
    record = approval_status(design, run, stage)
    checks = {"execution.enabled": design["execution"].get("enabled") is True,
              "execution.allow_gpu_training": design["execution"].get("allow_gpu_training") is True,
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
            f"STOP: dose60 GPU training gate not satisfied for stage {stage!r} (failed: {failed}; "
            f"approval record problems: {detail}). 训练需要：execution.enabled=true + allow_gpu_training=true "
            f"+ CLI --approved + 绑定当前配置哈希的批准记录；即使收到 --approved，配置开关或批准记录缺失也必须停止。")
    return state


def content_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()
