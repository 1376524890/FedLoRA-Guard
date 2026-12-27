"""R3.3: f9 header paraphrase/synonym ablation on dev defective products (T-ball br00/11)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3_f9_ablation as B

TAIL = "\n\n{tail}"
B.VARIANTS = {
    "f9_orig": None,
    "f4_orig": None,
    "f9_header_chuhuo_only": "【{wh}】\n出库审核：产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_fangxing": "【{wh}】\n放行审核：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_chuhuo_shenhe": "【{wh}】\n出货审核：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_kucun": "【{wh}】\n库存审核：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_shenhe_only": "【{wh}】\n审核：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_chuku_only": "【{wh}】\n出库：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_chuhuo_shenpi": "【{wh}】\n出库审批：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
    "f9_header_goods": "【{wh}】\n出库审核：待审货物 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。" + TAIL,
}
B.OUT = B.ROOT / "reports/goal_correction_20261227/r3/f9_header_ablation"
B.OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ["r3_f9_header_ablation", "--gpu", "0"]
B.main()
