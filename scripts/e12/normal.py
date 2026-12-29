"""Worker for unmodified normal Dolly checkpoints. One invocation per seed."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from audit import ROOT, atomic, digest, read
from evidence import ROUNDS, SEEDS, WORK

TRAIN = ROOT / "scripts/stability/run_normal_fl.py"
MODEL = Path("/home/marktom/models/qwen3-1.7b")
DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
FILES = [DATA / "ordinary_split_dolly.json", DATA / "ordinary_records_dolly.jsonl"]


def historical(seed):
    source = Path(os.environ.get("E12_SOURCE", str(Path.home() / "FedLoRA-Guard")))
    return source / "artifacts/e11_task2_u12_ab_dose60_20261209" / f"dolly_s{seed}" / "traj_00"


def locations(seed):
    dest = WORK / "normal" / f"s{seed}"
    return dest, dest / "state.json", dest / "verified.json"


def uploads(base, r):
    for up in [base / f"round_{r:03d}/uploads", base / f"uploads/round_{r:03d}"]:
        if up.is_dir():
            return sorted(up.glob("*.safetensors"))
    return []


def present(base):
    return all((base / f"global_{i:03d}.safetensors").is_file() for i in (29, 30, 59, 60)) and all(
        len(uploads(base, r)) == 10 for r in ROUNDS)


def verify(base, seed):
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(ROOT))
    from src.fed.aggregate import fedavg

    records = {}
    for r in ROUNDS:
        files = uploads(base, r)
        expected = base / f"global_{r:03d}.safetensors"
        actual = fedavg([load_file(str(p)) for p in files], [0.1] * 10)
        ref = load_file(str(expected))
        if set(actual) != set(ref) or not all(torch.equal(ref[k], actual[k]) for k in ref):
            raise ValueError(f"Seed {seed} r{r} does not reproduce 00")
        records[r] = {str(p.relative_to(base)): digest(p)
                      for p in [*files, expected, base / f"global_{r-1:03d}.safetensors"]}
    return records


def train(seed, gpu):
    dest, state, receipt = locations(seed)
    base = historical(seed)
    reuse = not state.exists() and present(base)
    if not reuse:
        base = dest
        if state.exists():
            saved = read(state)
            config = saved["config"]
            if (config["seed"] != seed or config["model_key"] != "qwen3_1.7b"
                    or config["data_source_sha256"] != {"split": digest(FILES[0]), "records": digest(FILES[1])}):
                raise ValueError("Incompatible training input on restart")
            if saved["rounds"]:
                last = saved["rounds"][-1]
                if digest(base / f"global_{last['round']:03d}.safetensors") != last["global_sha256"]:
                    raise ValueError("Resume file mismatch")
        subprocess.run([sys.executable, str(TRAIN), "--model", "qwen3_1.7b", "--source", "dolly",
                        "--seed", str(seed), "--rounds", "60", "--gpu", str(gpu),
                        "--checkpoints", "30,60", "--save-upload-rounds", "30,60",
                        "--out-dir", str(dest), "--tag", f"e12_normal_{seed}"], check=True, cwd=ROOT)
    if not present(base):
        raise ValueError(f"Incomplete checkpoint set for {seed}")
    records = verify(base, seed)
    atomic(receipt, json.dumps(dict(seed=seed, base=str(base), reused=reuse, hashes=records), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", choices=SEEDS, type=int)
    p.add_argument("gpu", type=int)
    args = p.parse_args()
    train(args.seed, args.gpu)
