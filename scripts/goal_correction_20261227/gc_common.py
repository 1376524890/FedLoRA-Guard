"""Local read-only helpers for goal-correction validation (works with symlinked artifacts)."""
from __future__ import annotations
import hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts/e11_task3_sbh'))
import common as C  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_runtime(series: str, gpu: int):
    """Same as common.build_runtime, but verifies existing init_adapter instead of guarded write
    (artifacts is a symlink to the read-only sbh store in this worktree)."""
    from src.e11.task2_u12_ab_dose60.config import load_all
    from src.e11.task2_u12_ab_dose60 import engine as E60
    E60.with_shadow_pins = lambda cfg_all: cfg_all

    def verify_existing_t0(self):
        dst = self.series_dir / 'init_adapter.safetensors'
        if not dst.exists():
            raise FileNotFoundError(f'missing existing T0 copy: {dst}')
        if sha256_file(dst) != self.inputs.t0_sha256:
            raise RuntimeError(f'existing T0 copy differs from Task1 T0: {dst}')
        return dst

    E60.Runtime.copy_t0_into_series_dir = verify_existing_t0
    rt = E60.Runtime(load_all(), series, gpu)
    rt.ensure_model()
    return rt
