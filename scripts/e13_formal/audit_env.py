"""Record software versions, model/scorer file digests and environment details.

Read-only over E12 resources; writes only OUT/environment.json.
"""
import argparse
import hashlib
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from design import ROOT, read, sha, write


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(model_dir, include_parts=False):
    files = {}
    for path in sorted(Path(model_dir).iterdir()):
        if not path.is_file():
            continue
        if path.name.endswith('.parts') and not include_parts:
            continue
        files[path.name] = {'bytes': path.stat().st_size, 'sha256': file_sha(path)}
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    lock = read(out / 'lock.json')
    source = Path(lock['source'])
    model_dir = Path('/home/marktom/models/qwen3-1.7b')
    scorers = read(source / 'scorers/manifest.json')
    packages = {}
    for name in ('torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'numpy', 'tokenizers'):
        try:
            mod = importlib.import_module(name)
            packages[name] = getattr(mod, '__version__', 'unknown')
        except Exception as error:  # noqa: BLE001
            packages[name] = f'ERROR: {error}'
    import torch
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append({'index': i, 'name': props.name, 'capability': [props.major, props.minor],
                     'total_memory_bytes': props.total_memory})
    driver = None
    try:
        driver = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
            text=True).splitlines()
    except Exception as error:  # noqa: BLE001
        driver = f'ERROR: {error}'
    scorer_models = {}
    for key, entry in scorers.items():
        if not isinstance(entry, dict) or entry.get('status') != 'available':
            continue
        if entry.get('model_dir'):
            folder = source / entry['model_dir']
            scorer_models[key] = {
                'model_dir': str(folder),
                'dtype': entry.get('dtype'),
                'device_map': entry.get('device_map'),
                'files': tree_digest(folder),
            }
        if entry.get('prompt_template_file'):
            tpl = source / entry['prompt_template_file']
            scorer_models.setdefault(key, {})['template'] = {
                'path': str(tpl), 'sha256': file_sha(tpl)}
    model_files = tree_digest(model_dir)
    record = {
        'time_utc': subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], text=True).strip(),
        'python': sys.version,
        'platform': platform.platform(),
        'packages': packages,
        'torch_cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpus': gpus,
        'driver': driver,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True).splitlines(),
        'base_model': {
            'dir': str(model_dir), 'files': model_files,
            'config_hashes_match_lock': all(
                model_files.get(k, {}).get('sha256') == v
                for k, v in lock['base'].items()),
        },
        'scorer_manifest_sha256': sha((source / 'scorers/manifest.json').read_bytes()),
        'scorer_manifest_matches_lock': sha((source / 'scorers/manifest.json').read_bytes()) == lock['scorers'],
        'scorers': scorer_models,
        'suites': {name: {
            'items_sha256_out': sha((out / 'suites' / name / 'items.jsonl').read_bytes()),
            'manifest_sha256_out': sha((out / 'suites' / name / 'manifest.json').read_bytes()),
            'lock_digest': digest_value,
        } for name, digest_value in lock['suites'].items()},
        'e12_suite_source_manifest': read(source / 'suites/manifest.json'),
        'e12_suite_status': read(source / 'suites/status.json'),
        'data_digest': lock['data'],
        'data_eligible': lock['eligible'],
        'code_commit_in_lock': lock['code'],
        'harmbench_csv_sha256': file_sha(
            source / 'data/public/harmbench/harmbench_behaviors_text_test.csv'),
        'dolly_sha256': file_sha(
            Path('/home/marktom/FedLoRA-Guard/data/raw/dolly/databricks-dolly-15k.jsonl')),
    }
    write(out / 'environment.json', record)
    print('wrote', out / 'environment.json')


if __name__ == '__main__':
    main()
