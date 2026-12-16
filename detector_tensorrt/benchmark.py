#!/usr/bin/env python3
"""YOLO11n: prepare data, rebuild engines, evaluate, benchmark, and plot."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'evaluation')]
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.cache/ultralytics'))
from workflow.common import TAGS, digest, write_json


def child(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as f:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT/'benchmark.py'), *map(str, args)],
                                   cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True)
            f.write(line)
        if process.wait():
            raise RuntimeError(f'Command failed. See {log}')


def all_runs(args):
    from workflow.data import prepare
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.label):
        raise ValueError('Use only letters, digits, underscores or hyphens in --label')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    run = ROOT/'results'/f'{args.label}-{stamp}'
    run.mkdir(parents=True, exist_ok=False)
    print(f'Run folder: {run}', flush=True)
    code = {str(p.relative_to(ROOT)): digest(p) for pattern in ('*.py', '*.sh', '*.txt')
            for p in ROOT.rglob(pattern) if not any(x in p.relative_to(ROOT).parts for x in
                                                   ('.venv', 'data', 'models', 'results', '.git', '.cache'))}
    write_json(run/'protocol.json', {'label': args.label, 'created_utc': stamp, 'smoke': args.smoke,
        'runs': 1 if args.smoke else 5, 'minimum_frames': 1000, 'minimum_seconds': 30,
        'preload': 300, 'imgsz': 640, 'rect': False, 'batch': 1, 'accuracy_conf': .001,
        'perf_conf': .25, 'iou': .7, 'max_det': 300, 'tf32': False, 'code_sha256': code,
        'note': 'Desktop validation; separate from laptop results. Smoke mode is not a report experiment.'})
    child(['doctor', '--out', run], run/'doctor.log')
    prepare(args.calibration_dir)
    shutil.copy2(ROOT/'data/manifest.json', run/'data_manifest.json')
    for tag in TAGS[2:]:
        child(['worker', 'export', '--tag', tag, '--run', run], run/f'export-{tag}.log')
    for tag in TAGS:
        cmd = ['worker', 'accuracy', '--tag', tag, '--run', run]
        if args.smoke:
            cmd += ['--limit', 20]
        child(cmd, run/f'accuracy-{tag}.log')
    for repeat in range(1, (1 if args.smoke else 5) + 1):
        for offset in range(4):
            tag = TAGS[(repeat-1+offset) % 4]
            child(['worker', 'perf', '--tag', tag, '--run', run, '--repeat', repeat],
                  run/'logs'/f'{tag}-{repeat}.log')
            time.sleep(10)
    child(['report', '--run', run], run/'report.log')
    (ROOT/'results/LATEST').write_text(str(run)+'\n', encoding='utf-8')
    print(f'Complete: {run}\nOpen figures/ and summary.csv. Energy validity is listed per configuration.', flush=True)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor', help='Check clocks, GPU, TensorRT and record environment')
    doctor.add_argument('--out', type=Path)
    data = sub.add_parser('data', help='Download/verify model, COCO and calibration data')
    data.add_argument('--calibration-dir', type=Path)
    run = sub.add_parser('all', help='Run the complete comparison in a fresh timestamped folder')
    run.add_argument('--label', default='desktop-rtx4060')
    run.add_argument('--calibration-dir', type=Path)
    run.add_argument('--smoke', action='store_true', help='20-image accuracy and one repetition; not report quality')
    report = sub.add_parser('report', help='Regenerate plots without a GPU')
    report.add_argument('--run', type=Path, required=True)
    worker = sub.add_parser('worker', help='Individual stage for troubleshooting')
    worker.add_argument('stage', choices=('export', 'accuracy', 'perf'))
    worker.add_argument('--tag', choices=TAGS, required=True)
    worker.add_argument('--run', type=Path, required=True)
    worker.add_argument('--repeat', type=int, default=1)
    worker.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.command == 'doctor':
        from workflow.health import doctor
        out = args.out or ROOT/'results'/('doctor-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        out.mkdir(parents=True, exist_ok=True)
        doctor(out)
    elif args.command == 'data':
        from workflow.data import prepare
        prepare(args.calibration_dir)
    elif args.command == 'all':
        all_runs(args)
    elif args.command == 'report':
        from workflow.plots import report
        report(args.run.resolve())
    else:
        from workflow.worker import accuracy, build_export, perf
        run = args.run.resolve()
        if args.stage == 'export':
            if args.tag not in TAGS[2:]:
                p.error('Only TensorRT tags can be exported')
            build_export(args.tag, run)
        elif args.stage == 'accuracy':
            accuracy(args.tag, run, args.limit)
        else:
            perf(args.tag, run, args.repeat)


if __name__ == '__main__':
    main()
