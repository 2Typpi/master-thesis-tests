"""Reproducibility check: regenerate scenes from the frozen manifest in a fresh output dir and compare byte-for-byte.

    $PY -m vlm_eval.check_repro --scenes 0 1 2 --workers 4
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config as C

FILES = ('rgb.png', 'instance.npy', 'segment.npy', 'depth.npy', 'gt.json')


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--ref', default=C.DATA_DIR)
    a = ap.parse_args()
    plan = json.loads((Path(C.MANIFEST_DIR) / 'plan.json').read_text())['scenes']
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, '-m', 'vlm_eval.generate_scenes', '--out', tmp, '--scenes', *map(str, a.scenes),
                        '--workers', str(a.workers), '--verify'], check=True)
        bad = 0
        for i in a.scenes:
            sid = plan[i]['scene_id']
            for f in FILES:
                x, y = Path(a.ref) / sid / f, Path(tmp) / sid / f
                if f == 'gt.json':  # wall_s differs between runs by design
                    gx, gy = json.loads(x.read_text()), json.loads(y.read_text())
                    gx.pop('wall_s'), gy.pop('wall_s')
                    same = gx == gy
                else:
                    same = sha(x) == sha(y)
                bad += (not same)
                print(f"{'OK  ' if same else 'DIFF'} {sid}/{f}")
    print('REPRODUCIBLE' if not bad else f'{bad} files differ')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
