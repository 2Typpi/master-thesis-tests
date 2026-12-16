import argparse

from .build_cache import GRASP_PROMPTS, build
from .cache import CACHE_NAME
from .experiment import experiment, smoke
from .visualize import viz
from .masks import DEFAULT_CKPT, DEFAULT_CROP


def main():
    ap = argparse.ArgumentParser(prog='python -m sam_stage', description='MobileSAM masks for grasp pixels')
    ap.add_argument('--mode', choices=['smoke', 'experiment', 'results', 'viz'], required=True)
    ap.add_argument('results', nargs='?', help='results JSONL of a VLM run (mode results)')
    ap.add_argument('--scenes-dir', default='data/scenes_v2')
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: every --stride-th scene)')
    ap.add_argument('--stride', type=int, default=5, help='use every N-th scene when --scenes is not given (default 5 = 30 scenes)')
    ap.add_argument('--n', type=int, default=4, help='random cable pixels per scene')
    ap.add_argument('--crop', type=int, default=DEFAULT_CROP, help='crop size for smoke')
    ap.add_argument('--crops', type=int, nargs='+', default=[0, 256, 320, 480], help='experiment: crop sizes, 0 = full image')
    ap.add_argument('--ckpt', default=str(DEFAULT_CKPT))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='viz: output folder (default /tmp/sam_viz); smoke: write overlay crops (red = mask, blue = cable pixels SAM missed) to this folder')
    ap.add_argument('--csv', default=None, help='experiment: write every sample to this CSV')
    ap.add_argument('--prompts', nargs='*', default=list(GRASP_PROMPTS), help='results: prompts to cache (default P1-P4)')
    ap.add_argument('--cache-name', default=CACHE_NAME, help='results: folder per scene')
    ap.add_argument('--size', type=int, default=960, help='results: image side in px (scenes are square)')
    ap.add_argument('--dry-run', action='store_true', help='results: only count the pixels, no SAM')
    ap.add_argument('--sample', type=int, default=12, help='viz: number of random rows (0 = all selected)')
    ap.add_argument('--cols', type=int, default=4, help='viz: tiles per row')
    a = ap.parse_args()
    if a.mode in ('results', 'viz') and not a.results:
        ap.error('modes results and viz need the results JSONL')
    if a.mode == 'smoke' and a.scenes is None:
        a.scenes = [0]
    {'smoke': smoke, 'experiment': experiment, 'results': build, 'viz': viz}[a.mode](a)


if __name__ == '__main__':
    main()
