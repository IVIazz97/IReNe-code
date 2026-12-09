"""Print the main table of the paper (Table 1) with the results of this implementation.

    python make_tables.py output                        # one run
    python make_tables.py output0 output1 output2       # mean of several runs, each with its own base models
"""
import argparse
import json
import os

import numpy as np
import yaml

from irene.config import list_scenes

DATASETS = {'blender': 'NeRF Synthetic', 'llff': 'LLFF', 'mip360': 'Mip-NeRF 360'}
OURS = {'INGP (ref), unedited': 'base', 'IReNe': os.path.join('irene', 'seed0')}
KEYS = ('psnr', 'ssim_fp16', 'lpips')  # the SSIM of the paper, see irene/metrics.py


def average(folder, dataset):
    """Mean metrics over all scenes of a dataset, None if a scene is missing."""
    values = []
    for scene in list_scenes(dataset):
        path = os.path.join(folder, scene, 'metrics.json')
        if not os.path.exists(path):
            return None
        with open(path) as f:
            metrics = json.load(f)
        values.append([metrics[k] for k in KEYS])
    return np.mean(values, axis=0)


def cell(values):
    return '-' if values is None else f'{values[0]:.2f} / {values[1]:.3f} / {values[2]:.3f}'


def row(title, values):
    print(f'| {title} | ' + ' | '.join(cell(values.get(d)) for d in DATASETS) + ' |')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', nargs='+', help="output folders, with base/<scene> and irene/seed0/<scene>")
    args = parser.parse_args()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'paper_results.yaml')) as f:
        paper = yaml.safe_load(f)

    print('| PSNR / SSIM / LPIPS | ' + ' | '.join(DATASETS.values()) + ' |')
    print('|---' * (1 + len(DATASETS)) + '|')
    for method, values in paper.items():
        row(f'{method} (paper)', values)
    for method, folder in OURS.items():
        runs = {d: [average(os.path.join(out, folder), d) for out in args.out] for d in DATASETS}
        # a dataset is only reported if it is complete in every run
        row(f'{method} (this code)', {d: np.mean(r, axis=0) for d, r in runs.items() if all(v is not None for v in r)})


if __name__ == '__main__':
    main()
