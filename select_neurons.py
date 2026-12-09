"""Find the neurons of a base model that encode diffuse colour.

    python select_neurons.py llff/fern --base output/base/llff/fern --out output/neurons/llff/fern.json
"""
import argparse
import json
import os

import numpy as np

from irene.config import base_dir, load_scene, recolor_dir
from irene.data import Views
from irene.model import RecolorNetwork, build_network, latest_checkpoint, load_base_weights
from irene.sweep import activation_sums, sweep_angles, vote_diffuse


def select(cfg, base, data_root, steps=30, fraction=None, tau_ratio=0.5, tau_min=100.0, view='base', num_views=1):
    # forward-facing scenes are only ever seen from one side
    fraction = fraction or (0.5 if cfg.dataset == 'llff' else 1.0)
    views = Views((recolor_dir if view == 'edit' else base_dir)(data_root, cfg.name), 'train', cfg)
    # evenly spread over the training views, the first one if num_views is 1
    index = np.unique(np.linspace(0, len(views) - 1, num_views).astype(int)) if num_views > 1 else [0]
    model = build_network(cfg, RecolorNetwork, variant='last_layer')
    load_base_weights(model, latest_checkpoint(base), cfg.iters)
    model.cuda()
    angles = sweep_angles(steps, fraction)
    sums = [activation_sums(model, views, int(i), cfg, angles) for i in index]
    diffuse, view_dependent = vote_diffuse(sums, tau_ratio, tau_min)
    return {
        'scene': cfg.name, 'views': [views.names[i] for i in index], 'height': views.H, 'width': views.W,
        'tau_ratio': tau_ratio, 'tau_min': tau_min, 'angles_deg': np.rad2deg(angles).round(3).tolist(),
        'diffuse': diffuse, 'view_dependent': view_dependent, 'activation_sums': [s.round(3).tolist() for s in sums],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene')
    parser.add_argument('--base', required=True, help="output folder of main_nerf.py")
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--out', required=True, help="json file")
    parser.add_argument('--sweep_steps', type=int, default=30)
    parser.add_argument('--sweep_fraction', type=float, help="part of the circle, default: 0.5 for llff, else 1")
    parser.add_argument('--tau_ratio', type=float, default=0.5, help="largest std / mean of a diffuse neuron")
    parser.add_argument('--tau_min', type=float, default=100, help="smallest activation sum of a diffuse neuron")
    parser.add_argument('--view', choices=['base', 'edit'], default='base',
                        help="sweep training views of the base model (default), or the edited view")
    parser.add_argument('--num_views', type=int, default=1,
                        help="sweep several training views and let them vote, default: only the first one")
    args = parser.parse_args()

    result = select(load_scene(args.scene), args.base, args.data_root, args.sweep_steps, args.sweep_fraction,
                    args.tau_ratio, args.tau_min, args.view, args.num_views)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f)
    print(f"{args.scene}: {len(result['diffuse'])} diffuse, {len(result['view_dependent'])} view-dependent neurons")


if __name__ == '__main__':
    main()
