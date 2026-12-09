"""Recolour a base model from a single edited view.

    python recolor.py llff/fern --base output/base/llff/fern --neurons output/neurons/llff/fern.json \\
        --out output/irene/seed0/llff/fern
"""
import argparse
import json
import os

import torch

from irene.config import load_scene, recolor_dir
from irene.data import Views
from irene.model import VARIANTS, RecolorNetwork, build_network, latest_checkpoint, load_base_weights
from irene.train import train
from nerf.utils import seed_everything


def recolor(cfg, base, data_root, variant='irene', neurons=None, seed=0, **kwargs):
    """Train one variant. Returns the model, the averaged weights and the checkpoint to save."""
    seed_everything(seed)
    views = Views(recolor_dir(data_root, cfg.name), 'train', cfg)
    model = build_network(cfg, RecolorNetwork, variant=variant, neurons=neurons)
    load_base_weights(model, latest_checkpoint(base), cfg.iters)
    ema, seconds = train(model.cuda(), views, cfg, **kwargs)
    raw = model.head_state()
    with ema.average_parameters():
        averaged = model.head_state()
    return model, ema, {'scene': cfg.name, 'variant': variant, 'seed': seed, 'seconds': seconds,
                        'edit_view': views.names[0], 'head': averaged, 'head_raw': raw}


def load_recolored(cfg, base, path, raw=False):
    """Model of a checkpoint written by this script."""
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint['scene'] != cfg.name:
        raise ValueError(f"{path} belongs to {checkpoint['scene']}, not to {cfg.name}")
    head = checkpoint['head_raw' if raw else 'head']
    neurons = head['neurons'].tolist() if checkpoint['variant'] == 'irene' else None
    model = build_network(cfg, RecolorNetwork, variant=checkpoint['variant'], neurons=neurons)
    load_base_weights(model, latest_checkpoint(base), cfg.iters)
    model.load_state_dict({**model.state_dict(), **head})
    return model.cuda(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene')
    parser.add_argument('--base', required=True, help="output folder of main_nerf.py")
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--out', required=True, help="output folder")
    parser.add_argument('--variant', choices=VARIANTS, default='irene')
    parser.add_argument('--neurons', help="output of select_neurons.py, needed by the variant irene")
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--num_rays', type=int, default=4096)
    parser.add_argument('--lambda_sparse', type=float, help="weight of the per-sample colour loss, 0 turns it off")
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    neurons = None
    if args.variant == 'irene':
        if not args.neurons:
            parser.error('--variant irene needs --neurons')
        with open(args.neurons) as f:
            selection = json.load(f)
        if selection['scene'] != args.scene:
            parser.error(f"{args.neurons} belongs to {selection['scene']}")
        neurons = selection['diffuse']
    _, _, checkpoint = recolor(load_scene(args.scene), args.base, args.data_root, args.variant, neurons, args.seed,
                               steps=args.steps, lr=args.lr, num_rays=args.num_rays, lambda_sparse=args.lambda_sparse)
    os.makedirs(args.out, exist_ok=True)
    torch.save(checkpoint, os.path.join(args.out, 'recolor.pth'))
    print(f"{args.scene} ({args.variant}): {checkpoint['seconds']:.1f} s")


if __name__ == '__main__':
    main()
