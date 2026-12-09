"""Render the evaluation views of a scene and compute PSNR, SSIM and LPIPS.

    # recoloured model against the edited views
    python evaluate.py llff/fern --base output/base/llff/fern --recolor output/irene/seed0/llff/fern
    # base model against the original views ("INGP (ref)" in the paper)
    python evaluate.py llff/fern --base output/base/llff/fern

The results are written to metrics.json in the folder of the model.
"""
import argparse
import json
import os

import cv2
import numpy as np

from irene.config import base_dir, load_scene, recolor_dir
from irene.data import Views, edit_mask, on_white
from irene.metrics import Metrics, average
from irene.model import build_network, latest_checkpoint, load_base_weights
from irene.render import render_view
from recolor import load_recolored


def save_png(path, image):
    image = (image.clamp(0, 1) * 255).round().byte().cpu().numpy()
    cv2.imwrite(path, image if image.ndim == 2 else image[..., ::-1])


def evaluate(model, views, cfg, metrics, target='image', save=None, alpha=False):
    """Average metrics and per-view metrics. target is 'image' or 'original' (the view before the edit)."""
    per_view = []
    if save:
        os.makedirs(save, exist_ok=True)
    for i, name in enumerate(views.names):
        pred = render_view(model, views, i, cfg)
        truth = on_white(getattr(views, target)(i))
        mask = edit_mask(truth, views.original(i)) if target == 'image' and views.has_original else None
        per_view.append(metrics(pred, truth, mask))
        if save:
            save_png(os.path.join(save, f'{name}.png'), pred)
            if alpha:
                save_png(os.path.join(save, f'{name}_alpha.png'), render_view(model, views, i, cfg, alpha=True))
    return {**average(per_view), 'views': dict(zip(views.names, per_view))}


def reference_views(cfg, data_root):
    """Unedited evaluation views, and which image of them to compare with."""
    if cfg.dataset == 'blender':
        return Views(base_dir(data_root, cfg.name), 'test', cfg), 'image'
    return Views(recolor_dir(data_root, cfg.name), 'test', cfg), 'original'


def load_base(cfg, base):
    model = build_network(cfg)
    load_base_weights(model, latest_checkpoint(base), cfg.iters)
    return model.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene')
    parser.add_argument('--base', required=True, help="output folder of main_nerf.py")
    parser.add_argument('--recolor', help="output folder of recolor.py")
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--save_images', action='store_true', help="also save the renderings and soft segmentations")
    args = parser.parse_args()

    cfg = load_scene(args.scene)
    out = args.recolor or args.base
    images = os.path.join(out, 'renders') if args.save_images else None
    if args.recolor:
        model, checkpoint = load_recolored(cfg, args.base, os.path.join(args.recolor, 'recolor.pth'))
        info = {k: checkpoint[k] for k in ('scene', 'variant', 'seed', 'seconds', 'edit_view')}
        result = evaluate(model, Views(recolor_dir(args.data_root, cfg.name), 'test', cfg), cfg, Metrics(),
                          save=images, alpha=model.alpha_net is not None)
    else:
        info = {'scene': cfg.name, 'variant': 'base'}
        views, target = reference_views(cfg, args.data_root)
        result = evaluate(load_base(cfg, args.base), views, cfg, Metrics(), target, save=images)
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump({**info, **result}, f, indent=1)
    print(args.scene, info['variant'], ' '.join(f'{k} {v:.3f}' for k, v in result.items() if np.isscalar(v)))


if __name__ == '__main__':
    main()
