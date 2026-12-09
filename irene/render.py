"""Rendering of whole views. The same ray-marching settings are used for training and neuron selection."""
import torch

from nerf.utils import get_rays


def march_settings(cfg):
    return dict(dt_gamma=cfg.dt_gamma, max_steps=cfg.max_steps)


@torch.no_grad()
def render_view(model, views, i, cfg, alpha=False):
    """Image of view i on white as a (H, W, 3) tensor, or the (H, W) soft segmentation."""
    device = model.aabb_infer.device
    model.eval()
    rays = get_rays(views.poses[i:i + 1].to(device), views.intrinsics, views.H, views.W)
    model.show_alpha = alpha
    with torch.cuda.amp.autocast():
        out = model.render(rays['rays_o'], rays['rays_d'], bg_color=0 if alpha else 1, perturb=False, **march_settings(cfg))
    model.show_alpha = False
    image = out['image'].float().view(views.H, views.W, 3)
    return image[..., 0] if alpha else image
