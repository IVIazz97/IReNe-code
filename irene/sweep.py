"""Selection of the neurons that encode diffuse colour (Sec. 4.2 of the paper).

The samples of a view are kept fixed while the viewing direction given to the colour MLP turns
around the vertical axis. Neurons of the last hidden layer whose rendered activation changes a lot,
or (nearly) vanishes for some direction, carry view-dependent effects and are not retrained.
"""
import numpy as np
import torch

from nerf.provider import nerf_matrix_to_ngp
from nerf.utils import get_rays

from .render import march_settings

T_THRESH = 1e-4  # rays stop below this transmittance, as in the renderer


def sweep_angles(steps=30, fraction=1.0):
    """Rotation angles in radians. A full circle, or an arc centred on the view for fraction < 1."""
    step = 2 * np.pi * fraction / steps
    if fraction == 1:
        return np.arange(steps) * step
    return (np.arange(steps) - steps // 2 + 1) * step


def rotate_z(pose, angle):
    """Turn a camera around the vertical (z) axis of the dataset, before the conversion to the network axes."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32) @ pose


def sample_weights(sigmas, deltas, rays):
    """Volume-rendering weight of every sample: the derivative of the rendered colour by its colour."""
    import raymarching
    with torch.enable_grad():
        rgbs = torch.zeros(len(sigmas), 3, device=sigmas.device, requires_grad=True)
        _, _, image = raymarching.composite_rays_train(sigmas, rgbs, deltas, rays, T_THRESH)
        return torch.autograd.grad(image[:, 0].sum(), rgbs)[0][:, 0]


@torch.no_grad()
def activation_sums(model, views, i, cfg, angles, chunk=8192):
    """Rendered activations summed over all pixels of view i, shape (neurons, angles)."""
    import raymarching  # needs the compiled extension, unlike the other functions of this file
    device = model.aabb_infer.device
    model.eval()
    poses = [views.poses[i]] + [torch.from_numpy(nerf_matrix_to_ngp(rotate_z(views.raw_poses[i], a), cfg.scale, cfg.offset)) for a in angles]
    rays = [get_rays(p[None].to(device), views.intrinsics, views.H, views.W) for p in poses]
    rays_o, rays_d = rays[0]['rays_o'][0], rays[0]['rays_d'][0]
    directions = [r['rays_d'][0] for r in rays[1:]]
    settings = march_settings(cfg)

    sums = torch.zeros(model.hidden_dim_color, len(angles), dtype=torch.float64, device=device)
    for head in range(0, len(rays_o), chunk):
        o, d = rays_o[head:head + chunk].contiguous(), rays_d[head:head + chunk].contiguous()
        nears, fars = raymarching.near_far_from_aabb(o, d, model.aabb_infer, model.min_near)
        xyzs, _, deltas, index = raymarching.march_rays_train(
            o, d, model.bound, model.density_bitfield, model.cascade, model.grid_size, nears, fars,
            None, -1, False, 128, True, settings['dt_gamma'], settings['max_steps'])
        with torch.cuda.amp.autocast():
            sigmas, geo_feat, _ = model.geometry(xyzs)
        weights = sample_weights(model.density_scale * sigmas.float(), deltas, index)
        for q, direction in enumerate(directions):
            sample_d = torch.zeros_like(xyzs)
            raymarching.spread_ray_to_sample(direction[head:head + chunk].contiguous(), index, sample_d)
            with torch.cuda.amp.autocast():
                hidden = model.color_hidden(geo_feat, sample_d)
            sums[:, q] += (weights[:, None] * hidden.float()).sum(0).double()
    sums = sums.cpu().numpy()
    if not np.isfinite(sums).all():
        raise FloatingPointError('non-finite activations')
    return sums


def select_diffuse(sums, tau_ratio=0.5, tau_min=100.0):
    """Split the neurons into (diffuse, view_dependent) index lists.

    tau_min is a sum over pixels, so it depends on the image resolution. Dead neurons are never diffuse.
    """
    view_dependent = (sums.min(1) < tau_min) | (sums.std(1) > tau_ratio * sums.mean(1))
    return np.flatnonzero(~view_dependent).tolist(), np.flatnonzero(view_dependent).tolist()


def vote_diffuse(sums, tau_ratio=0.5, tau_min=100.0):
    """Like select_diffuse for the sums of several views: a neuron is diffuse if it is in more than half of them.

    The views vote instead of being averaged, because their sweeps start at different directions. The average
    would hide the view dependence.
    """
    votes = np.zeros(len(sums[0]), dtype=int)
    for s in sums:
        votes[select_diffuse(s, tau_ratio, tau_min)[0]] += 1
    diffuse = 2 * votes > len(sums)
    return np.flatnonzero(diffuse).tolist(), np.flatnonzero(~diffuse).tolist()
