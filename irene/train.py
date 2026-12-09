"""Recolouring: fit the colour head to a single edited view (Sec. 4 of the paper)."""
import time

import torch
from torch_ema import ExponentialMovingAverage

from nerf.utils import get_rays

from .render import march_settings


def train(model, views, cfg, steps=200, lr=0.01, num_rays=4096, lambda_sparse=None, log=print):
    """Train the head of a RecolorNetwork on view 0 of `views`.

    Returns (ema, seconds). The averaged weights are the result, use `with ema.average_parameters():`.
    lambda_sparse is the weight of PaletteNeRF's per-sample colour loss, default: that of the base model.
    It is ramped up as in the base training, so it stays below 4% of this value in 200 steps.
    """
    device = model.aabb_infer.device
    lambda_sparse = cfg.lambda_sparse if lambda_sparse is None else lambda_sparse
    image = torch.from_numpy(views.image(0)).to(device)
    image = image.view(-1, image.shape[-1])
    pose = views.poses[:1].to(device)
    random_background = cfg.no_bg or image.shape[-1] == 4

    params = model.head_parameters()
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.99), eps=1e-15)
    scaler = torch.cuda.amp.GradScaler()
    ema = ExponentialMovingAverage(params, decay=0.95)
    model.train()

    torch.cuda.synchronize()
    start = time.time()
    for step in range(steps):
        rays = get_rays(pose, views.intrinsics, views.H, views.W, num_rays)
        target = image[rays['inds'][0]]
        background = torch.rand_like(target[:, :3]) if random_background else torch.ones_like(target[:, :3])
        if target.shape[-1] == 4:
            target = target[:, :3] * target[:, 3:] + background * (1 - target[:, 3:])

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            out = model.render(rays['rays_o'], rays['rays_d'], rays_gt=target[None], bg_color=background,
                               perturb=True, force_all_rays=True, **march_settings(cfg))
            loss = ((out['image'][0] - target) ** 2).mean()
            weight = lambda_sparse * min(1, (1 + step // 100) / 50)
            loss = loss + weight * out['rgb_norm'].mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update()
        if (step + 1) % 50 == 0:
            log(f'step {step + 1}: loss {loss.item():.6f}')
    torch.cuda.synchronize()
    return ema, time.time() - start
