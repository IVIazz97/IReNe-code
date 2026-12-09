"""Image metrics. The definitions follow the meters of PaletteNeRF (nerf/utils.py).

SSIM is reported twice. `ssim` is computed in single precision. `ssim_fp16` uses a target image that
is rounded to half precision, which is what PaletteNeRF's data loader does. The rounding error lowers
the SSIM of smooth regions, by up to 0.03 on the LLFF scenes. The numbers in the paper were computed
this way, so compare them with `ssim_fp16` only.
"""
import lpips
import numpy as np
import torch
from kornia.losses import ssim_loss


class Metrics:
    """PSNR, SSIM and LPIPS (AlexNet) of single images, (H, W, 3) tensors in [0, 1]."""

    def __init__(self, device='cuda'):
        self.device = device
        self.lpips = lpips.LPIPS(net='alex', verbose=False).eval().to(device)

    @torch.no_grad()
    def __call__(self, pred, target, mask=None):
        pred, target = (torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in (pred, target))
        error = (pred - target) ** 2
        out = {'psnr': psnr(error)}
        p, t = (x.permute(2, 0, 1)[None] for x in (pred, target))
        # kornia returns the dissimilarity (1 - SSIM) / 2
        out['ssim'] = 1 - 2 * ssim_loss(p, t, window_size=11).item()
        out['ssim_fp16'] = 1 - 2 * ssim_loss(p, t.half(), window_size=11).item()
        out['lpips'] = self.lpips(t, p, normalize=True).item()
        if mask is not None:
            mask = torch.as_tensor(mask, device=self.device)
            out['psnr_inside'] = psnr(error[mask])
            out['psnr_outside'] = psnr(error[~mask])
        return out


def psnr(squared_error):
    """NaN for an empty selection, e.g. a view in which the edited object is not visible."""
    return (-10 * torch.log10(squared_error.mean())).item()


def average(per_view):
    """Mean of every metric over a list of per-view results. Undefined values (NaN) are left out."""
    return {k: float(np.nanmean([v[k] for v in per_view])) for k in per_view[0]}
