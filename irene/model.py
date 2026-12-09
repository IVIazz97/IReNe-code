"""The recolouring network: a frozen base model with a small trainable colour head."""
import copy
import glob
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from activation import trunc_exp
from nerf.network import NeRFNetwork

VARIANTS = ('irene', 'soft_seg', 'last_layer', 'full_mlp')


def latest_checkpoint(folder):
    """Last checkpoint written by main_nerf.py in an output folder."""
    files = sorted(glob.glob(os.path.join(folder, 'checkpoints', 'ngp_ep*.pth')))
    if not files:
        raise FileNotFoundError(f'no checkpoint of a base model in {folder}')
    return files[-1]


def build_network(cfg, cls=NeRFNetwork, **kwargs):
    """Instant-NGP network (or a subclass) with the settings of a scene."""
    return cls(encoding='hashgrid', bound=cfg.bound, cuda_ray=True, density_scale=1, min_near=cfg.min_near,
               density_thresh=cfg.density_thresh, bg_radius=0, filter_close_point=cfg.filter_close_point, **kwargs)


def load_base_weights(model, path, iters=None):
    """Load a base checkpoint. Everything but the new colour head must be in it, also the density grid.

    `iters` is the expected length of the training, to notice an interrupted one.
    """
    checkpoint = torch.load(path, map_location='cpu')
    if iters and checkpoint['global_step'] < iters:
        warnings.warn(f"{path} was trained for {checkpoint['global_step']} of {iters} iterations")
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
    new = set(model.head_keys()) if isinstance(model, RecolorNetwork) else set()
    if unexpected or set(missing) != new:
        raise RuntimeError(f'{path} does not fit: missing {sorted(set(missing) - new)}, unexpected {unexpected}')
    if isinstance(model, RecolorNetwork):
        model.reset_head()


class RecolorNetwork(NeRFNetwork):
    """Base network whose colour is edited.

    variant     trained part
    irene       columns of the last colour layer that belong to diffuse neurons + soft segmentation
    soft_seg    the whole last colour layer + soft segmentation
    last_layer  the whole last colour layer
    full_mlp    the whole colour MLP

    `neurons` are the trainable (diffuse) inputs of the last colour layer, used by 'irene' only.
    """

    def __init__(self, variant='irene', neurons=None, **kwargs):
        super().__init__(**kwargs)
        assert variant in VARIANTS, variant
        self.variant = variant
        self.show_alpha = False  # return the segmentation instead of the colour, see `render_view`
        for p in self.parameters():
            p.requires_grad_(False)

        self.new_color_net = self.new_columns = self.alpha_net = None
        if variant == 'full_mlp':
            self.new_color_net = copy.deepcopy(self.color_net).requires_grad_(True)
            return
        if variant == 'irene':
            if neurons is None:
                raise ValueError("the variant 'irene' needs the list of diffuse neurons")
            if not neurons:
                warnings.warn('no diffuse neurons were selected, the colours cannot change')
        else:
            neurons = range(self.hidden_dim_color)
        self.register_buffer('neurons', torch.tensor(list(neurons), dtype=torch.long))
        self.new_columns = nn.Parameter(torch.empty(3, len(self.neurons)))
        if variant in ('irene', 'soft_seg'):
            self.alpha_net = nn.ModuleList([nn.Linear(self.in_dim, 64, bias=False), nn.Linear(64, 1, bias=False)])

    def head_keys(self):
        return [k for k in self.state_dict() if k.split('.')[0] in ('new_color_net', 'new_columns', 'alpha_net', 'neurons')]

    def head_state(self):
        state = self.state_dict()
        return {k: state[k].detach().cpu().clone() for k in self.head_keys()}

    @torch.no_grad()
    def reset_head(self):
        """Start from the colours of the base model."""
        if self.variant == 'full_mlp':
            self.new_color_net.load_state_dict(self.color_net.state_dict())
        else:
            self.new_columns.copy_(self.color_net[-1].weight[:, self.neurons])

    def head_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def geometry(self, x):
        """Density, geometry feature and hash-grid feature of the positions x."""
        feature = self.encoder(x, bound=self.bound)
        h = F.relu(self.sigma_net[0](feature))
        for layer in self.sigma_net[1:-1]:
            h = F.relu(layer(h))
        h = self.sigma_net[-1](h)
        return trunc_exp(h[..., 0]), h[..., 1:], feature

    def color_hidden(self, geo_feat, d, color_net=None):
        """Activations that enter the last colour layer."""
        h = torch.cat([self.encoder_dir(d), geo_feat], dim=-1)
        for layer in (color_net or self.color_net)[:-1]:
            h = F.relu(layer(h))
        return h

    def forward(self, x, d):
        with torch.no_grad():
            sigma, geo_feat, feature = self.geometry(x)

        if self.variant == 'full_mlp':
            hidden = self.color_hidden(geo_feat, d, self.new_color_net)
            return sigma, torch.sigmoid(self.new_color_net[-1](hidden))

        with torch.no_grad():
            hidden = self.color_hidden(geo_feat, d)
        old_weight = self.color_net[-1].weight
        new_weight = old_weight.index_copy(1, self.neurons, self.new_columns)
        rgb_new = torch.sigmoid(F.linear(hidden, new_weight))
        if self.alpha_net is None:
            return sigma, rgb_new

        rgb_old = torch.sigmoid(F.linear(hidden, old_weight))
        alpha = torch.sigmoid(self.alpha_net[1](F.relu(self.alpha_net[0](feature))))
        if self.show_alpha:
            return sigma, alpha.expand_as(rgb_new)
        return sigma, torch.lerp(rgb_old, rgb_new, alpha)
