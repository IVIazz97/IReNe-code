"""Checks of the recolouring network with a random base model. They need a GPU and the compiled extensions."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')

raymarching = pytest.importorskip('raymarching', reason='needs the compiled extensions')
import recolor as recolor_cli
from irene.config import load_scene
from irene.model import VARIANTS, RecolorNetwork, build_network, load_base_weights
from irene.render import render_view
from irene.sweep import T_THRESH, activation_sums, sample_weights, sweep_angles
from irene.train import train
from nerf.provider import nerf_matrix_to_ngp
from nerf.utils import LPIPSMeter, PSNRMeter, SSIMMeter, get_rays

CFG = load_scene('blender/lego')
NEURONS = list(range(0, 64, 4))


@pytest.fixture(scope='module')
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    model = build_network(CFG).cuda()
    torch.nn.init.normal_(model.encoder.embeddings, std=0.3)
    for layer in list(model.sigma_net) + list(model.color_net):
        torch.nn.init.normal_(layer.weight, std=0.3)
    model.density_bitfield.fill_(255)
    path = tmp_path_factory.mktemp('base') / 'ngp_ep0001.pth'
    torch.save({'model': model.state_dict(), 'global_step': 1}, path)
    return path


@pytest.fixture(scope='module')
def views():
    H = W = 64
    raw = np.array([[[1, 0, 0, 0], [0, 0, -1, -1.5], [0, 1, 0, 0.2], [0, 0, 0, 1]]], dtype=np.float32)
    rng = np.random.default_rng(0)
    image = rng.random((H, W, 3), dtype=np.float32)
    return SimpleNamespace(H=H, W=W, raw_poses=raw, names=['v'], intrinsics=np.array([70.0, 70.0, W / 2, H / 2]),
                           poses=torch.from_numpy(np.stack([nerf_matrix_to_ngp(p, CFG.scale, CFG.offset) for p in raw])),
                           image=lambda i: image)


def network(checkpoint, variant):
    model = build_network(CFG, RecolorNetwork, variant=variant, neurons=NEURONS if variant == 'irene' else None)
    load_base_weights(model, checkpoint)
    return model.cuda()


@pytest.mark.parametrize('variant', VARIANTS)
def test_starts_as_the_base_model_and_changes_only_the_head(checkpoint, views, variant):
    base = build_network(CFG)
    load_base_weights(base, checkpoint)
    reference = render_view(base.cuda(), views, 0, CFG)
    model = network(checkpoint, variant)
    assert (render_view(model, views, 0, CFG) - reference).abs().max() < 5e-3  # half precision

    before = {k: v.clone() for k, v in model.state_dict().items()}
    ema, _ = train(model, views, CFG, steps=20, log=lambda *_: None)
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    trainable = {k for k in model.head_keys() if k != 'neurons'}
    assert trainable <= changed <= trainable | {'step_counter'}
    with ema.average_parameters():
        assert (render_view(model, views, 0, CFG) - reference).abs().max() > 1e-2


@pytest.mark.parametrize('variant', VARIANTS)
def test_checkpoint_round_trip(checkpoint, views, variant, tmp_path, monkeypatch):
    monkeypatch.setattr(recolor_cli, 'latest_checkpoint', lambda base: checkpoint)
    monkeypatch.setattr(recolor_cli, 'load_base_weights', lambda model, path, iters: load_base_weights(model, path))
    monkeypatch.setattr(recolor_cli, 'Views', lambda *_: views)
    model, _, saved = recolor_cli.recolor(CFG, None, 'data', variant, NEURONS if variant == 'irene' else None, steps=20)
    raw = render_view(model, views, 0, CFG)
    torch.save(saved, tmp_path / 'recolor.pth')
    again, _ = recolor_cli.load_recolored(CFG, None, tmp_path / 'recolor.pth', raw=True)
    assert torch.allclose(render_view(again, views, 0, CFG), raw, atol=1e-3)
    averaged, _ = recolor_cli.load_recolored(CFG, None, tmp_path / 'recolor.pth')
    assert not torch.allclose(render_view(averaged, views, 0, CFG), raw, atol=1e-3)
    with pytest.raises(ValueError):
        recolor_cli.load_recolored(load_scene('blender/mic'), None, tmp_path / 'recolor.pth')


def test_no_diffuse_neurons(checkpoint, views):
    with pytest.warns(UserWarning):
        model = build_network(CFG, RecolorNetwork, variant='irene', neurons=[])
    load_base_weights(model, checkpoint)
    reference = render_view(model.cuda(), views, 0, CFG)
    train(model, views, CFG, steps=5, log=lambda *_: None)
    assert (render_view(model, views, 0, CFG) - reference).abs().max() < 5e-3


def test_sweep_matches_rendering(checkpoint, views):
    """At angle 0 the activation sums equal those of densely rendered activations."""
    model = network(checkpoint, 'last_layer').eval()
    rays = get_rays(views.poses.cuda(), views.intrinsics, views.H, views.W)
    o, d = rays['rays_o'][0].contiguous(), rays['rays_d'][0].contiguous()
    near, far = raymarching.near_far_from_aabb(o, d, model.aabb_infer, model.min_near)
    xyzs, dirs, deltas, index = raymarching.march_rays_train(o, d, model.bound, model.density_bitfield, model.cascade,
                                                             model.grid_size, near, far, None, -1, False, 128, True, 0, 1024)
    with torch.no_grad():
        sigma, geo, _ = model.geometry(xyzs)
        hidden = model.color_hidden(geo, dirs)
    weights = sample_weights(sigma, deltas, index)
    weights_sum, _, image = raymarching.composite_rays_train(sigma, hidden[:, :3].contiguous(), deltas, index, T_THRESH)
    assert torch.allclose(weights.sum(), weights_sum.sum(), rtol=1e-4)
    sums = activation_sums(model, views, 0, CFG, sweep_angles(4, 1.0), chunk=1000)
    assert np.allclose(sums[:3, 0], image.sum(0).detach().cpu().numpy(), rtol=1e-2)
    assert not np.allclose(sums[:, 0], sums[:, 2], rtol=1e-2)


def test_metrics_are_those_of_upstream():
    from irene.metrics import Metrics
    torch.manual_seed(0)
    a = torch.rand(48, 64, 3, device='cuda')
    b = (a + 0.1 * torch.randn_like(a)).clamp(0, 1)
    ours = Metrics()(a, b)
    for key, meter, target in (('psnr', PSNRMeter(), b), ('ssim', SSIMMeter(device='cuda'), b), ('lpips', LPIPSMeter(device='cuda'), b),
                               ('ssim_fp16', SSIMMeter(device='cuda'), b.half())):
        meter.update(a[None], target[None])
        assert abs(float(meter.measure()) - ours[key]) < 1e-4


def test_gradients_near_the_camera_are_scaled():
    from nerf.renderer import scale_near_gradients
    origins = torch.tensor([[0., 0, 0], [1, 0, 0]]).cuda()
    xyzs = torch.tensor([[0.1, 0, 0], [0.25, 0, 0], [2, 0, 0], [1.25, 0, 0]]).cuda()
    rays = torch.tensor([[0, 0, 3], [1, 3, 1]], dtype=torch.int32).cuda()  # ray, first sample, number of samples
    sigmas = torch.ones(4, device='cuda', requires_grad=True)
    rgbs = torch.ones(4, 3, device='cuda', requires_grad=True)
    new_sigmas, new_rgbs = scale_near_gradients(xyzs, origins, rays, 0.5, sigmas, rgbs)
    assert torch.equal(new_sigmas, sigmas) and torch.equal(new_rgbs, rgbs)
    (new_sigmas.sum() + new_rgbs.sum()).backward()
    expected = torch.tensor([0.04, 0.25, 1, 0.25], device='cuda')
    assert torch.allclose(sigmas.grad, expected) and torch.allclose(rgbs.grad, expected[:, None].expand(4, 3))


def test_recolouring_does_not_scale_gradients(checkpoint, views, monkeypatch):
    import nerf.renderer
    monkeypatch.setattr(nerf.renderer, 'scale_near_gradients', lambda *_: pytest.fail('used while recolouring'))
    cfg = SimpleNamespace(**{**vars(CFG), 'grad_radius': 0.5})
    train(network(checkpoint, 'irene'), views, cfg, steps=2, log=lambda *_: None)
