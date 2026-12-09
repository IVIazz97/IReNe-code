"""Checks that need neither a GPU nor data."""
from argparse import Namespace

import numpy as np
import pytest
import torch

from irene.config import list_scenes, load_scene
from irene.data import edit_mask, on_white
from irene.sweep import rotate_z, select_diffuse, sweep_angles, vote_diffuse
from nerf.provider import NeRFDataset, nerf_matrix_to_ngp
from nerf.utils import get_rays


def test_scenes():
    assert [len(list_scenes(d)) for d in ('blender', 'llff', 'mip360')] == [5, 8, 7]
    assert load_scene('llff/room').scale != load_scene('mip360/room').scale
    with pytest.raises(ValueError):
        load_scene('room')


def test_sweep_angles():
    full = np.rad2deg(sweep_angles(30, 1.0))
    half = np.rad2deg(sweep_angles(30, 0.5))
    assert np.allclose(full, np.arange(30) * 12)
    assert np.allclose(half, np.arange(-84, 91, 6))  # includes the unrotated view


def test_rotation_about_vertical_axis_is_rotation_about_network_y():
    rng = np.random.default_rng(0)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    pose[:3, 3] = rng.normal(size=3)
    a = 0.7
    c, s = np.cos(a), np.sin(a)
    about_y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    rotated = nerf_matrix_to_ngp(rotate_z(pose, a), 0.5, [0, 0, 1.5])
    assert np.allclose(rotated[:3, :3], about_y @ nerf_matrix_to_ngp(pose, 0.5, [0, 0, 1.5])[:3, :3], atol=1e-5)


def test_select_diffuse():
    sums = np.array([
        [500.0, 510.0, 490.0],  # constant: diffuse
        [10.0, 3000.0, 10.0],   # peaks for one direction
        [150.0, 2000.0, 160.0],  # never below tau_min but varies a lot
        [0.0, 0.0, 0.0],        # dead
        [90.0, 95.0, 92.0],     # constant but too weak
    ])
    assert select_diffuse(sums) == ([0], [1, 2, 3, 4])
    assert vote_diffuse([sums]) == select_diffuse(sums)


def test_vote_diffuse():
    peak = np.array([[10.0, 3000.0, 10.0], [500.0, 500.0, 500.0]])
    # the same view-dependent neuron seen from three start directions: its average is constant, but no view votes for it
    views = [np.roll(peak, k, axis=1) for k in range(3)]
    assert select_diffuse(np.mean(views, axis=0))[0] == [0, 1]
    assert vote_diffuse(views) == ([1], [0])
    constant = np.full((2, 3), 500.0)
    assert vote_diffuse([constant, peak])[0] == [1]  # half of the views is not enough
    assert vote_diffuse([constant, constant, peak])[0] == [0, 1]


def test_images():
    rgba = np.zeros((2, 2, 4), dtype=np.float32)
    rgba[0, 0] = [1, 0, 0, 1]
    white = on_white(rgba)
    assert white[0, 0].tolist() == [1, 0, 0] and white[1, 1].tolist() == [1, 1, 1]
    assert edit_mask(white, np.ones_like(white)).sum() == 1


def test_base_batch_mixes_views():
    """Every ray of a mixed batch equals the ray that upstream's get_rays gives for the same view and pixel."""
    n, h, w = 5, 6, 8
    data = NeRFDataset.__new__(NeRFDataset)
    data.device, data.training, data.num_rays, data.H, data.W = 'cpu', True, 64, h, w
    data.opt = Namespace(views_per_step=16)
    data.intrinsics = np.array([7.0, 9.0, 3.5, 3.0])
    data.poses = torch.eye(4).repeat(n, 1, 1)
    data.poses[:, :3, :3] = torch.linalg.qr(torch.randn(n, 3, 3))[0]
    data.poses[:, :3, 3] = torch.randn(n, 3)
    data.images = torch.arange(n * h * w).view(n, h, w, 1)  # the value of a pixel is its index

    batch = data.collate([0])
    view, pixel = batch['images'][0, :, 0] // (h * w), batch['images'][0, :, 0] % (h * w)
    assert batch['rays_o'].shape == batch['rays_d'].shape == (1, 64, 3)
    assert (view.view(16, 4) == view.view(16, 4)[:, :1]).all() and len(view.unique()) > 1
    every = get_rays(data.poses, data.intrinsics, h, w)
    assert torch.allclose(batch['rays_d'][0], every['rays_d'][view, pixel], atol=1e-5)
    assert torch.allclose(batch['rays_o'][0], every['rays_o'][view, pixel])
