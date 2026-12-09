import os
import glob
import numpy as np
import math
import json
import argparse

def nearest_point_of_two_lines(oa, da, ob, db):
    """Midpoint of the shortest segment between the lines oa + s * da and ob + t * db, with s, t <= 0 (the points
    lie behind the cameras, which look along -z). Also returns |da x db|^2 of the unit directions, which is 0 for
    parallel lines."""
    da = da / np.linalg.norm(da)
    db = db / np.linalg.norm(db)
    r = oa - ob
    b, d, e = da @ db, da @ r, db @ r
    sin2 = 1 - b * b  # |da x db|^2
    s = min((b * e - d) / (sin2 + 1e-10), 0)
    t = min((e - b * d) / (sin2 + 1e-10), 0)
    return 0.5 * (oa + s * da + ob + t * db), sin2


def rotation_between(a, b):
    """Rotation matrix that turns the direction of a into the direction of b (Rodrigues' formula)."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    axis, cos = np.cross(a, b), a @ b
    sin = np.linalg.norm(axis)
    if sin < 1e-12:
        if cos > 0:
            return np.eye(3)
        # opposite directions: half turn about any axis orthogonal to a
        u = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        u /= np.linalg.norm(u)
        return 2 * np.outer(u, u) - np.eye(3)
    k = axis / sin
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin * K + (1 - cos) * K @ K


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str, help="root directory to the LLFF dataset (contains images/ and pose_bounds.npy)")
    parser.add_argument('--images', type=str, default='images_8', help="images folder (do not include full path, e.g., just use `images_4`)")
    parser.add_argument('--downscale', type=float, default=8, help="image size down scale, e.g., 4")
    parser.add_argument('--hold', type=int, default=8, help="hold out for validation every $ images")
    parser.add_argument('--datatype', type=str, required=True, choices=['llff', 'mip360'], help="datatype for video generation")

    opt = parser.parse_args()
    print(f'[INFO] process {opt.path}')

    # path must end with / to make sure image path is relative
    if opt.path[-1] != '/':
        opt.path += '/'
    
    # load data
    images = [f[len(opt.path):] for f in sorted(glob.glob(os.path.join(opt.path, opt.images, "*"))) if f.lower().endswith('png') or f.lower().endswith('jpg') or f.lower().endswith('jpeg')]
    
    poses_bounds = np.load(os.path.join(opt.path, 'poses_bounds.npy'))
    N = poses_bounds.shape[0]

    print(f'[INFO] loaded {len(images)} images, {N} poses_bounds as {poses_bounds.shape}')

    assert N == len(images)

    poses = poses_bounds[:, :15].reshape(-1, 3, 5) # (N, 3, 5)
    bounds = poses_bounds[:, -2:] # (N, 2)

    H, W, fl = poses[0, :, -1] 

    H = H // opt.downscale
    W = W // opt.downscale
    fl = fl / opt.downscale

    print(f'[INFO] H = {H}, W = {W}, fl = {fl} (downscale = {opt.downscale})')

    if opt.datatype == 'llff':
        from data_utils.llff import gen_renderposes
        render_poses = gen_renderposes(poses, bounds)[:,:,:4]
        render_poses[:, 0:3, 1] *= -1
        render_poses[:, 0:3, 2] *= -1
    elif opt.datatype == 'mip360':
        from data_utils.nerf_360_v2 import gen_renderposes
        render_poses = gen_renderposes(poses, bounds, 120)[:,:,:4]
        render_poses[:, 0:3, 1] *= -1
        render_poses[:, 0:3, 2] *= -1
        
    # inversion of this: https://github.com/Fyusion/LLFF/blob/c6e27b1ee59cb18f054ccb0f87a90214dbe70482/llff/poses/pose_utils.py#L51
    poses = np.concatenate([poses[..., 1:2], poses[..., 0:1], -poses[..., 2:3], poses[..., 3:4]], -1) # (N, 3, 4)
    # the video poses also enter the up vector and the average radius below, so they cannot be left out
    poses = np.concatenate([poses, render_poses], 0)

    # to homogeneous 
    last_row = np.tile(np.array([0, 0, 0, 1]), (len(poses), 1, 1)) # (N, 1, 4)
    poses = np.concatenate([poses, last_row], axis=1) # (N, 4, 4) 

    # LLFF camera axes to those of NeRF, with z pointing up
    poses[:, 0:3, 1] *= -1
    poses[:, 0:3, 2] *= -1
    poses = poses[:, [1, 0, 2, 3], :] # swap y and z
    poses[:, 2, :] *= -1 # flip whole world upside down

    up = poses[:, 0:3, 1].sum(0)
    up = up / np.linalg.norm(up)
    R = rotation_between(up, [0, 0, 1]) # rotate up vector to [0,0,1]
    R = np.pad(R, [0, 1])
    R[-1, -1] = 1

    poses = R @ poses

    # centre: weighted mean of the points where pairs of optical axes pass closest to each other
    points, weights = [], []
    for i in range(N):
        for j in range(i + 1, N):
            p, w = nearest_point_of_two_lines(poses[i, :3, 3], poses[i, :3, 2], poses[j, :3, 3], poses[j, :3, 2])
            if w > 0.01:
                points.append(p)
                weights.append(w)
    totp = np.average(points, axis=0, weights=weights)
    print(f'[INFO] totp = {totp}')
    poses[:, :3, 3] -= totp
    avglen = np.linalg.norm(poses[:, :3, 3], axis=-1).mean()
    poses[:, :3, 3] *= 4.0 / avglen
    print(f'[INFO] average radius = {avglen}')

    # construct frames

    all_ids = np.arange(N)
    video_ids = np.arange(N, len(poses))
    test_ids = all_ids[::opt.hold]
    train_ids = np.array([i for i in all_ids if i not in test_ids])

    frames_train = []
    frames_test = []
    frames_video = []
    for i in train_ids:
        frames_train.append({
            'file_path': images[i],
            'transform_matrix': poses[i].tolist(),
        })
    for i in test_ids:
        frames_test.append({
            'file_path': images[i],
            'transform_matrix': poses[i].tolist(),
        })
    for i in video_ids:
        frames_video.append({
            'file_path': '---',
            'transform_matrix': poses[i].tolist(),
        })

    def write_json(filename, frames):

        # construct a transforms.json
        out = {
            'w': W,
            'h': H,
            'fl_x': fl,
            'fl_y': fl,
            'cx': W // 2,
            'cy': H // 2,
            'aabb_scale': 2,
            'frames': frames,
        }

        # write
        output_path = os.path.join(opt.path, filename)
        print(f'[INFO] write {len(frames)} images to {output_path}')
        with open(output_path, 'w') as f:
            json.dump(out, f, indent=2)

    write_json('transforms_train.json', frames_train)
    write_json('transforms_val.json', frames_test[::10])
    write_json('transforms_test.json', frames_test)
    write_json('transforms_video.json', frames_video)
