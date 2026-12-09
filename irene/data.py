"""Views of a prepared scene (see prepare_data.py)."""
import json
import os

import cv2
import numpy as np
import torch

from nerf.provider import nerf_matrix_to_ngp


def read_image(path, size=None):
    """Read an image as float RGB(A) in [0, 1]. size = (H, W) resizes like the upstream loader."""
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 3 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'{path}: expected an RGB or RGBA image with 8 or 16 bits')
    if image.dtype == np.uint16:
        image = (image // 256).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if image.shape[-1] == 3 else cv2.COLOR_BGRA2RGBA)
    if size is not None and image.shape[:2] != tuple(size):
        image = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255


def on_white(image):
    """Composite an RGBA image on white. RGB images are returned unchanged."""
    if image.shape[-1] == 3:
        return image
    return image[..., :3] * image[..., 3:] + (1 - image[..., 3:])


class Views:
    """One split of a scene: camera poses, intrinsics and images.

    The poses are kept in the dataset convention (`raw_poses`) and in the one of the network
    (`poses`). `image(i)` is the image of the split, `original(i)` the same view before editing.
    The latter exists only for the LLFF and Mip-NeRF 360 recolouring sets: the edited Blender
    scenes were rendered from other cameras than the original ones.
    """

    def __init__(self, root, split, cfg):
        self.root = root
        with open(os.path.join(root, f'transforms_{split}.json')) as f:
            meta = json.load(f)
        self.frames = meta['frames']
        self.names = [os.path.splitext(os.path.basename(f['file_path']))[0] for f in self.frames]

        if 'h' in meta:
            self.H, self.W = int(meta['h']), int(meta['w'])
        else:
            self.H, self.W = read_image(self._path(0)).shape[:2]
        if 'fl_x' in meta:
            fx, fy = meta['fl_x'], meta['fl_y']
        else:
            fx = fy = self.W / (2 * np.tan(meta['camera_angle_x'] / 2))
        self.intrinsics = np.array([fx, fy, meta.get('cx', self.W / 2), meta.get('cy', self.H / 2)])

        self.raw_poses = np.array([f['transform_matrix'] for f in self.frames], dtype=np.float32)
        self.poses = torch.from_numpy(np.stack(
            [nerf_matrix_to_ngp(p, scale=cfg.scale, offset=cfg.offset) for p in self.raw_poses]))

    def __len__(self):
        return len(self.frames)

    def _path(self, i, key='file_path'):
        path = os.path.join(self.root, self.frames[i][key])
        return path if os.path.splitext(path)[1] else path + '.png'

    @property
    def has_original(self):
        return 'original_path' in self.frames[0]

    def image(self, i):
        return read_image(self._path(i), (self.H, self.W))

    def original(self, i):
        return read_image(self._path(i, 'original_path'), (self.H, self.W))


def edit_mask(edited, original, threshold=8 / 255):
    """Pixels changed by the edit, as a boolean (H, W) array."""
    return np.abs(edited[..., :3] - original[..., :3]).max(-1) > threshold
