"""Scene settings, shared by every stage."""
import os
from argparse import Namespace

import yaml

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'scenes.yaml')


def _read(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def list_scenes(dataset=None):
    """All scenes as '<dataset>/<scene>', optionally of one dataset only."""
    cfg = _read()
    datasets = [dataset] if dataset else [k for k in cfg if k != 'defaults']
    return [f'{d}/{s}' for d in datasets for s in cfg[d]['scenes']]


def load_scene(name):
    """Settings of one scene, e.g. load_scene('llff/fern')."""
    cfg = _read()
    dataset, _, scene = name.partition('/')
    if dataset == 'defaults' or dataset not in cfg or scene not in cfg[dataset]['scenes']:
        raise ValueError(f"unknown scene '{name}', choose from: {', '.join(list_scenes())}")
    settings = {**cfg['defaults'], **cfg[dataset]['settings'], **cfg[dataset]['scenes'][scene]}
    return Namespace(name=name, dataset=dataset, scene=scene, **settings)


def base_dir(data_root, name):
    """Folder with the original (unedited) images of a scene."""
    return os.path.join(data_root, 'base', name)


def recolor_dir(data_root, name):
    """Folder with the recoloured images of a scene."""
    return os.path.join(data_root, 'recolor', name)
