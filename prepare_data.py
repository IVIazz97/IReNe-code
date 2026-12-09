"""Build the data folder used by all other scripts.

    python prepare_data.py --irene IReNe_dataset --llff nerf_llff_data --mip360 360_v2 --out data

    data/base/<dataset>/<scene>      original images, used to train the base model
    data/recolor/<dataset>/<scene>   recoloured images: one training view and the evaluation views

--irene is the extracted recolouring dataset of the paper, which also has the original Blender
renders. --llff and --mip360 are the public datasets (images_4 and poses_bounds.npy of each scene).
Images are linked, not copied.
"""
import argparse
import json
import os
import subprocess
import sys

from irene.config import base_dir, list_scenes, load_scene, recolor_dir

RECOLOR_FOLDERS = {'blender': 'nerf_synthetic_recolor', 'llff': 'nerf_llff_data_recolor', 'mip360': '360_mip_recolor'}


def link(src, dst):
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    if os.path.lexists(path):
        os.remove(path)  # never write through a link
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def prepare_blender(scene, irene_root, base, recolor):
    """The release has both sets with their splits. Their cameras are different."""
    for src, dst, splits in [(f'synthetic_new/{scene}_base', base, ('train', 'val', 'test')),
                             (f'nerf_synthetic_recolor/{scene}', recolor, ('train', 'test'))]:
        src = os.path.join(irene_root, src)
        link(os.path.join(src, 'images'), os.path.join(dst, 'images'))
        for split in splits:
            write_json(os.path.join(dst, f'transforms_{split}.json'), read_json(os.path.join(src, f'transforms_{split}.json')))


def prepare_real(dataset, scene, source_root, irene_root, base, recolor):
    # base model: convert the public dataset, every 8th image is held out
    link(os.path.join(source_root, scene, 'images_4'), os.path.join(base, 'images_4'))
    link(os.path.join(source_root, scene, 'poses_bounds.npy'), os.path.join(base, 'poses_bounds.npy'))
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts', 'llff2nerf.py')
    subprocess.run([sys.executable, script, base, '--images', 'images_4', '--downscale', '4', '--datatype', dataset],
                   check=True, stdout=subprocess.DEVNULL)

    # recoloured views: the evaluation split is the released one, the cameras are those of the base model.
    # The training view is the edited image that is not evaluated. In every scene but garden the released
    # training file names the same image; garden's names an evaluation view.
    released = os.path.join(irene_root, RECOLOR_FOLDERS[dataset], scene)
    link(os.path.join(released, 'images_4'), os.path.join(recolor, 'images_4'))
    meta = read_json(os.path.join(base, 'transforms_train.json'))
    frames = {stem(f['file_path']): f for s in ('train', 'test') for f in read_json(os.path.join(base, f'transforms_{s}.json'))['frames']}
    test = [stem(f['file_path']) for f in read_json(os.path.join(released, 'transforms_test.json'))['frames']]
    train = sorted({stem(f) for f in os.listdir(os.path.join(released, 'images_4')) if f.endswith('.png')} - set(test))
    if len(train) != 1:
        raise ValueError(f'{released}: expected one edited image outside the test split, found {train}')
    for split, names in (('train', train), ('test', test)):
        out = []
        for view in names:
            original = frames[view]
            edited_path = f'images_4/{view}.png'
            for path in (os.path.join(recolor, edited_path), os.path.join(base, original['file_path'])):
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
            out.append({
                'file_path': edited_path,
                'original_path': os.path.relpath(os.path.join(base, original['file_path']), recolor),
                'transform_matrix': original['transform_matrix'],
            })
        write_json(os.path.join(recolor, f'transforms_{split}.json'), {**meta, 'frames': out})


def check(name, recolor):
    frames = {s: read_json(os.path.join(recolor, f'transforms_{s}.json'))['frames'] for s in ('train', 'test')}
    for f in frames['train'] + frames['test']:
        path = os.path.join(recolor, f['file_path'])
        if not os.path.isfile(path) and not os.path.isfile(path + '.png'):
            raise FileNotFoundError(path)
    shared = {stem(f['file_path']) for f in frames['train']} & {stem(f['file_path']) for f in frames['test']}
    if shared:
        raise ValueError(f'{name}: {shared} is a training and an evaluation view')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--irene', required=True, help="extracted IReNe_dataset folder")
    parser.add_argument('--llff', help="nerf_llff_data folder")
    parser.add_argument('--mip360', help="Mip-NeRF 360 folder")
    parser.add_argument('--out', default='data')
    parser.add_argument('--scenes', nargs='*', help="default: all scenes of the given datasets")
    args = parser.parse_args()

    for name in args.scenes or list_scenes():
        cfg = load_scene(name)
        dataset, scene = cfg.dataset, cfg.scene
        source = {'blender': args.irene, 'llff': args.llff, 'mip360': args.mip360}[dataset]
        if source is None:
            if args.scenes:
                parser.error(f'{name} needs --{dataset}')
            print(f'{name}: skipped, --{dataset} not given')
            continue
        print(name)
        base, recolor = base_dir(args.out, name), recolor_dir(args.out, name)
        os.makedirs(base, exist_ok=True)
        os.makedirs(recolor, exist_ok=True)
        if dataset == 'blender':
            prepare_blender(scene, args.irene, base, recolor)
        else:
            prepare_real(dataset, scene, source, args.irene, base, recolor)
        check(name, recolor)


if __name__ == '__main__':
    main()
