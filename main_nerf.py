"""Train the base Instant-NGP model of a scene on its original (unedited) images.

    python main_nerf.py llff/fern --data_root data --out output/base/llff/fern
"""
import argparse
import os

import numpy as np
import torch

from irene.config import base_dir, load_scene
from irene.model import build_network
from nerf.provider import NeRFDataset
from nerf.utils import LPIPSMeter, PSNRMeter, SSIMMeter, Trainer, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene', help="<dataset>/<scene>, see configs/scenes.yaml")
    parser.add_argument('--data_root', default='data', help="output folder of prepare_data.py")
    parser.add_argument('--out', required=True, help="output folder of this model")
    parser.add_argument('--iters', type=int, help="override the number of iterations of the config")
    parser.add_argument('--grad_radius', type=float, help="override the value of the config")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', action='store_true', help="continue from the latest checkpoint in --out")
    args = parser.parse_args()

    opt = load_scene(args.scene)
    if args.iters:
        opt.iters = args.iters
    if args.grad_radius is not None:
        opt.grad_radius = args.grad_radius
    opt.path = base_dir(args.data_root, args.scene)
    # options of the upstream trainer that are the same for all scenes
    opt.fp16 = opt.preload = opt.cuda_ray = True
    opt.color_space = 'srgb'
    opt.update_extra_interval = 16
    opt.patch_size = 1
    opt.error_map = False
    print(opt)

    if not args.resume and os.path.exists(os.path.join(args.out, 'checkpoints')) and os.listdir(os.path.join(args.out, 'checkpoints')):
        parser.error(f'{args.out} already contains checkpoints, use --resume or another --out')

    seed_everything(args.seed)
    device = torch.device('cuda')
    model = build_network(opt)

    train_loader = NeRFDataset(opt, device=device, type='train').dataloader()
    test_loader = NeRFDataset(opt, device=device, type='test').dataloader()
    max_epochs = int(np.ceil(opt.iters / len(train_loader)))

    trainer = Trainer(
        'ngp', opt, model,
        device=device,
        workspace=args.out,
        optimizer=lambda m: torch.optim.Adam(m.get_params(opt.lr), betas=(0.9, 0.99), eps=1e-15),
        criterion=torch.nn.MSELoss(reduction='none'),
        ema_decay=0.95,
        fp16=opt.fp16,
        # decay to 0.1 * lr at the last iteration
        lr_scheduler=lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda it: 0.1 ** min(it / opt.iters, 1)),
        scheduler_update_every_step=True,
        metrics=[PSNRMeter(), SSIMMeter(device=device), LPIPSMeter(device=device)],
        use_checkpoint='latest' if args.resume else 'scratch',
        eval_interval=50,
        max_keep_ckpt=1,
    )
    trainer.train(train_loader, None, max_epochs)
    trainer.evaluate(test_loader)  # held-out views


if __name__ == '__main__':
    main()
