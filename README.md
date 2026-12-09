# IReNe: Instant Recoloring of Neural Radiance Fields

**CVPR 2024**

> **Unofficial reimplementation.** This is not the original codebase that produced the results in the paper. This
> repository reimplements the method on top of PaletteNeRF and torch-ngp, and its numbers differ slightly from the
> published ones (see [Results](#results)).

[Alessio Mazzucchelli](https://iviazz97.github.io/),
Adrian Garcia-Garcia,
[Elena Garces](https://elenagarces.es/),
[Fernando Rivas-Manzaneque](https://scholar.google.com/citations?user=iGeVSccAAAAJ),
[Francesc Moreno-Noguer](https://www.iri.upc.edu/people/fmoreno/),
[Adrian Penate-Sanchez](https://www.iri.upc.edu/people/apenate/)

[Project page](https://iviazz97.github.io/irene/) |
[Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Mazzucchelli_IReNe_Instant_Recoloring_of_Neural_Radiance_Fields_CVPR_2024_paper.pdf) |
[Supplementary](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Mazzucchelli_IReNe_Instant_Recoloring_CVPR_2024_supplemental.pdf) |
[arXiv](https://arxiv.org/abs/2405.19876) |
[Video](https://www.youtube.com/watch?v=JA5trEVJtSE) |
[Data](https://drive.google.com/drive/folders/12I6NTP4xHj6HzPWTllKrJUx_tqSbRlYa)

IReNe changes the colours of a trained NeRF from **one** edited view, in a few seconds. It freezes an Instant-NGP
model and retrains only a small part of the last colour layer:

1. **Neuron selection.** The view direction is rotated while the geometry stays fixed. Neurons of the last hidden
   layer whose activation changes with the direction encode view-dependent effects and stay frozen. The others
   encode diffuse colour and are trained.
2. **Soft segmentation.** A tiny MLP on the features of the hash grid predicts where the new colours apply, so the
   rest of the scene keeps its original colours.

This reimplementation is written on top of [PaletteNeRF](https://github.com/zfkuang/palettenerf) and
[torch-ngp](https://github.com/ashawkey/torch-ngp).

## Install

Tested with Python 3.10, PyTorch 2.1.2, CUDA 12.1 (toolkit 12.2 for the extensions), gcc 12.2, on an NVIDIA A100.

```bash
python -m venv irene-env && source irene-env/bin/activate
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-build-isolation ./raymarching ./gridencoder ./shencoder   # needs nvcc and a C++17 compiler
pytest                                                                     # most tests need a GPU
```

LPIPS downloads the AlexNet weights of torchvision the first time it is used. On a machine without internet access,
run `python -c "import lpips; lpips.LPIPS(net='alex')"` once where there is.

## Data

1. Download and extract the recolouring dataset from the link above. It has the edited views of all 20 scenes and the
   original renders of the 5 Blender scenes.
2. Download the original [LLFF](https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4) and
   [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes. Only `images_4` and `poses_bounds.npy` are used.
3. Build the data folder. Images are linked, not copied:

```bash
python prepare_data.py --irene IReNe_dataset --llff nerf_llff_data --mip360 360_v2 --out data
```

## Run

Scenes are named `<dataset>/<scene>`, see [configs/scenes.yaml](configs/scenes.yaml).

```bash
SCENE=llff/fern
# 1. train the base model
python main_nerf.py $SCENE --out output/base/$SCENE
# 2. find the diffuse neurons
python select_neurons.py $SCENE --base output/base/$SCENE --out output/neurons/$SCENE.json
# 3. recolour from the edited view
python recolor.py $SCENE --base output/base/$SCENE --neurons output/neurons/$SCENE.json --out output/irene/seed0/$SCENE
# 4. evaluate on the other edited views
python evaluate.py $SCENE --base output/base/$SCENE --recolor output/irene/seed0/$SCENE --save_images
```

`recolor.py --variant` also has the ablations of the paper:

| Variant | Trained | Soft segmentation |
|---|---|---|
| `full_mlp` | the whole colour MLP | no |
| `last_layer` | the last colour layer | no |
| `soft_seg` | the last colour layer | yes |
| `irene` (default) | the diffuse neurons of the last colour layer | yes |

[slurm/](slurm) has array jobs for all scenes. `python make_tables.py output` prints the table
below. It also needs the base model evaluated: `python evaluate.py $SCENE --base output/base/$SCENE`.

## Trained models

The base models of our first run (weights only, about 70 MB per scene) are in
[this Drive folder](https://drive.google.com/drive/folders/1DB6rMbTGR7y76dNeOvCGl9sRNG45-t-Y), one zip per dataset.
They come from this reimplementation, not from the paper. To skip `main_nerf.py`, unzip them into `output/` and pass
`--base output/irene_base_models_run1/$SCENE` to the other scripts.

## Results

Table 1 of the paper, averaged over the scenes of each dataset. *This code* is the mean of three runs, each with newly
trained base models. The other rows are the published numbers.

| PSNR / SSIM / LPIPS | NeRF Synthetic | LLFF | Mip-NeRF 360 |
|---|---|---|---|
| INGP (ref), unedited (paper) | 32.88 / 0.968 / 0.025 | 25.95 / 0.786 / 0.161 | 27.32 / 0.720 / 0.278 |
| PaletteNeRF (paper) | 29.92 / 0.960 / 0.038 | 24.02 / 0.763 / 0.200 | 22.24 / 0.666 / 0.351 |
| RecolorNeRF (paper) | 29.00 / 0.943 / 0.048 | 24.07 / 0.714 / 0.340 | - |
| IReNe (paper) | 30.33 / 0.959 / 0.035 | 25.63 / 0.783 / 0.165 | 26.80 / 0.714 / 0.292 |
| INGP (ref), unedited (this code) | 32.95 / 0.968 / 0.025 | 26.08 / 0.787 / 0.159 | 27.78 / 0.739 / 0.255 |
| **IReNe (this code)** | 30.12 / 0.959 / 0.035 | 25.56 / 0.782 / 0.167 | 26.84 / 0.728 / 0.275 |

Recolouring takes about 2 seconds on an A100. Training is not deterministic: the PSNR of a single run on NeRF
Synthetic was between 29.85 and 30.52 dB.

## Notes on reproducing the paper

Details of the original experiments that the paper does not state, or states differently:

- **Selection rule.** The paper prints the first condition for a view-dependent neuron as `std / mean < tau_1`. The
  inequality is the other way round: a neuron is view-dependent if `std / mean > 0.5` or if its smallest activation sum
  is below 100. The second threshold is a sum over pixels, so it depends on the image resolution.
- **Swept view.** The paper describes the sweep from the edited view. The original experiments used the first training
  view of the base model, which is the default here. `select_neurons.py --view edit` sweeps the edited view, and
  `--num_views 16` lets 16 training views vote. Neither was clearly better in our tests.
- **Extra loss term.** Besides the MSE on the pixels there is a small loss on the colour of every sample, inherited
  from PaletteNeRF. `--lambda_sparse 0` turns it off.
- **Weights.** The results use an exponential moving average (0.95) of the trained weights.
- **SSIM.** The published SSIM was computed against target images in half precision, which lowers it by up to 0.03.
  `metrics.json` has this value as `ssim_fp16`, and the usual one as `ssim`. LPIPS uses AlexNet.
- **INGP (ref)** compares the unedited model with the unedited views, so it is not a bound for recolouring.
- **Base model.** A training step draws its rays from 16 random images, as in the original experiments.
  PaletteNeRF uses one image per step.
- **Fog near the cameras (Mip-NeRF 360 only).** This is our addition, not part of the paper or, as far as we know, of
  its models. Without it, the base models of `bicycle` and `stump` fill the space in front of the cameras with fog. We
  scale down the gradients of samples closer to the camera than `grad_radius: 0.5`, by `(distance / 0.5)^2`, as in
  Philip and Deschaintre, *Floaters No More* (EGSR 2023). This applies only when training the base model, never when
  recolouring, and it is on for all seven scenes. `main_nerf.py --grad_radius 0` turns it off.

About the data:

- Most evaluation views of the LLFF and Mip-NeRF 360 scenes were also used, unedited, to train the base model. We keep
  this split to match the paper.
- The released training file of `mip360/garden` names `DSC07969`, which is also an evaluation view. We train on `DSC08064`,
  the only edited image that is not evaluated. The renders released with the paper also fit this view better.
- Some released camera files of LLFF and Mip-NeRF 360 scenes pair an image with the camera of another one.
  `prepare_data.py` takes the cameras of the original dataset instead.

## Citation

```bibtex
@InProceedings{Mazzucchelli_2024_CVPR,
    author    = {Mazzucchelli, Alessio and Garcia-Garcia, Adrian and Garces, Elena and Rivas-Manzaneque, Fernando and Moreno-Noguer, Francesc and Penate-Sanchez, Adrian},
    title     = {IReNe: Instant Recoloring of Neural Radiance Fields},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {5937-5946}
}
```

## Acknowledgements

Built on [PaletteNeRF](https://github.com/zfkuang/palettenerf) and [torch-ngp](https://github.com/ashawkey/torch-ngp)
(MIT). The pose conversion uses code of [NeRF](https://github.com/bmild/nerf) (MIT) and
[multinerf](https://github.com/google-research/multinerf) (Apache 2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
