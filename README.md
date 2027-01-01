# RimSAM (research preview)

Local vehicle wheel detection and metal rim segmentation using a frozen MobileSAM TinyViT encoder and two specially trained lightweight semantic decoders. This is a research release candidate, not an official MobileSAM project.

## What it returns

- WheelSAM: prompt-free whole-wheel region proposals from a full vehicle photo, with auxiliary body/bumper predictions.
- RimSAM: separate whole-wheel and outer metal-rim mask proposals in each detected crop. The metal rim envelope includes open spoke spaces; it is not the whole tire.
- PNG binary masks, a local overlay, native-region coordinates, and a JSON report. A fitted ellipse is diagnostic only, never a verified hidden edge.

The pipeline does not select tire or wheel size, alter photos, generate replacement rims, check actual vehicle fitment, or send images to a remote service. It can miss wheels, return extras, or misclassify dark body parts. It never labels outputs as safe for automatic editing.

## Install

Python 3.10–3.12 is the intended environment; CPU inference tested with Python 3.12 and PyTorch 2.6.0. Create a fresh virtual environment. Install the matching CPU/GPU build of PyTorch and torchvision from the [official instructions](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install --no-deps "git+https://github.com/ChaoningZhang/MobileSAM.git@f706ad9c4eb7f219c00d9050e46328518ffb65d2"
```

Obtain the original [MobileSAM checkpoint from the official repository](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights). Expected SHA256 for `mobile_sam.pt` is:

`6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`

The CLI verifies that hash. The two lightweight learned heads are included as numeric-only NPZ files under `weights/` (WheelSAM and RimSAM semantic v1, plus optional v7). The CLI verifies their SHA256 before loading. This release does not install or download the original MobileSAM checkpoint automatically.

## Run locally

```bash
python -m rimsam car.jpg --mobile-checkpoint checkpoints/mobile_sam.pt --wheel-checkpoint weights/wheelsam.npz --rim-checkpoint weights/rimsam-semantic-v1.npz --out outputs/car
```

Use a new/empty output folder. For an explicit wheel crop, add `--roi X0 Y0 X1 Y1` (repeat per wheel) using EXIF-oriented native image coordinates. Manual ROI bypasses automatic localization; recorded separately. Default CPU thread count is 3. `--device cuda` is optional and not verified in the smoke test.

The JSON ROIs and crop boxes are native half-open XYXY coordinates. Mask PNG dimensions equal the reported crop size, with mask values 0 or 255. Outline and diagnostic ellipse points are crop-relative (add crop x0/y0 to map to the native image). Mask probabilities are not calibrated accuracy scores. No exact count is enforced.

## Reproduce the smoke test

```bash
python -m unittest discover -s tests -v
python examples/make_synthetic.py synthetic.png
python -m rimsam synthetic.png --mobile-checkpoint checkpoints/mobile_sam.pt --wheel-checkpoint weights/wheelsam.npz --rim-checkpoint weights/rimsam-semantic-v1.npz --out outputs/synthetic --roi 132 212 237 317 --roi 427 212 532 317
```

The generated schematic is original test input. This checks execution, coordinates and file output, not accuracy on car photos.

## Research and limitations

See [model card](MODEL_CARD.md) for measured results and failure cases, [training guide](TRAINING.md) to train heads with your own authorized mask annotations. Pixel masks from a model cannot prove invisible rim or tire boundaries. Always review partial/occluded, strongly oblique, low-light, reflective and low-resolution photographs. The frozen research pipeline had **0/10 fully validated hard-angle cars** at the full strict geometry validation stage. The minimal public CLI exposes candidates, not that private application validator, and its own end-to-end accuracy is not established by that research metric.

## License and attribution

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [MODEL_CARD.md](MODEL_CARD.md). No training photographs, third-party code, or upstream base-model checkpoints are redistributed. Only the original learned semantic head tensors are included.
