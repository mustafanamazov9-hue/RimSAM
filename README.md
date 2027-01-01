# RimSAM (research preview)

Local vehicle wheel detection and metal rim segmentation using a frozen MobileSAM TinyViT encoder and two specially trained lightweight semantic decoders. This is a research release candidate, not an official MobileSAM project.

## Why RimSAM exists

Automotive image tools often need to distinguish the metal rim from the surrounding rubber, not just locate a wheel. A whole-wheel bounding box is insufficient for this: the rim boundary, visible tire sidewall, perspective, and nearby bodywork are different image regions. RimSAM provides inspectable local mask proposals as building blocks for developers researching this problem, without requiring a hosted inference API at runtime.

### Practical uses

- **Virtual wheel visualization research:** propose a rim edit region and review its boundary before passing a mask to a separately implemented image editor.
- **Dataset annotation:** use candidate masks to accelerate manual labeling and correction of wheel/rim boundaries.
- **Automotive computer vision:** study detection, segmentation and contour quality in difficult perspectives, darkness, reflections and partially obscured wheels.
- **Local integration:** use the exported PNG masks and native coordinates in Python, OpenCV or other image processing pipelines; keep the source image on the user's own machine.

These are intended uses for a research component, not claims of successful automated commercial deployments.

### Relationship to our virtual wheel try-on project

RimSAM grew out of the development of an automotive virtual wheel try-on SaaS. Its practical research objective is to identify where a metal rim ends and visible rubber begins, including on difficult vehicle photographs. The SaaS is a continuing source of engineering requirements and motivates further segmentation research, training and regression testing.

We intend to maintain RimSAM as an independently usable, Apache-2.0 open-source recognition component. Developers can run it locally, inspect its mask proposals and train the included heads on their own authorized data. The separate commercial application, its image-generation and size-selection logic, integration code and customer data are not part of this repository. The public research preview has not yet been validated as a complete replacement for other production recognition methods.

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

## Project development and contribution

The first public version includes reproducible local inference, independently trained lightweight heads, checkpoint integrity checks, a training guide and automated smoke tests. The [model card](MODEL_CARD.md) reports held-out crop results and limitations, including failed hard-angle full-car validation.

The primary maintainer plans ongoing fine-tuning, evaluation and public maintenance. Codex will support reproducible test and training workflows, investigation of segmentation failures, documentation, review of contributions and release checks. Model changes will be evaluated against independent held-out examples before considering them for promotion; unsuccessful experiments will not be represented as improvements. Public releases will retain model provenance, exact checkpoint versions, known limitations and instructions to reproduce inference.

Next research priorities:

- Improve the outer metal-rim boundary without consuming visible rubber; evaluate errors on independent, source-group-separated photos.
- Improve tire and body separation in low light, reflective wheels, perspective and partial occlusions.
- Add reproducible benchmark fixtures and regression tests for missing wheels, false positives and unsafe contour proposals.
- Keep installation, checkpoint provenance and documentation reproducible, and review community bug reports and pull requests.

For reproducible feedback, include the model/checkpoint version, Python/PyTorch versions, command line, and an authorized example or a minimal synthetic fixture. Do not upload customer photos, personal information, or images you lack permission to share. Useful contributions include independent evaluation, documentation fixes and tests that demonstrate known failures.

## License and attribution

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [MODEL_CARD.md](MODEL_CARD.md). No training photographs, third-party code, or upstream base-model checkpoints are redistributed. Only the original learned semantic head tensors are included.
