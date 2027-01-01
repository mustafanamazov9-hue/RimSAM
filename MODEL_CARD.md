# RimSAM research model card

## Intended use and architecture

The project builds two independently learned semantic heads on the official MobileSAM TinyViT encoder. Both heads receive a 256×64×64 embedding; encoder weights are frozen. WheelSAM outputs three independent 256×256 grids: complete visible wheel, other body, bumper. RimSAM outputs complete wheel and the outer rim replacement envelope. No calibration guarantees or invisible-boundary inference are claimed. Model predictions are not a physical fitment certificate or a permission to alter an image.

## Training provenance and attribution

- **MobileSAM**, Chaoning Zhang and contributors, Apache-2.0. Source: https://github.com/ChaoningZhang/MobileSAM ; dependency revision f706ad9c4eb7f219c00d9050e46328518ffb65d2. Official mobile_sam.pt SHA256 6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f. No base checkpoint redistribution.
- **Carparts-Seg**, original car-seg by Gianmarco Russo, curated by Ultralytics, CC BY 4.0 as declared by [dataset documentation](https://docs.ultralytics.com/datasets/segment/carparts-seg) and [original source](https://universe.roboflow.com/gianmarco-russo-vt9xr/car-seg-un1pm). Archive from the official release, SHA256 071f2fc627ee0ec755a175fce1db1192346e1eb9596de992c99c58783b5968b2. For WheelSAM, 120 training, 28 validation and 24 test distinct source groups sampled from the provider split, with no cross-split group reuse. Labels rasterized to wheel/body/bumper, padded pixels excluded, feature/mask mirror augmentation. No Ultralytics code or YOLO/AGPL weights used.
- **Wheel Visualizer, Tire Segmentation Dataset version 1**, [source](https://universe.roboflow.com/wheel-visualizer/tire-segmentation-eqoeu-1cehv/dataset/1), provider-declared CC BY 4.0. Licensed export used; grouped original train/validation/test.
- **CarBotDisk, CarWheels Dataset version 4**, [source](https://universe.roboflow.com/carbotdisk/carwheels-ukxep/dataset/4), provider-declared CC BY 4.0; licensed export SHA256 4325205e3225fe5621092eea11bf9b9349977f3b1fe1fec5c1a0e6adc861d61. Original unannotated validation/test omitted. Curated vehicle-family disjoint groups (27 train, 10 validation, 14 test). Labels transformed into crop-aligned masks. Ambiguous whole-wheel polygons ignored. RimSAM v1 trained on 115 authorized external crops / 89 source frames, validated on 28 crops, tested on 34. No customer files used in these two heads.

CC BY 4.0 license text: https://creativecommons.org/licenses/by/4.0/. Dataset publisher attribution does not guarantee every underlying photograph's rights chain; verify redistribution scope independently. No raw photos, label exports or embeddings are bundled. These heads are separate research artifacts, not re-licensed dataset archives.

## Prior measured research results (not a performance guarantee)

| Model / evaluation | Result |
|---|---:|
| WheelSAM external sampled test, positive-mask mean IoU (19 positive source frames of 24 total) | 0.748 |
| WheelSAM sampled-test micro precision / recall | 0.767 / 0.871 |
| RimSAM v1 Wheel Visualizer test (10 source groups), wheel / rim mean IoU | 0.984 / 0.974 |
| RimSAM v1 CarWheels test (14 source groups), wheel / rim mean IoU | 0.838 / 0.868 |
| Wheel Visualizer / CarWheels rim boundary symmetric P90, 256-grid pixels | 7.06 / 19.70 |
| Independent hard-angle challenge: complete eligible full-car strict geometry validation | 0/10 |

The trained head metrics are based on source-group held-out slices and noisy source dataset polygons. The challenge result is from the prior experimental pipelines, including external validation/candidate filters; not a new benchmark of this minimal CLI. Overlap is not contour precision. Some mask heads increased IoU while degrading edge distance. Later experimental fine-tunes are deliberately not included in this release; improved generalization and production readiness have not been established.

### Known failures

- Severe foreshortening and thin far-wheel visibility cause incomplete contours.
- Dark glossy bodywork, bumper trim and reflections can be mistaken for wheels.
- Outer rim and tire edges can merge, causing missing or consumed sidewall.
- Low-resolution, highlights, cropped wheels and hidden contours have no reliable full boundary evidence.
- A fitted ellipse can overrun bodywork or invisible portions. Treat it as a diagnostic only.
- An automatic proposal can have high uncalibrated probability and still be wrong.

### Checkpoints

The independently trained weights are supplied as numeric-only NPZ files. Every tensor was compared for exact equality with the original state dictionary. See weights/manifest.json for converted and original checkpoint SHA256; the hashes identify exact model versions and do not prove safety. The original PyTorch file hashes below identify the source checkpoints used in the prior measured experiments, not additional files included in this repository.

- WheelSAM SHA256: `ba4fcedac1f8571e4b3cf10d5d1d3ddda8a6f21532305556f940ae1b23fe0c39`.
- RimSAM semantic v1 SHA256: `1ada4c2f6a5955cbe8292d507d43bcf50483746d489c6c470608a2a44d5ea889`.

- Optional RimSAM semantic v7 comparison: SHA256 `8982aa82e74878cd2a759861bb028d2a5d26479c6cf0301b155fe83ed9f380ce`; same architecture and v1 initialization, updated on 12 manually corrected external train crops (10 CarWheels, 2 Wheel Visualizer), with 24 external training anchors selected per epoch from a pool of 89, over a fixed four-epoch training schedule. Uses no client images. Source-family split remained separate. The mixed difficult-case strict validation remained 0/10; the optional version is not a recommended replacement or proof of a performance gain. No private-data fine-tune is included.

On the same held-out external groups, v7 had Wheel Visualizer rim IoU 0.980 and symmetric rim P90 3.12 pixels; CarWheels rim IoU 0.868 and P90 11.46 pixels at 256 grid. This reduction in boundary distance on labeled crops did not establish strict full-car eligibility.
