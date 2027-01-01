# Train compatible heads on authorized masks

A trainable semantic decoder is included. This small, generic reproduction path accepts locally provided masks; it does not fetch any dataset or reproduce private preprocessing. Only train on source images you have permission to use. Do not mix augmented variants of the same original, scene, or vehicle family across train/validation/test.

Use a JSON manifest with an array of records:

```json
[
  {"image":"images/one.jpg","group":"vehicle-a","split":"train","masks":["masks/one-wheel.png","masks/one-body.png","masks/one-bumper.png"]},
  {"image":"images/two.jpg","group":"vehicle-b","split":"val","masks":["masks/two-wheel.png","masks/two-body.png","masks/two-bumper.png"]}
]
```

For `wheel`, masks represent visible whole-wheel, other body, bumper in this exact order. For `rim`, provide whole-wheel and metal-rim envelope. Masks must be single-channel binary, same dimensions as EXIF-oriented source, 0 background and 255 foreground. Optional `valid` list supplies one binary supervision mask per channel (0 unknown/excluded, 255 known); omit only where all source annotations are trustworthy. Full car inputs for wheel and clean wheel crops for rim are expected. Encoder resizing/padding is handled consistently.

```bash
python -m rimsam.train wheel manifest.json --mobile-checkpoint checkpoints/mobile_sam.pt --out checkpoints/new-wheelsam.pt --epochs 12
python -m rimsam.train rim manifest-rim.json --mobile-checkpoint checkpoints/mobile_sam.pt --out checkpoints/new-rimsam.pth --epochs 12
```

The frozen encoder extracts features in memory, then updates the small semantic decoder. Checkpoint chosen by masked validation IoU; held-out test is never used for selection. This is a portable training example, not an exact reproduction of all the historical dataset selection, augmentation, loss and sampling recipes. CPU feature extraction is slow and scales with manifest size. Inspect mask boundaries and explicit unknown areas as well as mean IoU.
