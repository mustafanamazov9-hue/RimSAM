# Local smoke test report

Source-only candidate tested in an isolated Python interpreter with installed dependencies; no fresh network installation was attempted, no server or remote inference, and no training/test photographs are packaged.

Tested environment: Windows CPU; Python 3.12.10, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, NumPy 2.5.5, Pillow 13.0.0, OpenCV 4.12.0, timm 0.6.13. Requirements specify compatibility ranges rather than an exact cross-platform lock.

- Unit tests: six passed; verify output shapes/parameter counts, mapping of padded model grid to native pixels, connected components, empty mask, diagnostic ellipse, ROI bounds and checksum/strict-load of all three included numeric heads.
- Original synthetic schematic 640×360 with two explicit manual ROIs: 2 candidates, 2 rim and 2 wheel masks, JSON and local overlay produced in 10.57 s including initialization.
- Previously acquired permissioned public test photo (Wikimedia Commons, CC BY-SA 4.0, BarnCas), 1850×1392, automatic full-frame location: 2 candidate wheel ROIs, 2 rim and 2 wheel masks generated in 15.00 s including initialization. Source photograph/overlay excluded. Visual review: both intended wheel positions proposed; background/ground and bumper pixels incorrectly predicted in raw masks, so no verified boundary or automatic editing eligibility.

The CLI reports `research_candidates_only` and `safe_for_automatic_editing=false` for both. The smoke checks executable behavior, not reliable recognition accuracy or physical geometry. Model-card metrics are separate earlier research measurements.

The optional v7 head also executed with the two synthetic manual ROIs (11.53 s); portable training CLI completed one epoch on two independent generated schematic fixtures (one train, one validation), created a compatible checkpoint, no test groups. This checks execution, not learned generalization.

Final numeric-weight publication candidate: the automatic public-photo inference completed in 13.53 s. All 5 output PNGs (4 masks and overlay) were pixel-identical and all candidate JSON fields matched the original PyTorch-weight smoke run exactly. Each included NPZ was also loaded and its SHA was checked in unit tests. No original photograph or output image is included.
