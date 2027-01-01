# Included lightweight learned heads

The upstream MobileSAM checkpoint is obtained from the official link in the main README, not distributed here.

- `wheelsam.npz`: 72,627 own trained semantic parameters and scalar threshold 0.7; whole-wheel localization.
- `rimsam-semantic-v1.npz`: 125,282 own trained semantic parameters, whole-wheel and metal-rim proposal. Default.
- `rimsam-semantic-v7.npz`: same architecture, additional externally labeled training; optional research comparison, not a safety upgrade.

Files contain only primitive numeric arrays; the conversion was checked for exact equality of every original tensor. See manifest.json for original and converted checksum, metadata and byte count. The loader verifies known filenames against the expected SHA256 and uses NumPy with allow_pickle=False. Local training can produce custom .pth/.pt state dictionaries; use trusted files, distinguishable names and independent checksum verification.

See MODEL_CARD.md for dataset provenance and limitations, and LICENSE.md for terms/attribution. No raw photos, annotation archives, embeddings or upstream weights are included.
