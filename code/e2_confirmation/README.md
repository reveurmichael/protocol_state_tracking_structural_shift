# Projection-intervention confirmation

The frozen runner, analyzer, plan, configuration, scoring sources, and recorded verification result are preserved without changes. Public plotting inputs are `data/e2_conditions.csv` and `data/e2_effects.json`.

The independent CPU verifier checks the original archive and sidecar, replays protocol inputs, rescores native outputs, and reproduces the four primary bootstrap intervals. Its interface is:

```sh
python code/e2_confirmation/verify.py data/raw/a5_e2_paper_materials.zip --output-dir /tmp/pst-e2-audit
```

The checksum sidecar must be beside the archive under the name `a5_e2_paper_materials.zip.sha256`. NumPy is required. The original raw ZIP and its checksum sidecar are included in `data/raw/`; aggregate files alone cannot substitute for that archive.

There are 192 confirmation protocols, two fixed Qwen checkpoints, two task conditions, and six intervention conditions. The four primary contrasts use adjusted 98.75% intervals; secondary complete-generation metrics use the stated descriptive 95% intervals. The source distinguishes explicit-state and full-history tasks. It disables selected LoRA projection updates while retaining base projections.

The experiment preparation helper `A5_E2_freeze_confirmation.py` and its available Python dependencies are supplied beside the frozen runner. The independent verifier does not depend on that helper. Frozen scripts are supplied as provenance and for inspection, not as a claim of a portable, complete training or inference installation.
