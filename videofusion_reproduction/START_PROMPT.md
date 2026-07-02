# Codex start prompt

Use the `videofusion-reproduction` skill in this workspace.

The VideoFusion paper PDF, source code, M3SVD dataset, and any available checkpoints are already somewhere under the current folder. Do not download replacements or overwrite original files.

Start by locating and auditing the local assets. Then create or validate the conda environment named exactly `videofusion` with Python 3.9. Follow the staged workflow: environment -> data audit -> paper/code alignment -> smoke tests -> pretrained inference -> smoke training -> paper-faithful training/evaluation.

Maintain separate code-faithful and paper-faithful configs, document all discrepancies, and never claim numerical reproduction without matching metric provenance. Put all new outputs under `reproduction/`, `tools/repro/`, and `options/repro/`.
