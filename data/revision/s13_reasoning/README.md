# S13 recorded data

These selected records support v17 Tables S42–S43. See the
[CPU audit and configuration guide](../../../code/revision/s13_reasoning/README.md).

All 1,536 formal outcomes are included: eight conditions on the same 192 inputs.
`on` is the recorded native HIGH condition. `raw/` and `archived_scores/` contain
lossless gzip files; `SHA256SUMS.json` hashes the published files. Each raw receipt
also retains the hash of the original uncompressed JSONL. Model receipt paths are
reduced to their filenames; source hashes and transformations are in `provenance.json`.
No model weights or trained adapters are included.
