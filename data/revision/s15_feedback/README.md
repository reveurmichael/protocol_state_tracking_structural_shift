# S15 recorded data

These selected records support v17 Tables S47–S49. See the
[CPU audit and configuration guide](../../../code/revision/s15_feedback/README.md).

All 192 reused direct outputs and 384 additional revisions are retained. The direct
records are the same S13 base-OFF outputs, not a new independent baseline. Frozen
revision messages and prompt token IDs are in `requests.json.gz`. Raw outputs and
archived per-row scores are losslessly compressed. `provenance.json` documents
source hashes and the limited path-prefix change to the binding metadata;
`SHA256SUMS.json` covers the published files. No model weights, private service
configuration, or GPU environment is included.
