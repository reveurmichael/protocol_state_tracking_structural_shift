# S14 scientific records

These files accompany Section S14 and Tables S44–S46 of the v17 revised manuscript.

| Directory | Contents | Analysis entry point |
| --- | --- | --- |
| `gemma_budget/` | 384 shared prompts/references, protocol strata, 1024- and 2048-token native ON continuations, generation settings and archived scientific summary | [S14 verifier](../../../code/revision/s14_budget_api/README.md) |
| `bailian48/` | 48 prompts/references and all 144 request outcomes from three hosted models, including one failed request | Same verifier; denominator remains 48 per model |
| `official96/` | 96 prompts/references and official DeepSeek final outputs; matching Gemma results are selected from `gemma_budget/` by trace ID | Same verifier; reported separately from Bailian48 |

`provenance.json` records source archive/member hashes, published-file hashes and field selection. Final answer content is unchanged. Files have been curated to exclude credentials, account information, provider tenant endpoints and machine-specific control records. The verifier checks the original strict scoring separately from a bounded outer-fence diagnostic.

Run from the repository root:

```sh
python code/revision/s14_budget_api/verify.py
```

The program needs Python and NumPy, makes no API calls and writes `.audit/s14/report.json`.
