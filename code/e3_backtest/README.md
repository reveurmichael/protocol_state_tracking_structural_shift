# Original-task backtest

The E3 plan, runtime configuration, analysis, scoring sources, and CPU verifier are preserved. Available companion helpers from the full original E3 archive are included without changes. The original archive is placed in `data/raw/a5_e3_results.tar.gz`.

From the repository root, use Python 3.12+ and NumPy:

```sh
python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir /tmp/pst-e3-audit
```

The explicit archive option is necessary for the reorganized layout: the preserved verifier's historical default points beside the script. The command extracts into the output directory, checks source and completion hashes, scores 6,240 recorded outputs, and reproduces 66 stored effect intervals. It does not train a model or generate new predictions.

The backtest uses two fixed checkpoints and previously evaluated Test-ID and Family OOD inputs. The Length subset is scored from Family OOD outputs without extra generation. Intervals are exploratory and conditional on these checkpoints. This evaluation is distinct from the new-protocol projection confirmation. The later direct metric-response analysis reuses these same outputs.

The packaged Python files retain the original server model paths and frozen source hashes. CPU output verification is supported by the compact archive; rerunning GPU inference additionally requires the original model, adapters, environment, and preparation assets.
