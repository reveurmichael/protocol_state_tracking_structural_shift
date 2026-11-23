"""Run the independent Llama audit on a baseline-vs-guarded dev evaluation.

Run after llama31_split_eval.py from the repository root:
    python scripts/llama31_audit_dev_results.py
"""
from __future__ import annotations

from pathlib import Path

import llama31_audit_rescore as audit


audit.DATA = Path(
    "datasets/protocol_state_tracking_v1/chat/"
    "compact_delta_conservative200_balanced_messages/dev.jsonl"
)
audit.PRED_ROOT = Path("outputs/llama31/seed46_dev_baseline_guarded_v1")
audit.OUT = audit.PRED_ROOT / "audit_rescore_v1"
audit.MODES = ("baseline", "guarded_loop_only")

if __name__ == "__main__":
    audit.main()
