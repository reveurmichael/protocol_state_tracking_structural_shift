from __future__ import annotations

import json
from typing import Any

from protocol_state_tracking.rendering import Supervision


def parse_prediction(text: str, supervision: Supervision) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prediction must be strict JSON without markdown or trailing text") from exc
    if not isinstance(value, dict) or set(value) - {"is_valid", "states", "state_changes", "first_invalid_step"}:
        raise ValueError("prediction must be a JSON object with allowed fields")
    if not isinstance(value.get("is_valid"), bool):
        raise ValueError("is_valid must be boolean")
    if supervision == "final_answer":
        if set(value) != {"is_valid"}:
            raise ValueError("final_answer requires only is_valid")
    elif supervision == "full_snapshot":
        if set(value) != {"is_valid", "states", "first_invalid_step"} or not isinstance(value["states"], list):
            raise ValueError("full_snapshot requires states and first_invalid_step")
    else:
        if set(value) != {"is_valid", "state_changes", "first_invalid_step"} or not isinstance(value["state_changes"], list):
            raise ValueError("delta formats require state_changes and first_invalid_step")
    return value
