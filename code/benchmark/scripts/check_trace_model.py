from protocol_state_tracking.models import Trace


trace_data = {
    "trace_id": "p_0001_t_001",
    "protocol_id": "p_0001",
    "initial_state": "S0",
    "events": ["OPEN", "ACK", "CLOSE"],
    "states": ["S0", "S1", "S2", "S3"],
    "steps": [
        {
            "step": 1,
            "event": "OPEN",
            "state_before": "S0",
            "state_after": "S1",
            "legal_actions": ["OPEN"],
            "is_valid": True,
        },
        {
            "step": 2,
            "event": "ACK",
            "state_before": "S1",
            "state_after": "S2",
            "legal_actions": ["ACK"],
            "is_valid": True,
        },
        {
            "step": 3,
            "event": "CLOSE",
            "state_before": "S2",
            "state_after": "S3",
            "legal_actions": ["CLOSE"],
            "is_valid": True,
        },
    ],
    "is_valid": True,
    "first_invalid_step": None,
    "generator_seed": 2026080802,
}



trace = Trace.model_validate(trace_data)

print("Trace validation: OK")
print(trace.model_dump_json(indent=2))