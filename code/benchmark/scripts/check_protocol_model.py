from protocol_state_tracking.models import Protocol


protocol_data = {
    "protocol_id": "p_0001",
    "family_id": "linear",
    "states": ["S0", "S1", "S2", "S3"],
    "initial_state": "S0",
    "terminal_states": ["S3"],
    "events": ["OPEN", "ACK", "CLOSE"],
    "transitions": [
        {
            "source": "S0",
            "event": "OPEN",
            "target": "S1",
        },
        {
            "source": "S1",
            "event": "ACK",
            "target": "S2",
        },
        {
            "source": "S2",
            "event": "CLOSE",
            "target": "S3",
        },
    ],
    "motifs": ["linear"],
    "generator_seed": 2026080801,
}


protocol = Protocol.model_validate(protocol_data)

print("Protocol validation: OK")
print(f"Protocol ID: {protocol.protocol_id}")
print(f"Initial state: {protocol.initial_state}")
print(f"Terminal states: {protocol.terminal_states}")
print(f"Number of states: {len(protocol.states)}")
print(f"Number of transitions: {len(protocol.transitions)}")

print("\nValidated protocol JSON:")
print(protocol.model_dump_json(indent=2))