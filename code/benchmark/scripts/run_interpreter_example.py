from pathlib import Path

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol


PROJECT_ROOT = Path(__file__).parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "data" / "examples" / "protocol_valid.json"


def main() -> None:
    protocol = Protocol.model_validate_json(PROTOCOL_PATH.read_text(encoding="utf-8"))
    interpreter = ProtocolInterpreter(protocol)

    valid_trace = interpreter.execute(
        events=["OPEN", "ACK", "CLOSE"],
        trace_id="generated_valid_001",
        generator_seed=2026081001,
    )
    invalid_trace = interpreter.execute(
        events=["OPEN", "CLOSE"],
        trace_id="generated_invalid_001",
        generator_seed=2026081002,
    )

    print("Valid trace:")
    print(valid_trace.model_dump_json(indent=2))
    print("\nInvalid trace:")
    print(invalid_trace.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
