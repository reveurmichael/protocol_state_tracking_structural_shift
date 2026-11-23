from protocol_state_tracking.baselines import EventNgramBaseline, LastEventBaseline, MajorityBaseline
from protocol_state_tracking.generator import ProtocolGenerator
from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Trace


def traces() -> list[Trace]:
    protocol = ProtocolGenerator(900, 5, 5).generate("p", "retry_loop")
    interpreter = ProtocolInterpreter(protocol)
    return [
        interpreter.execute(["OPEN", "ACK", "STEP_1"], "v", 1),
        interpreter.execute(["OPEN", "UNKNOWN"], "i", 2),
    ]


def test_majority_baseline() -> None:
    data = traces()
    model = MajorityBaseline()
    model.fit(data)
    assert len(model.predict(data)) == 2


def test_last_event_baseline() -> None:
    data = traces()
    model = LastEventBaseline()
    model.fit(data)
    assert len(model.predict(data)) == 2


def test_ngram_baselines() -> None:
    data = traces()
    for ngram in [(1, 1), (1, 2)]:
        model = EventNgramBaseline(ngram)
        model.fit(data)
        assert len(model.predict(data)) == 2
