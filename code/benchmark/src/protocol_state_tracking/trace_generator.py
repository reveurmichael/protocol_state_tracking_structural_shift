from __future__ import annotations

import random

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace, Transition


class TraceGenerator:
    """Sample event sequences and label them with the protocol interpreter."""

    def __init__(self, protocol: Protocol, seed: int) -> None:
        if seed < 0:
            raise ValueError("seed must be non-negative")

        self.protocol = protocol
        self.seed = seed
        self.random = random.Random(seed)
        self.interpreter = ProtocolInterpreter(protocol)
        self._transition_map: dict[tuple[str, str], Transition] = {
            (transition.source, transition.event): transition
            for transition in protocol.transitions
        }

    def generate_valid(self, trace_id: str, target_length: int) -> Trace:
        """Generate a valid trace, stopping early at a terminal state."""

        self._validate_target_length(target_length)
        trace_seed = self._next_trace_seed()
        events = self._sample_valid_events(target_length, random.Random(trace_seed))
        trace = self.interpreter.execute(events, trace_id, trace_seed)

        if not trace.is_valid:
            raise RuntimeError("valid trace sampling produced an invalid trace")

        return trace

    def generate_invalid(self, trace_id: str, target_length: int) -> Trace:
        """Generate a trace with one controlled invalid event."""

        self._validate_target_length(target_length)
        trace_seed = self._next_trace_seed()
        local_random = random.Random(trace_seed)
        events = self._sample_valid_events(target_length, local_random)

        invalid_index = local_random.randrange(len(events))
        state_before = self._state_before_event(events, invalid_index)
        legal_actions = set(self.interpreter.legal_actions(state_before))
        illegal_candidates = [
            event for event in self.protocol.events if event not in legal_actions
        ]
        invalid_event = (
            local_random.choice(illegal_candidates)
            if illegal_candidates
            else "UNKNOWN_EVENT"
        )

        mutated_events = list(events)
        mutated_events[invalid_index] = invalid_event
        trace = self.interpreter.execute(mutated_events, trace_id, trace_seed)

        expected_invalid_step = invalid_index + 1
        if trace.is_valid or trace.first_invalid_step != expected_invalid_step:
            raise RuntimeError("invalid mutation did not create the expected first error")

        return trace

    def generate_pair(
        self,
        pair_id: str,
        target_length: int,
        invalid_index: int | None = None,
    ) -> tuple[Trace, Trace]:
        """Generate a valid/invalid pair with equal input lengths."""
        self._validate_target_length(target_length)
        pair_seed = self._next_trace_seed()
        local_random = random.Random(pair_seed)
        valid_events = self._sample_valid_events(target_length, local_random)
        if invalid_index is None:
            invalid_index = (pair_seed % len(valid_events))
        else:
            invalid_index %= len(valid_events)
        if not 0 <= invalid_index < len(valid_events):
            raise ValueError("invalid_index must be within the sampled event sequence")

        state_before = self._state_before_event(valid_events, invalid_index)
        legal_actions = set(self.interpreter.legal_actions(state_before))
        candidates = [event for event in self.protocol.events if event not in legal_actions]
        invalid_event = local_random.choice(candidates) if candidates else "UNKNOWN_EVENT"
        invalid_events = list(valid_events)
        invalid_events[invalid_index] = invalid_event
        valid_id = f"{pair_id}_valid"
        invalid_id = f"{pair_id}_invalid"
        valid_trace = self.interpreter.execute(
            valid_events, valid_id, pair_seed, invalid_id, target_length
        )
        invalid_trace = self.interpreter.execute(
            invalid_events, invalid_id, pair_seed, valid_id, target_length
        )
        if invalid_trace.first_invalid_step != invalid_index + 1:
            raise RuntimeError("pair mutation did not create expected first error")
        return valid_trace, invalid_trace

    def _sample_valid_events(
        self,
        target_length: int,
        local_random: random.Random,
    ) -> list[str]:
        current_state = self.protocol.initial_state
        events: list[str] = []

        while len(events) < target_length:
            legal_actions = self.interpreter.legal_actions(current_state)
            if not legal_actions:
                break

            event = local_random.choice(legal_actions)
            events.append(event)
            current_state = self._transition_map[(current_state, event)].target

        if not events:
            raise ValueError("protocol has no executable event from its initial state")

        return events

    def _state_before_event(self, events: list[str], event_index: int) -> str:
        current_state = self.protocol.initial_state
        for event in events[:event_index]:
            current_state = self._transition_map[(current_state, event)].target
        return current_state

    def _next_trace_seed(self) -> int:
        return self.random.randrange(0, 2**31)

    @staticmethod
    def _validate_target_length(target_length: int) -> None:
        if target_length < 1:
            raise ValueError("target_length must be at least 1")
