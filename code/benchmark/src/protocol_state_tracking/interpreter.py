from __future__ import annotations

from protocol_state_tracking.models import Protocol, Trace, TraceStep, Transition


class ProtocolInterpreter:
    """Execute event sequences against a deterministic protocol."""

    def __init__(self, protocol: Protocol) -> None:
        self.protocol = protocol
        self._transition_map: dict[tuple[str, str], Transition] = {
            (transition.source, transition.event): transition
            for transition in protocol.transitions
        }

    def legal_actions(self, state: str) -> list[str]:
        """Return legal events in the protocol's declared event order."""

        if state not in self.protocol.states:
            raise ValueError(f"unknown state: {state}")

        return [
            event
            for event in self.protocol.events
            if (state, event) in self._transition_map
        ]

    def execute(
        self,
        events: list[str],
        trace_id: str,
        generator_seed: int,
        paired_trace_id: str | None = None,
        target_length: int | None = None,
    ) -> Trace:
        """Execute events and stop at the first invalid event."""

        if not events:
            raise ValueError("events must not be empty")

        current_state = self.protocol.initial_state
        states = [current_state]
        steps: list[TraceStep] = []
        first_invalid_step: int | None = None

        for step_number, event in enumerate(events, start=1):
            legal_actions = self.legal_actions(current_state)
            transition = self._transition_map.get((current_state, event))

            if transition is None:
                steps.append(
                    TraceStep(
                        step=step_number,
                        event=event,
                        state_before=current_state,
                        state_after=None,
                        legal_actions=legal_actions,
                        is_valid=False,
                    )
                )
                first_invalid_step = step_number
                break

            next_state = transition.target
            steps.append(
                TraceStep(
                    step=step_number,
                    event=event,
                    state_before=current_state,
                    state_after=next_state,
                    legal_actions=legal_actions,
                    is_valid=True,
                )
            )
            current_state = next_state
            states.append(current_state)

        return Trace(
            trace_id=trace_id,
            protocol_id=self.protocol.protocol_id,
            initial_state=self.protocol.initial_state,
            events=events,
            states=states,
            steps=steps,
            is_valid=first_invalid_step is None,
            first_invalid_step=first_invalid_step,
            generator_seed=generator_seed,
            paired_trace_id=paired_trace_id,
            target_length=target_length if target_length is not None else len(events),
        )
