from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Transition(BaseModel):
    """A deterministic transition in a finite-state protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    event: str = Field(min_length=1)
    target: str = Field(min_length=1)


class Protocol(BaseModel):
    """A validated deterministic finite-state protocol."""

    model_config = ConfigDict(extra="forbid")

    protocol_id: str = Field(min_length=1)
    family_id: str = Field(min_length=1)
    states: list[str] = Field(min_length=1)
    initial_state: str = Field(min_length=1)
    terminal_states: list[str] = Field(min_length=1)
    events: list[str] = Field(min_length=1)
    transitions: list[Transition] = Field(min_length=1)
    motifs: list[str] = Field(default_factory=list)
    generator_seed: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_protocol(self) -> Protocol:
        if len(self.states) != len(set(self.states)):
            raise ValueError("states must not contain duplicates")

        if len(self.events) != len(set(self.events)):
            raise ValueError("events must not contain duplicates")

        if len(self.terminal_states) != len(set(self.terminal_states)):
            raise ValueError("terminal_states must not contain duplicates")

        state_set = set(self.states)
        event_set = set(self.events)

        if self.initial_state not in state_set:
            raise ValueError("initial_state must be included in states")

        unknown_terminal_states = set(self.terminal_states) - state_set
        if unknown_terminal_states:
            raise ValueError(
                "terminal_states contain unknown states: "
                f"{sorted(unknown_terminal_states)}"
            )

        transition_keys: set[tuple[str, str]] = set()

        for transition in self.transitions:
            if transition.source not in state_set:
                raise ValueError(
                    f"transition source is unknown: {transition.source}"
                )

            if transition.target not in state_set:
                raise ValueError(
                    f"transition target is unknown: {transition.target}"
                )

            if transition.event not in event_set:
                raise ValueError(
                    f"transition event is unknown: {transition.event}"
                )

            key = (transition.source, transition.event)
            if key in transition_keys:
                raise ValueError(
                    "duplicate deterministic transition: "
                    f"state={transition.source}, event={transition.event}"
                )

            transition_keys.add(key)

        return self


class TraceStep(BaseModel):
    """One executed event in a protocol trace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int = Field(ge=1)
    event: str = Field(min_length=1)
    state_before: str = Field(min_length=1)
    state_after: str | None = None
    legal_actions: list[str]
    is_valid: bool

    @model_validator(mode="after")
    def validate_step(self) -> TraceStep:
        if len(self.legal_actions) != len(set(self.legal_actions)):
            raise ValueError("legal_actions must not contain duplicates")

        if any(not action for action in self.legal_actions):
            raise ValueError("legal_actions must not contain empty strings")

        if self.is_valid:
            if self.event not in self.legal_actions:
                raise ValueError(
                    "a valid event must be included in legal_actions"
                )

            if self.state_after is None:
                raise ValueError(
                    "a valid step must contain state_after"
                )
        else:
            if self.event in self.legal_actions:
                raise ValueError(
                    "an invalid event must not be included in legal_actions"
                )

            if self.state_after is not None:
                raise ValueError(
                    "an invalid step must not contain state_after"
                )

        return self


class Trace(BaseModel):
    """A valid trace or a trace stopped at its first invalid event."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)
    protocol_id: str = Field(min_length=1)
    initial_state: str = Field(min_length=1)
    events: list[str] = Field(min_length=1)
    states: list[str] = Field(min_length=1)
    steps: list[TraceStep] = Field(min_length=1)
    is_valid: bool
    first_invalid_step: int | None = Field(default=None, ge=1)
    generator_seed: int = Field(ge=0)
    paired_trace_id: str | None = None
    target_length: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_trace(self) -> Trace:
        if any(not event for event in self.events):
            raise ValueError("events must not contain empty strings")

        if any(not state for state in self.states):
            raise ValueError("states must not contain empty strings")

        if self.states[0] != self.initial_state:
            raise ValueError(
                "states must begin with initial_state"
            )

        if len(self.steps) > len(self.events):
            raise ValueError(
                "steps must not be longer than events"
            )

        if len(self.steps) > len(self.states):
            raise ValueError(
                "steps must not be longer than recorded states"
            )

        for index, trace_step in enumerate(self.steps):
            expected_step_number = index + 1

            if trace_step.step != expected_step_number:
                raise ValueError(
                    "step numbers must be consecutive and start at 1"
                )

            if trace_step.event != self.events[index]:
                raise ValueError(
                    "step events must match the events sequence"
                )

            if trace_step.state_before != self.states[index]:
                raise ValueError(
                    "state_before must match the states sequence"
                )

        if self.is_valid:
            self._validate_valid_trace()
        else:
            self._validate_invalid_trace()

        return self

    def _validate_valid_trace(self) -> None:
        if self.first_invalid_step is not None:
            raise ValueError(
                "a valid trace must not contain first_invalid_step"
            )

        if len(self.steps) != len(self.events):
            raise ValueError(
                "a valid trace must contain one step per event"
            )

        if len(self.states) != len(self.events) + 1:
            raise ValueError(
                "a valid trace must contain len(events) + 1 states"
            )

        for index, trace_step in enumerate(self.steps):
            if not trace_step.is_valid:
                raise ValueError(
                    "a valid trace must contain only valid steps"
                )

            if trace_step.state_after != self.states[index + 1]:
                raise ValueError(
                    "state_after must match the next state"
                )

    def _validate_invalid_trace(self) -> None:
        if self.first_invalid_step is None:
            raise ValueError(
                "an invalid trace must contain first_invalid_step"
            )

        if self.first_invalid_step > len(self.events):
            raise ValueError(
                "first_invalid_step exceeds the event sequence"
            )

        if len(self.steps) != self.first_invalid_step:
            raise ValueError(
                "an invalid trace must stop at first_invalid_step"
            )

        if len(self.states) != self.first_invalid_step:
            raise ValueError(
                "invalid trace states must stop before the invalid event"
            )

        for index, trace_step in enumerate(self.steps[:-1]):
            if not trace_step.is_valid:
                raise ValueError(
                    "steps before first_invalid_step must be valid"
                )

            if trace_step.state_after != self.states[index + 1]:
                raise ValueError(
                    "state_after must match the next state"
                )

        if self.steps[-1].is_valid:
            raise ValueError(
                "the final recorded step of an invalid trace must be invalid"
            )
