from __future__ import annotations

import random
from collections import Counter
from typing import Any

import networkx as nx

from protocol_state_tracking.models import Protocol, Transition


SUPPORTED_MOTIFS = ("linear", "branch_merge", "retry_loop")


class ProtocolGenerator:
    """Generate small, deterministic FSM protocols from fixed seeds."""

    def __init__(
        self,
        seed: int,
        min_states: int = 4,
        max_states: int = 8,
    ) -> None:
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if min_states < 4 or max_states < min_states:
            raise ValueError("state range must satisfy 4 <= min_states <= max_states")

        self.seed = seed
        self.min_states = min_states
        self.max_states = max_states
        self.random = random.Random(seed)

    def generate(self, protocol_id: str, motif: str) -> Protocol:
        if motif not in SUPPORTED_MOTIFS:
            raise ValueError(
                f"unsupported motif: {motif}; expected one of {SUPPORTED_MOTIFS}"
            )

        if motif == "linear":
            protocol = self._generate_linear(protocol_id)
        elif motif == "branch_merge":
            protocol = self._generate_branch_merge(protocol_id)
        else:
            protocol = self._generate_retry_loop(protocol_id)

        self._check_reachability(protocol)
        return protocol

    def _state_names(self) -> list[str]:
        count = self.random.randint(self.min_states, self.max_states)
        return [f"S{i}" for i in range(count)]

    @staticmethod
    def _protocol(
        protocol_id: str,
        family_id: str,
        states: list[str],
        events: list[str],
        transitions: list[Transition],
        motifs: list[str],
        seed: int,
    ) -> Protocol:
        return Protocol(
            protocol_id=protocol_id,
            family_id=family_id,
            states=states,
            initial_state=states[0],
            terminal_states=[states[-1]],
            events=events,
            transitions=transitions,
            motifs=motifs,
            generator_seed=seed,
        )

    def _generate_linear(self, protocol_id: str) -> Protocol:
        states = self._state_names()
        events = [f"STEP_{i}" for i in range(len(states) - 1)]
        transitions = [
            Transition(source=states[i], event=events[i], target=states[i + 1])
            for i in range(len(states) - 1)
        ]
        return self._protocol(
            protocol_id,
            "linear",
            states,
            events,
            transitions,
            ["linear"],
            self.seed,
        )

    def _generate_branch_merge(self, protocol_id: str) -> Protocol:
        if self.max_states < 5:
            raise ValueError("branch_merge requires max_states >= 5")

        count = self.random.randint(max(5, self.min_states), self.max_states)
        states = [f"S{i}" for i in range(count)]
        transitions = [
            Transition(source="S0", event="LEFT", target="S1"),
            Transition(source="S0", event="RIGHT", target="S2"),
            Transition(source="S1", event="MERGE_LEFT", target="S3"),
            Transition(source="S2", event="MERGE_RIGHT", target="S3"),
        ]
        events = [transition.event for transition in transitions]

        for i in range(3, count - 1):
            event = f"TAIL_{i - 2}"
            transitions.append(
                Transition(source=states[i], event=event, target=states[i + 1])
            )
            events.append(event)

        return self._protocol(
            protocol_id,
            "branch_merge",
            states,
            events,
            transitions,
            ["branch_merge"],
            self.seed,
        )

    def _generate_retry_loop(self, protocol_id: str) -> Protocol:
        states = self._state_names()
        transitions = [
            Transition(source="S0", event="OPEN", target="S1"),
            Transition(source="S1", event="RETRY", target="S1"),
            Transition(source="S1", event="ACK", target="S2"),
        ]
        events = [transition.event for transition in transitions]

        for i in range(2, len(states) - 1):
            event = f"STEP_{i - 1}"
            transitions.append(
                Transition(source=states[i], event=event, target=states[i + 1])
            )
            events.append(event)

        return self._protocol(
            protocol_id,
            "retry_loop",
            states,
            events,
            transitions,
            ["retry_loop"],
            self.seed,
        )

    @staticmethod
    def _check_reachability(protocol: Protocol) -> None:
        graph: nx.DiGraph[Any, Any] = nx.DiGraph()
        graph.add_nodes_from(protocol.states)
        graph.add_edges_from(
            (transition.source, transition.target)
            for transition in protocol.transitions
        )

        reachable = nx.descendants(graph, protocol.initial_state)
        reachable.add(protocol.initial_state)
        if reachable != set(protocol.states):
            missing = sorted(set(protocol.states) - reachable)
            raise ValueError(f"unreachable states: {missing}")

        for terminal_state in protocol.terminal_states:
            if not nx.has_path(graph, protocol.initial_state, terminal_state):
                raise ValueError(f"terminal state is unreachable: {terminal_state}")


def motif_counts(protocols: list[Protocol]) -> dict[str, int]:
    """Return counts by protocol family for a generation summary."""

    return dict(Counter(protocol.family_id for protocol in protocols))
