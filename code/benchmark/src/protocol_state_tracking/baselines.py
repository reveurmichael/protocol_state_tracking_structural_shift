from __future__ import annotations

from collections import Counter, defaultdict

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace


class MajorityBaseline:
    def __init__(self) -> None:
        self.label = True

    def fit(self, traces: list[Trace]) -> None:
        counts = Counter(trace.is_valid for trace in traces)
        self.label = counts[True] >= counts[False]

    def predict(self, traces: list[Trace]) -> list[bool]:
        return [self.label] * len(traces)


class LastEventBaseline:
    def __init__(self) -> None:
        self.global_label = True
        self.by_event: dict[str, bool] = {}

    def fit(self, traces: list[Trace]) -> None:
        majority = MajorityBaseline()
        majority.fit(traces)
        self.global_label = majority.label
        grouped: defaultdict[str, list[bool]] = defaultdict(list)
        for trace in traces:
            grouped[trace.events[-1]].append(trace.is_valid)
        self.by_event = {
            event: sum(labels) >= len(labels) / 2
            for event, labels in grouped.items()
        }

    def predict(self, traces: list[Trace]) -> list[bool]:
        fallback = self.global_label
        return [self.by_event.get(trace.events[-1], fallback) for trace in traces]


class EventNgramBaseline:
    def __init__(self, ngram_range: tuple[int, int]) -> None:
        self.vectorizer = CountVectorizer(ngram_range=ngram_range, token_pattern=r"[^ ]+")
        self.classifier = LogisticRegression(max_iter=1000, random_state=0)
        self.fallback = MajorityBaseline()
        self._fitted = False

    def fit(self, traces: list[Trace]) -> None:
        self.fallback.fit(traces)
        labels = [trace.is_valid for trace in traces]
        if len(set(labels)) < 2:
            return
        self.classifier.fit(self.vectorizer.fit_transform(self._texts(traces)), labels)
        self._fitted = True

    def predict(self, traces: list[Trace]) -> list[bool]:
        if not self._fitted:
            return self.fallback.predict(traces)
        return [bool(value) for value in self.classifier.predict(self.vectorizer.transform(self._texts(traces)))]

    @staticmethod
    def _texts(traces: list[Trace]) -> list[str]:
        return [" ".join(trace.events) for trace in traces]


class InterpreterBaseline:
    def __init__(self, protocols: dict[str, Protocol]) -> None:
        self.interpreters = {
            protocol_id: ProtocolInterpreter(protocol)
            for protocol_id, protocol in protocols.items()
        }

    def predict(self, traces: list[Trace]) -> list[bool]:
        predictions: list[bool] = []
        for trace in traces:
            interpreter = self.interpreters[trace.protocol_id]
            replay = interpreter.execute(trace.events, trace.trace_id, trace.generator_seed)
            predictions.append(replay.is_valid)
        return predictions
