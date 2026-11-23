from protocol_state_tracking.generator import ProtocolGenerator, motif_counts


def test_same_seed_is_reproducible() -> None:
    first = ProtocolGenerator(10).generate("p_0001", "linear")
    second = ProtocolGenerator(10).generate("p_0001", "linear")

    assert first == second


def test_each_supported_motif_is_valid() -> None:
    generator = ProtocolGenerator(20)

    protocols = [
        generator.generate(f"p_{index}", motif)
        for index, motif in enumerate(("linear", "branch_merge", "retry_loop"))
    ]

    assert [protocol.family_id for protocol in protocols] == [
        "linear",
        "branch_merge",
        "retry_loop",
    ]
    assert all(len(protocol.states) >= 4 for protocol in protocols)


def test_branch_merge_has_two_initial_actions() -> None:
    protocol = ProtocolGenerator(30).generate("p_branch", "branch_merge")
    initial_events = [
        transition.event
        for transition in protocol.transitions
        if transition.source == protocol.initial_state
    ]

    assert initial_events == ["LEFT", "RIGHT"]


def test_retry_loop_has_self_loop() -> None:
    protocol = ProtocolGenerator(40).generate("p_retry", "retry_loop")

    assert any(
        transition.source == transition.target
        for transition in protocol.transitions
    )


def test_unsupported_motif_is_rejected() -> None:
    generator = ProtocolGenerator(50)

    try:
        generator.generate("p_bad", "unknown")
    except ValueError as error:
        assert "unsupported motif" in str(error)
    else:
        raise AssertionError("unsupported motif was accepted")


def test_motif_counts() -> None:
    generator = ProtocolGenerator(60)
    protocols = [
        generator.generate(f"p_{index}", motif)
        for index, motif in enumerate(
            ["linear", "branch_merge", "retry_loop", "linear"]
        )
    ]

    assert motif_counts(protocols) == {
        "linear": 2,
        "branch_merge": 1,
        "retry_loop": 1,
    }
