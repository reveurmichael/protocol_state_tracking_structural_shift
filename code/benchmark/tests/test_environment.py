from pathlib import Path

import yaml


def test_week1_config_is_loadable() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "week1.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["protocols"] == 50
    assert config["traces_per_protocol"] == 20
    assert 0 < config["valid_trace_ratio"] < 1

