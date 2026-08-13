from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memoire.evals import EvaluationScenario, MemoryAbility

FIXTURE_DIR = Path(__file__).parents[2] / "fixtures" / "evaluation"


@pytest.mark.parametrize("path", sorted(FIXTURE_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_example_scenarios_validate_and_round_trip(path: Path) -> None:
    scenario = EvaluationScenario.model_validate_json(path.read_text())

    assert EvaluationScenario.model_validate_json(scenario.model_dump_json()) == scenario


def test_examples_cover_each_target_ability() -> None:
    covered = {
        ability
        for path in FIXTURE_DIR.glob("*.json")
        for ability in EvaluationScenario.model_validate_json(path.read_text()).abilities
    }

    assert covered == set(MemoryAbility)


def test_scenario_schema_is_versioned() -> None:
    schema = EvaluationScenario.model_json_schema()

    assert schema["properties"]["schema_version"]["const"] == "1"


def test_scenario_rejects_unknown_schema_version() -> None:
    data = _valid_scenario_data()
    data["schema_version"] = "2"

    with pytest.raises(ValidationError, match="Input should be '1'"):
        EvaluationScenario.model_validate(data)


def test_scenario_rejects_duplicate_event_ids() -> None:
    data = _valid_scenario_data()
    data["events"][1]["event_id"] = data["events"][0]["event_id"]

    with pytest.raises(ValidationError, match="event IDs must be unique"):
        EvaluationScenario.model_validate(data)


def test_scenario_rejects_unknown_evidence_references() -> None:
    data = _valid_scenario_data()
    data["expected"]["required_event_ids"] = ["evt-missing"]

    with pytest.raises(ValidationError, match="expectations reference unknown events"):
        EvaluationScenario.model_validate(data)


def test_scenario_rejects_required_and_forbidden_overlap() -> None:
    data = _valid_scenario_data()
    data["expected"]["forbidden_event_ids"] = data["expected"]["required_event_ids"]

    with pytest.raises(ValidationError, match="events cannot be both required and forbidden"):
        EvaluationScenario.model_validate(data)


def test_abstention_requires_an_explicit_unknown() -> None:
    data = _valid_scenario_data()
    data["expected"]["must_abstain"] = True

    with pytest.raises(ValidationError, match="abstention scenarios must identify"):
        EvaluationScenario.model_validate(data)


def _valid_scenario_data() -> dict[str, Any]:
    scenario = EvaluationScenario.model_validate_json(
        (FIXTURE_DIR / "partial_cue_recall.json").read_text()
    )
    return scenario.model_dump(mode="json")
