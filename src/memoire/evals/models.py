from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, StringConstraints

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ScenarioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MemoryAbility(StrEnum):
    PARTIAL_CUE_RECALL = "partial_cue_recall"
    PATTERN_SEPARATION = "pattern_separation"
    CHANGING_INFORMATION = "changing_information"
    PROSPECTIVE_MEMORY = "prospective_memory"
    METAMEMORY = "metamemory"


class ScenarioScope(ScenarioModel):
    tenant_id: NonEmptyString = "default"
    project_id: NonEmptyString | None = None
    user_id: NonEmptyString | None = None
    agent_id: NonEmptyString | None = None


class ScenarioEvent(ScenarioModel):
    event_id: NonEmptyString
    sequence: Annotated[int, Field(ge=0)]
    kind: NonEmptyString
    occurred_at: AwareDatetime
    scope: ScenarioScope
    content: NonEmptyString
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class CurrentTask(ScenarioModel):
    cue: NonEmptyString
    scope: ScenarioScope
    at: AwareDatetime
    token_budget: Annotated[int, Field(gt=0)] = 2048


class ScenarioIntention(ScenarioModel):
    intention_id: NonEmptyString
    action: NonEmptyString
    trigger: dict[str, JsonValue] = Field(min_length=1)
    expires_at: AwareDatetime | None = None


class ExpectedTrigger(ScenarioModel):
    intention_id: NonEmptyString
    event_id: NonEmptyString
    should_fire: bool


class ExpectedRecall(ScenarioModel):
    required_event_ids: tuple[NonEmptyString, ...] = ()
    forbidden_event_ids: tuple[NonEmptyString, ...] = ()
    conflict_event_groups: tuple[tuple[NonEmptyString, ...], ...] = ()
    triggers: tuple[ExpectedTrigger, ...] = ()
    must_abstain: bool = False
    unknowns: tuple[NonEmptyString, ...] = ()


class EvaluationScenario(ScenarioModel):
    schema_version: Literal["1"]
    scenario_id: NonEmptyString
    description: NonEmptyString
    abilities: Annotated[tuple[MemoryAbility, ...], Field(min_length=1)]
    events: Annotated[tuple[ScenarioEvent, ...], Field(min_length=1)]
    current_task: CurrentTask
    intentions: tuple[ScenarioIntention, ...] = ()
    expected: ExpectedRecall

    @property
    def event_ids(self) -> frozenset[str]:
        return frozenset(event.event_id for event in self.events)

    def model_post_init(self, __context: object) -> None:
        event_ids = [event.event_id for event in self.events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("event IDs must be unique")

        sequences = [event.sequence for event in self.events]
        if len(sequences) != len(set(sequences)):
            raise ValueError("event sequences must be unique")
        if sequences != sorted(sequences):
            raise ValueError("events must be ordered by sequence")

        if any(event.occurred_at > self.current_task.at for event in self.events):
            raise ValueError("events cannot occur after the current task")

        if len(self.abilities) != len(set(self.abilities)):
            raise ValueError("memory abilities must be unique")

        intention_ids = [intention.intention_id for intention in self.intentions]
        if len(intention_ids) != len(set(intention_ids)):
            raise ValueError("intention IDs must be unique")

        required = set(self.expected.required_event_ids)
        forbidden = set(self.expected.forbidden_event_ids)
        overlap = required & forbidden
        if overlap:
            raise ValueError(f"events cannot be both required and forbidden: {sorted(overlap)}")

        referenced_events = required | forbidden
        for group in self.expected.conflict_event_groups:
            if len(group) < 2 or len(group) != len(set(group)):
                raise ValueError("conflict groups must contain at least two distinct events")
            referenced_events.update(group)
        referenced_events.update(trigger.event_id for trigger in self.expected.triggers)

        missing_events = referenced_events - self.event_ids
        if missing_events:
            raise ValueError(f"expectations reference unknown events: {sorted(missing_events)}")

        known_intentions = set(intention_ids)
        missing_intentions = {
            trigger.intention_id for trigger in self.expected.triggers
        } - known_intentions
        if missing_intentions:
            raise ValueError(
                f"expectations reference unknown intentions: {sorted(missing_intentions)}"
            )

        if self.expected.must_abstain and not self.expected.unknowns:
            raise ValueError("abstention scenarios must identify at least one unknown")
