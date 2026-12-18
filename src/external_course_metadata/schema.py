"""Output schema of the model for one external course.

ExternalCourseLLMOutput mirrors Section 5 of EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT in
src/prompts/prompts_v4_1.py: the fields an external course's catalogue lacks. Keep the two in sync (a test
checks the example in the prompt against this schema and its key order).

The other fields of the stored row (description, learning outcomes, ...) come from the catalogue
itself. `learning_level` is in both: the catalogue's level is stored when it has one, the model's
judgement only when it does not. `keywords` is built by code from the model's `keywords_list`
(the catalogue's own tags are mostly the course title), see build_row in src/external_course_metadata/extraction.py.

Like a rolled-up course, the stored row has competencies from ONE area: the list of its primary
area, which is never empty; the other two lists are `[]`. The prompt asks for that, the validator
below rejects an answer whose primary list is empty (so the LLM client asks again, as for any
answer that breaks the schema), and build_row empties any other list the model filled anyway.
"""

from pydantic import BaseModel, model_validator

from src.course_metadata.schema import COMPETENCY_FIELD_OF_AREA, CourseDomainCompetency
from src.resource_metadata.schema import (
    BloomLevel,
    Designation,
    EmployeeGroup,
    KcmCompetency,
    Keyword,
    LearningLevel,
    Prerequisite,
    PrimaryCompetencyArea,
    StoLevelJudgement,
)


class ExternalCourseLLMOutput(BaseModel):
    """The fields the model generates for one external course, in the prompt's order."""

    keywords_list: list[Keyword]  # code builds the `keywords` column from it
    learning_level: LearningLevel  # stored only when the catalogue has no level
    prerequisites: list[Prerequisite]
    bloom_taxonomy: list[BloomLevel]
    primary_competency_area: PrimaryCompetencyArea
    behavioural_competencies: list[KcmCompetency]
    functional_competencies: list[KcmCompetency]
    domain_competencies: list[CourseDomainCompetency]  # theme is never null
    sto_level: StoLevelJudgement
    responsibilities_addressed: list[str]
    activities_enabled: list[str]
    target_employee_groups: list[EmployeeGroup]
    target_roles: list[Designation]
    target_roles_exclusions: list[Designation]

    @property
    def primary_competency_field(self) -> str:
        """The competency field of the primary area, e.g. "domain_competencies"."""
        return COMPETENCY_FIELD_OF_AREA[self.primary_competency_area.value]

    @model_validator(mode="after")
    def has_competencies_in_its_primary_area(self) -> "ExternalCourseLLMOutput":
        """The primary area's competency list is not empty (the course always gets a competency)."""
        if not getattr(self, self.primary_competency_field):
            raise ValueError(
                f"{self.primary_competency_field} is empty, but the primary competency area is "
                f"{self.primary_competency_area.value}"
            )
        return self
