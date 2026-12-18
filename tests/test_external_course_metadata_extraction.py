"""External courses: catalogue fields in, one model call per course, a v5 roll-up row out."""

import asyncio
import json
import re

import pytest
from pydantic import ValidationError

from src.prompts import prompts_v4_1
from src.config import RetryPolicy
from src.external_course_metadata import extraction
from src.external_course_metadata.extraction import (
    CATALOGUE_RATIONALE,
    ROW_COLUMNS,
    CourseSkippedError,
    PreparedCourse,
    build_row,
    build_system_prompt,
    build_user_prompt,
    create_table_sql,
    prompt_payload,
    selected_ids,
    build_arg_parser,
)
from src.external_course_metadata.schema import ExternalCourseLLMOutput
from src.llm import QuotaExhaustedError
from tests.conftest import sql_text

SYSTEM_PROMPT = prompts_v4_1.EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT
RUN_INFO = {"model_used": "gemini-test", "prompt_version": "v4_1", "resource_prompt_version": "external"}


def example(prompt):
    return re.search(r"```json\n(.*?)\n```", prompt, re.S).group(1)


def generated(**changes) -> ExternalCourseLLMOutput:
    """The prompt's own example as a model answer, with `changes` (validated like an answer)."""
    return ExternalCourseLLMOutput.model_validate({**json.loads(example(SYSTEM_PROMPT)), **changes})


def catalogue_course(**changes):
    course = {
        "course_id": "ext_1",
        "name": "Policy Analysis",
        "topic": None,
        "language": "English",
        "presenters": ["Coursera", "University of Michigan", " "],
        "description": "Develop data analysis skills for policy analysis.",
        "learning_outcomes": ["Apply t-tests to policy data."],
        "course_coverage": "Develop data analysis skills for policy analysis.",
        "keywords": ["policy analysis"],
        "learning_level": "Intermediate",
        "learning_mode": "Online",
        "primary_competency_area": "Functional",
        "behavioural_competencies": [],
        "functional_competencies": [{"theme": "Data Analytics", "sub_theme": "Data Analysis & Visualization"}],
        "domain_competencies": [],
    }
    return {**course, **changes}


# --- The prompt ---------------------------------------------------------------------------------


def test_rows_are_stored_under_prompt_version_v4_1():
    assert prompts_v4_1.PROMPT_VERSION == "v4_1"
    assert extraction.PROMPTS is prompts_v4_1


def test_the_prompt_example_matches_the_schema_and_its_key_order():
    document = example(SYSTEM_PROMPT)
    ExternalCourseLLMOutput.model_validate_json(document)
    assert list(json.loads(document)) == list(ExternalCourseLLMOutput.model_fields)


def test_the_reference_data_placeholders_are_all_filled():
    assert set(re.findall(r"\{\{[A-Z_]+\}\}", SYSTEM_PROMPT)) == {
        "{{KCM_CATALOGUE}}",
        "{{SGOS_TREE}}",
        "{{DESIGNATION_LIST}}",
    }
    assert not re.findall(r"\{\{[A-Z_]+\}\}", build_system_prompt())


def test_the_payload_uses_the_prompt_names_and_leaves_out_what_the_prompt_ignores():
    payload = prompt_payload(catalogue_course())
    assert list(payload) == [
        "title",
        "description",
        "learning_outcomes",
        "search_tags",
        "learning_level",
        "primary_competency_area",
        "functional_competencies",
    ]  # topic (None) and the empty competency lists are left out
    assert payload["title"] == "Policy Analysis"
    assert payload["search_tags"] == ["policy analysis"]


def test_the_user_prompt_wraps_the_payload_as_json():
    prompt = build_user_prompt(catalogue_course())
    body = re.search(r"<course_information_json>\n(.*)\n</course_information_json>", prompt, re.S).group(1)
    assert json.loads(body) == prompt_payload(catalogue_course())


def test_a_course_with_no_text_is_skipped():
    with pytest.raises(CourseSkippedError):
        build_user_prompt(catalogue_course(description="  ", learning_outcomes=[]))


# --- The row ------------------------------------------------------------------------------------


def test_the_row_has_every_roll_up_column_in_table_order():
    row = build_row(catalogue_course(), generated(), RUN_INFO)
    assert list(row) == ROW_COLUMNS
    assert row["course_id"] == "ext_1"
    assert row["prompt_version"] == "v4_1"
    assert row["resource_prompt_version"] == "external"
    assert row["source"] == "metadata_api"


def test_the_row_takes_the_catalogue_fields_and_has_no_resources():
    row = build_row(catalogue_course(), generated(), RUN_INFO)
    assert row["resource_ids"] == []
    assert row["list_of_languages"] == ["English"]
    assert row["presenters"] == [
        {"name": "Coursera", "designation": None, "organisation": None},
        {"name": "University of Michigan", "designation": None, "organisation": None},
    ]
    assert row["reference_resources"] == []
    assert row["learning_level"] == {"rationale": CATALOGUE_RATIONALE, "value": "Intermediate", "confidence": 1.0}
    assert row["learning_mode"]["value"] == "Online"


KCM_ITEM = {
    "competency_id": "KCM-1",
    "theme": "Theme",
    "sub_theme": "Sub-theme",
    "rationale": "r",
    "proficiency_level": "Tactical",
    "confidence": 0.8,
}
DOMAIN_ITEM = {"sector": "Energy", "subsector": "Renewable Energy", "theme": "Wind", "rationale": "r", "confidence": 0.7}


def test_the_row_takes_the_generated_fields_over_the_catalogue_competencies():
    answer = generated(functional_competencies=[KCM_ITEM])
    row = build_row(catalogue_course(), answer, RUN_INFO)
    assert [item["competency_id"] for item in row["functional_competencies"]] == ["KCM-1"]
    assert row["sto_level"] == answer.sto_level.model_dump(mode="json")


def test_the_row_keeps_only_the_primary_areas_competencies_like_the_roll_up():
    answer = generated(
        primary_competency_area={"rationale": "r", "value": "Domain", "confidence": 0.8},
        behavioural_competencies=[KCM_ITEM],
        functional_competencies=[KCM_ITEM],
        domain_competencies=[DOMAIN_ITEM],
    )
    row = build_row(catalogue_course(), answer, RUN_INFO)
    assert row["domain_competencies"] == [DOMAIN_ITEM]
    assert row["behavioural_competencies"] == []
    assert row["functional_competencies"] == []


@pytest.mark.parametrize(
    ("area", "field"),
    [("Domain", "domain_competencies"), ("Functional", "functional_competencies"), ("Behavioural", "behavioural_competencies")],
)
def test_an_answer_without_competencies_in_its_primary_area_is_rejected(area, field):
    # Rejected as off-schema, so the LLM client asks again (InvalidResponseError).
    answer = {
        **json.loads(example(SYSTEM_PROMPT)),
        "primary_competency_area": {"rationale": "r", "value": area, "confidence": 0.8},
        "behavioural_competencies": [KCM_ITEM],
        "functional_competencies": [KCM_ITEM],
        "domain_competencies": [DOMAIN_ITEM],
        field: [],
    }
    with pytest.raises(ValidationError, match=f"{field} is empty"):
        ExternalCourseLLMOutput.model_validate(answer)


def test_keywords_are_built_from_the_generated_keywords_not_the_catalogue_tags():
    answer = generated(
        keywords_list=[
            {"keyword": "t-test", "type": "Concept", "importance": "Low", "variants": ["t-test"]},
            {"keyword": "Policy Analysis", "type": "Concept", "importance": "High", "variants": ["policy analysis"]},
            {"keyword": "Analysis of Variance", "type": "Concept", "importance": "Medium", "variants": ["ANOVA"]},
        ]
    )
    row = build_row(catalogue_course(), answer, RUN_INFO)
    assert row["keywords"] == ["Policy Analysis", "Analysis of Variance (ANOVA)", "t-test"]  # High first
    assert row["keywords_list"] == [keyword.model_dump() for keyword in answer.keywords_list]


def test_the_catalogue_tags_are_kept_when_the_model_gives_no_keyword():
    row = build_row(catalogue_course(), generated(keywords_list=[]), RUN_INFO)
    assert row["keywords"] == ["policy analysis"]
    assert row["keywords_list"] == []


def test_a_missing_learning_level_is_the_models_judgement():
    judged = {"rationale": "Introduces the subject.", "value": "Beginner", "confidence": 0.6}
    row = build_row(catalogue_course(learning_level=None), generated(learning_level=judged), RUN_INFO)
    assert row["learning_level"] == judged


def test_the_catalogue_learning_level_wins_over_the_models():
    judged = {"rationale": "Introduces the subject.", "value": "Beginner", "confidence": 0.6}
    row = build_row(catalogue_course(learning_level="Advanced"), generated(learning_level=judged), RUN_INFO)
    assert row["learning_level"] == {"rationale": CATALOGUE_RATIONALE, "value": "Advanced", "confidence": 1.0}


def test_the_resource_label_option_keys_the_rows_of_an_earlier_run(external_run):
    input_path, connection = external_run
    assert build_arg_parser().parse_args([]).resource_label == "pending_courses"
    assert build_arg_parser().parse_args(["--resource-label", "external"]).resource_label == "external"
    run(input_path, ["ext_1"], resource_label="external")
    saved = json.loads(next((input_path.parent / "out").glob("*/ext_1.json")).read_text(encoding="utf-8"))
    assert saved["resource_prompt_version"] == "external"


def test_the_table_is_v5_by_default_keyed_by_course_and_run():
    text = sql_text(create_table_sql())
    assert "course_metadata_rollup_v5" in text
    assert "PRIMARY KEY (course_id, model_used, prompt_version, resource_prompt_version)" in text
    assert "course_metadata_rollup_v4" in sql_text(create_table_sql("course_metadata_rollup_v4"))
    assert "source TEXT NOT NULL" in text


def test_the_table_option_takes_only_known_roll_up_tables():
    assert build_arg_parser().parse_args([]).table == "course_metadata_rollup_v5"
    assert build_arg_parser().parse_args(["--table", "course_metadata_rollup_v4"]).table == "course_metadata_rollup_v4"
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--table", "users"])


# --- Command line -------------------------------------------------------------------------------


def test_no_ids_means_every_course_in_the_input(tmp_path):
    assert selected_ids(build_arg_parser().parse_args([])) is None
    assert selected_ids(build_arg_parser().parse_args(["--ids", "a, b,a,"])) == ["a", "b"]
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("# failed\nx\n\ny\n", encoding="utf-8")
    assert selected_ids(build_arg_parser().parse_args(["--ids-file", str(ids_file)])) == ["x", "y"]


# --- Running ------------------------------------------------------------------------------------


class FakeConnection:
    """Says `done` already have a row; records the rows inserted."""

    def __init__(self, done=()):
        self.done = list(done)
        self.inserted = []
        self._last = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def cursor(self):
        return self

    def execute(self, query, params=None):
        self._last = sql_text(query)
        if self._last.startswith("INSERT"):
            self.inserted.append(params[0])  # course_id is the first column

    def fetchall(self):
        return [(course_id,) for course_id in self.done]

    def close(self):
        pass


class FakeLLM:
    """Answers every course with the prompt example; "ext_bad" fails, "ext_quota" exhausts the quota."""

    async def agenerate(self, user_prompt, output_model):
        await asyncio.sleep(0)
        if "Bad course" in user_prompt:
            raise RuntimeError("model failed")
        if "Quota course" in user_prompt:
            raise QuotaExhaustedError("quota gone")
        return generated()


def test_process_course_drops_invalid_designations_and_saves_file_then_row(monkeypatch, tmp_path):
    monkeypatch.setattr(extraction, "EXTERNAL_COURSE_OUTPUT_DIR", tmp_path)
    connection = FakeConnection()
    answer = generated(
        target_roles=[
            {"name": "Section Officer", "rationale": "r", "confidence": 0.8},
            {"name": "Not A Designation", "rationale": "r", "confidence": 0.8},
        ]
    )

    class OneAnswer:
        async def agenerate(self, user_prompt, output_model):
            return answer

    course = catalogue_course()
    asyncio.run(
        extraction.process_course(
            connection, OneAnswer(), "ext_1", PreparedCourse(course, "prompt"), RUN_INFO, frozenset({"Section Officer"})
        )
    )
    saved = json.loads((tmp_path / "gemini-test_v4_1" / "ext_1.json").read_text(encoding="utf-8"))
    assert [role["name"] for role in saved["target_roles"]] == ["Section Officer"]
    assert connection.inserted == ["ext_1"]


@pytest.fixture
def external_run(monkeypatch, tmp_path):
    """An input file of five courses; the database, the model and the reference data replaced."""
    courses = [
        catalogue_course(course_id="ext_1"),
        catalogue_course(course_id="ext_done"),
        catalogue_course(course_id="ext_empty", description="", learning_outcomes=[]),
        catalogue_course(course_id="ext_bad", name="Bad course"),
        catalogue_course(course_id="ext_2"),
    ]
    input_path = tmp_path / "external_courses.json"
    input_path.write_text(json.dumps(courses), encoding="utf-8")
    connection = FakeConnection(done=["ext_done"])

    settings = type("S", (), {"max_concurrency": 2, "model": "gemini-test", "retry": RetryPolicy()})()
    monkeypatch.setattr(extraction, "load_llm_settings", lambda model_env_var: settings)
    monkeypatch.setattr(extraction.psycopg2, "connect", lambda dsn: connection)
    monkeypatch.setattr(extraction, "load_db_dsn", lambda: "dsn")
    monkeypatch.setattr(extraction, "build_system_prompt", lambda: "system")
    monkeypatch.setattr(extraction, "GeminiProvider", lambda settings, system_prompt: None)
    monkeypatch.setattr(extraction, "LLMClient", lambda provider, concurrency, retry: FakeLLM())
    monkeypatch.setattr(extraction, "load_designation_names", lambda: frozenset())
    monkeypatch.setattr(extraction, "EXTERNAL_COURSE_OUTPUT_DIR", tmp_path / "out")
    return input_path, connection


def run(input_path, ids=None, **options):
    return asyncio.run(extraction.extract_external_course_metadata(ids, input_path=input_path, **options))


def test_a_run_does_every_course_skips_done_and_empty_ones_and_lists_failures(external_run, tmp_path):
    input_path, connection = external_run
    summary = run(input_path, batch_size=2)

    assert sorted(connection.inserted) == ["ext_1", "ext_2"]
    assert summary.skipped == ["ext_empty"]
    assert summary.failed == ["ext_bad"]
    [retry_file] = (tmp_path / "out").glob("*/failed_*.txt")
    assert retry_file.read_text().split() == ["ext_bad"]


def test_a_run_with_force_redoes_done_courses_and_skips_unknown_ids(external_run):
    input_path, connection = external_run
    summary = run(input_path, ["ext_done", "ext_unknown"], skip_done=False)
    assert connection.inserted == ["ext_done"]
    assert summary.skipped == ["ext_unknown"]


def test_a_run_writes_to_the_table_asked_for(external_run):
    input_path, connection = external_run
    run(input_path, ["ext_1"], table="course_metadata_rollup_v4")
    assert connection.inserted == ["ext_1"]
    assert connection._last.startswith("INSERT INTO public.course_metadata_rollup_v4 ")


def test_a_run_refuses_an_unknown_table(external_run):
    input_path, _ = external_run
    with pytest.raises(ValueError, match="Unknown table"):
        run(input_path, table="users")


def test_a_run_honours_the_limit(external_run):
    input_path, connection = external_run
    run(input_path, limit=1)
    assert connection.inserted == ["ext_1"]
