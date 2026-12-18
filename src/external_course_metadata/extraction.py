"""Metadata for external (content-partner) courses, one model call per course.

An external course (Coursera, Simplilearn, eCornell, ...) has no resources or transcripts in
iGOT, only its catalogue metadata (data/input/transcripts/external_courses.json, written by the
`partner-courses` or `courses` step of src/utils/preparing_the_transcription_data.py). So nothing
is rolled up from resources. For each course:
  1. Send its catalogue fields to the model with EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT
     (src/prompts/prompts_v4_1.py), renamed to the names the prompt expects (see PROMPT_FIELDS).
  2. The model returns the fields the catalogue lacks (ExternalCourseLLMOutput): prerequisites,
     Bloom levels, competencies, STO level, duties, activities, groups and roles. Designations
     that are not in the master list are dropped.
  3. Join them with the catalogue fields into one row of the roll-up table's shape and store it
     in public.course_metadata_rollup_v5 (or the table --table names, e.g. course_metadata_rollup_v4_1
     for the iGOT courses that were never rolled up) with prompt_version "v4_1" and resource_prompt_version
     "external" (there are no resource rows), keyed by (course_id, model_used, prompt_version,
     resource_prompt_version), with source "metadata_api" (rolled-up rows have "transcriptions").
     Write the same row to
     <OUTPUT_DIR>/external_course_metadata_output/<model>_v4_1/<course_id>.json.

Run from the project root:
    python -m src.external_course_metadata.extraction                     # every course in the JSON
    python -m src.external_course_metadata.extraction --ids ext_1,ext_2
    python -m src.external_course_metadata.extraction --limit 5 --concurrency 4
    python -m src.external_course_metadata.extraction --ids-file <failed_*.txt>
    python -m src.external_course_metadata.extraction --input data/input/transcripts/unprocessed_courses.json --table course_metadata_rollup_v4_1
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, NamedTuple

import psycopg2
from psycopg2 import sql
from psycopg2.extras import Json

from src.config import (
    DEFAULT_MODEL_ENV_VAR,
    INPUT_DIR,
    OUTPUT_DIR,
    load_db_dsn,
    load_llm_settings,
)
from src.prompts import prompts_v4_1
from src.course_metadata.extraction import (
    SOURCE_METADATA_API,
    add_source_column_sql,
    build_keywords,
)
from src.course_metadata.schema import COMPETENCY_FIELD_OF_AREA
from src.external_course_metadata.schema import ExternalCourseLLMOutput
from src.llm import GeminiProvider, LLMClient
from src.reference_data import (
    load_designation_names,
    load_designations,
    load_kcm_catalogue,
    load_sgos_tree,
)
from src.resource_metadata.extraction import validate_designations
from src.runner import RunSummary, log_summary, positive_int, run_pool, write_retry_file

logger = logging.getLogger(__name__)

Connection = psycopg2.extensions.connection
# One course of external_courses.json.
Course = dict[str, Any]
# `model_used`, `prompt_version` and `resource_prompt_version` of a run.
RunInfo = dict[str, str]

# --- Settings ---------------------------------------------------------------------------------

# Imported directly rather than through src/config.py: this pipeline always uses v4_1, the only
# version with the external-course prompt, and its PROMPT_VERSION ("v4_1") is what the rows store
# in prompt_version.
PROMPTS = prompts_v4_1

INPUT_PATH = INPUT_DIR / "transcripts" / "external_courses.json"
EXTERNAL_COURSE_OUTPUT_DIR = OUTPUT_DIR / "external_course_metadata_output"

# The rows go into a roll-up table, next to the rolled-up courses: v5 by default (external
# courses), or another one with --table (e.g. v4_1 for the iGOT courses that were never rolled up).
# Every table in ROLLUP_TABLES has the same columns and primary key. resource_prompt_version is part
# of that key and NOT NULL; these courses have no resource rows, so it is "external", which also
# tells these rows apart from rolled-up ones.
ROLLUP_TABLE = "course_metadata_rollup_v5"
ROLLUP_TABLES = ("course_metadata_rollup_v4", "course_metadata_rollup_v4_1", "course_metadata_rollup_v5")
RESOURCE_PROMPT_VERSION = "pending_courses"

# Default for --batch-size: courses prepared at a time, and how often progress is logged. The
# number of model calls in flight is --concurrency (default MAX_CONCURRENCY), not this.
DEFAULT_BATCH_SIZE = 20

# --- Columns ----------------------------------------------------------------------------------

RUN_COLUMNS = ["model_used", "prompt_version", "resource_prompt_version"]
KEY_COLUMNS = ["course_id", *RUN_COLUMNS]
# The columns of course_metadata_rollup_<version>, in table order.
ROW_COLUMNS = [
    *KEY_COLUMNS,
    "resource_ids",
    "language",
    "list_of_languages",
    "presenters",
    "course_coverage",
    "description",
    "learning_outcomes",
    "keywords_list",
    "keywords",
    "reference_resources",
    "learning_level",
    "learning_mode",
    # keywords_list and learning_level are model fields too, but their columns come earlier
    # (listed above).
    *(
        name
        for name in ExternalCourseLLMOutput.model_fields
        if name not in {"keywords_list", "learning_level"}
    ),
    "source",  # always SOURCE_METADATA_API here
]
TEXT_COLUMNS = {*KEY_COLUMNS, "language", "course_coverage", "description", "source"}  # the others are JSONB
NOT_NULL_COLUMNS = {*KEY_COLUMNS, "resource_ids", "list_of_languages", "source"}

CREATE_TABLE_SQL_TEMPLATE = sql.SQL(
    "CREATE TABLE IF NOT EXISTS public.{table} ({columns}, PRIMARY KEY ({key_columns}))"
)
COLUMNS_SQL = sql.SQL(", ").join(
    sql.SQL("{} {}{}").format(
        sql.Identifier(column),
        sql.SQL("TEXT" if column in TEXT_COLUMNS else "JSONB"),
        sql.SQL(" NOT NULL" if column in NOT_NULL_COLUMNS else ""),
    )
    for column in ROW_COLUMNS
)
KEY_COLUMNS_SQL = sql.SQL(", ").join(sql.Identifier(column) for column in KEY_COLUMNS)


def create_table_sql(table: str = ROLLUP_TABLE) -> sql.Composed:
    """CREATE TABLE IF NOT EXISTS for the roll-up table `table` (it normally exists already)."""
    return CREATE_TABLE_SQL_TEMPLATE.format(
        table=sql.Identifier(table), columns=COLUMNS_SQL, key_columns=KEY_COLUMNS_SQL
    )

# --- The prompt -------------------------------------------------------------------------------

# Catalogue field -> its name in the prompt (Section 1.2 of the system prompt), in prompt order.
# Left out: course_coverage (always a copy of description), and course_id, language, presenters
# and learning_mode, which the prompt ignores. The catalogue has no `summary`.
PROMPT_FIELDS = {
    "name": "title",
    "topic": "topic",
    "description": "description",
    "learning_outcomes": "learning_outcomes",
    "keywords": "search_tags",
    "learning_level": "learning_level",
    "primary_competency_area": "primary_competency_area",
    "behavioural_competencies": "behavioural_competencies",
    "functional_competencies": "functional_competencies",
    "domain_competencies": "domain_competencies",
}

# What a learning level or mode taken from the catalogue says about itself.
CATALOGUE_RATIONALE = "As given in the external course catalogue."


class CourseSkippedError(Exception):
    """The course cannot be processed (not in the input file, or nothing to send)."""


class PreparedCourse(NamedTuple):
    """One course and its user prompt."""

    course: Course
    user_prompt: str


def is_empty(value: Any) -> bool:
    """None, a blank string, or an empty list or object."""
    if isinstance(value, str):
        return not value.strip()
    return value is None or (isinstance(value, (list, dict)) and not value)


def prompt_payload(course: Course) -> dict[str, Any]:
    """The course's catalogue fields under their prompt names; empty fields are left out."""
    return {
        prompt_name: course[field]
        for field, prompt_name in PROMPT_FIELDS.items()
        if not is_empty(course.get(field))
    }


def build_user_prompt(course: Course) -> str:
    """The user prompt of one course. Raises CourseSkippedError if it has no text to judge from."""
    payload = prompt_payload(course)
    if "description" not in payload and "learning_outcomes" not in payload:
        raise CourseSkippedError("no description and no learning outcomes")
    return PROMPTS.EXTERNAL_COURSE_METADATA_USER_PROMPT.format(
        external_course_metadata_json=json.dumps(payload, ensure_ascii=False, indent=2)
    )


def build_system_prompt() -> str:
    """The external course system prompt with the reference data filled in. Same for every course,
    so it is cached once. `str.replace`, not `str.format`: the prompt contains JSON braces."""
    return (
        PROMPTS.EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT.replace("{{KCM_CATALOGUE}}", load_kcm_catalogue())
        .replace("{{SGOS_TREE}}", load_sgos_tree())
        .replace("{{DESIGNATION_LIST}}", load_designations())
    )


# --- The row ----------------------------------------------------------------------------------


def catalogue_judgement(value: str | None) -> dict[str, Any] | None:
    """A catalogue value in the {rationale, value, confidence} shape of a judged field, so the
    column reads like the rolled-up rows. None when the catalogue has no value."""
    if is_empty(value):
        return None
    return {"rationale": CATALOGUE_RATIONALE, "value": value, "confidence": 1.0}


def presenters_of(course: Course) -> list[dict[str, str | None]]:
    """The content partner and providers (plain names in the catalogue) in the presenter shape."""
    presenters = []
    for presenter in course.get("presenters") or []:
        if isinstance(presenter, dict):
            presenters.append(presenter)
        elif not is_empty(presenter):
            presenters.append({"name": presenter.strip(), "designation": None, "organisation": None})
    return presenters


def keep_primary_area_only(generated: ExternalCourseLLMOutput, course_id: str) -> ExternalCourseLLMOutput:
    """The answer with only the primary area's competencies, as in the course roll-up: the other
    two competency lists are emptied (and what was dropped is logged)."""
    primary_field = generated.primary_competency_field
    others = [field for field in COMPETENCY_FIELD_OF_AREA.values() if field != primary_field]
    dropped = {field: len(getattr(generated, field)) for field in others if getattr(generated, field)}
    if dropped:
        logger.info(
            "%s: kept only the %s competencies (primary area); dropped %s",
            course_id,
            generated.primary_competency_area.value,
            ", ".join(f"{count} {field}" for field, count in dropped.items()),
        )
    return generated.model_copy(update={field: [] for field in others})


def build_row(course: Course, generated: ExternalCourseLLMOutput, run_info: RunInfo) -> dict[str, Any]:
    """The roll-up table row of one course, JSON-ready, keyed by column in table order.

    The catalogue gives the text fields, language, learning level and mode; the model the rest.
    When the catalogue has no learning level, the model's judged one is stored instead.
    `keywords` is built from the model's `keywords_list` as in the course roll-up (High first,
    "Full Form (ABBR)"); the catalogue's tags are kept only if the model returns no keyword.
    There are no resource ids or reference resources. Competencies come from the primary area only
    (keep_primary_area_only), as in a rolled-up row.
    """
    generated = keep_primary_area_only(generated, course["course_id"])
    language = course.get("language") or None
    row = {
        "course_id": course["course_id"],
        **{column: run_info[column] for column in RUN_COLUMNS},
        "resource_ids": [],
        "language": language,
        "list_of_languages": [language] if language else [],
        "presenters": presenters_of(course),
        "course_coverage": course.get("course_coverage") or course.get("description"),
        "description": course.get("description"),
        "learning_outcomes": course.get("learning_outcomes") or [],
        "keywords_list": [keyword.model_dump(mode="json") for keyword in generated.keywords_list],
        "keywords": build_keywords(generated.keywords_list) or course.get("keywords") or [],
        "reference_resources": [],
        "learning_level": catalogue_judgement(course.get("learning_level"))
        or generated.learning_level.model_dump(mode="json"),
        "learning_mode": catalogue_judgement(course.get("learning_mode")),
        **generated.model_dump(mode="json", exclude={"learning_level"}),
        "source": SOURCE_METADATA_API,
    }
    return {column: row[column] for column in ROW_COLUMNS}


# --- Reading and saving -----------------------------------------------------------------------


def load_courses(path: Path = INPUT_PATH) -> dict[str, Course]:
    """The courses of the input file by course_id, in file order (the first of a repeated id)."""
    courses: dict[str, Course] = {}
    for course in json.loads(path.read_text(encoding="utf-8")):
        course_id = (course.get("course_id") or "").strip()
        if course_id:
            courses.setdefault(course_id, course)
    return courses


def create_table(connection: Connection, table: str = ROLLUP_TABLE) -> None:
    """Create public.<table> if it does not exist (it normally does), and give an older one the
    `source` column."""
    with connection, connection.cursor() as cursor:
        cursor.execute(create_table_sql(table))
        for statement in add_source_column_sql(table):
            cursor.execute(statement)


def leave_out_done(
    connection: Connection, course_ids: list[str], run_info: RunInfo, table: str = ROLLUP_TABLE
) -> list[str]:
    """`course_ids` without those that already have a row in `table` from this run (`run_info`),
    order kept."""
    query = sql.SQL(
        "SELECT course_id FROM public.{table} WHERE course_id = ANY(%s) "
        "AND model_used = %s AND prompt_version = %s AND resource_prompt_version = %s"
    ).format(table=sql.Identifier(table))
    with connection, connection.cursor() as cursor:
        cursor.execute(query, (course_ids, *(run_info[column] for column in RUN_COLUMNS)))
        done = {row[0] for row in cursor.fetchall()}
    if done:
        logger.info("Skipping %d courses that already have metadata.", len(done))
    return [course_id for course_id in course_ids if course_id not in done]


def save_row(connection: Connection, row: dict[str, Any], table: str = ROLLUP_TABLE) -> None:
    """Insert the row into `table`, or replace the one from the same model and prompt versions."""
    columns = list(row)
    query = sql.SQL(
        "INSERT INTO public.{table} ({columns}) VALUES ({placeholders}) "
        "ON CONFLICT ({key_columns}) DO UPDATE SET {assignments}"
    ).format(
        table=sql.Identifier(table),
        columns=sql.SQL(", ").join(sql.Identifier(column) for column in columns),
        placeholders=sql.SQL(", ").join(sql.Placeholder() * len(columns)),
        key_columns=sql.SQL(", ").join(sql.Identifier(column) for column in KEY_COLUMNS),
        assignments=sql.SQL(", ").join(
            sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(column))
            for column in columns
            if column not in KEY_COLUMNS
        ),
    )
    parameters = [row[column] if column in TEXT_COLUMNS else Json(row[column]) for column in columns]
    with connection, connection.cursor() as cursor:
        cursor.execute(query, parameters)


def run_output_dir(run_info: RunInfo) -> Path:
    """<EXTERNAL_COURSE_OUTPUT_DIR>/<model>_<prompt_version>: the files of one model and prompt
    version, and the failed_*.txt id lists of its runs."""
    return EXTERNAL_COURSE_OUTPUT_DIR / f"{run_info['model_used']}_{run_info['prompt_version']}"


def save_row_file(row: dict[str, Any]) -> None:
    """Write the row to <run_output_dir>/<course_id>.json."""
    output_path = run_output_dir(row) / f"{row['course_id']}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")


# --- Running ----------------------------------------------------------------------------------


def prepare_courses(courses: dict[str, Course], course_ids: list[str]) -> dict[str, PreparedCourse]:
    """The user prompt of each course. A course that is not in the input file, or has nothing to
    send, is left out (skipped) and logged."""
    prepared: dict[str, PreparedCourse] = {}
    for course_id in course_ids:
        try:
            if course_id not in courses:
                raise CourseSkippedError("not in the input file")
            course = courses[course_id]
            prepared[course_id] = PreparedCourse(course, build_user_prompt(course))
        except CourseSkippedError as error:
            logger.warning("Skipped %s: %s", course_id, error)
    return prepared


async def process_course(
    connection: Connection,
    llm: LLMClient,
    course_id: str,
    prepared: PreparedCourse,
    run_info: RunInfo,
    valid_names: frozenset[str],
    table: str = ROLLUP_TABLE,
) -> None:
    """Ask the model for the course's missing fields, then build and save its row (in `table`).
    Raises if either fails."""
    generated = await llm.agenerate(prepared.user_prompt, ExternalCourseLLMOutput)
    generated = validate_designations(generated, valid_names, course_id)
    row = build_row(prepared.course, generated, run_info)
    # File first: if the database save fails, the billed response is still kept.
    save_row_file(row)
    save_row(connection, row, table)


async def extract_external_course_metadata(
    requested_ids: list[str] | None = None,
    skip_done: bool = True,
    *,
    input_path: Path = INPUT_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    concurrency: int | None = None,
    limit: int | None = None,
    model_env_var: str = DEFAULT_MODEL_ENV_VAR,
    table: str = ROLLUP_TABLE,
    resource_label: str = RESOURCE_PROMPT_VERSION,
) -> RunSummary:
    """Generate and store the metadata of external courses in `table` (one of ROLLUP_TABLES).

    `resource_label` is stored in resource_prompt_version (part of the key). Give the label of an
    earlier run (e.g. "external") with skip_done=False to replace that run's rows.

    With ids, process those; with None, every course in `input_path`. Courses that already have a
    row in `table` from this model and prompt version are left out, unless skip_done=False (which
    replaces their row and bills them again). `limit` caps how many are processed; `concurrency`
    (default MAX_CONCURRENCY) how many model calls run at once.
    """
    if table not in ROLLUP_TABLES:
        raise ValueError(f"Unknown table {table!r}; choose one of {', '.join(ROLLUP_TABLES)}")
    settings = load_llm_settings(model_env_var)
    concurrency = concurrency or settings.max_concurrency
    run_info = {
        "model_used": settings.model,
        "prompt_version": PROMPTS.PROMPT_VERSION,
        "resource_prompt_version": resource_label,
    }
    courses = load_courses(input_path)
    course_ids = list(courses) if requested_ids is None else list(requested_ids)

    connection = psycopg2.connect(load_db_dsn())
    try:
        create_table(connection, table)
        if skip_done and course_ids:
            course_ids = leave_out_done(connection, course_ids, run_info, table)
        course_ids = course_ids[:limit] if limit else course_ids
        if not course_ids:
            logger.info("No courses to process.")
            return RunSummary()
        logger.info(
            "Processing %d external courses with %s, prompt %s, into %s: %d calls at a time",
            len(course_ids),
            run_info["model_used"],
            run_info["prompt_version"],
            table,
            concurrency,
        )

        llm = LLMClient(GeminiProvider(settings, build_system_prompt()), concurrency, settings.retry)
        valid_names = load_designation_names()

        async def process_one(course_id: str, prepared: PreparedCourse) -> None:
            await process_course(connection, llm, course_id, prepared, run_info, valid_names, table)

        summary = await run_pool(
            course_ids,
            lambda batch: prepare_courses(courses, batch),
            process_one,
            concurrency=concurrency,
            batch_size=batch_size,
            label="courses",
        )
        retry_file = write_retry_file(summary, run_output_dir(run_info))
        log_summary(summary, "courses", retry_file)
        return summary
    finally:
        connection.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate metadata for external courses with the LLM.")
    parser.add_argument(
        "--input", type=Path, default=INPUT_PATH, help=f"the external courses JSON (default {INPUT_PATH})"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ids", help="comma-separated course ids (default: every course in the input)")
    selection.add_argument("--ids-file", type=Path, help="file with one course id per line (e.g. a failed_*.txt)")
    parser.add_argument("--limit", type=positive_int, help="process at most this many (after the done ones are left out)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="also redo courses that already have a row from this model and prompt version (bills them again)",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=DEFAULT_BATCH_SIZE,
        help=f"courses prepared at a time, and how often progress is logged (default {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--concurrency", type=positive_int, help="model calls in flight at the same time (default MAX_CONCURRENCY)"
    )
    parser.add_argument(
        "--model-env",
        default=DEFAULT_MODEL_ENV_VAR,
        help=f"the .env variable that names the model (default {DEFAULT_MODEL_ENV_VAR})",
    )
    parser.add_argument(
        "--table",
        choices=ROLLUP_TABLES,
        default=ROLLUP_TABLE,
        help=f"the roll-up table the rows go into (default {ROLLUP_TABLE})",
    )
    parser.add_argument(
        "--resource-label",
        default=RESOURCE_PROMPT_VERSION,
        help=(
            "stored in resource_prompt_version, part of the row key; with --force, the label of an "
            f"earlier run replaces its rows (default {RESOURCE_PROMPT_VERSION})"
        ),
    )
    return parser


def selected_ids(args: argparse.Namespace) -> list[str] | None:
    """The ids asked for, in order and without repeats; None for every course in the input."""
    if args.ids:
        ids = args.ids.split(",")
    elif args.ids_file:
        ids = [line for line in args.ids_file.read_text(encoding="utf-8").splitlines() if not line.strip().startswith("#")]
    else:
        return None
    return list(dict.fromkeys(item.strip() for item in ids if item.strip()))


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = asyncio.run(
        extract_external_course_metadata(
            selected_ids(args),
            skip_done=not args.force,
            input_path=args.input,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            limit=args.limit,
            model_env_var=args.model_env,
            table=args.table,
            resource_label=args.resource_label,
        )
    )
    return summary.exit_code


if __name__ == "__main__":
    sys.exit(main())
