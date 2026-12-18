"""Save the catalogue metadata of the iGOT courses that were never rolled up, as one JSON list.

REPLACED: no longer imported. The `courses` step of src/utils/preparing_the_transcription_data.py
does this now: `courses --csv [--include-rolled-up]` for the CSV below, `courses --ids FILE` for an
ids file. Kept for reference only.

data/output/not_processed_resources.csv lists the resources that got no metadata, with the course
of each and whether that course was still rolled up (`course_rolled_up`). A course marked "no"
has no course metadata at all: none of its resources could be used. For each such course this
script reads the course from the Extended Content Read API (the cached response in
data/input/course_api/<course_id>.json when there is one, see fetch_course_tree) and maps its
fields onto the same shape as data/input/transcripts/external_courses.json, so the courses can go
through the same catalogue-only pipeline:

    python -m src.utils.previous_code.fetch_unprocessed_course_metadata
    python -m src.external_course_metadata.extraction --input data/input/transcripts/unprocessed_courses.json

API field -> output field: name, description (also course_coverage), instructions (the learning
objectives, often HTML) -> learning_outcomes, keywords, difficultyLevel -> learning_level,
language (first of the list), source and organisation -> presenters, competencies_v6 -> the
competency fields. The API has no topic (null) and learning_mode is "Online".

Usage:
    python -m src.utils.previous_code.fetch_unprocessed_course_metadata
    python -m src.utils.previous_code.fetch_unprocessed_course_metadata --include-rolled-up --out data/input/transcripts/x.json
    python -m src.utils.previous_code.fetch_unprocessed_course_metadata --ids-file data/input/new_pending_courses.txt --out data/input/transcripts/new_pending_courses.json

--ids-file takes the courses from a file with one course id per line (blank lines and repeats
ignored) instead of from the CSV, e.g. new courses whose resources have no transcripts yet.
"""

import argparse
import csv
import logging
from pathlib import Path

from src.config import INPUT_DIR, OUTPUT_DIR
from src.utils.preparing_the_transcription_data import (  # the iGOT half of the `courses` step
    fetch_igot_courses as fetch_courses,
    igot_course_language as course_language,
    igot_course_metadata as to_course_metadata,
    igot_presenters as presenters,
    write_json_atomic as write_json,
)

__all__ = ["course_language", "course_ids_from_file", "fetch_courses", "main", "presenters",
           "to_course_metadata", "unprocessed_course_ids"]

logger = logging.getLogger(__name__)

DEFAULT_CSV = OUTPUT_DIR / "not_processed_resources.csv"
DEFAULT_OUT = INPUT_DIR / "transcripts" / "unprocessed_courses.json"


def unprocessed_course_ids(csv_path: Path, include_rolled_up: bool = False) -> list[str]:
    """The distinct course ids of the CSV whose course was not rolled up, in file order. With
    include_rolled_up, also the courses that were rolled up without some of their resources."""
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        ids = (
            row["course_id"].strip()
            for row in csv.DictReader(file)
            if include_rolled_up or row["course_rolled_up"].strip().lower() == "no"
        )
        return list(dict.fromkeys(course_id for course_id in ids if course_id))


def course_ids_from_file(path: Path) -> list[str]:
    """The distinct course ids of a file with one id per line, in file order; blank lines ignored."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, default=DEFAULT_CSV, help=f"the not-processed resources CSV (default: {DEFAULT_CSV})")
    source.add_argument("--ids-file", type=Path, help="file with one course id per line, read instead of the CSV")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output JSON file (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--include-rolled-up",
        action="store_true",
        help="also take the courses that were rolled up without some of their resources",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.ids_file and args.include_rolled_up:
        parser.error("--include-rolled-up applies to --csv only")
    if args.ids_file:
        course_ids = course_ids_from_file(args.ids_file)
        logger.info("%d courses to read from %s", len(course_ids), args.ids_file)
    else:
        course_ids = unprocessed_course_ids(args.csv, args.include_rolled_up)
        logger.info("%d courses to read from %s", len(course_ids), args.csv)
    courses, failed = fetch_courses(course_ids)
    write_json(args.out, courses)
    logger.info("Wrote %d courses to %s", len(courses), args.out)
    if failed:
        logger.warning("%d courses could not be read: %s", len(failed), ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
