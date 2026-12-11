"""Export the transcript rows of chosen courses as CSV, Excel and JSON.

Reads the resource transcripts CSV export (one row per resource) and writes the rows of the
courses listed in a text file, with only the columns in OUTPUT_COLUMNS.

A resource can belong to several courses, but the export's course_id holds only one of its
parents. So the course's tree (data/input/course_api/<course_id>.json, fetched from the content
read API when it is not cached there) decides which resources belong to a course and their order,
and the output's course_id / course_name are the requested course's. A course whose tree cannot be
read falls back to the export's own course_id (with a warning), which can miss resources that the
export filed under another course.

Usage:
    python -m src.utils.export_course_transcripts /path/to/data_resourse_transcriptions.csv
    python -m src.utils.export_course_transcripts INPUT.csv --ids data/input/course_ids.txt \
        --out data/output/course_transcripts
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from src.course_metadata.course_structure import CourseStructureError, fetch_course_tree, ordered_resource_ids

OUTPUT_COLUMNS = [
    "resource_id",
    "name",
    "course_id",
    "course_name",
    "mime_type",
    "duration_in_sec",
    "video_transcript",
    "source_language",
    "audio_transcript",
    "pdf_data",
]

DEFAULT_IDS_PATH = Path("data/input/course_ids.txt")
DEFAULT_OUT = Path("data/output/course_transcripts")

# Excel keeps at most this many characters in a cell; longer text is cut in the .xlsx only.
EXCEL_CELL_LIMIT = 32767
TRUNCATION_NOTE = " …[cut for Excel: {length} characters in all, full text in the CSV]"

# The export writes empty values as NULL.
NULL = "NULL"


def read_course_ids(path):
    """Course ids from a text file: one per line (commas also separate), blank lines and lines
    starting with # left out, duplicates dropped, file order kept."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == "course_id":  # blank, comment, CSV header
            continue
        ids.extend(part.strip() for part in line.split(",") if part.strip())
    return list(dict.fromkeys(ids))


def course_membership(course_ids, read_tree=fetch_course_tree):
    """course_id -> (course_name, [resource_id, ...] in portal order) for the courses whose tree
    can be read; the others are left out (see select_rows)."""
    courses = {}
    for course_id in course_ids:
        try:
            tree = read_tree(course_id)
        except CourseStructureError as error:
            print(f"WARNING: no course tree for {course_id}: {error}")
            continue
        # Some courses (e.g. the *_rc ones) come without a `children` tree, only a flat
        # `leafNodes` list of their resources.
        resource_ids = ordered_resource_ids(tree) or [r for r in tree.get("leafNodes") or [] if isinstance(r, str)]
        courses[course_id] = ((tree.get("name") or "").strip(), resource_ids)
    return courses


def clean(value):
    """The export's NULL as an empty string."""
    return "" if value is None or value == NULL else value


def select_rows(transcripts_path, course_ids, course_resources):
    """The output rows of the requested courses, course by course in the requested order.

    course_resources is course_membership's result. Returns (rows, report): report lists the
    courses that fell back to the export's course_id, the courses with no rows at all, and per
    course how many of its tree's resources have no row in the export (assessments, links and
    resources without a transcript)."""
    wanted_resources = {r for c in course_ids if c in course_resources for r in course_resources[c][1]}
    fallback_set = set(course_ids)

    by_resource = {}  # resource_id -> its export row, for resources of the courses' trees
    by_course = {c: [] for c in course_ids}  # requested course -> the export rows filed under it
    csv.field_size_limit(sys.maxsize)
    with open(transcripts_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["resource_id"] in wanted_resources:
                by_resource[row["resource_id"]] = row
            if row["course_id"] in fallback_set:
                by_course[row["course_id"]].append(row)

    rows, missing, empty, fallback = [], {}, [], []
    for course_id in course_ids:
        course_name, found = "", []
        if course_id in course_resources:
            course_name, resource_ids = course_resources[course_id]
            for resource_id in resource_ids:
                if resource_id in by_resource:
                    found.append(by_resource[resource_id])
                else:
                    missing[course_id] = missing.get(course_id, 0) + 1
        if not found:
            # No tree, or none of its resources is in the export: use the export's course_id.
            found = by_course[course_id]
            if found:
                fallback.append(course_id)
                missing.pop(course_id, None)
                course_name = course_name or clean(found[0]["course_name"])
        if not found:
            empty.append(course_id)
        for row in found:
            out = {column: clean(row.get(column)) for column in OUTPUT_COLUMNS}
            out["course_id"] = course_id
            out["course_name"] = course_name or out["course_name"]
            rows.append(out)
    report = {"fallback": fallback, "empty": empty, "missing": missing}
    return rows, report


def write_json(rows, path):
    """Write the rows as a JSON list of objects, full text, empty values as null."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{column: row[column] or None for column in OUTPUT_COLUMNS} for row in rows],
                  f, ensure_ascii=False, indent=2)


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def excel_value(value):
    """value as Excel can hold it: characters Excel refuses removed, text over the cell limit
    cut with a note. Returns (value, was_cut)."""
    value = ILLEGAL_CHARACTERS_RE.sub("", value)
    if len(value) <= EXCEL_CELL_LIMIT:
        return value, False
    note = TRUNCATION_NOTE.format(length=len(value))
    return value[: EXCEL_CELL_LIMIT - len(note)] + note, True


def write_excel(rows, path):
    """Write the rows to an .xlsx file; returns how many cells were cut to fit Excel."""
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("transcripts")
    sheet.append(OUTPUT_COLUMNS)
    cut = 0
    for row in rows:
        values = []
        for column in OUTPUT_COLUMNS:
            value, was_cut = excel_value(row[column])
            cut += was_cut
            if column == "duration_in_sec" and value.isdigit():
                value = int(value)
            values.append(value)
        sheet.append(values)
    workbook.save(path)
    return cut


def export_course_transcripts(transcripts_path, ids_path=DEFAULT_IDS_PATH, out=DEFAULT_OUT,
                              read_tree=fetch_course_tree):
    """Write <out>.csv, <out>.xlsx and <out>.json for the courses in ids_path; returns the number of rows."""
    course_ids = read_course_ids(ids_path)
    if not course_ids:
        raise SystemExit(f"No course ids in {ids_path}: add one course id per line.")
    course_resources = course_membership(course_ids, read_tree)
    rows, report = select_rows(transcripts_path, course_ids, course_resources)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path, xlsx_path, json_path = (out.with_suffix(s) for s in (".csv", ".xlsx", ".json"))
    write_csv(rows, csv_path)
    cut = write_excel(rows, xlsx_path)
    write_json(rows, json_path)

    print(f"{len(course_ids)} courses requested, {len(rows)} rows written to {csv_path}, {xlsx_path} and {json_path}")
    if report["fallback"]:
        print(f"WARNING: {len(report['fallback'])} courses have no usable course tree; their rows were matched "
              "on the export's course_id and may be incomplete: " + ", ".join(report["fallback"]))
    if report["missing"]:
        print(f"note: {sum(report['missing'].values())} resources in the trees of {len(report['missing'])} "
              "courses have no row in the export (assessments, links, or no transcript)")
    if report["empty"]:
        print(f"WARNING: {len(report['empty'])} courses have no rows: " + ", ".join(report["empty"]))
    if cut:
        print(f"NOTE: {cut} cells were longer than Excel's {EXCEL_CELL_LIMIT}-character limit and were "
              "cut in the .xlsx; the CSV has the full text.")
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("transcripts", help="the resource transcripts CSV export")
    parser.add_argument("--ids", default=DEFAULT_IDS_PATH, help=f"course ids file (default {DEFAULT_IDS_PATH})")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help=f"output path without extension (default {DEFAULT_OUT})")
    args = parser.parse_args(argv)
    export_course_transcripts(args.transcripts, args.ids, args.out)


if __name__ == "__main__":
    main()
