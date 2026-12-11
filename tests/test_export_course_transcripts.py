import csv
import json

from openpyxl import load_workbook

from src.course_metadata.course_structure import CourseStructureError
from src.utils.export_course_transcripts import (
    EXCEL_CELL_LIMIT,
    OUTPUT_COLUMNS,
    export_course_transcripts,
    read_course_ids,
)

EXPORT_COLUMNS = [
    "resource_id", "name", "course_id", "course_name", "status", "mime_type", "duration_in_sec",
    "latest_created_timestamp", "chunk_count", "video_transcript", "source_languages",
    "source_language", "audio_transcript", "pdf_data", "pdf_extraction", "pdf_order_quality",
    "pdf_readability",
]


def write_rows(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "NULL") for column in columns})


def export_row(resource_id, course_id, **values):
    row = {"resource_id": resource_id, "name": f"name {resource_id}", "course_id": course_id,
           "course_name": f"name {course_id}", "status": "Live", "mime_type": "video/mp4",
           "duration_in_sec": "60", "video_transcript": f"video {resource_id}",
           "source_language": "English", "audio_transcript": "NULL"}
    row.update(values)
    return row


def test_read_course_ids_skips_blanks_comments_and_duplicates(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("course_id\n# courses\ndo_a\n\ndo_b, do_c\ndo_a\n", encoding="utf-8")
    assert read_course_ids(path) == ["do_a", "do_b", "do_c"]


def fake_trees(course_id):
    if course_id == "do_A":
        # r2 sits in a module; r_quiz is an assessment with no transcript row.
        return {"name": "Course A", "children": [
            {"identifier": "m1", "index": 1, "children": [{"identifier": "r2", "index": 1}]},
            {"identifier": "r1", "index": 2},
            {"identifier": "r_quiz", "index": 3},
        ]}
    if course_id == "do_C_rc":
        return {"name": "Course C", "leafNodes": ["r5", "r_quiz2"]}  # no children tree
    if course_id == "do_D":
        return {"name": "Course D", "children": [{"identifier": "r_gone"}]}  # nothing in the export
    raise CourseStructureError(f"no tree for {course_id}")


def test_export_uses_course_tree_and_falls_back_to_export_course_id(tmp_path, capsys):
    transcripts = tmp_path / "transcripts.csv"
    write_rows(transcripts, EXPORT_COLUMNS, [
        # r1 is shared by course A and course X; the export files it under X.
        export_row("r1", "do_X"),
        export_row("r2", "do_A", video_transcript="x" * (EXCEL_CELL_LIMIT + 10)),
        export_row("r3", "do_B", mime_type="application/pdf", pdf_data="pdf text"),
        export_row("r4", "do_other"),
        export_row("r5", "do_C"),
        export_row("r6", "do_D"),
    ])
    ids = tmp_path / "ids.txt"
    ids.write_text("do_A\ndo_B\ndo_C_rc\ndo_D\ndo_none\n", encoding="utf-8")
    out = tmp_path / "out" / "result"

    assert export_course_transcripts(transcripts, ids, out, read_tree=fake_trees) == 5

    with open(out.with_suffix(".csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == OUTPUT_COLUMNS
    assert [(r["course_id"], r["resource_id"]) for r in rows] == [("do_A", "r2"), ("do_A", "r1"), ("do_B", "r3"), ("do_C_rc", "r5"), ("do_D", "r6")]
    assert rows[1]["course_name"] == "Course A"  # the requested course, not the export's parent
    assert rows[0]["audio_transcript"] == ""  # NULL written as empty
    assert len(rows[0]["video_transcript"]) == EXCEL_CELL_LIMIT + 10  # full text in the CSV
    assert rows[2]["pdf_data"] == "pdf text"

    sheet = load_workbook(out.with_suffix(".xlsx"), read_only=True).active
    values = list(sheet.values)
    assert list(values[0]) == OUTPUT_COLUMNS
    assert len(values) == 6
    assert len(values[1][OUTPUT_COLUMNS.index("video_transcript")]) == EXCEL_CELL_LIMIT
    assert values[1][OUTPUT_COLUMNS.index("duration_in_sec")] == 60

    records = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert [(r["course_id"], r["resource_id"]) for r in records] == [("do_A", "r2"), ("do_A", "r1"), ("do_B", "r3"), ("do_C_rc", "r5"), ("do_D", "r6")]
    assert list(records[0]) == OUTPUT_COLUMNS
    assert records[0]["audio_transcript"] is None  # empty as null
    assert len(records[0]["video_transcript"]) == EXCEL_CELL_LIMIT + 10  # full text, not cut

    printed = capsys.readouterr().out
    assert "2 courses have no usable course tree" in printed and "do_B, do_D" in printed
    assert "2 resources in the trees of 2 courses have no row" in printed
    assert "1 courses have no rows: do_none" in printed
    assert "1 cells were longer" in printed
