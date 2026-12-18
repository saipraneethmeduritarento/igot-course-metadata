"""Tests of src/utils/previous_code/fetch_unprocessed_course_metadata.py (replaced by the
`courses` step of src/utils/preparing_the_transcription_data.py)."""

import json

from src.course_metadata.course_structure import CourseStructureError
from src.utils.previous_code import fetch_unprocessed_course_metadata as fetch

CSV_TEXT = """course_id,course_name,resource_id,resource_name,mime_type,course_rolled_up,reason
do_a,A,r1,R1,video/mp4,no,no transcript (empty)
do_b,B,r2,R2,video/mp4,yes,no PDF text
do_a,A,r3,R3,application/pdf,no,no PDF text
do_c_rc,C,r4,R4,video/mp4,no,no transcript (empty)
"""

CONTENT = {
    "identifier": "do_c",
    "name": " Wind Energy ",
    "description": "<p>Wind&nbsp;energy for district offices.</p>",
    "instructions": "<ul><li>Explain wind turbines.</li><li>Plan a site survey.</li></ul>",
    "keywords": ["wind energy", " wind energy", "turbine", ""],
    "difficultyLevel": "Intermediate",
    "language": ["Hindi"],
    "source": "Institute of Secretariat Training and Management",
    "organisation": ["Institute of Secretariat Training and Management", "NIWE"],
    "competencies_v6": [
        {"competencyAreaName": "Domain", "competencyThemeName": "Energy", "competencySubThemeName": "Renewable Energy"},
        {"competencyAreaName": "Functional", "competencyThemeName": "Project Management", "competencySubThemeName": "Planning"},
        {"competencyAreaName": "Domain", "competencyThemeName": "Energy", "competencySubThemeName": "Wind"},
    ],
}


def test_only_courses_that_were_not_rolled_up_are_taken_once_in_file_order(tmp_path):
    path = tmp_path / "not_processed.csv"
    path.write_text(CSV_TEXT, encoding="utf-8")
    assert fetch.unprocessed_course_ids(path) == ["do_a", "do_c_rc"]
    assert fetch.unprocessed_course_ids(path, include_rolled_up=True) == ["do_a", "do_b", "do_c_rc"]


def test_api_fields_are_mapped_to_the_external_courses_shape():
    course = fetch.to_course_metadata("do_c_rc", CONTENT)

    assert course == {
        "course_id": "do_c_rc",  # the id asked for, with its _rc
        "name": "Wind Energy",
        "topic": None,
        "language": "Hindi",
        "presenters": ["Institute of Secretariat Training and Management", "NIWE"],
        "description": "Wind energy for district offices.",
        "learning_outcomes": ["Explain wind turbines.", "Plan a site survey."],
        "course_coverage": "Wind energy for district offices.",
        "keywords": ["wind energy", "turbine"],
        "learning_level": "Intermediate",
        "learning_mode": "Online",
        "primary_competency_area": "Domain",
        "behavioural_competencies": [],
        "functional_competencies": [{"theme": "Project Management", "sub_theme": "Planning"}],
        "domain_competencies": [
            {"theme": "Energy", "sub_theme": "Renewable Energy"},
            {"theme": "Energy", "sub_theme": "Wind"},
        ],
    }


def test_the_shape_matches_external_courses_keys():
    from src.utils.previous_code.fetch_external_course_metadata import to_course_metadata as external_shape

    external = external_shape({"contentId": "ext_1", "name": "X"})
    assert list(fetch.to_course_metadata("do_x", {"name": "X"})) == list(external)


def test_missing_fields_get_defaults():
    course = fetch.to_course_metadata("do_x", {"name": "X", "organisation": "Org", "keywords": "a, b"})
    assert course["language"] == "English"
    assert course["presenters"] == ["Org"]
    assert course["keywords"] == ["a", "b"]
    assert course["learning_level"] is None
    assert course["primary_competency_area"] is None


def test_a_course_that_cannot_be_read_is_reported_and_left_out():
    def fake_fetch(course_id):
        if course_id == "do_gone":
            raise CourseStructureError("HTTP 404")
        return {"name": course_id}

    courses, failed = fetch.fetch_courses(["do_a", "do_gone", "do_b"], fetch=fake_fetch)
    assert [course["course_id"] for course in courses] == ["do_a", "do_b"]
    assert failed == ["do_gone"]


def test_main_writes_the_json_list(tmp_path, monkeypatch):
    csv_path = tmp_path / "not_processed.csv"
    csv_path.write_text(CSV_TEXT, encoding="utf-8")
    out = tmp_path / "unprocessed_courses.json"
    monkeypatch.setattr(fetch, "fetch_courses", lambda ids: ([{"course_id": i} for i in ids], []))

    assert fetch.main(["--csv", str(csv_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == [{"course_id": "do_a"}, {"course_id": "do_c_rc"}]


def test_ids_file_courses_are_taken_once_in_file_order(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("do_x\n\n do_y \ndo_x\ndo_z_rc", encoding="utf-8")
    assert fetch.course_ids_from_file(path) == ["do_x", "do_y", "do_z_rc"]


def test_main_reads_the_ids_file_instead_of_the_csv(tmp_path, monkeypatch):
    ids = tmp_path / "ids.txt"
    ids.write_text("do_x\ndo_y\n", encoding="utf-8")
    out = tmp_path / "pending.json"
    monkeypatch.setattr(fetch, "fetch_courses", lambda ids: ([{"course_id": i} for i in ids], []))

    assert fetch.main(["--ids-file", str(ids), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == [{"course_id": "do_x"}, {"course_id": "do_y"}]

