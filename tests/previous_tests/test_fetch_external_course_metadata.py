"""Tests of src/utils/previous_code/fetch_external_course_metadata.py (replaced by the
`partner-courses` and `courses` steps of src/utils/preparing_the_transcription_data.py)."""

import json

from src.config import ApiSettings
from src.utils.previous_code import fetch_external_course_metadata as fetch

SETTINGS = ApiSettings(base_url="https://example.test", authorization="Bearer x", timeout_seconds=5)


def competency(area, theme, sub_theme):
    return {"competencyAreaName": area, "competencyThemeName": theme, "competencySubThemeName": sub_theme}


ITEM = {
    "contentId": "ext_1",
    "name": " Policy Analysis",
    "topic": "Data Science & Business Analytics",
    "isActive": True,
    "description": "Learn policy analysis.",
    "objectives": "Analyse policies.\n\nUse R for statistics.\n",
    "contentPartner": {"contentPartnerName": "Coursera", "isActive": True},
    "courseProvider": [{"name": "University of Michigan", "logoUrl": "x"}, {"name": "Coursera"}],
    "searchTags": [" policy analysis", "policy analysis", ""],
    "difficultyLevel": "Intermediate",
    "competencies_v6": [
        competency("Functional", "Data Analytics", "Data Analysis & Visualization"),
        competency("Functional", "Data Analytics", "Data Analysis & Visualization"),
        competency("Functional", "Data Analytics", "Statistics"),
        competency("Domain", "Infrastructure", "Road Transport and Highways"),
    ],
}


def test_to_course_metadata_maps_api_fields_and_defaults():
    course = fetch.to_course_metadata(ITEM)

    assert course == {
        "course_id": "ext_1",
        "name": "Policy Analysis",
        "topic": "Data Science & Business Analytics",
        "language": "English",
        "presenters": ["Coursera", "University of Michigan"],
        "description": "Learn policy analysis.",
        "learning_outcomes": ["Analyse policies.", "Use R for statistics."],
        "course_coverage": "Learn policy analysis.",
        "keywords": ["policy analysis"],
        "learning_level": "Intermediate",
        "learning_mode": "Online",
        "primary_competency_area": "Functional",
        "behavioural_competencies": [],
        "functional_competencies": [
            {"theme": "Data Analytics", "sub_theme": "Data Analysis & Visualization"},
            {"theme": "Data Analytics", "sub_theme": "Statistics"},
        ],
        "domain_competencies": [{"theme": "Infrastructure", "sub_theme": "Road Transport and Highways"}],
    }


def test_to_course_metadata_without_optional_fields():
    course = fetch.to_course_metadata({"contentId": "ext_2"})

    assert course["name"] == ""
    assert course["topic"] is None
    assert course["presenters"] == []
    assert course["learning_outcomes"] == []
    assert course["keywords"] == []
    assert course["learning_level"] is None
    assert course["primary_competency_area"] is None
    assert course["behavioural_competencies"] == course["functional_competencies"] == course["domain_competencies"] == []


def test_learning_outcomes_from_html():
    objectives = (
        '<p data-start="23">Upon&nbsp;completion,&nbsp;learners&nbsp;will:</p><ul>'
        "<li>Explain&nbsp;the&nbsp;DFT&nbsp;initiative.</li>"
        "<li>Design&nbsp;networks &amp; pipes&#39; layout.</li></ul>"
        "<p>&bull; Use <strong>R</strong>.<br>&bull;&nbsp;Plot data.‍</p>"
    )

    assert fetch.learning_outcomes(objectives) == [
        "Upon completion, learners will:",
        "Explain the DFT initiative.",
        "Design networks & pipes' layout.",
        "Use R.",
        "Plot data.",
    ]


def test_html_is_removed_from_keywords_and_description():
    course = fetch.to_course_metadata(
        {"contentId": "x", "searchTags": ["ccba<sup>®</sup>"], "description": "<p>One</p>\n\n<p>Two&nbsp;lines</p>"}
    )

    assert course["keywords"] == ["ccba®"]
    assert course["description"] == "One Two lines"


def test_learning_outcomes_keeps_a_list():
    assert fetch.learning_outcomes([" a ", "b", "a", ""]) == ["a", "b"]


def test_fetch_all_courses_pages_until_a_short_page_and_drops_duplicates():
    pages = [
        {"data": [{"contentId": "a"}, {"contentId": "b"}], "totalCount": 3},
        {"data": [{"contentId": "b"}], "totalCount": 3},
    ]
    bodies = []

    def request(settings, body):
        bodies.append(body)
        return pages[body["pageNumber"]]

    items = fetch.fetch_all_courses(SETTINGS, page_size=2, request=request)

    assert [item["contentId"] for item in items] == ["a", "b"]
    assert [body["pageNumber"] for body in bodies] == [0, 1]
    assert all(body["filterCriteriaMap"] == {"contentPartner.isActive": True} for body in bodies)


def test_fetch_all_courses_stops_at_total_count():
    calls = []

    def request(settings, body):
        calls.append(body["pageNumber"])
        return {"data": [{"contentId": f"c{body['pageNumber']}"}, {"contentId": f"d{body['pageNumber']}"}], "totalCount": 4}

    items = fetch.fetch_all_courses(SETTINGS, page_size=2, request=request)

    assert calls == [0, 1]
    assert len(items) == 4


def test_main_writes_active_courses_only(tmp_path, monkeypatch):
    inactive = {**ITEM, "contentId": "ext_off", "isActive": False}
    monkeypatch.setattr(fetch, "load_api_settings", lambda: SETTINGS)
    monkeypatch.setattr(fetch, "fetch_all_courses", lambda settings, page_size: [ITEM, inactive])
    out = tmp_path / "transcriptions" / "external_courses.json"
    ids_out = tmp_path / "external_course_ids.txt"

    assert fetch.main(["--out", str(out), "--ids-out", str(ids_out)]) == 0

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [course["course_id"] for course in saved] == ["ext_1"]
    assert ids_out.read_text(encoding="utf-8") == "ext_1\n"
