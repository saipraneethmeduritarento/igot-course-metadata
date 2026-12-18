import csv
import json

import pytest

from src.utils.check_duplicate_courses import (
    ERROR,
    WARNING,
    Row,
    base_course_id,
    dedupe,
    dedupe_list,
    find_duplicates,
    keep_rows,
    main,
    read_rows,
    write_rows,
)


def course(course_id, **overrides):
    data = {
        "course_id": course_id,
        "resource_prompt_version": "v4_1",
        "resource_ids": json.dumps([f"{course_id}-r1"]),
        "description": f"About {course_id}.",
        "course_coverage": f"Coverage of {course_id}.",
        "learning_outcomes": json.dumps([f"Learn {course_id}."]),
        "presenters": "[]",
        "target_roles": "[]",
        "domain_competencies": "[]",
    }
    return {**data, **{key: json.dumps(value) if isinstance(value, list) else value for key, value in overrides.items()}}


def rows(*data):
    return [Row(number, row) for number, row in enumerate(data, start=2)]


def checks(findings):
    return [(finding.severity, finding.check, finding.field) for finding in findings]


def test_distinct_courses_have_no_findings():
    assert find_duplicates(rows(course("do_1"), course("do_2"))) == []


def test_duplicate_course_id_names_the_differing_columns():
    first = course("do_1", resource_prompt_version="pending_courses")
    second = course("do_1", description="Another description.")
    findings = find_duplicates(rows(first, second, course("do_2")))
    assert checks(findings) == [(ERROR, "duplicate_course_id", "course_id")]
    assert (findings[0].rows, findings[0].count) == ("2 | 3", 2)
    assert findings[0].detail == (
        "differs in: resource_prompt_version, description; resource_prompt_version: pending_courses | v4_1"
    )


def test_identical_duplicate_rows():
    findings = find_duplicates(rows(course("do_1"), course("do_1")))
    assert findings[0].detail == "identical rows; resource_prompt_version: v4_1 | v4_1"


def test_course_id_variants():
    assert base_course_id("do_1.img") == base_course_id("do_1_rc") == "do_1"
    findings = find_duplicates(rows(course("do_1"), course("do_1.img"), course("do_2_rc")))
    assert checks(findings) == [(WARNING, "course_id_variant", "course_id")]
    assert (findings[0].course_ids, findings[0].value) == ("do_1 | do_1.img", "do_1")


def test_same_resources_ignores_order_and_empty_lists():
    findings = find_duplicates(rows(
        course("do_1", resource_ids=["a", "b"]),
        course("do_2", resource_ids=["b", "a"]),
        course("do_3", resource_ids=[]),
        course("do_4", resource_ids=[]),
    ))
    assert checks(findings) == [(WARNING, "same_resources", "resource_ids")]
    assert findings[0].course_ids == "do_1 | do_2"


def test_same_text_ignores_case_spacing_and_json_formatting():
    findings = find_duplicates(rows(
        course("do_1", description="Same  TEXT.", learning_outcomes='["One.", "Two."]'),
        course("do_2", description="same text.", learning_outcomes='[ "one.",\n "two." ]'),
    ))
    assert checks(findings) == [(WARNING, "same_text", "description"), (WARNING, "same_text", "learning_outcomes")]


def test_text_fields_can_be_chosen():
    data = rows(course("do_1", description="Same."), course("do_2", description="Same."))
    assert find_duplicates(data, text_fields=["course_coverage"]) == []


def test_duplicate_list_items_within_a_row():
    presenters = [
        {"name": "Rajesh Singh", "designation": "Deputy Director", "organisation": "ISTM"},
        {"name": "rajesh  singh", "designation": None, "organisation": "ISTM"},
    ]
    domains = [{"sector": "S", "subsector": "B", "theme": "T", "confidence": 0.8}] * 2
    findings = find_duplicates(rows(course(
        "do_1", presenters=presenters, target_roles=[{"name": "SO"}, {"name": "SO"}], domain_competencies=domains,
    )))
    assert checks(findings) == [
        (WARNING, "duplicate_list_item", "presenters"),
        (WARNING, "duplicate_list_item", "target_roles"),
        (WARNING, "duplicate_list_item", "domain_competencies"),
    ]
    assert [(finding.value, finding.detail) for finding in findings] == [
        ("rajesh singh", "differs in: designation; differs in case or spacing of: name"),
        ("so", "identical"),
        ("s > b > t", "identical"),
    ]


def test_main_writes_findings_and_exit_code(tmp_path):
    source = tmp_path / "in.csv"
    data = [course("do_1"), course("do_1"), course("do_2", presenters=[{"name": "A"}, {"name": "A"}])]
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    out = tmp_path / "duplicates.csv"

    assert main(["--input", str(source), "--out", str(out)]) == 1
    with out.open(newline="", encoding="utf-8") as file:
        assert [(r["check"], r["course_ids"]) for r in csv.DictReader(file)] == [
            ("duplicate_course_id", "do_1"),
            ("duplicate_list_item", "do_2"),
        ]

    assert main(["--input", str(source), "--out", str(out), "--skip-list-items"]) == 1
    with out.open(newline="", encoding="utf-8") as file:
        assert [r["check"] for r in csv.DictReader(file)] == ["duplicate_course_id"]


# --dedupe


def numbers(data):
    return [row.number for row in data]


def test_keep_rows_prefers_the_keep_version():
    data = rows(
        course("do_1", resource_prompt_version="v4_1"),
        course("do_1", resource_prompt_version="pending_courses"),
        course("do_2"),
    )
    kept, dropped = keep_rows(data)
    assert (numbers(kept), numbers(dropped)) == ([2, 4], [3])
    kept, dropped = keep_rows(data, keep_version="pending_courses")
    assert (numbers(kept), numbers(dropped)) == ([3, 4], [2])


def test_keep_rows_falls_back_to_the_last_row():
    data = rows(course("do_1", resource_prompt_version="a"), course("do_1", resource_prompt_version="b"))
    assert numbers(keep_rows(data)[0]) == [3]
    data = rows(course("do_1"), course("do_1", description="x"), course("do_1", resource_prompt_version="a"))
    assert numbers(keep_rows(data)[0]) == [3]


def test_dedupe_list_keeps_the_most_complete_copy_at_the_first_place():
    presenters = [
        {"name": "SIMPLILEARN", "designation": None},
        {"name": "B", "designation": None},
        {"name": "Simplilearn", "designation": None},
        {"name": "b", "designation": "Director"},
    ]
    assert dedupe_list("presenters", presenters) == [
        {"name": "Simplilearn", "designation": None},
        {"name": "b", "designation": "Director"},
    ]
    assert dedupe_list("list_of_languages", ["english", "Hindi", "English"]) == ["English", "Hindi"]
    bloom = [{"level": "Remember", "confidence": 0.5}, {"level": "Remember", "confidence": 0.8}]
    assert dedupe_list("bloom_taxonomy", bloom) == [{"level": "Remember", "confidence": 0.8}]


def test_dedupe_cleans_rows_and_counts_removals():
    data = rows(
        course("do_1", resource_prompt_version="pending_courses"),
        course("do_1", list_of_languages=["English", "english"]),
        course("do_2", presenters=[{"name": "A"}, {"name": "a"}]),
    )
    cleaned, dropped, removed = dedupe(data)
    assert (numbers(cleaned), numbers(dropped)) == ([3, 4], [2])
    assert cleaned[0].data["list_of_languages"] == '["English"]'
    assert cleaned[1].data["presenters"] == '[{"name": "A"}]'
    assert removed == {"list_of_languages": 1, "presenters": 1}
    assert data[1].data["list_of_languages"] == '["English", "english"]'  # the input rows are not changed


def test_rows_without_duplicates_are_written_back_byte_for_byte(tmp_path):
    source = tmp_path / "in.csv"
    data = [course("do_1", description='He said "hi",\nthen left.'), course("do_2", presenters=[{"name": "हिंदी"}])]
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(data)
    read = read_rows(source)
    out = tmp_path / "out.csv"
    write_rows(dedupe(read)[0], list(read[0].data), out)
    assert out.read_bytes() == source.read_bytes()


def test_main_dedupe(tmp_path):
    source = tmp_path / "in.csv"
    data = [course("do_1", resource_prompt_version="pending_courses"), course("do_1"), course("do_2")]
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(data)
    deduped = tmp_path / "deduped.csv"

    assert main(["--input", str(source), "--out", str(tmp_path / "f.csv"), "--dedupe", str(deduped)]) == 1
    assert [(r.course_id, r.data["resource_prompt_version"]) for r in read_rows(deduped)] == [
        ("do_1", "v4_1"),
        ("do_2", "v4_1"),
    ]
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--out", str(tmp_path / "f.csv"), "--dedupe", str(source)])
