import csv
import json

import pytest

from src.utils.validate_course_competencies import (
    ERROR,
    WARNING,
    check_row,
    load_catalogue,
    main,
)

LEVELS = [{"level": level, "label": "", "description": ""} for level in ("Operational", "Tactical", "Strategic")]
KCM = [
    {"competency_id": "BEH-001", "type": "Behavioural", "theme": "Self-awareness", "sub_theme": "Self-analysis"},
    {"competency_id": "FUN-086", "type": "Functional", "theme": "Office Management", "sub_theme": "Office Procedures"},
    {"competency_id": "FUN-042", "type": "Functional", "theme": "Citizen Centricity", "sub_theme": "Design thinking"},
]
SGOS = {
    "Infrastructure": {
        "Railways": [{"theme": "Rail Safety", "description": ""}],
        "Transport & Logistics": [{"theme": "Multimodal Connectivity & Logistics", "description": ""}],
    },
    "Science and Technology": {"Space": [{"theme": "Space Technologies & Applications", "description": ""}]},
}


@pytest.fixture
def kcm_path(tmp_path):
    path = tmp_path / "kcm.json"
    path.write_text(json.dumps([{**item, "proficiency_levels": LEVELS} for item in KCM]), encoding="utf-8")
    return path


@pytest.fixture
def sgos_path(tmp_path):
    path = tmp_path / "sgos.json"
    path.write_text(json.dumps(SGOS), encoding="utf-8")
    return path


@pytest.fixture
def catalogue(kcm_path, sgos_path):
    return load_catalogue(kcm_path, sgos_path)


def entry(competency_id="FUN-086", theme="Office Management", sub_theme="Office Procedures", **extra):
    return {
        "competency_id": competency_id,
        "theme": theme,
        "sub_theme": sub_theme,
        "proficiency_level": "Operational",
        "confidence": 0.9,
        "rationale": "r",
        **extra,
    }


def domain(sector="Infrastructure", subsector="Railways", theme="Rail Safety", **extra):
    return {"sector": sector, "subsector": subsector, "theme": theme, "confidence": 0.8, "rationale": "r", **extra}


def row(functional=(), behavioural=(), primary="Functional", sto="Operational", domains=()):
    return {
        "course_id": "do_1",
        "behavioural_competencies": json.dumps(list(behavioural)),
        "functional_competencies": json.dumps(list(functional)),
        "domain_competencies": json.dumps(list(domains)),
        "primary_competency_area": json.dumps({"value": primary}),
        "sto_level": json.dumps({"value": sto}),
    }


def domain_row(*domains):
    return row(primary="Domain", domains=domains)


def rules(issues):
    return [(issue.severity, issue.rule) for issue in issues]


# Behavioural / Functional against KCM


def test_valid_row_has_no_issues(catalogue):
    assert check_row(row(functional=[entry()], domains=[domain()]), catalogue) == []


def test_theme_and_sub_theme_mismatch_report_kcm_value_and_suggested_id(catalogue):
    issues = check_row(row(functional=[entry(theme="Citizen Centricity", sub_theme="Design thinking")]), catalogue)
    assert rules(issues) == [(ERROR, "theme_mismatch"), (ERROR, "sub_theme_mismatch")]
    assert issues[0].expected == "Office Management"
    assert issues[0].suggestion == "FUN-042"


def test_case_only_difference_is_noted(catalogue):
    issues = check_row(row(functional=[entry(theme="office  management")]), catalogue)
    assert rules(issues) == [(ERROR, "theme_mismatch")]
    assert issues[0].note == "differs only in case or spacing"


def test_unknown_and_missing_ids(catalogue):
    issues = check_row(row(functional=[entry("FUN-999"), entry(None)]), catalogue)
    assert rules(issues) == [(ERROR, "unknown_competency_id"), (ERROR, "missing_competency_id")]
    assert issues[0].suggestion == "FUN-086"


def test_behavioural_id_in_functional_list(catalogue):
    wrong = entry("BEH-001", "Self-awareness", "Self-analysis")
    issues = check_row(row(functional=[entry(), wrong]), catalogue)
    assert rules(issues) == [(ERROR, "wrong_list")]
    assert issues[0].note == "belongs in behavioural_competencies"


def test_invalid_level_and_confidence(catalogue):
    issues = check_row(row(functional=[entry(proficiency_level="Expert", confidence=1.5)]), catalogue)
    assert rules(issues) == [(ERROR, "invalid_proficiency_level"), (ERROR, "invalid_confidence")]


def test_duplicate_and_too_many(catalogue):
    issues = check_row(row(functional=[entry()] * 6), catalogue)
    assert rules(issues) == [(ERROR, "duplicate_competency"), (WARNING, "too_many_competencies")]


def test_primary_list_empty(catalogue):
    assert rules(check_row(row(behavioural=[], functional=[entry()], primary="Behavioural"), catalogue)) == [
        (ERROR, "primary_list_empty")
    ]
    assert rules(check_row(domain_row(), catalogue)) == [(ERROR, "primary_list_empty")]
    assert check_row(domain_row(domain()), catalogue) == []


def test_sto_level_checked_against_first_primary_competency_only(catalogue):
    second = entry("FUN-042", "Citizen Centricity", "Design thinking", proficiency_level="Tactical")
    assert check_row(row(functional=[entry(), second]), catalogue) == []
    issues = check_row(row(functional=[entry()], sto="Strategic"), catalogue)
    assert rules(issues) == [(WARNING, "sto_level_mismatch")]
    assert (issues[0].found, issues[0].expected, issues[0].position) == ("Strategic", "Operational", 0)


def test_sto_level_not_compared_for_a_domain_primary(catalogue):
    functional = entry(proficiency_level="Tactical")
    assert check_row(row(functional=[functional], primary="Domain", sto="Strategic", domains=[domain()]), catalogue) == []


def test_invalid_json_cell(catalogue):
    bad = row(functional=[entry()])
    bad["behavioural_competencies"] = "{not json"
    bad["domain_competencies"] = '{"sector": "x"}'
    assert rules(check_row(bad, catalogue)) == [(ERROR, "invalid_json"), (ERROR, "invalid_json")]


# Domain against SGOS


def test_unknown_sector_suggests_the_sector_of_the_subsector(catalogue):
    issues = check_row(domain_row(domain(sector="Technology", subsector="Space",
                                         theme="Space Technologies & Applications")), catalogue)
    assert rules(issues) == [(ERROR, "unknown_sector")]
    assert (issues[0].found, issues[0].suggestion) == ("Technology", "Science and Technology")
    assert issues[0].competency == "Technology > Space > Space Technologies & Applications"


def test_subsector_in_the_wrong_sector(catalogue):
    issues = check_row(domain_row(domain(subsector="Space", theme="Space Technologies & Applications")), catalogue)
    assert rules(issues) == [(ERROR, "subsector_not_in_sector")]
    assert issues[0].suggestion == "Science and Technology"
    assert issues[0].note == "the subsector belongs to the suggested sector"


def test_theme_of_another_subsector(catalogue):
    issues = check_row(domain_row(domain(theme="Multimodal Connectivity & Logistics")), catalogue)
    assert rules(issues) == [(ERROR, "theme_not_in_subsector")]
    assert issues[0].expected == "a theme of Infrastructure > Railways"
    assert issues[0].suggestion == "Infrastructure > Transport & Logistics > Multimodal Connectivity & Logistics"


def test_theme_with_the_sgos_description_appended(catalogue):
    issues = check_row(domain_row(domain(theme="Rail Safety: Keeps trains safe.")), catalogue)
    assert rules(issues) == [(ERROR, "theme_not_in_subsector")]
    assert issues[0].suggestion == "Infrastructure > Railways > Rail Safety"
    assert issues[0].note == "the SGOS description was appended to the theme"


def test_theme_misspelt_suggests_the_closest_sgos_theme(catalogue):
    issues = check_row(domain_row(domain(theme="Rail Saftey"), domain(theme="Space Technology & Applications")),
                       catalogue)
    assert [(issue.suggestion, issue.note) for issue in issues] == [
        ("Infrastructure > Railways > Rail Safety", "closest spelling in this subsector"),
        ("Science and Technology > Space > Space Technologies & Applications", "closest spelling in SGOS"),
    ]


def test_theme_with_no_close_match_has_no_suggestion(catalogue):
    issues = check_row(domain_row(domain(theme="Something Else Entirely")), catalogue)
    assert [(issue.rule, issue.suggestion, issue.note) for issue in issues] == [("theme_not_in_subsector", "", "")]


def test_domain_names_differing_only_in_case(catalogue):
    issues = check_row(domain_row(domain(sector="infrastructure"), domain(theme="rail  safety")), catalogue)
    assert rules(issues) == [(ERROR, "unknown_sector"), (ERROR, "theme_not_in_subsector")]
    assert [(issue.suggestion, issue.note) for issue in issues] == [
        ("Infrastructure", "differs only in case or spacing"),
        ("Infrastructure > Railways > Rail Safety", "differs only in case or spacing"),
    ]


def test_missing_theme_unknown_names_and_bad_confidence(catalogue):
    issues = check_row(domain_row(domain(theme=None), domain(sector="Nowhere", subsector="Nothing", confidence=None)),
                       catalogue)
    assert rules(issues) == [(ERROR, "missing_theme"), (ERROR, "invalid_confidence"), (ERROR, "unknown_sector")]
    assert (issues[2].suggestion, issues[2].note) == ("", "")


def test_domain_duplicates_and_too_many(catalogue):
    issues = check_row(domain_row(*[domain()] * 6), catalogue)
    assert rules(issues) == [(ERROR, "duplicate_competency"), (WARNING, "too_many_competencies")]
    assert issues[0].competency == "Infrastructure > Railways > Rail Safety"


# Command line


def test_main_writes_issues_csv_and_exit_code(tmp_path, kcm_path, sgos_path):
    rows = [row(functional=[entry()]), {**row(functional=[entry("FUN-999")]), "course_id": "do_2"}]
    rows.append({**row(functional=[entry()], sto="Tactical"), "course_id": "do_3"})
    rows.append({**domain_row(domain(sector="Nowhere")), "course_id": "do_4"})
    source = tmp_path / "in.csv"
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "issues.csv"
    args = ["--input", str(source), "--kcm", str(kcm_path), "--sgos", str(sgos_path), "--out", str(out)]

    assert main(args) == 1
    with out.open(newline="", encoding="utf-8") as file:
        written = list(csv.DictReader(file))
    assert [(r["course_id"], r["column"], r["rule"]) for r in written] == [
        ("do_2", "functional_competencies", "unknown_competency_id"),
        ("do_3", "functional_competencies", "sto_level_mismatch"),
        ("do_4", "domain_competencies", "unknown_sector"),
    ]

    assert main([*args, "--errors-only"]) == 1
    with out.open(newline="", encoding="utf-8") as file:
        assert [r["rule"] for r in csv.DictReader(file)] == ["unknown_competency_id", "unknown_sector"]


# --kcm-only


def test_kcm_only_keeps_only_the_comparisons_with_kcm(catalogue):
    data = row(
        functional=[entry(theme="Citizen Centricity"), entry(confidence=2), entry()],
        behavioural=[entry("FUN-042", "Citizen Centricity", "Design thinking")],
        primary="Domain",
        domains=[domain(sector="Nowhere")],
    )
    assert rules(check_row(data, catalogue)) == [
        (ERROR, "wrong_list"),
        (ERROR, "theme_mismatch"),
        (ERROR, "invalid_confidence"),
        (ERROR, "duplicate_competency"),
        (ERROR, "unknown_sector"),
    ]
    assert rules(check_row(data, catalogue, kcm_only=True)) == [(ERROR, "wrong_list"), (ERROR, "theme_mismatch")]


def test_kcm_only_needs_no_domain_column_and_reports_match_rates(tmp_path, kcm_path, sgos_path, caplog):
    rows = [row(functional=[entry(), entry("FUN-042", "Citizen Centricity", "Design thinking")]),
            {**row(functional=[entry(sub_theme="Wrong")]), "course_id": "do_2"}]
    for data in rows:
        del data["domain_competencies"]
    source = tmp_path / "in.csv.csv"
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "issues.csv"

    with caplog.at_level("INFO"):
        assert main(["--input", str(source), "--kcm", str(kcm_path), "--sgos", str(sgos_path),
                     "--out", str(out), "--kcm-only"]) == 1
    with out.open(newline="", encoding="utf-8") as file:
        assert [(r["course_id"], r["rule"]) for r in csv.DictReader(file)] == [("do_2", "sub_theme_mismatch")]
    assert "functional_competencies   2 of 3 (66.67%); 1 with a mismatch" in caplog.text
    assert "behavioural_competencies  0 of 0 (-); 0 with a mismatch" in caplog.text
