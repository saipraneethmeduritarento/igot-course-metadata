"""Check the competencies of a course metadata CSV against the KCM catalogue and the SGOS tree.

Rule based, no LLM. Each row of the input CSV is one course. Its competency cells are JSON lists:

    behavioural_competencies, functional_competencies (checked against data/input/KCM_competency.json)
        {"competency_id", "theme", "sub_theme", "proficiency_level", "confidence", "rationale"}
    domain_competencies (checked against data/input/sgos_sectors.json: sector > subsector > themes)
        {"sector", "subsector", "theme", "confidence", "rationale"}

The rules are the ones the prompts give the model (src/prompts/prompts_v4_1.py, the competency lists and
`sto_level`):

    any list
    error    invalid_json              the cell is not a JSON list of objects
    error    invalid_confidence        confidence missing, not a number, or outside 0..1
    error    duplicate_competency      the same competency twice in one list
    error    primary_list_empty        the list matching primary_competency_area is empty
    warning  too_many_competencies     more than COURSE_MAX_ITEMS entries in one list

    Behavioural / Functional (KCM)
    error    missing_competency_id     the entry has no competency_id
    error    unknown_competency_id     the competency_id is not in KCM
    error    wrong_list                a Behavioural id in functional_competencies, or the reverse
    error    theme_mismatch            theme is not the KCM theme of that competency_id
    error    sub_theme_mismatch        sub_theme is not the KCM sub_theme of that competency_id
    error    invalid_proficiency_level not one of the KCM levels (Operational, Tactical, Strategic)
    warning  sto_level_mismatch        sto_level differs from the proficiency_level of the first
                                       competency of the primary list (the prompt allows this when
                                       the rationale explains it, hence only a warning)

    Domain (SGOS)
    error    unknown_sector            the sector is not an SGOS sector
    error    subsector_not_in_sector   the subsector is not one of that sector's subsectors
    error    missing_theme             theme is missing or null
    error    theme_not_in_subsector    the theme is not one of that subsector's themes

Each issue names the competency it is about in `competency`: the KCM id, or for a domain entry the
path `sector > subsector > theme`. `suggestion` gives a likely fix when the catalogue has one:

    theme / sub_theme mismatch   the id of the KCM line whose (theme, sub_theme) the row wrote
                                 (`competency_id` is authoritative, so `expected` is the KCM value
                                 of that id; the suggestion shows when the id is the wrong side)
    unknown_sector               the sector the subsector belongs to (subsector names are unique)
    subsector_not_in_sector      the sector the subsector does belong to
    theme_not_in_subsector       the full SGOS path(s) of the theme it most likely is: the same name
                                 up to case or spacing, the name without an appended
                                 ": description", the same name in another subsector, or the
                                 closest spelling (see suggest_theme)

A name that differs from the catalogue only in case or spacing gets a note saying so.

--kcm-only leaves Domain out and keeps only the comparison of each Behavioural or Functional
entry with KCM: the KCM_RULES below (does the id exist, is it in the right list, are its theme,
sub_theme and level the ones KCM has). Confidence, duplicates, list length and the course-level
checks (primary list, sto_level) are skipped. The summary then gives, per list, how many entries
match KCM exactly.

Usage:
    python -m src.utils.validate_course_competencies
    python -m src.utils.validate_course_competencies --kcm-only --input data/x.csv
    python -m src.utils.validate_course_competencies --input data/x.csv --out data/output/x_issues.csv
    python -m src.utils.validate_course_competencies --errors-only
"""

import argparse
import csv
import difflib
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Iterator

from src.config import COURSE_MAX_ITEMS, KCM_PATH, OUTPUT_DIR, PROJECT_ROOT, SGOS_PATH

logger = logging.getLogger(__name__)

DEFAULT_INPUT = PROJECT_ROOT / "data" / "course_metadata_with_sto_tagging_15_12_2026.csv"

# KCM-checked CSV column -> KCM `type` of the competencies it may hold.
KCM_COLUMNS = {
    "behavioural_competencies": "Behavioural",
    "functional_competencies": "Functional",
}
DOMAIN_COLUMN = "domain_competencies"
COMPETENCY_COLUMNS = [*KCM_COLUMNS, DOMAIN_COLUMN]
# primary_competency_area value -> the column that must not be empty.
PRIMARY_COLUMNS = {
    "Behavioural": "behavioural_competencies",
    "Functional": "functional_competencies",
    "Domain": DOMAIN_COLUMN,
}

# How similar (difflib ratio) an unknown theme must be to an SGOS theme to be suggested as its spelling.
SPELLING_CUTOFF = 0.85

ERROR = "error"
WARNING = "warning"
# The rules that compare a Behavioural or Functional entry with its KCM line (--kcm-only).
KCM_RULES = frozenset({
    "invalid_json",
    "missing_competency_id",
    "unknown_competency_id",
    "wrong_list",
    "theme_mismatch",
    "sub_theme_mismatch",
    "invalid_proficiency_level",
})


@dataclass(frozen=True)
class Issue:
    course_id: str
    column: str
    position: int | None  # 0-based index of the entry in its list; None for a whole-list issue
    competency: str  # KCM competency_id, or the domain path "sector > subsector > theme"
    severity: str
    rule: str
    found: str
    expected: str
    suggestion: str = ""
    note: str = ""


ISSUE_FIELDS = [field.name for field in fields(Issue)]


@dataclass(frozen=True)
class Kcm:
    by_id: dict[str, dict[str, Any]]
    id_by_pair: dict[tuple[str, str], str]  # (theme, sub_theme) -> competency_id
    levels: frozenset[str]


@dataclass(frozen=True)
class Sgos:
    tree: dict[str, dict[str, frozenset[str]]]  # sector -> subsector -> theme names
    sector_of: dict[str, str]  # subsector -> its sector (subsector names are unique in SGOS)
    paths_of_theme: dict[str, list[str]]  # theme -> every "sector > subsector" that lists it


@dataclass(frozen=True)
class Catalogue:
    kcm: Kcm
    sgos: Sgos


def load_kcm(path: Path = KCM_PATH) -> Kcm:
    competencies = json.loads(path.read_text(encoding="utf-8"))
    return Kcm(
        by_id={item["competency_id"]: item for item in competencies},
        id_by_pair={(item["theme"], item["sub_theme"]): item["competency_id"] for item in competencies},
        levels=frozenset(level["level"] for item in competencies for level in item["proficiency_levels"]),
    )


def load_sgos(path: Path = SGOS_PATH) -> Sgos:
    sectors = json.loads(path.read_text(encoding="utf-8"))
    tree = {
        sector: {subsector: frozenset(theme["theme"] for theme in themes) for subsector, themes in subsectors.items()}
        for sector, subsectors in sectors.items()
    }
    paths_of_theme: dict[str, list[str]] = {}
    for sector, subsectors in tree.items():
        for subsector, themes in subsectors.items():
            for theme in themes:
                paths_of_theme.setdefault(theme, []).append(f"{sector} > {subsector}")
    return Sgos(
        tree=tree,
        sector_of={subsector: sector for sector, subsectors in tree.items() for subsector in subsectors},
        paths_of_theme=paths_of_theme,
    )


def load_catalogue(kcm_path: Path = KCM_PATH, sgos_path: Path = SGOS_PATH) -> Catalogue:
    return Catalogue(kcm=load_kcm(kcm_path), sgos=load_sgos(sgos_path))


def _normalise(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _close_match(value: Any, candidates: Iterable[str]) -> str:
    """The candidate that `value` equals up to case and spacing, or ""."""
    return next((candidate for candidate in candidates if _normalise(candidate) == _normalise(value)), "")


def _suggest(value: Any, candidates: Iterable[str], fallback: str, fallback_note: str) -> tuple[str, str]:
    """(suggestion, note): the candidate `value` matches up to case and spacing, else `fallback`."""
    if close := _close_match(value, candidates):
        return close, "differs only in case or spacing"
    return (fallback, fallback_note) if fallback else ("", "")


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _parse_list(cell: str) -> list[Any] | None:
    """A JSON list from the cell (an empty cell is []), or None when it is not one."""
    if not cell.strip():
        return []
    try:
        value = json.loads(cell)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def _parse_object(cell: str) -> dict[str, Any]:
    try:
        value = json.loads(cell) if cell.strip() else {}
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def competency_key(entry: dict[str, Any], column: str) -> str:
    """What names the entry: its KCM competency_id, or its domain path."""
    if column == DOMAIN_COLUMN:
        return " > ".join(_text(entry.get(key)) for key in ("sector", "subsector", "theme"))
    return _text(entry.get("competency_id")).strip()


def _confidence_issue(entry: dict[str, Any]) -> tuple[str, str] | None:
    confidence = entry.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        return _text(confidence), "a number from 0 to 1"
    return None


def check_kcm_entry(
    entry: dict[str, Any], column: str, position: int, course_id: str, kcm: Kcm
) -> Iterator[Issue]:
    """The issues of one Behavioural or Functional entry."""
    competency_id = competency_key(entry, column)
    theme, sub_theme = entry.get("theme"), entry.get("sub_theme")
    pair_id = kcm.id_by_pair.get((theme, sub_theme), "")
    suggestion = pair_id if pair_id != competency_id else ""

    def issue(severity: str, rule: str, found: Any, expected: Any, suggestion: str = "", note: str = "") -> Issue:
        return Issue(course_id, column, position, competency_id, severity, rule,
                     _text(found), _text(expected), suggestion, note)

    level = entry.get("proficiency_level")
    if level not in kcm.levels:
        yield issue(ERROR, "invalid_proficiency_level", level, " | ".join(sorted(kcm.levels)))
    if bad := _confidence_issue(entry):
        yield issue(ERROR, "invalid_confidence", *bad)

    if not competency_id:
        yield issue(ERROR, "missing_competency_id", "", "a KCM competency_id", suggestion)
        return
    item = kcm.by_id.get(competency_id)
    if item is None:
        yield issue(ERROR, "unknown_competency_id", competency_id, "a KCM competency_id", suggestion)
        return

    expected_type = KCM_COLUMNS[column]
    if item["type"] != expected_type:
        right_column = next(col for col, kind in KCM_COLUMNS.items() if kind == item["type"])
        yield issue(ERROR, "wrong_list", item["type"], expected_type, note=f"belongs in {right_column}")

    for rule, key, value in (("theme_mismatch", "theme", theme), ("sub_theme_mismatch", "sub_theme", sub_theme)):
        if value != item[key]:
            note = "differs only in case or spacing" if _close_match(value, [item[key]]) else ""
            yield issue(ERROR, rule, value, item[key], suggestion, note)


def check_domain_entry(
    entry: dict[str, Any], position: int, course_id: str, sgos: Sgos
) -> Iterator[Issue]:
    """The issues of one Domain entry: its sector > subsector > theme path must exist in SGOS."""
    sector, subsector, theme = entry.get("sector"), entry.get("subsector"), entry.get("theme")
    path = competency_key(entry, DOMAIN_COLUMN)

    def issue(rule: str, found: Any, expected: Any, suggestion: str = "", note: str = "") -> Issue:
        return Issue(course_id, DOMAIN_COLUMN, position, path, ERROR, rule,
                     _text(found), _text(expected), suggestion, note)

    if bad := _confidence_issue(entry):
        yield issue("invalid_confidence", *bad)

    subsectors = sgos.tree.get(sector)
    if subsectors is None:
        yield issue("unknown_sector", sector, "an SGOS sector",
                    *_suggest(sector, sgos.tree, sgos.sector_of.get(subsector, ""),
                              "the subsector belongs to the suggested sector"))
        return
    if subsector not in subsectors:
        yield issue("subsector_not_in_sector", subsector, f"a subsector of {sector}",
                    *_suggest(subsector, subsectors, sgos.sector_of.get(subsector, ""),
                              "the subsector belongs to the suggested sector"))
        return
    if theme is None or not _text(theme).strip():
        yield issue("missing_theme", theme, f"a theme of {sector} > {subsector}")
    elif theme not in subsectors[subsector]:
        yield issue("theme_not_in_subsector", theme, f"a theme of {sector} > {subsector}",
                    *suggest_theme(_text(theme), sector, subsector, sgos))


def suggest_theme(theme: str, sector: str, subsector: str, sgos: Sgos) -> tuple[str, str]:
    """(suggestion, note) for a theme that is not one of its subsector's themes; the suggestion is
    one or more full SGOS paths. Tried in order, in the row's own subsector first:
    the same name up to case or spacing; the name cut at ": " (the prompt shows the tree as
    `Theme: description`, and the model sometimes copies the description too); the same name in
    another subsector; the closest spelling (difflib)."""
    themes = sgos.tree[sector][subsector]
    here = f"{sector} > {subsector}"
    if close := _close_match(theme, themes):
        return f"{here} > {close}", "differs only in case or spacing"
    head = theme.split(": ", 1)[0].strip()
    if head != theme:
        if close := _close_match(head, themes):
            return f"{here} > {close}", "the SGOS description was appended to the theme"
        if head in sgos.paths_of_theme:
            return " | ".join(f"{path} > {head}" for path in sgos.paths_of_theme[head]), (
                "the SGOS description was appended to the theme, which belongs to the suggested path(s)"
            )
    if theme in sgos.paths_of_theme:
        return " | ".join(f"{path} > {theme}" for path in sgos.paths_of_theme[theme]), (
            "the theme belongs to the suggested path(s)"
        )
    for candidates, where in ((themes, "this subsector"), (sgos.paths_of_theme, "SGOS")):
        if match := difflib.get_close_matches(head, list(candidates), n=1, cutoff=SPELLING_CUTOFF):
            paths = [here] if candidates is themes else sgos.paths_of_theme[match[0]]
            return " | ".join(f"{path} > {match[0]}" for path in paths), f"closest spelling in {where}"
    return "", ""


def check_list(column: str, entries: list[dict[str, Any]], course_id: str, catalogue: Catalogue) -> Iterator[Issue]:
    """The issues of one competency list: of each entry, then duplicates and length."""
    for position, entry in enumerate(entries):
        if column == DOMAIN_COLUMN:
            yield from check_domain_entry(entry, position, course_id, catalogue.sgos)
        else:
            yield from check_kcm_entry(entry, column, position, course_id, catalogue.kcm)

    for key, count in Counter(competency_key(entry, column) for entry in entries).items():
        if key.replace(" > ", "") and count > 1:
            yield Issue(course_id, column, None, key, ERROR, "duplicate_competency", str(count), "1")

    limit = COURSE_MAX_ITEMS.get(column)
    if limit is not None and len(entries) > limit:
        yield Issue(course_id, column, None, "", WARNING, "too_many_competencies", str(len(entries)), f"<= {limit}")


def check_primary(row: dict[str, str], lists: dict[str, list[Any]], course_id: str, kcm: Kcm) -> Iterator[Issue]:
    """The list of the primary competency area is filled, and sto_level agrees with its first entry."""
    primary = _parse_object(row.get("primary_competency_area") or "").get("value")
    column = PRIMARY_COLUMNS.get(primary)
    if column is None or column not in lists:
        return
    if not lists[column]:
        yield Issue(course_id, column, None, "", ERROR, "primary_list_empty", "[]",
                    f"at least one entry (primary_competency_area is {primary})")
        return
    # Domain entries have no proficiency_level, so only a Behavioural or Functional primary list is compared.
    sto_level = _parse_object(row.get("sto_level") or "").get("value")
    first = lists[column][0]
    level = first.get("proficiency_level")
    if column in KCM_COLUMNS and sto_level and level in kcm.levels and level != sto_level:
        yield Issue(course_id, column, 0, competency_key(first, column), WARNING, "sto_level_mismatch",
                    sto_level, level, note="sto_level differs from the first primary competency's proficiency_level")


def check_row(row: dict[str, str], catalogue: Catalogue, kcm_only: bool = False) -> list[Issue]:
    """All the issues of one course row; with kcm_only, only the KCM_RULES of its KCM lists."""
    course_id = (row.get("course_id") or "").strip()
    issues: list[Issue] = []
    lists: dict[str, list[Any]] = {}
    for column in KCM_COLUMNS if kcm_only else COMPETENCY_COLUMNS:
        cell = row.get(column) or ""
        entries = _parse_list(cell)
        if entries is None or not all(isinstance(entry, dict) for entry in entries):
            issues.append(Issue(course_id, column, None, "", ERROR, "invalid_json", cell[:200],
                                "a JSON list of objects"))
            continue
        lists[column] = entries
        issues.extend(check_list(column, entries, course_id, catalogue))
    if kcm_only:
        return [issue for issue in issues if issue.rule in KCM_RULES]
    issues.extend(check_primary(row, lists, course_id, catalogue.kcm))
    return issues


def read_rows(path: Path, columns: Iterable[str] = COMPETENCY_COLUMNS) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = {"course_id", *columns} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} lacks the column(s): {', '.join(sorted(missing))}")
        yield from reader


@dataclass
class Result:
    rows: int
    entries: Counter  # column -> number of entries checked
    issues: list[Issue]


def validate(rows: Iterable[dict[str, str]], catalogue: Catalogue, kcm_only: bool = False) -> Result:
    result = Result(0, Counter(), [])
    for row in rows:
        result.rows += 1
        for column in KCM_COLUMNS if kcm_only else COMPETENCY_COLUMNS:
            result.entries[column] += len(_parse_list(row.get(column) or "") or [])
        result.issues.extend(check_row(row, catalogue, kcm_only))
    return result


def write_issues(issues: list[Issue], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ISSUE_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(issue) for issue in issues)


def match_rates(result: Result) -> list[str]:
    """Per KCM list: entries checked, and how many match their KCM line exactly."""
    lines = ["Entries matching KCM:"]
    for column in KCM_COLUMNS:
        total = result.entries[column]
        wrong = len({(issue.course_id, issue.position) for issue in result.issues
                     if issue.column == column and issue.position is not None and issue.rule in KCM_RULES})
        rate = f"{(total - wrong) / total:.2%}" if total else "-"
        lines.append(f"  {column:<26}{total - wrong} of {total} ({rate}); {wrong} with a mismatch")
    return lines


def summary(result: Result, kcm_only: bool = False) -> str:
    issues = result.issues
    courses_with_errors = {issue.course_id for issue in issues if issue.severity == ERROR}
    courses_with_issues = {issue.course_id for issue in issues}
    lines = [
        f"Courses checked: {result.rows}",
        f"Courses with errors: {len(courses_with_errors)}",
        f"Courses with any issue: {len(courses_with_issues)}",
        "Issues by rule:",
    ]
    by_rule = Counter((issue.severity, issue.column, issue.rule) for issue in issues)
    lines += [
        f"  {severity:<8}{column:<26}{rule:<26}{count}" for (severity, column, rule), count in sorted(by_rule.items())
    ]
    if not by_rule:
        lines.append("  none")
    if kcm_only:
        lines += match_rates(result)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="course metadata CSV")
    parser.add_argument("--kcm", type=Path, default=KCM_PATH, help="KCM competency JSON")
    parser.add_argument("--sgos", type=Path, default=SGOS_PATH, help="SGOS sectors JSON")
    parser.add_argument("--out", type=Path, help="issues CSV (default: data/output/<input>_competency_issues.csv)")
    parser.add_argument("--errors-only", action="store_true", help="leave warnings out of the issues CSV")
    parser.add_argument("--kcm-only", action="store_true",
                        help="only compare the Behavioural and Functional entries with KCM (no Domain)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    stem = args.input.name.split(".")[0]
    out = args.out or OUTPUT_DIR / f"{stem}_{'kcm' if args.kcm_only else 'competency'}_issues.csv"
    columns = KCM_COLUMNS if args.kcm_only else COMPETENCY_COLUMNS
    result = validate(read_rows(args.input, columns), load_catalogue(args.kcm, args.sgos), args.kcm_only)
    if args.errors_only:
        result.issues = [issue for issue in result.issues if issue.severity == ERROR]
    write_issues(result.issues, out)
    logger.info("%s\nIssues written to %s", summary(result, args.kcm_only), out)
    return 1 if any(issue.severity == ERROR for issue in result.issues) else 0


if __name__ == "__main__":
    sys.exit(main())
