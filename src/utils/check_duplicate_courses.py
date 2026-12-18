"""Find duplicates in a course metadata CSV (one row per course), rule based.

Across rows (one finding per group of rows):

    error    duplicate_course_id   the same course_id on more than one row; `detail` names the
                                   columns whose values differ and each row's resource_prompt_version
    warning  course_id_variant     different course_ids that are the same course once a draft or
                                   copy suffix is removed (`do_X` and `do_X.img`, `do_X_rc`)
    warning  same_resources        different course_ids with the same non-empty set of resource_ids
    warning  same_text             different course_ids with the same text in a TEXT_FIELDS column
                                   (compared ignoring case and spacing)

Within a row (one finding per repeated item):

    warning  duplicate_list_item   an item repeated in one of the row's JSON list columns
                                   (LIST_ITEM_KEYS says what makes two items the same); `detail`
                                   says whether the repeats are identical or which keys differ,
                                   e.g. a presenter listed twice with two designations

Row numbers are spreadsheet rows: the header is row 1, the first course row 2.

--dedupe also writes a cleaned copy of the CSV (default data/output/<input>_deduped.csv):

    duplicate_course_id   one row per course_id is kept: the row whose resource_prompt_version is
                          --keep-version (default v4_1); the last of them if several have it, the
                          last row if none has it. The other rows are dropped.
    duplicate_list_item   each repeated item is kept once, at the place of its first occurrence;
                          the copy kept is the most complete one (most non-empty fields), then the
                          one whose name is not all upper or all lower case ("Simplilearn" over
                          "SIMPLILEARN", "English" over "english"), then the highest confidence,
                          then the first. A presenter listed with two designations keeps only one:
                          the findings CSV lists every such case.

The other findings (course_id variants, same resources, same text) are between different courses
and are left as they are. Rows and cells that are not changed are written back as they were read.

Usage:
    python -m src.utils.check_duplicate_courses
    python -m src.utils.check_duplicate_courses --input data/x.csv --out data/output/x_duplicates.csv
    python -m src.utils.check_duplicate_courses --text-fields description learning_outcomes
    python -m src.utils.check_duplicate_courses --dedupe
    python -m src.utils.check_duplicate_courses --dedupe data/output/clean.csv --keep-version v4   # an export of v4 runs
"""

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from src.config import OUTPUT_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_INPUT = PROJECT_ROOT / "data" / "course_metadata_with_sto_tagging_15_12_2026.csv"

# Suffixes that mark another copy of the same course: `.img` is the draft image of a published
# course, `_rc` a copy of it.
ID_SUFFIXES = (".img", "_rc")
TEXT_FIELDS = ["description", "course_coverage", "learning_outcomes"]
# JSON list column -> the key of an item that makes two items the same (None: the item itself).
LIST_ITEM_KEYS: dict[str, str | None] = {
    "resource_ids": None,
    "list_of_languages": None,
    "presenters": "name",
    "learning_outcomes": None,
    "keywords": None,
    "keywords_list": "keyword",
    "reference_resources": "value",
    "prerequisites": None,
    "bloom_taxonomy": "level",
    "behavioural_competencies": "competency_id",
    "functional_competencies": "competency_id",
    "responsibilities_addressed": None,
    "activities_enabled": None,
    "target_employee_groups": "group",
    "target_roles": "name",
    "target_roles_exclusions": "name",
}
# Domain competencies are the same when their whole sector > subsector > theme path is.
DOMAIN_PATH = ("sector", "subsector", "theme")
MAX_VALUE_CHARS = 300
KEEP_VERSION = "v4_1"

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Finding:
    severity: str
    check: str
    course_ids: str  # " | "-separated
    rows: str  # spreadsheet row numbers, " | "-separated
    field: str
    value: str
    count: int
    detail: str = ""


FINDING_FIELDS = [field.name for field in fields(Finding)]


@dataclass(frozen=True)
class Row:
    number: int  # spreadsheet row number
    data: dict[str, str]

    @property
    def course_id(self) -> str:
        return (self.data.get("course_id") or "").strip()


def normalise(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def base_course_id(course_id: str) -> str:
    """The course_id without its draft or copy suffixes (`do_X.img`, `do_X_rc`, `do_X_rc.img` -> `do_X`)."""
    while course_id.endswith(ID_SUFFIXES):
        course_id = next(course_id.removesuffix(suffix) for suffix in ID_SUFFIXES if course_id.endswith(suffix))
    return course_id


def _json_list(cell: str) -> list[Any] | None:
    """The JSON list in the cell, or None when the cell is not one."""
    try:
        value = json.loads(cell)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, list) else None


def _parse_list(cell: str) -> list[Any]:
    """The JSON list in the cell; [] for an empty or unparseable cell."""
    return _json_list(cell) or []


def _clip(text: str) -> str:
    return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 1] + "…"


def _join(values: Iterable[Any]) -> str:
    return " | ".join(str(value) for value in values)


def _group(rows: list[Row], key: Callable[[Row], str]) -> Iterator[tuple[str, list[Row]]]:
    """(key, rows) for every non-empty key shared by rows of more than one course_id."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if value := key(row):
            groups[value].append(row)
    for value, members in groups.items():
        if len({row.course_id for row in members}) > 1:
            yield value, members


def _group_finding(
    severity: str, check: str, members: list[Row], field: str, value: str, detail: str = ""
) -> Finding:
    course_ids = list(dict.fromkeys(row.course_id for row in members))
    return Finding(severity, check, _join(course_ids), _join(row.number for row in members), field,
                   _clip(value), len(course_ids), detail)


def duplicate_course_ids(rows: list[Row]) -> Iterator[Finding]:
    by_id: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_id[row.course_id].append(row)
    for course_id, members in by_id.items():
        if len(members) < 2:
            continue
        columns = members[0].data.keys()
        differing = [column for column in columns if len({row.data.get(column) for row in members}) > 1]
        versions = _join(row.data.get("resource_prompt_version", "") for row in members)
        detail = (f"differs in: {', '.join(differing)}" if differing else "identical rows")
        detail += f"; resource_prompt_version: {versions}"
        yield Finding(ERROR, "duplicate_course_id", course_id, _join(row.number for row in members),
                      "course_id", course_id, len(members), detail)


def course_id_variants(rows: list[Row]) -> Iterator[Finding]:
    for base, members in _group(rows, lambda row: base_course_id(row.course_id)):
        yield _group_finding(WARNING, "course_id_variant", members, "course_id", base)


def same_resources(rows: list[Row]) -> Iterator[Finding]:
    def key(row: Row) -> str:
        resource_ids = sorted({str(item) for item in _parse_list(row.data.get("resource_ids", ""))})
        return json.dumps(resource_ids) if resource_ids else ""

    for value, members in _group(rows, key):
        yield _group_finding(WARNING, "same_resources", members, "resource_ids", value)


def same_text(rows: list[Row], text_fields: list[str]) -> Iterator[Finding]:
    for field in text_fields:
        def key(row: Row, field: str = field) -> str:
            cell = row.data.get(field) or ""
            items = _json_list(cell)
            if items is not None:  # a JSON list: compare its items, not its formatting
                return normalise(" \n".join(str(item) for item in items))
            return normalise(cell)

        for _, members in _group(rows, key):
            yield _group_finding(WARNING, "same_text", members, field, members[0].data.get(field, ""))


def _item_key(field: str, item: Any) -> str:
    if field == "domain_competencies" and isinstance(item, dict):
        return " > ".join(normalise(item.get(key)) for key in DOMAIN_PATH)
    key = LIST_ITEM_KEYS.get(field)
    if key and isinstance(item, dict):
        return normalise(item.get(key))
    if isinstance(item, (dict, list)):
        return json.dumps(item, sort_keys=True, ensure_ascii=False).casefold()
    return normalise(item)


def _difference(items: list[Any]) -> str:
    if len({json.dumps(item, sort_keys=True, ensure_ascii=False) for item in items}) == 1:
        return "identical"
    if not all(isinstance(item, dict) for item in items):
        return "differs in case or spacing"
    keys = sorted({key for item in items for key in item})
    differing = [key for key in keys if len({json.dumps(item.get(key), sort_keys=True) for item in items}) > 1]
    # A key whose string values are the same once case and spacing are ignored only differs in how it is written.
    case_only = [
        key for key in differing
        if all(isinstance(item.get(key), str) for item in items) and len({normalise(item[key]) for item in items}) == 1
    ]
    really = [key for key in differing if key not in case_only]
    parts = [f"differs in: {', '.join(really)}"] if really else []
    if case_only:
        parts.append(f"differs in case or spacing of: {', '.join(case_only)}")
    return "; ".join(parts)


LIST_FIELDS = [*LIST_ITEM_KEYS, "domain_competencies"]


def _repeated_items(field: str, items: list[Any]) -> dict[str, list[Any]]:
    """Item key -> its items, for every non-empty key that more than one item of the list has."""
    groups: dict[str, list[Any]] = defaultdict(list)
    for item in items:
        groups[_item_key(field, item)].append(item)
    return {key: members for key, members in groups.items() if key.replace(" > ", "") and len(members) > 1}


def duplicate_list_items(row: Row) -> Iterator[Finding]:
    for field in LIST_FIELDS:
        if field not in row.data:
            continue
        for key, items in _repeated_items(field, _parse_list(row.data[field])).items():
            yield Finding(WARNING, "duplicate_list_item", row.course_id, str(row.number), field,
                          _clip(key), len(items), _difference(items))


def find_duplicates(rows: list[Row], text_fields: list[str] = TEXT_FIELDS) -> list[Finding]:
    findings = [
        *duplicate_course_ids(rows),
        *course_id_variants(rows),
        *same_resources(rows),
        *same_text(rows, [field for field in text_fields if rows and field in rows[0].data]),
    ]
    for row in rows:
        findings.extend(duplicate_list_items(row))
    return findings


def keep_rows(rows: list[Row], keep_version: str = KEEP_VERSION) -> tuple[list[Row], list[Row]]:
    """(kept rows in file order, dropped rows): one row per course_id, see --dedupe."""
    by_id: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_id[row.course_id].append(row)
    kept_numbers = set()
    for members in by_id.values():
        preferred = [row for row in members if row.data.get("resource_prompt_version", "").strip() == keep_version]
        kept_numbers.add((preferred or members)[-1].number)
    kept = [row for row in rows if row.number in kept_numbers]
    dropped = [row for row in rows if row.number not in kept_numbers]
    return kept, dropped


def _well_cased(text: Any) -> bool:
    return isinstance(text, str) and text != text.upper() and text != text.lower()


def _completeness(field: str, item: Any) -> tuple[int, bool, float]:
    """How good a copy of a repeated item is: more is better."""
    if not isinstance(item, dict):
        return 1, _well_cased(item), 0.0
    filled = sum(value not in (None, "", [], {}) for value in item.values())
    name = item.get(LIST_ITEM_KEYS.get(field) or "")
    confidence = item.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = 0.0
    return filled, _well_cased(name), float(confidence)


def dedupe_list(field: str, items: list[Any]) -> list[Any]:
    """The list with each repeated item kept once, at its first place, as its most complete copy."""
    repeated = _repeated_items(field, items)
    best = {key: max(members, key=lambda item: _completeness(field, item)) for key, members in repeated.items()}
    result, seen = [], set()
    for item in items:
        key = _item_key(field, item)
        if key not in best:
            result.append(item)
        elif key not in seen:
            seen.add(key)
            result.append(best[key])
    return result


def dedupe_row(row: Row) -> tuple[Row, Counter]:
    """(the row with its repeated list items removed, items removed per field)."""
    data, removed = dict(row.data), Counter()
    for field in LIST_FIELDS:
        items = _json_list(data.get(field) or "")
        if not items:
            continue
        cleaned = dedupe_list(field, items)
        if len(cleaned) < len(items):
            data[field] = json.dumps(cleaned, ensure_ascii=False)
            removed[field] += len(items) - len(cleaned)
    return Row(row.number, data), removed


def dedupe(rows: list[Row], keep_version: str = KEEP_VERSION) -> tuple[list[Row], list[Row], Counter]:
    """(cleaned rows, dropped rows, list items removed per field)."""
    kept, dropped = keep_rows(rows, keep_version)
    cleaned, removed = [], Counter()
    for row in kept:
        new_row, row_removed = dedupe_row(row)
        cleaned.append(new_row)
        removed.update(row_removed)
    return cleaned, dropped, removed


def write_rows(rows: list[Row], fieldnames: list[str], path: Path) -> None:
    """Write the rows in the input's own format: every field quoted, CRLF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(row.data for row in rows)


def dedupe_summary(rows: list[Row], cleaned: list[Row], dropped: list[Row], removed: Counter, path: Path) -> str:
    lines = [f"Deduplicated CSV: {len(rows)} rows in, {len(cleaned)} rows out, written to {path}"]
    lines += [
        f"  dropped row {row.number}: {row.course_id} (resource_prompt_version "
        f"{row.data.get('resource_prompt_version', '')})"
        for row in dropped
    ]
    lines += [f"  removed {count} repeated item(s) from {field}" for field, count in sorted(removed.items())]
    return "\n".join(lines)


def read_rows(path: Path) -> list[Row]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if "course_id" not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no course_id column")
        return [Row(number, data) for number, data in enumerate(reader, start=2)]


def write_findings(findings: list[Finding], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FINDING_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(finding) for finding in findings)


def summary(rows: list[Row], findings: list[Finding]) -> str:
    lines = [
        f"Rows: {len(rows)}, distinct course_ids: {len({row.course_id for row in rows})}",
        "Findings (groups or repeated items) by check:",
    ]
    by_check = Counter((finding.severity, finding.check, finding.field) for finding in findings)
    lines += [
        f"  {severity:<8}{check:<22}{field:<28}{count}" for (severity, check, field), count in sorted(by_check.items())
    ]
    if not by_check:
        lines.append("  none")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="course metadata CSV")
    parser.add_argument("--out", type=Path, help="findings CSV (default: data/output/<input>_duplicates.csv)")
    parser.add_argument("--text-fields", nargs="*", default=TEXT_FIELDS,
                        help=f"columns compared by same_text (default: {' '.join(TEXT_FIELDS)})")
    parser.add_argument("--skip-list-items", action="store_true",
                        help="leave out the within-row duplicate_list_item check")
    parser.add_argument("--dedupe", nargs="?", type=Path, const=True, default=None, metavar="PATH",
                        help="also write a deduplicated CSV (default: data/output/<input>_deduped.csv)")
    parser.add_argument("--keep-version", default=KEEP_VERSION,
                        help=f"with --dedupe, the resource_prompt_version of the row kept per course_id "
                             f"(default: {KEEP_VERSION})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out = args.out or OUTPUT_DIR / f"{args.input.stem}_duplicates.csv"
    rows = read_rows(args.input)
    findings = find_duplicates(rows, args.text_fields)
    if args.skip_list_items:
        findings = [finding for finding in findings if finding.check != "duplicate_list_item"]
    write_findings(findings, out)
    logger.info("%s\nFindings written to %s", summary(rows, findings), out)

    if args.dedupe is not None:
        deduped = args.dedupe if isinstance(args.dedupe, Path) else OUTPUT_DIR / f"{args.input.stem}_deduped.csv"
        if deduped.resolve() == args.input.resolve():
            raise SystemExit("--dedupe must not overwrite the input CSV")
        cleaned, dropped, removed = dedupe(rows, args.keep_version)
        write_rows(cleaned, list(rows[0].data) if rows else ["course_id"], deduped)
        logger.info("%s", dedupe_summary(rows, cleaned, dropped, removed, deduped))
    return 1 if any(finding.severity == ERROR for finding in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
