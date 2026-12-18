"""Fetch external (content-partner) courses from the CIOS search API and save their metadata.

REPLACED: no longer imported. Section 6 (COURSES) of src/utils/preparing_the_transcription_data.py
does this now: `partner-courses` fetches every partner course, as this script did, and `courses`
fetches a list of do_... and ext_... ids. Kept for reference only.

Pulls every course whose content partner is active, page by page, maps the fields the API already
has onto our course-metadata field names, and writes them all as one JSON list. Fields the model
generates later (prerequisites, bloom_taxonomy, sto_level, target roles, ...) are left out.

    POST {KARMAYOGI_BASE_URL}/api/cios/v1/search/content

A course whose own `isActive` is false is skipped. Uses KARMAYOGI_BASE_URL and KARMAYOGI_API_KEY
from .env (see .env.example).

Usage:
    python -m src.utils.previous_code.fetch_external_course_metadata
    python -m src.utils.previous_code.fetch_external_course_metadata --out data/input/transcriptions/x.json --page-size 50

Also writes the course ids, one per line, to data/input/external_course_ids.txt (--ids-out).
"""

import argparse
import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.config import INPUT_DIR, ApiSettings, load_api_settings
from src.course_metadata.course_structure import MAX_ATTEMPTS, RETRY_DELAY_SECONDS, RETRYABLE_STATUS_CODES

logger = logging.getLogger(__name__)

SEARCH_PATH = "/api/cios/v1/search/content"
DEFAULT_OUT = INPUT_DIR / "transcripts" / "external_courses.json"
DEFAULT_IDS_OUT = INPUT_DIR / "external_course_ids.txt"
DEFAULT_PAGE_SIZE = 100

DEFAULT_LANGUAGE = "English"
DEFAULT_LEARNING_MODE = "Online"

# competencies_v6[].competencyAreaName -> the output field that holds that area's competencies.
COMPETENCY_FIELD_OF_AREA = {
    "Behavioural": "behavioural_competencies",
    "Functional": "functional_competencies",
    "Domain": "domain_competencies",
}

# Tags that start a new line when HTML is turned into text.
BLOCK_TAGS = frozenset(
    {"p", "br", "li", "ul", "ol", "div", "section", "article", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}
)
# Non-breaking spaces become spaces; zero-width characters are dropped.
INVISIBLE_CHARS = str.maketrans({"\xa0": " ", "​": None, "‌": None, "‍": None, "﻿": None})
# A bullet typed into the text ("• Item", "- Item") at the start of a line.
BULLET_PREFIX = re.compile(r"^(?:[•·▪◦‣●]|-(?=\s))\s*")

Item = dict[str, Any]


class ExternalCourseApiError(Exception):
    """The CIOS search API could not be reached or answered with something unusable."""


def search_body(page_number: int, page_size: int) -> dict[str, Any]:
    """The request body of one page: courses whose content partner is active, ordered by name."""
    return {
        "filterCriteriaMap": {"contentPartner.isActive": True},
        "requestedFields": [],
        "pageNumber": page_number,
        "pageSize": page_size,
        "facets": [],
        "orderBy": "name",
        "orderDirection": "asc",
        "searchString": "",
    }


def request_page(settings: ApiSettings, body: dict[str, Any]) -> dict[str, Any]:
    """The JSON response of one search request, retrying failures that can go away."""
    request = urllib.request.Request(
        settings.base_url + SEARCH_PATH,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": settings.authorization,
        },
    )
    page = body["pageNumber"]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
                result = json.load(response)
            break
        except urllib.error.HTTPError as error:
            problem = f"search API answered HTTP {error.code} for page {page}"
            retryable = error.code in RETRYABLE_STATUS_CODES
            cause: Exception = error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            problem = f"could not read page {page} from the search API: {error!r}"
            retryable = True
            cause = error
        if not retryable or attempt == MAX_ATTEMPTS:
            raise ExternalCourseApiError(problem) from cause
        delay = RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
        logger.warning("%s (attempt %d/%d), retrying in %ds", problem, attempt, MAX_ATTEMPTS, delay)
        time.sleep(delay)

    if not isinstance(result, dict) or not isinstance(result.get("data"), list):
        raise ExternalCourseApiError(f"search API response for page {page} has no data list")
    return result


def fetch_all_courses(settings: ApiSettings, page_size: int = DEFAULT_PAGE_SIZE, request=request_page) -> list[Item]:
    """Every course the search returns, page by page, without duplicates (first one kept)."""
    courses: dict[str, Item] = {}
    page_number = 0
    while True:
        response = request(settings, search_body(page_number, page_size))
        items = response["data"]
        total = response.get("totalCount")
        for item in items:
            course_id = item.get("contentId")
            if course_id and course_id not in courses:
                courses[course_id] = item
        logger.info("Page %d: %d courses (%d so far, %s in all)", page_number, len(items), len(courses), total)
        page_number += 1
        if len(items) < page_size or (isinstance(total, int) and page_number * page_size >= total):
            break
    return list(courses.values())


class _HtmlText(HTMLParser):
    """Collects the text of an HTML fragment, with a line break at every block-level tag."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)  # decodes &nbsp;, &bull;, &#39;, ...
        self.parts: list[str] = []

    def _break_at(self, tag: str) -> None:
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self._break_at(tag)

    def handle_endtag(self, tag: str) -> None:
        self._break_at(tag)

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_lines(value: Any) -> list[str]:
    """The non-empty lines of a text that may be HTML: tags removed, entities decoded, spaces tidied.

    Some partners send `objectives` as HTML (<p>, <ul><li>, &nbsp;); others as plain text with
    line breaks. Both come out as one line per paragraph or list item, without leading bullets.
    """
    if not isinstance(value, str):
        return []
    parser = _HtmlText()
    parser.feed(value)
    parser.close()
    text = "".join(parser.parts).translate(INVISIBLE_CHARS)
    lines = (BULLET_PREFIX.sub("", " ".join(line.split())) for line in text.splitlines())
    return [line for line in lines if line]


def _text(value: Any) -> str:
    """A string field as one line of plain text: HTML and line breaks removed."""
    return " ".join(html_lines(value))


def _unique(values: list[str]) -> list[str]:
    """Non-empty values, in order, without duplicates."""
    return list(dict.fromkeys(value for value in values if value))


def presenters(item: Item) -> list[str]:
    """The content partner's name and the course providers' names, e.g. ["Coursera", "University of X"]."""
    partner = item.get("contentPartner") or {}
    names = [_text(partner.get("contentPartnerName"))]
    providers = item.get("courseProvider") or []
    if isinstance(providers, (str, dict)):
        providers = [providers]
    for provider in providers:
        names.append(_text(provider.get("name") if isinstance(provider, dict) else provider))
    return _unique(names)


def learning_outcomes(objectives: Any) -> list[str]:
    """`objectives` as a list of plain-text lines: one per paragraph or list item."""
    if isinstance(objectives, list):
        return _unique([line for objective in objectives for line in html_lines(objective)])
    return _unique(html_lines(objectives))


def competencies(item: Item) -> dict[str, Any]:
    """primary_competency_area and the three competency lists, from competencies_v6.

    The primary area is the area with the most entries (the first one listed on a tie); None
    when the course has no competencies.
    """
    fields: dict[str, Any] = {field: [] for field in COMPETENCY_FIELD_OF_AREA.values()}
    areas: Counter[str] = Counter()
    for entry in item.get("competencies_v6") or []:
        area = _text(entry.get("competencyAreaName"))
        field = COMPETENCY_FIELD_OF_AREA.get(area)
        if field is None:
            continue
        competency = {
            "theme": _text(entry.get("competencyThemeName")),
            "sub_theme": _text(entry.get("competencySubThemeName")),
        }
        areas[area] += 1
        if competency not in fields[field]:
            fields[field].append(competency)
    primary = areas.most_common(1)[0][0] if areas else None
    return {"primary_competency_area": primary, **fields}


def to_course_metadata(item: Item) -> Item:
    """The course-metadata fields the API (or a default) fills, for one search result."""
    description = _text(item.get("description"))
    return {
        "course_id": item.get("contentId"),
        "name": _text(item.get("name")),
        "topic": _text(item.get("topic")) or None,  # as the API gives it; some list several, comma-separated
        "language": DEFAULT_LANGUAGE,
        "presenters": presenters(item),
        "description": description,
        "learning_outcomes": learning_outcomes(item.get("objectives")),
        "course_coverage": description,
        "keywords": _unique([_text(tag) for tag in item.get("searchTags") or []]),
        "learning_level": _text(item.get("difficultyLevel")) or None,
        "learning_mode": DEFAULT_LEARNING_MODE,
        **competencies(item),
    }


def write_text(path: Path, text: str) -> None:
    """Write `text` to `path` in one step (via a temporary file), creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output JSON file (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--ids-out", type=Path, default=DEFAULT_IDS_OUT, help=f"course ids, one per line (default: {DEFAULT_IDS_OUT})"
    )
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE, help="courses per API request")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    items = fetch_all_courses(load_api_settings(), args.page_size)
    active = [item for item in items if item.get("isActive") is not False]
    if len(active) < len(items):
        logger.info("Skipped %d courses that are not active", len(items) - len(active))
    courses = [to_course_metadata(item) for item in active]
    write_json(args.out, courses)
    logger.info("Wrote %d courses to %s", len(courses), args.out)
    write_text(args.ids_out, "".join(f"{course['course_id']}\n" for course in courses))
    logger.info("Wrote %d course ids to %s", len(courses), args.ids_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
