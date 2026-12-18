"""Preparing the transcription data: everything from fetching transcripts to the
resource_transcripts table.

The steps, in the order they run (each is a subcommand):

    fetch     Fetch the English video transcripts (VTT) of a list of courses from the Karmayogi
              APIs into a folder, one subfolder per course and video. Only videos; no PDFs and no
              model calls.
    to-json   Turn such a folder into one JSON list with one record per video (the shape of
              data/input/transcripts/audio_vtt_transcripts_en.json).
    combine   Join the transcript files (video export, languages, audio/VTT transcripts, and the
              optional resource list and PDF text) into data/input/resource_transcripts.json.
    load      Load that JSON into public.resource_transcripts in Postgres.
    table     Export that JSON as a flat CSV, one row per resource (optional, for reading it
              outside the database).

Two more subcommands stand apart from the transcripts: they fetch catalogue metadata instead, for
src.external_course_metadata.extraction.

    courses          Fetch the catalogue metadata of a list of courses into one JSON list, each
                     course from the API its id points to: do_... from the Extended Content Read
                     API, ext_... (content-partner / marketplace courses) from the CIOS search API.
                     The list is a text file of ids (--ids), or the iGOT courses that were never
                     rolled up, from data/output/not_processed_resources.csv (--csv).
    partner-courses  Fetch every active content-partner course from the CIOS search API, and write
                     their ids too.

The PDF text helpers (pdf_readability, clean_pdf_text) are here too: combine and load use them,
and so does the resource extraction (src/resource_metadata/extraction.py).

Run from the project root:

    python -m src.utils.preparing_the_transcription_data fetch --ids data/input/new_pending_courses.txt --out data/input/new_pending_transcripts
    python -m src.utils.preparing_the_transcription_data to-json --src data/input/new_pending_transcripts --out data/input/transcripts/new_pending_audio_vtt_transcripts_en.json
    python -m src.utils.preparing_the_transcription_data combine
    python -m src.utils.preparing_the_transcription_data load [data/input/resource_transcripts.json]
    python -m src.utils.preparing_the_transcription_data table [input.json] [output.csv]
    python -m src.utils.preparing_the_transcription_data courses --ids data/input/mixed_ids.txt --out data/input/transcripts/mixed_courses.json
    python -m src.utils.preparing_the_transcription_data courses --csv [--include-rolled-up] --out data/input/transcripts/unprocessed_courses.json
    python -m src.utils.preparing_the_transcription_data partner-courses [--out ...] [--ids-out ...] [--page-size 50]
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import logging
import os
import random
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import psycopg2
from dotenv import load_dotenv
from psycopg2 import sql
from psycopg2.extensions import make_dsn, parse_dsn
from psycopg2.extras import execute_values

from src.config import INPUT_DIR, OUTPUT_DIR, ApiSettings, load_api_settings
from src.course_metadata.course_structure import CourseStructureError, fetch_course_tree

logger = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


##########################################################################################################
# 1. FETCH: English video transcripts (VTT) of a list of courses, from the Karmayogi APIs
##########################################################################################################
#
# Output folder (re-running skips the courses that already have _fetch_status.json; --refresh
# fetches them again):
#
#     <out>/
#     |-- summary.csv                       one row per course
#     `-- do_<courseid>/
#         |-- metadata.json                 course name, category, duration, ...
#         |-- transcript.txt                cleaned text, "## Module: <name>" blocks, in leafNodes order
#         |-- _fetch_status.json            per-video result; its presence = done
#         `-- do_<leafid>/
#             |-- metadata.json             name, mimeType, duration, source_language
#             `-- english_subtitles.vtt     raw VTT (only when one is published)
#
# A course is looked up with the content search API, its videos (leafNodes) one by one too, and
# each video's subtitle URLs and spoken (source) language come from the transcoder stats API.

SEARCH_API_PATH = "/api/content/v1/search"
TRANSCODER_STATS_PATH = "/api/kb-pipeline/v3/transcoder/stats"
DEFAULT_LEARNING_AI_BASE_URL = "https://learning-ai.prod.karmayogibharat.net"

# The Learning API returns 504s under load, so every call retries transient failures with backoff,
# and the number of calls in flight across all courses is capped.
API_MAX_ATTEMPTS = int(os.environ.get("API_MAX_ATTEMPTS", "4"))
API_CONCURRENCY = int(os.environ.get("API_CONCURRENCY", "8"))
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
NETWORK_ERRORS = (OSError, http.client.HTTPException)  # urllib's URLError and HTTPError are OSErrors
_API_SLOTS = threading.BoundedSemaphore(max(1, API_CONCURRENCY))

DEFAULT_COURSE_CONCURRENCY = 4

SUMMARY_FIELDS = [
    "course_id", "status", "name", "primaryCategory", "leaves", "video_leaves",
    "videos_with_transcript", "videos_no_transcript", "transcript_chars",
    "transcript_seconds", "source_languages", "error",
]

# A VTT that holds one of these (or nothing) was never published.
VTT_SENTINELS = ("// no english subtitles found",)
CUE_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[.,](\d{3})")


@dataclass(frozen=True)
class TranscriptApi:
    """Where to call, and with which headers. The search and stats calls carry the Karmayogi
    headers; subtitle downloads carry none (signed CDN links refuse the auth header)."""

    search_url: str
    stats_url: str
    headers: dict[str, str]
    timeout_seconds: int


def load_transcript_api() -> TranscriptApi:
    """The API settings from .env: KARMAYOGI_BASE_URL, KARMAYOGI_API_KEY, LEARNING_AI_BASE_URL and
    API_REQUEST_TIMEOUT."""
    settings = load_api_settings()
    learning_ai = os.environ.get("LEARNING_AI_BASE_URL", DEFAULT_LEARNING_AI_BASE_URL).rstrip("/")
    return TranscriptApi(
        search_url=settings.base_url + SEARCH_API_PATH,
        stats_url=learning_ai + TRANSCODER_STATS_PATH,
        headers={
            "accept": "application/json, text/plain, */*",
            "authorization": settings.authorization,
            "org": "dopt",
            "rootorg": "igot",
            "locale": "en",
        },
        timeout_seconds=settings.timeout_seconds,
    )


def api_request(method: str, url: str, *, timeout: float, headers: dict[str, str] | None = None,
                params: dict[str, str] | None = None, body: Any = None) -> bytes:
    """One API call, retried on 408/425/429/5xx and network errors with backoff. Returns the body.
    Raises urllib.error.HTTPError for any other status, or once the attempts run out."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    request_headers = dict(headers or {})
    if data is not None:
        request_headers["content-type"] = "application/json"
    for attempt in range(1, API_MAX_ATTEMPTS + 1):
        try:
            with _API_SLOTS:
                request = urllib.request.Request(url, data=data, headers=request_headers, method=method)
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_STATUS or attempt == API_MAX_ATTEMPTS:
                raise
            reason: Any = exc.code
        except NETWORK_ERRORS as exc:
            if attempt == API_MAX_ATTEMPTS:
                raise
            reason = type(exc).__name__
        backoff = min(20.0, 2**attempt) + random.uniform(0, 1.0)
        logger.info("API %s %s failed (%s); retry %d/%d in %.1fs",
                    method, url.split("?")[0], reason, attempt, API_MAX_ATTEMPTS - 1, backoff)
        time.sleep(backoff)
    raise RuntimeError("unreachable")


def search_content(api: TranscriptApi, identifier: str) -> dict[str, Any] | None:
    """The Live content (course or resource) with this identifier, or None."""
    body = {
        "request": {
            "filters": {"identifier": identifier},
            "isSecureSettingsDisabled": True,
            "status": ["Live"],
            "fields": [],
            "limit": 1,
        }
    }
    raw = api_request("POST", api.search_url, timeout=api.timeout_seconds, headers=api.headers, body=body)
    content = (json.loads(raw).get("result") or {}).get("content") or []
    return content[0] if content else None


def _vtt_urls(obj: Any, found: list[str] | None = None) -> list[str]:
    """Every string ending in .vtt anywhere in obj."""
    found = [] if found is None else found
    if isinstance(obj, str):
        if obj.endswith(".vtt"):
            found.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _vtt_urls(item, found)
    elif isinstance(obj, dict):
        for value in obj.values():
            _vtt_urls(value, found)
    return found


def _default_lang(obj: Any) -> str | None:
    """The transcoder's first non-empty `default_lang`: the spoken (source) language of the video."""
    if isinstance(obj, dict):
        value = obj.get("default_lang")
        if isinstance(value, str) and value.strip():
            return value.strip()
        children = obj.values()
    elif isinstance(obj, list):
        children = obj
    else:
        return None
    return next((found for child in children if (found := _default_lang(child))), None)


def transcription_info(api: TranscriptApi, video_id: str) -> tuple[list[str], str | None]:
    """(English subtitle URLs, source language) of one video; ([], None) when nothing is published
    yet or the transcoder keeps failing."""
    try:
        raw = api_request("GET", api.stats_url, timeout=api.timeout_seconds, headers=api.headers,
                          params={"resource_id": video_id})
    except NETWORK_ERRORS as exc:
        logger.warning("transcoder stats failed for video %s: %s", video_id, exc)
        return [], None
    data = json.loads(raw)
    english = [url for url in _vtt_urls(data) if "/en/" in url or "/english/" in url.lower()]
    return english, _default_lang(data)


def dir_name(identifier: str) -> str:
    """The folder of a course or video: its identifier, with "do_" in front if it lacks it."""
    return identifier if identifier.startswith("do_") else f"do_{identifier}"


def read_text_any_encoding(path: Path) -> str:
    """A text file's content, tolerating the mixed encodings of the exports; "" if unreadable."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
        except OSError:
            return ""
    return ""


def vtt_is_real(text: str) -> bool:
    """A usable VTT is not empty, not a "no subtitles" placeholder, and has a cue timing."""
    stripped = (text or "").strip().lower()
    if not stripped or any(sentinel in stripped for sentinel in VTT_SENTINELS):
        return False
    return "-->" in text


def vtt_span_seconds(text: str) -> float:
    """Last cue end minus first cue start. Cues do not always start at 00:00, so this is not the
    largest end. It underestimates the platform duration, so it is only a rough length."""
    starts: list[float] = []
    ends: list[float] = []
    for match in CUE_TIME_RE.finditer(text):
        sh, sm, ss, sms, eh, em, es, ems = (int(g) for g in match.groups())
        starts.append(sh * 3600 + sm * 60 + ss + sms / 1000)
        ends.append(eh * 3600 + em * 60 + es + ems / 1000)
    return max(0.0, max(ends) - min(starts)) if starts else 0.0


def clean_vtt_text(text: str) -> str:
    """The spoken text of a VTT: without the WEBVTT header, NOTE blocks, cue ids and timings, and
    with a caption line repeated right after itself kept once (auto captions repeat lines)."""
    lines: list[str] = []
    previous = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("WEBVTT") or upper.startswith("NOTE") or "-->" in line or line.isdigit():
            continue
        if line == previous:
            continue
        previous = line
        lines.append(line)
    return "\n".join(lines)


def _is_audio_or_video(mime: str) -> bool:
    return mime.startswith("video/") or mime.startswith("audio/")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_leaf(api: TranscriptApi, course_id: str, leaf_id: str, course_dir: Path) -> dict[str, Any]:
    """Fetch one resource of a course. For a video, write its metadata.json and, when a usable
    English VTT is published, english_subtitles.vtt. Returns its entry of _fetch_status.json (with
    the cleaned `text` and `seconds` when it has a transcript)."""
    info: dict[str, Any] = {"leaf_id": leaf_id}
    try:
        leaf = search_content(api, leaf_id)
    except NETWORK_ERRORS as exc:
        info["status"] = f"lookup_failed: {exc}"
        return info
    if not leaf:
        info["status"] = "leaf_not_found"
        return info

    mime = str(leaf.get("mimeType") or "")
    info.update(name=leaf.get("name"), mimeType=mime, duration=leaf.get("duration"))
    if not _is_audio_or_video(mime):
        info["status"] = "not_video"
        return info

    leaf_dir = course_dir / dir_name(leaf_id)
    vtt_urls, source_language = transcription_info(api, leaf_id)
    info["source_language"] = source_language
    info["vtt_urls"] = vtt_urls

    parts: list[str] = []
    for url in vtt_urls:
        try:
            parts.append(api_request("GET", url, timeout=api.timeout_seconds).decode("utf-8", errors="replace"))
        except NETWORK_ERRORS as exc:
            logger.warning("%s/%s: VTT download failed %s: %s", course_id, leaf_id, url, exc)

    leaf_meta = {key: info.get(key) for key in ("name", "mimeType", "duration", "source_language")}
    leaf_meta["identifier"] = leaf_id
    _write_json(leaf_dir / "metadata.json", leaf_meta)

    raw = "\n\n".join(parts)
    if parts and vtt_is_real(raw):
        (leaf_dir / "english_subtitles.vtt").write_text(raw, encoding="utf-8")
        info["status"] = "transcript"
        info["text"] = clean_vtt_text(raw)
        info["seconds"] = vtt_span_seconds(raw)
    else:
        info["status"] = "no_transcript" if not vtt_urls else "vtt_unusable"
    return info


def fetch_course(api: TranscriptApi, course_id: str, out: Path, refresh: bool) -> dict[str, Any]:
    """Fetch one course and its videos into out/<course_id>/. Returns its summary.csv row. A course
    already done (it has _fetch_status.json) is not fetched again unless `refresh`; a course whose
    lookups failed is left without that file, so the next run tries it again."""
    course_dir = out / course_id
    status_path = course_dir / "_fetch_status.json"
    if status_path.is_file() and not refresh:
        return json.loads(status_path.read_text(encoding="utf-8"))["summary"]
    if course_dir.is_dir() and course_dir.resolve().parent == out.resolve():
        shutil.rmtree(course_dir)

    row: dict[str, Any] = {"course_id": course_id}
    try:
        root = search_content(api, course_id)
    except NETWORK_ERRORS as exc:
        row.update(status="error", error=f"course lookup failed: {exc}")
        return row
    if not root:
        row.update(status="course_not_found")
        _write_json(status_path, {"summary": row, "leaves": []})
        return row

    leaf_ids = list(root.get("leafNodes") or [])
    _write_json(course_dir / "metadata.json", {
        "identifier": course_id,
        "name": root.get("name"),
        "primaryCategory": root.get("primaryCategory"),
        "mimeType": root.get("mimeType"),
        "duration": root.get("duration"),
        "language": root.get("language"),
        "organisation": root.get("organisation"),
        "leafNodes": leaf_ids,
    })
    with ThreadPoolExecutor(max_workers=max(1, API_CONCURRENCY)) as pool:
        leaves = list(pool.map(lambda leaf_id: fetch_leaf(api, course_id, leaf_id, course_dir), leaf_ids))

    transcript = "\n\n".join(
        f"## Module: {leaf.get('name') or leaf['leaf_id']}\n{leaf['text']}" for leaf in leaves if leaf.get("text")
    )
    if transcript:
        (course_dir / "transcript.txt").write_text(transcript, encoding="utf-8")

    videos = [leaf for leaf in leaves if leaf.get("mimeType") and _is_audio_or_video(leaf["mimeType"])]
    with_transcript = [leaf for leaf in videos if leaf.get("status") == "transcript"]
    languages = sorted({leaf["source_language"] for leaf in videos if leaf.get("source_language")})
    lookup_errors = [leaf for leaf in leaves if str(leaf.get("status", "")).startswith("lookup_failed")]
    row.update(
        status="transcript" if with_transcript else "no_video" if not videos else "no_transcript",
        name=root.get("name"),
        primaryCategory=root.get("primaryCategory"),
        leaves=len(leaf_ids),
        video_leaves=len(videos),
        videos_with_transcript=len(with_transcript),
        videos_no_transcript=len(videos) - len(with_transcript),
        transcript_chars=len(transcript),
        transcript_seconds=round(sum(leaf.get("seconds") or 0 for leaf in with_transcript), 1),
        source_languages=";".join(languages),
        error=f"{len(lookup_errors)} leaf lookups failed" if lookup_errors else "",
    )
    if not lookup_errors:  # a partial fetch stays unmarked, so the next run retries it
        leaf_log = [{key: value for key, value in leaf.items() if key != "text"} for leaf in leaves]
        _write_json(status_path, {"summary": row, "leaves": leaf_log})
    return row


def read_course_ids(path: Path) -> list[str]:
    """The course ids of a text file, one per line, in order, without blanks, # comments and repeats
    (and without the byte-order mark some exports start with)."""
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        course_id = line.strip()
        if course_id and not course_id.startswith("#") and course_id not in ids:
            ids.append(course_id)
    return ids


def fetch_transcripts(ids: list[str], out: Path, refresh: bool = False,
                      course_concurrency: int = DEFAULT_COURSE_CONCURRENCY,
                      api: TranscriptApi | None = None) -> list[dict[str, Any]]:
    """Fetch every course of `ids` into `out` and write out/summary.csv. Returns its rows. A course
    that fails is logged and recorded with status "error"; the others go on."""
    api = api or load_transcript_api()
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    lock = threading.Lock()

    def one(course_id: str) -> dict[str, Any]:
        nonlocal done
        try:
            row = fetch_course(api, course_id, out, refresh)
        except Exception as exc:  # keep going; recorded, and retried on the next run
            logger.exception("%s: failed", course_id)
            row = {"course_id": course_id, "status": "error", "error": str(exc)}
        with lock:
            done += 1
            logger.info("[%d/%d] %s: %s (%s chars)", done, len(ids), course_id,
                        row.get("status"), row.get("transcript_chars", 0))
        return row

    with ThreadPoolExecutor(max_workers=max(1, course_concurrency)) as pool:
        rows = list(pool.map(one, ids))  # in the order of `ids`

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("done: %s -> %s", dict(Counter(row.get("status", "?") for row in rows)), out / "summary.csv")
    return rows


##########################################################################################################
# 2. TO-JSON: a fetched folder as one JSON list, one record per video
##########################################################################################################
#
#     [{"resource_id": "do_...", "resource_name": "...", "course_id": "do_...", "course_name": "...",
#       "transcriptions": "..."}, ...]
#
# `transcriptions` is the cleaned VTT text (clean_vtt_text) on one line; tags such as [silence] or
# [music] are kept. Records follow the course order of summary.csv, then each course's leafNodes
# order. Videos without a transcript are left out unless include_empty.


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def vtt_to_one_line(vtt_raw: str) -> str:
    """The cleaned text of a VTT, its lines joined with single spaces."""
    return re.sub(r"\s+", " ", clean_vtt_text(vtt_raw).replace("\n", " ")).strip()


def fetched_transcript_records(src: Path, include_empty: bool = False) -> list[dict[str, str]]:
    """One record per video of the folder `fetch` wrote."""
    summary = src / "summary.csv"
    if summary.is_file():
        with summary.open(encoding="utf-8") as file:
            course_ids = [row["course_id"] for row in csv.DictReader(file)]
    else:
        course_ids = sorted(path.name for path in src.iterdir() if path.is_dir())

    records: list[dict[str, str]] = []
    for course_id in course_ids:
        course_dir = src / course_id
        course_name = str((_load_json(course_dir / "metadata.json") or {}).get("name") or "")
        for leaf in (_load_json(course_dir / "_fetch_status.json") or {}).get("leaves") or []:
            if not _is_audio_or_video(str(leaf.get("mimeType") or "")):
                continue
            vtt = course_dir / dir_name(leaf["leaf_id"]) / "english_subtitles.vtt"
            text = vtt_to_one_line(read_text_any_encoding(vtt)) if vtt.is_file() else ""
            if not text and not include_empty:
                continue
            records.append({
                "resource_id": leaf["leaf_id"],
                "resource_name": str(leaf.get("name") or ""),
                "course_id": course_id,
                "course_name": course_name,
                "transcriptions": text,
            })
    return records


def transcripts_to_json(src: Path, out: Path, include_empty: bool = False) -> list[dict[str, str]]:
    """Write fetched_transcript_records(src) to `out`. Returns the records."""
    records = fetched_transcript_records(src, include_empty)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    courses = {record["course_id"] for record in records}
    empty = sum(1 for record in records if not record["transcriptions"])
    print(f"wrote {len(records)} records ({empty} empty) for {len(courses)} courses -> {out}")
    return records


##########################################################################################################
# PDF TEXT: how readable a PDF's text is, and cleaning it for the prompt (used by combine, load and
# the resource extraction)
##########################################################################################################
#
# Two jobs, both independent of how the text was extracted (today with Tesseract OCR, later perhaps
# with an LLM):
#
# - `pdf_readability` says whether the text is worth sending to the model. It is computed when the
#   transcripts are combined (or loaded) and stored in `resource_transcripts.pdf_readability`, so
#   that the resource extraction and the course roll-up (both read that column in SQL) agree on
#   which PDFs count.
# - `clean_pdf_text` removes noise from the text of a PDF that is sent. It never repairs or removes
#   content: damaged passages are the model's to ignore (see "PDF text" in the prompt).
#
# The readability check is a heuristic: in running text, a fair share of the words are very common
# words ("the", "of", "and", ...). Text damaged by OCR (a regional-language page read as English, a
# stylised page) has almost none. But slides written in bullet fragments are short of those words
# too, so a text with few of them is only called unreadable if it also has few long words (damaged
# text is mostly short fragments). Skipping a PDF loses its content, so the check is lenient: when
# in doubt the text is POOR, which is still processed. Thresholds are set from a look at the
# extracted PDFs; see the constants below.

# How a PDF's text was extracted: the value of resource_transcripts.pdf_extraction, and of the
# `extraction` attribute of <pdf_text> in the prompt.
EXTRACTION_OCR = "ocr"
EXTRACTION_LLM = "llm"
EXTRACTIONS = frozenset({EXTRACTION_OCR, EXTRACTION_LLM})

# Values of resource_transcripts.pdf_readability.
GOOD = "good"
POOR = "poor"  # readable in part: sent to the model, which is told to be careful
UNREADABLE = "unreadable"  # not sent to the model, and not counted in the course
# The readabilities whose resources are processed (SQL: pdf_readability IN (...)).
USABLE_READABILITIES = (GOOD, POOR)

# Fewer words than this: too little to describe, whatever they say.
MIN_WORDS = 30
# Share of the words that are very common words: below POOR_BELOW the text is poor. Below
# UNREADABLE_BELOW it is unreadable too, unless at least MIN_LONG_WORD_SHARE of its words have
# LONG_WORD_LETTERS letters or more (bullet-point slides). Ordinary English text has 0.20-0.30 very
# common words; damaged text has few of them and about a fifth of its words are long, against
# half or more for English slides. (Text with 30-45% long words is nearly always damaged or mostly
# images, with only fragments that read.)
UNREADABLE_BELOW = 0.08
POOR_BELOW = 0.15
LONG_WORD_LETTERS = 5
MIN_LONG_WORD_SHARE = 0.45

WORD = re.compile(r"[A-Za-z]{2,}|[ऀ-ॿ]{2,}")  # Latin and Devanagari words
COMMON_WORDS = frozenset(
    # English
    "the and of to in is for are with this that by on as be or an at from it not shall".split()
    # Hindi
    + "है हैं के की का को में से और पर यह कि ने एक था थी थे हो तो भी जो लिए या द्वारा".split()
)


def pdf_readability(text: str | None) -> str | None:
    """GOOD, POOR or UNREADABLE for the text of a PDF; None when there is no text."""
    if not text or not text.strip():
        return None
    words = WORD.findall(text)
    if len(words) < MIN_WORDS:
        return UNREADABLE
    share = sum(word.lower() in COMMON_WORDS for word in words) / len(words)
    if share < UNREADABLE_BELOW:
        long_word_share = sum(len(word) >= LONG_WORD_LETTERS for word in words) / len(words)
        return POOR if long_word_share >= MIN_LONG_WORD_SHARE else UNREADABLE
    return POOR if share < POOR_BELOW else GOOD


CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HAS_LETTER_OR_DIGIT = re.compile(r"[^\W_]")
# A line this long, repeated this often, is a running header or footer of the pages or slides
# (a logo name, "Follow us on"): only its first appearance is kept.
REPEATED_LINE_MIN_COUNT = 4
REPEATED_LINE_LENGTHS = range(8, 101)


def clean_pdf_text(text: str | None) -> str:
    """The text without control characters, extra spaces and blank lines, lines made only of
    symbols, and repeats of running headers and footers. Nothing else is changed."""
    text = CONTROL_CHARACTERS.sub(" ", (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n"))
    lines = [" ".join(line.split()) for line in text.split("\n")]
    counts = Counter(lines)

    kept: list[str] = []
    emitted: set[str] = set()
    for line in lines:
        if line and not HAS_LETTER_OR_DIGIT.search(line):
            continue  # only symbols (rules, bullets, scanner marks)
        if line and counts[line] >= REPEATED_LINE_MIN_COUNT and len(line) in REPEATED_LINE_LENGTHS:
            if line in emitted:
                continue
            emitted.add(line)
        if not line and (not kept or not kept[-1]):
            continue  # one blank line at most between paragraphs
        kept.append(line)
    return "\n".join(kept).strip()


##########################################################################################################
# 3. COMBINE: the transcript files joined into data/input/resource_transcripts.json
##########################################################################################################

# The video export also lists courses themselves, with this mimeType and resource_id == course_id.
COLLECTION_MIME_TYPE = "application/vnd.ekstep.content-collection"

# The resource list names mime types by their label; the video export uses the mime type itself.
# A row that already holds a mime type (e.g. "application/pdf") is kept as it is.
MIME_TYPE_OF_LABEL = {"Video MP4": "video/mp4", "PDF": "application/pdf"}

TRANSCRIPTS_INPUT_DIR = "data/input/"
VIDEO_TRANSCRIPTS_PATH = TRANSCRIPTS_INPUT_DIR + "transcripts/video_mp4_transcripts.json"
LANGUAGES_PATH = TRANSCRIPTS_INPUT_DIR + "transcripts/resource_language_from_audio_transcription.json"
AUDIO_TRANSCRIPTS_PATH = TRANSCRIPTS_INPUT_DIR + "transcripts/audio_vtt_transcripts_en.json"
COMBINED_TRANSCRIPTS_PATH = TRANSCRIPTS_INPUT_DIR + "resource_transcripts.json"
TRANSCRIPTS_TABLE_CSV_PATH = TRANSCRIPTS_INPUT_DIR + "resource_transcripts_table.csv"

# Resources (course, mime type and status of each) for the resources that the video export does
# not list (only a VTT transcript, or only PDF data). Optional: see combine_transcripts.
RESOURCE_LIST_PATH = "data/input/courses_run_1_vtt.csv"

# Text extracted from PDF resources (resource_id, resource_name, course_id, course_name, content,
# mimetype). Optional: see combine_transcripts. The file name is spelled as it is on disk.
PDF_PATH = "data/input/transcripts/pdf_data_ectracted.json"


def read_resource_list(path):
    """resource_id -> its row of the resource list CSV (columns content_id, content_name,
    resource_id, resource_name, mime_type, content_status), mime type labels turned into mime types."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = {}
        for row in csv.DictReader(f):
            row = {key: (value or "").strip() for key, value in row.items()}
            row["mime_type"] = MIME_TYPE_OF_LABEL.get(row.get("mime_type"), row.get("mime_type"))
            rows[row["resource_id"]] = row
        return rows


def combine_transcripts(video_path, language_path, audio_path, output_path, resource_list_path=None,
                        pdf_path=None):
    """Full outer join of the transcript files (and the optional PDF data file) on resource_id.

    A resource in the video export is kept when it is Live there (and is not a course row).
    A resource that is not in the video export and only has a VTT transcript is kept when it has an
    audio transcript and the resource list (`resource_list_path`) lists it as Live; its course,
    name, mime type and status then come from the audio file and the resource list.

    A resource that has PDF text is kept whether or not the resource list has it, and whatever the
    PDF file's own `status` says (that field is not used). Its course, name and mime type come from
    the resource list if it is listed, else from the PDF file; its status is the resource list's
    (None if it is not listed). Neither kind has a known duration (no file has it).

    A source that has nothing for a resource leaves that field None (NULL in the table): nothing is
    filled in. A video resource therefore has pdf_data None, and a PDF resource has both
    transcripts None.

    A PDF's text also gets: `pdf_extraction` (how the text was made: the PDF file's `extraction`,
    else "ocr"), `pdf_order_quality` (the PDF file's `order_quality`: whether the text is in reading
    order) and `pdf_readability` ("good", "poor" or "unreadable", see pdf_readability above). An
    unreadable PDF is kept in the table but is not processed: neither extracted nor rolled up.
    """

    def read(path):
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if text.startswith("["):
            return json.loads(text)
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def blank(v):
        return v is None or (isinstance(v, (str, list, dict)) and len(v) == 0) or (isinstance(v, str) and not v.strip())

    video = {r["identifier"]: r for r in read(video_path)}
    language = {r["resource_id"]: r for r in read(language_path)}  # last one wins on duplicates
    audio = {r["resource_id"]: r for r in read(audio_path)}
    listed = read_resource_list(resource_list_path) if resource_list_path else {}
    # Neither the PDF file's own status nor the resource list decides whether a PDF resource is kept.
    pdf = {r["resource_id"]: r for r in read(pdf_path)} if pdf_path else {}  # last one wins on duplicates

    def pick(*values):
        return next((v for v in values if not blank(v)), None)

    def pick_course(v, a, r, p):
        """(course_id, course_name), both from the same file. A resource can be in several
        courses (e.g. a course and a program that reuses its videos) and each file keeps only
        one of them, not always the same one, so taking the id from one file and the name from
        another can pair a course's name with another course's id. The files that have a name
        come first; the video export has none."""
        for course_id, course_name in [
            (a.get("course_id"), a.get("course_name")),
            (r.get("content_id"), r.get("content_name")),
            (p.get("course_id"), p.get("course_name")),
            (v.get("course_id"), None),
        ]:
            if not blank(course_id):
                return course_id, None if blank(course_name) else course_name
        return None, None

    result = []
    vtt_only = 0
    pdf_only = 0
    for rid in dict.fromkeys([*video, *language, *audio, *pdf]):
        v, l, a, r = video.get(rid, {}), language.get(rid, {}), audio.get(rid, {}), listed.get(rid, {})
        p = pdf.get(rid, {})
        if v:
            if v.get("status") != "Live":  # keep only Live resources
                continue
            if v.get("mimeType") == COLLECTION_MIME_TYPE:  # a course row, not a resource
                continue
        else:
            if not blank(p.get("content")):
                pdf_only += 1  # PDF text: kept without the resource list
            elif blank(a.get("transcriptions")) or r.get("content_status") != "Live":
                continue  # nothing to keep, or a VTT-only resource the resource list does not call Live
            else:
                vtt_only += 1
        course_id, course_name = pick_course(v, a, r, p)
        pdf_text = pick(p.get("content"))
        result.append({
            "resource_id": rid,
            "name": pick(v.get("name"), a.get("resource_name"), r.get("resource_name"), p.get("resource_name")),
            "course_id": course_id,
            "course_name": course_name,
            "status": pick(v.get("status"), r.get("content_status")),
            "mimeType": pick(v.get("mimeType"), r.get("mime_type"), p.get("mimetype")),
            "duration_in_sec": pick(v.get("duration_in_sec")),
            "latest_created_timestamp": pick(v.get("latest_created_timestamp")),
            "chunk_count": pick(v.get("chunk_count")),
            "video_transcript": pick(v.get("full_transcript")),
            "source_language": pick(l.get("source_language")),
            "audio_transcript": pick(a.get("transcriptions")),
            "pdf_data": pdf_text,
            "pdf_extraction": (pick(p.get("extraction")) or EXTRACTION_OCR) if pdf_text else None,
            "pdf_order_quality": pick(p.get("order_quality")) if pdf_text else None,
            "pdf_readability": pdf_readability(pdf_text),
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print_combine_summary(result, vtt_only, pdf_only)
    return len(result)


def print_combine_summary(result, vtt_only, pdf_only):
    """What each source gave. A missing source is left None, so these counts show what rows lack."""
    def count(*fields):
        return sum(1 for r in result if any(r[f] for f in fields))

    print(
        f"Kept {len(result)} resources: {count('video_transcript')} with a video transcript, "
        f"{count('audio_transcript')} with an audio transcript, {count('pdf_data')} with PDF data; "
        f"{len(result) - count('video_transcript', 'audio_transcript', 'pdf_data')} with none of the three."
    )
    print(f"Kept {vtt_only} resources that only have a VTT transcript and {pdf_only} that only have PDF data.")
    readability = {value: sum(1 for r in result if r["pdf_readability"] == value) for value in (GOOD, POOR, UNREADABLE)}
    print(
        f"PDF text: {readability[GOOD]} good, {readability[POOR]} poor (processed with care), "
        f"{readability[UNREADABLE]} unreadable (not processed)."
    )


def combine_default_files():
    """combine_transcripts on the usual files under data/input/ (the optional ones when present)."""
    return combine_transcripts(
        VIDEO_TRANSCRIPTS_PATH,
        LANGUAGES_PATH,
        AUDIO_TRANSCRIPTS_PATH,
        COMBINED_TRANSCRIPTS_PATH,
        RESOURCE_LIST_PATH if os.path.exists(RESOURCE_LIST_PATH) else None,
        PDF_PATH if os.path.exists(PDF_PATH) else None,
    )


##########################################################################################################
# 4. LOAD: the combined JSON into public.resource_transcripts
##########################################################################################################

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS public.resource_transcripts (
    resource_id              TEXT PRIMARY KEY,
    name                     TEXT,
    course_id                TEXT,
    course_name              TEXT,
    status                   TEXT,
    mime_type                TEXT,
    duration_in_sec          INTEGER,
    latest_created_timestamp TIMESTAMPTZ,
    chunk_count              INTEGER,
    video_transcript         TEXT,
    source_languages         TEXT[],
    source_language          TEXT,
    audio_transcript         TEXT,
    pdf_data                 TEXT,
    pdf_extraction           TEXT,
    pdf_order_quality        TEXT,
    pdf_readability          TEXT
)
"""
# Transcripts (and PDF text) only. The resource metadata is stored in its own table,
# public.resource_metadata_<version>, created and filled by src/resource_metadata/extraction.py.

# A table created before these columns existed gets them here; they are NULL for its existing rows.
# pdf_extraction: how the PDF text was made ("ocr", "llm"); pdf_order_quality: whether it is in
# reading order; pdf_readability: "good", "poor" or "unreadable" (pdf_readability above). The
# resource extraction and the course roll-up only use a PDF whose readability is good or poor.
ADD_COLUMNS_SQL = (
    "ALTER TABLE public.resource_transcripts "
    "ADD COLUMN IF NOT EXISTS pdf_data TEXT, "
    "ADD COLUMN IF NOT EXISTS pdf_extraction TEXT, "
    "ADD COLUMN IF NOT EXISTS pdf_order_quality TEXT, "
    "ADD COLUMN IF NOT EXISTS pdf_readability TEXT"
)

# Every column except the key, in the order of to_row()'s tuple after resource_id.
COLUMNS = [
    "name", "course_id", "course_name", "status", "mime_type",
    "duration_in_sec", "latest_created_timestamp", "chunk_count",
    "video_transcript", "source_languages", "source_language", "audio_transcript", "pdf_data",
    "pdf_extraction", "pdf_order_quality", "pdf_readability",
]

# Insert, or overwrite every column of a resource that is already there. A column the new data
# leaves empty becomes NULL again (the JSON is the complete picture), but rows that are not in
# the JSON are left alone.
INSERT_SQL = (
    "INSERT INTO public.resource_transcripts (resource_id, " + ", ".join(COLUMNS) + ") VALUES %s "
    "ON CONFLICT (resource_id) DO UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS)
)


def create_database(dsn):
    """Create the target database if it doesn't exist yet."""
    params = parse_dsn(dsn)
    dbname = params.get("dbname")
    if not dbname:
        return
    admin = psycopg2.connect(make_dsn(dsn, dbname="postgres"))
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
            if not cur.fetchone():
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
                print(f"Created database {dbname}.")
    finally:
        admin.close()


def to_int(v):
    return int(v) if v not in (None, "") else None


def to_row(r):
    """One combined record as a tuple: resource_id, then COLUMNS in order. A field the record
    lacks or has empty is NULL."""
    langs = r["source_language"]
    ts = r["latest_created_timestamp"]
    return (
        r["resource_id"], r["name"], r["course_id"], r["course_name"],
        r["status"], r["mimeType"], to_int(r["duration_in_sec"]),
        None if not ts or ts.startswith("0001-01-01") else ts,
        to_int(r["chunk_count"]), r["video_transcript"],
        langs, langs[0] if langs else None, r["audio_transcript"],
        r.get("pdf_data"),  # absent from a file written before pdf_data existed
        r.get("pdf_extraction"),
        r.get("pdf_order_quality"),
        r.get("pdf_readability") or pdf_readability(r.get("pdf_data")),  # worked out here for an older file
    )


def load_transcripts_to_postgres(json_path, batch_size=500):
    """Create public.resource_transcripts if needed (and add any column it lacks), then insert the
    records of the JSON file, overwriting the rows of resources that are already there. Rows of
    resources that are not in the file are kept."""
    load_dotenv()
    dsn = os.environ["DB_DSN"]
    create_database(dsn)
    conn = psycopg2.connect(dsn)
    try:
        with conn, conn.cursor() as cur:
            cur.execute(CREATE_SQL)
            cur.execute(ADD_COLUMNS_SQL)

            with open(json_path, encoding="utf-8") as f:
                records = json.load(f)

            for i in range(0, len(records), batch_size):
                execute_values(cur, INSERT_SQL, [to_row(r) for r in records[i:i + batch_size]])
            print(f"Upserted {len(records)} rows into public.resource_transcripts.")
            return len(records)
    finally:
        conn.close()


##########################################################################################################
# 5. TABLE: the combined JSON as a flat CSV, one row per resource
##########################################################################################################

# (CSV column, key in the combined JSON)
TABLE_CSV_COLUMNS = [
    ("course_id", "course_id"),
    ("course_name", "course_name"),
    ("resource_id", "resource_id"),
    ("resource_name", "name"),
    ("mime_type", "mimeType"),
    ("audio_transcript", "audio_transcript"),
    ("video_transcript", "video_transcript"),
    ("pdf_data", "pdf_data"),
    ("pdf_extraction", "pdf_extraction"),
    ("pdf_order_quality", "pdf_order_quality"),
    ("pdf_readability", "pdf_readability"),
]


def build_transcripts_table(json_path, csv_path):
    """Write the selected columns of every record in json_path to csv_path. Returns the row count."""
    with open(json_path, encoding="utf-8") as f:
        records = json.load(f)

    # Group a course's resources together.
    records.sort(key=lambda r: (r.get("course_id") or "", r.get("resource_id") or ""))

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    # utf-8-sig so Excel shows Hindi and other non-Latin text correctly.
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([col for col, _ in TABLE_CSV_COLUMNS])
        for r in records:
            writer.writerow(["" if r.get(key) is None else r[key] for _, key in TABLE_CSV_COLUMNS])
    return len(records)


##########################################################################################################
# 6. COURSES: catalogue metadata of a list of courses, each from the API its id points to
##########################################################################################################
#
#     do_...   an iGOT course: the Extended Content Read API, one course at a time, cached in
#              data/input/course_api/ (fetch_course_tree in src/course_metadata/course_structure.py)
#     ext_...  a content-partner (marketplace) course: the CIOS search API
#              POST {KARMAYOGI_BASE_URL}/api/cios/v1/search/content
#
# The iGOT courses are read first, then the partner courses. Both are mapped onto the same fields
# (the shape of data/input/transcripts/external_courses.json), so the output is one file for
# src.external_course_metadata.extraction. Fields the model generates later (prerequisites,
# bloom_taxonomy, sto_level, target roles, ...) are left out.
#
# The CIOS search cannot look up one id, so when there are partner ids every course of an active
# partner is fetched (about a dozen pages) and the wanted ones are kept. `partner-courses` writes
# all of them (and their ids) instead.
#
# The ids come from a text file (--ids), or (--csv) from data/output/not_processed_resources.csv:
# the resources that got no metadata, with the course of each and whether that course was still
# rolled up (`course_rolled_up`). A course marked "no" has no course metadata at all, so it goes
# through the catalogue-only pipeline instead. No script in this repo writes that CSV.
#
# This section replaces src/utils/previous_code/fetch_external_course_metadata.py and
# src/utils/previous_code/fetch_unprocessed_course_metadata.py.

INTERNAL_PREFIX = "do_"
EXTERNAL_PREFIX = "ext_"
DEFAULT_COURSES_OUT = INPUT_DIR / "transcripts" / "courses.json"
DEFAULT_NOT_PROCESSED_CSV = OUTPUT_DIR / "not_processed_resources.csv"
DEFAULT_PARTNER_COURSES_OUT = INPUT_DIR / "transcripts" / "external_courses.json"
DEFAULT_PARTNER_IDS_OUT = INPUT_DIR / "external_course_ids.txt"

PARTNER_SEARCH_PATH = "/api/cios/v1/search/content"
PARTNER_PAGE_SIZE = 100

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

Course = dict[str, Any]
# (the metadata of the courses found, the ids that were not)
CourseFetchResult = tuple[list[Course], list[str]]


class PartnerCourseApiError(Exception):
    """The CIOS search API answered with something unusable."""


# --- Catalogue text: HTML to plain text, competencies ---------------------------------------------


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


def learning_outcomes(objectives: Any) -> list[str]:
    """`objectives` as a list of plain-text lines: one per paragraph or list item."""
    if isinstance(objectives, list):
        return _unique([line for objective in objectives for line in html_lines(objective)])
    return _unique(html_lines(objectives))


def competencies(item: Course) -> dict[str, Any]:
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


def write_text_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` in one step (via a temporary file), creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2))


# --- iGOT courses (do_...): the Extended Content Read API -----------------------------------------


def igot_course_language(content: Course) -> str:
    """The course's language: the first of the API's list (or its string), else English."""
    language = content.get("language")
    if isinstance(language, list):
        language = next((value for value in language if _text(value)), None)
    return _text(language) or DEFAULT_LANGUAGE


def igot_presenters(content: Course) -> list[str]:
    """The providing institute: `source`, then `organisation` (a list or a string), no repeats."""
    organisations = content.get("organisation") or []
    if isinstance(organisations, str):
        organisations = [organisations]
    return _unique([_text(content.get("source")), *(_text(name) for name in organisations)])


def igot_course_metadata(course_id: str, content: Course) -> Course:
    """The catalogue fields of one iGOT course (`result.content` of the read API).

    `course_id` is the id asked for, which keeps the `_rc` of a moderated course (the content's
    own `identifier` may not). The API has no topic, and its learning objectives are `instructions`.
    """
    description = _text(content.get("description"))
    keywords = content.get("keywords") or []
    if isinstance(keywords, str):
        keywords = keywords.split(",")
    return {
        "course_id": course_id,
        "name": _text(content.get("name")),
        "topic": None,
        "language": igot_course_language(content),
        "presenters": igot_presenters(content),
        "description": description,
        "learning_outcomes": learning_outcomes(content.get("instructions")),
        "course_coverage": description,
        "keywords": _unique([_text(keyword) for keyword in keywords]),
        "learning_level": _text(content.get("difficultyLevel")) or None,
        "learning_mode": DEFAULT_LEARNING_MODE,
        **competencies(content),
    }


def fetch_igot_courses(course_ids: list[str], fetch=fetch_course_tree) -> CourseFetchResult:
    """(the metadata of every iGOT course that could be read, the ids that could not)."""
    courses: list[Course] = []
    failed: list[str] = []
    for number, course_id in enumerate(course_ids, start=1):
        try:
            courses.append(igot_course_metadata(course_id, fetch(course_id)))
        except CourseStructureError as error:
            logger.warning("Could not read %s: %s", course_id, error)
            failed.append(course_id)
        if number % 100 == 0:
            logger.info("Read %d of %d courses", number, len(course_ids))
    return courses, failed


# --- Partner courses (ext_...): the CIOS search API -----------------------------------------------


def partner_search_body(page_number: int, page_size: int) -> dict[str, Any]:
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


def request_partner_page(settings: ApiSettings, body: dict[str, Any]) -> dict[str, Any]:
    """The JSON response of one CIOS search request (api_request retries what can go away)."""
    raw = api_request(
        "POST", settings.base_url + PARTNER_SEARCH_PATH, timeout=settings.timeout_seconds,
        headers={"accept": "application/json", "authorization": settings.authorization}, body=body,
    )
    page = body["pageNumber"]
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PartnerCourseApiError(f"search API page {page} is not JSON") from error
    if not isinstance(result, dict) or not isinstance(result.get("data"), list):
        raise PartnerCourseApiError(f"search API response for page {page} has no data list")
    return result


def fetch_all_partner_courses(settings: ApiSettings, page_size: int = PARTNER_PAGE_SIZE,
                              request=request_partner_page) -> list[Course]:
    """Every course the CIOS search returns, page by page, without duplicates (first one kept)."""
    courses: dict[str, Course] = {}
    page_number = 0
    while True:
        response = request(settings, partner_search_body(page_number, page_size))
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


def partner_presenters(item: Course) -> list[str]:
    """The content partner's name and the course providers' names, e.g. ["Coursera", "University of X"]."""
    partner = item.get("contentPartner") or {}
    names = [_text(partner.get("contentPartnerName"))]
    providers = item.get("courseProvider") or []
    if isinstance(providers, (str, dict)):
        providers = [providers]
    for provider in providers:
        names.append(_text(provider.get("name") if isinstance(provider, dict) else provider))
    return _unique(names)


def partner_course_metadata(item: Course) -> Course:
    """The catalogue fields of one partner course (one CIOS search result)."""
    description = _text(item.get("description"))
    return {
        "course_id": item.get("contentId"),
        "name": _text(item.get("name")),
        "topic": _text(item.get("topic")) or None,  # as the API gives it; some list several, comma-separated
        "language": DEFAULT_LANGUAGE,
        "presenters": partner_presenters(item),
        "description": description,
        "learning_outcomes": learning_outcomes(item.get("objectives")),
        "course_coverage": description,
        "keywords": _unique([_text(tag) for tag in item.get("searchTags") or []]),
        "learning_level": _text(item.get("difficultyLevel")) or None,
        "learning_mode": DEFAULT_LEARNING_MODE,
        **competencies(item),
    }


def active_partner_courses(settings: ApiSettings, page_size: int = PARTNER_PAGE_SIZE,
                           request=request_partner_page) -> list[Course]:
    """The metadata of every partner course whose own `isActive` is not false."""
    items = fetch_all_partner_courses(settings, page_size, request)
    active = [item for item in items if item.get("isActive") is not False]
    if len(active) < len(items):
        logger.info("Skipped %d partner courses that are not active", len(items) - len(active))
    return [partner_course_metadata(item) for item in active]


def fetch_partner_courses_by_ids(course_ids: list[str], settings: ApiSettings,
                                 page_size: int = PARTNER_PAGE_SIZE,
                                 request=request_partner_page) -> CourseFetchResult:
    """The active partner courses of `course_ids`, in input order, and the ids that are missing
    from the CIOS search or inactive."""
    found = {course["course_id"]: course for course in active_partner_courses(settings, page_size, request)}
    courses = [found[course_id] for course_id in course_ids if course_id in found]
    missing = [course_id for course_id in course_ids if course_id not in found]
    return courses, missing


# --- Both kinds: route by id ----------------------------------------------------------------------


def split_by_source(course_ids: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(iGOT course ids, partner course ids, ids of neither kind), each in input order, without
    repeats. Quotes around an id are removed (some id files have "do_..."). A bare iGOT id (digits,
    without its do_) gets its do_; anything else without either prefix, such as a `course_id`
    header line, is of neither kind."""
    igot: list[str] = []
    partner: list[str] = []
    unknown: list[str] = []
    for raw in course_ids:
        course_id = raw.strip().strip("\"'")
        if course_id.startswith(EXTERNAL_PREFIX):
            partner.append(course_id)
        elif course_id.startswith(INTERNAL_PREFIX):
            igot.append(course_id)
        elif course_id[:1].isdigit():
            igot.append(INTERNAL_PREFIX + course_id)
        else:
            unknown.append(raw)
    return list(dict.fromkeys(igot)), list(dict.fromkeys(partner)), list(dict.fromkeys(unknown))


def unprocessed_course_ids(csv_path: Path, include_rolled_up: bool = False) -> list[str]:
    """The distinct course ids of the not-processed resources CSV whose course was not rolled up,
    in file order. With include_rolled_up, also the courses that were rolled up without some of
    their resources."""
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        ids = (
            row["course_id"].strip()
            for row in csv.DictReader(file)
            if include_rolled_up or row["course_rolled_up"].strip().lower() == "no"
        )
        return list(dict.fromkeys(course_id for course_id in ids if course_id))


def fetch_course_metadata(
    course_ids: list[str],
    fetch_igot: Callable[[list[str]], CourseFetchResult] | None = None,
    fetch_partner: Callable[[list[str]], CourseFetchResult] | None = None,
) -> CourseFetchResult:
    """The metadata of every course of `course_ids` (iGOT courses first, then partner courses) and
    the ids that could not be fetched, ids of neither kind included. The API settings are only
    loaded when there are partner ids."""
    fetch_igot = fetch_igot or fetch_igot_courses  # looked up here, so a test can replace it
    igot_ids, partner_ids, unknown_ids = split_by_source(course_ids)
    logger.info("%d iGOT courses, %d partner courses, %d ids of neither kind",
                len(igot_ids), len(partner_ids), len(unknown_ids))
    for course_id in unknown_ids:
        logger.warning("Skipped %s: not a %s... or %s... id", course_id, INTERNAL_PREFIX, EXTERNAL_PREFIX)

    courses: list[Course] = []
    failed: list[str] = list(unknown_ids)
    if igot_ids:
        found, not_read = fetch_igot(igot_ids)
        courses += found
        failed += not_read
        logger.info("Read %d of %d iGOT courses", len(found), len(igot_ids))
    if partner_ids:
        if fetch_partner is None:
            settings = load_api_settings()
            fetch_partner = lambda ids: fetch_partner_courses_by_ids(ids, settings)  # noqa: E731
        found, missing = fetch_partner(partner_ids)
        courses += found
        failed += missing
        logger.info("Found %d of %d partner courses", len(found), len(partner_ids))
    return courses, failed


def write_course_metadata(course_ids: list[str], out: Path) -> int:
    """fetch_course_metadata for `course_ids`, written to `out`. Returns 1 when some course could
    not be fetched, else 0."""
    courses, failed = fetch_course_metadata(course_ids)
    write_json_atomic(out, courses)
    logger.info("Wrote %d courses to %s", len(courses), out)
    if failed:
        logger.warning("%d courses could not be fetched: %s", len(failed), ", ".join(failed))
        return 1
    return 0


def write_partner_courses(out: Path, ids_out: Path, page_size: int = PARTNER_PAGE_SIZE,
                          request=request_partner_page) -> int:
    """Every active partner course to `out`, and their ids, one per line, to `ids_out`. Returns
    the number of courses."""
    courses = active_partner_courses(load_api_settings(), page_size, request)
    write_json_atomic(out, courses)
    logger.info("Wrote %d courses to %s", len(courses), out)
    write_text_atomic(ids_out, "".join(f"{course['course_id']}\n" for course in courses))
    logger.info("Wrote %d course ids to %s", len(courses), ids_out)
    return len(courses)


##########################################################################################################
# Command line
##########################################################################################################


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.utils.preparing_the_transcription_data",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    steps = parser.add_subparsers(dest="step", required=True)

    fetch = steps.add_parser("fetch", help="fetch the English video transcripts of courses from the API")
    fetch.add_argument("--ids", required=True, type=Path, help="text file, one course id per line")
    fetch.add_argument("--out", required=True, type=Path, help="output folder (created)")
    fetch.add_argument("--refresh", action="store_true", help="fetch the courses already done again")
    fetch.add_argument("--course-concurrency", type=int, default=DEFAULT_COURSE_CONCURRENCY,
                       help=f"courses fetched at a time (default {DEFAULT_COURSE_CONCURRENCY})")

    to_json = steps.add_parser("to-json", help="turn a fetched folder into one JSON list, one record per video")
    to_json.add_argument("--src", required=True, type=Path, help="the folder `fetch` wrote")
    to_json.add_argument("--out", required=True, type=Path, help="JSON file to write")
    to_json.add_argument("--include-empty", action="store_true",
                         help='also write the videos with no transcript, with transcriptions ""')

    steps.add_parser("combine", help=f"join the transcript files under data/input/ into {COMBINED_TRANSCRIPTS_PATH}")

    load = steps.add_parser("load", help="load the combined JSON into public.resource_transcripts")
    load.add_argument("json_path", nargs="?", default=COMBINED_TRANSCRIPTS_PATH,
                      help=f"default {COMBINED_TRANSCRIPTS_PATH}")

    table = steps.add_parser("table", help="export the combined JSON as a flat CSV")
    table.add_argument("json_path", nargs="?", default=COMBINED_TRANSCRIPTS_PATH,
                       help=f"default {COMBINED_TRANSCRIPTS_PATH}")
    table.add_argument("csv_path", nargs="?", default=TRANSCRIPTS_TABLE_CSV_PATH,
                       help=f"default {TRANSCRIPTS_TABLE_CSV_PATH}")

    courses = steps.add_parser("courses", help="fetch the catalogue metadata of courses (do_... and ext_...)")
    source = courses.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=Path, help="text file, one course id (do_... or ext_...) per line")
    source.add_argument("--csv", type=Path, nargs="?", const=DEFAULT_NOT_PROCESSED_CSV,
                        help="the not-processed resources CSV: its courses that were not rolled up "
                             f"(--csv alone: {DEFAULT_NOT_PROCESSED_CSV})")
    courses.add_argument("--include-rolled-up", action="store_true",
                         help="with --csv, also the courses rolled up without some of their resources")
    courses.add_argument("--out", type=Path, default=DEFAULT_COURSES_OUT,
                         help=f"JSON file to write (default {DEFAULT_COURSES_OUT})")

    partners = steps.add_parser("partner-courses", help="fetch every active content-partner (ext_...) course")
    partners.add_argument("--out", type=Path, default=DEFAULT_PARTNER_COURSES_OUT,
                          help=f"JSON file to write (default {DEFAULT_PARTNER_COURSES_OUT})")
    partners.add_argument("--ids-out", type=Path, default=DEFAULT_PARTNER_IDS_OUT,
                          help=f"course ids, one per line (default {DEFAULT_PARTNER_IDS_OUT})")
    partners.add_argument("--page-size", type=int, default=PARTNER_PAGE_SIZE,
                          help=f"courses per API request (default {PARTNER_PAGE_SIZE})")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.step == "fetch":
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        fetch_transcripts(read_course_ids(args.ids), args.out, args.refresh, args.course_concurrency)
    elif args.step == "to-json":
        transcripts_to_json(args.src, args.out, args.include_empty)
    elif args.step == "combine":
        print(f"Wrote {combine_default_files()} records")
    elif args.step == "load":
        load_transcripts_to_postgres(args.json_path)
    elif args.step == "table":
        print(f"Wrote {build_transcripts_table(args.json_path, args.csv_path)} rows to {args.csv_path}")
    elif args.step == "courses":
        if args.include_rolled_up and args.csv is None:
            parser.error("--include-rolled-up applies to --csv only")
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        source = args.ids or args.csv
        course_ids = read_course_ids(args.ids) if args.ids else unprocessed_course_ids(args.csv, args.include_rolled_up)
        logger.info("%d courses to fetch from %s", len(course_ids), source)
        return write_course_metadata(course_ids, args.out)
    elif args.step == "partner-courses":
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        write_partner_courses(args.out, args.ids_out, args.page_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
