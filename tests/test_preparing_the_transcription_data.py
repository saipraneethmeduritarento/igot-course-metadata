"""Tests of src/utils/preparing_the_transcription_data.py, one section per step: fetch, to-json,
the PDF text helpers, combine, load, the command line, and courses (partner and iGOT). No network or database: api_request is
faked, and load is tested through its SQL and to_row()."""

import csv
import io
import json
import urllib.error

import pytest

from src.course_metadata.course_structure import CourseStructureError
from src.utils import preparing_the_transcription_data as prep
from src.utils.preparing_the_transcription_data import (
    ADD_COLUMNS_SQL,
    COLLECTION_MIME_TYPE,
    COLUMNS,
    CREATE_SQL,
    GOOD,
    INSERT_SQL,
    POOR,
    UNREADABLE,
    clean_pdf_text,
    combine_transcripts,
    pdf_readability,
    to_row,
)

API = prep.TranscriptApi(
    search_url="https://portal.example/api/content/v1/search",
    stats_url="https://learning-ai.example/api/kb-pipeline/v3/transcoder/stats",
    headers={"authorization": "Bearer t"},
    timeout_seconds=5,
)

VTT = """WEBVTT

1
00:00:05.000 --> 00:00:07.000
Welcome to the course.

2
00:00:07.000 --> 00:00:09.500
Welcome to the course.

3
00:01:00.000 --> 00:01:05.000
[music] Let us begin.
"""

COURSE = {"identifier": "do_c", "name": "Course C", "primaryCategory": "Course", "leafNodes": ["do_v", "do_p"]}
LEAVES = {
    "do_v": {"identifier": "do_v", "name": "Video V", "mimeType": "video/mp4", "duration": 65},
    "do_p": {"identifier": "do_p", "name": "PDF P", "mimeType": "application/pdf"},
}
VTT_URL = "https://cdn.example/do_v/en/subtitles.vtt"


class FakeApi:
    """api_request for one course of a video with an English VTT and a PDF."""

    def __init__(self, fail_search_of=()):
        self.fail_search_of = set(fail_search_of)
        self.calls = []

    def __call__(self, method, url, *, timeout, headers=None, params=None, body=None):
        self.calls.append((method, url, headers))
        if url == API.search_url:
            identifier = body["request"]["filters"]["identifier"]
            if identifier in self.fail_search_of:
                raise urllib.error.URLError("down")
            content = [COURSE] if identifier == "do_c" else [LEAVES[identifier]] if identifier in LEAVES else []
            return json.dumps({"result": {"content": content}}).encode()
        if url == API.stats_url:
            stats = {"data": {"default_lang": "hi", "files": [VTT_URL, "https://cdn.example/do_v/ta/x.vtt"]}}
            return json.dumps(stats).encode()
        if url == VTT_URL:
            return VTT.encode()
        raise AssertionError(url)


@pytest.fixture
def fake_api(monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(prep, "api_request", api)
    return api


# --- fetch: VTT helpers -----------------------------------------------------------------------


def test_clean_vtt_text_keeps_only_the_spoken_lines_once():
    assert prep.clean_vtt_text(VTT) == "Welcome to the course.\n[music] Let us begin."


def test_a_vtt_is_real_only_with_a_cue_and_no_placeholder():
    assert prep.vtt_is_real(VTT)
    assert not prep.vtt_is_real("")
    assert not prep.vtt_is_real("WEBVTT\n\nno cues here")
    assert not prep.vtt_is_real("// No English subtitles found 00:00:01.000 --> 00:00:02.000")


def test_vtt_span_runs_from_the_first_cue_start_to_the_last_cue_end():
    assert prep.vtt_span_seconds(VTT) == 60.0
    assert prep.vtt_span_seconds("WEBVTT") == 0.0


def test_vtt_to_one_line():
    assert prep.vtt_to_one_line(VTT) == "Welcome to the course. [music] Let us begin."


def test_dir_name_adds_the_do_prefix_only_when_missing():
    assert prep.dir_name("do_1") == "do_1"
    assert prep.dir_name("123") == "do_123"


def test_read_course_ids_skips_blanks_comments_and_repeats(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("do_a\n\n# a note\n do_b \ndo_a\n", encoding="utf-8")
    assert prep.read_course_ids(ids) == ["do_a", "do_b"]


# --- API calls -----------------------------------------------------------------------------------


def test_transcription_info_keeps_the_english_urls_and_the_spoken_language(fake_api):
    assert prep.transcription_info(API, "do_v") == ([VTT_URL], "hi")


def test_transcription_info_is_empty_when_the_transcoder_fails(monkeypatch):
    def failing(*args, **kwargs):
        raise urllib.error.URLError("504")

    monkeypatch.setattr(prep, "api_request", failing)
    assert prep.transcription_info(API, "do_v") == ([], None)


def test_api_request_retries_a_transient_status_then_returns_the_body(monkeypatch):
    responses = [urllib.error.HTTPError("u", 503, "busy", {}, None), io.BytesIO(b"ok")]

    def urlopen(request, timeout):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(prep.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(prep.time, "sleep", lambda seconds: None)
    assert prep.api_request("GET", "https://x.example", timeout=1) == b"ok"


def test_api_request_does_not_retry_a_client_error(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError("u", 404, "missing", {}, None)

    monkeypatch.setattr(prep.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        prep.api_request("GET", "https://x.example", timeout=1)
    assert len(calls) == 1


def test_subtitles_are_downloaded_without_the_auth_header(fake_api, tmp_path):
    prep.fetch_course(API, "do_c", tmp_path, refresh=False)
    vtt_calls = [headers for method, url, headers in fake_api.calls if url == VTT_URL]
    assert vtt_calls == [None]


# --- fetch ---------------------------------------------------------------------------------------


def test_fetch_course_writes_the_course_folder_and_its_summary_row(fake_api, tmp_path):
    row = prep.fetch_course(API, "do_c", tmp_path, refresh=False)

    assert row["status"] == "transcript"
    assert (row["leaves"], row["video_leaves"], row["videos_with_transcript"]) == (2, 1, 1)
    assert row["source_languages"] == "hi"
    assert row["transcript_seconds"] == 60.0
    course_dir = tmp_path / "do_c"
    assert json.loads((course_dir / "metadata.json").read_text())["leafNodes"] == ["do_v", "do_p"]
    assert (course_dir / "do_v" / "english_subtitles.vtt").read_text() == VTT
    assert json.loads((course_dir / "do_v" / "metadata.json").read_text())["source_language"] == "hi"
    assert not (course_dir / "do_p").exists()  # a PDF is looked up but nothing is written for it
    assert (course_dir / "transcript.txt").read_text() == (
        "## Module: Video V\nWelcome to the course.\n[music] Let us begin."
    )
    status = json.loads((course_dir / "_fetch_status.json").read_text())
    assert [leaf["status"] for leaf in status["leaves"]] == ["transcript", "not_video"]
    assert all("text" not in leaf for leaf in status["leaves"])


def test_a_course_already_fetched_is_skipped_unless_refreshed(fake_api, tmp_path):
    prep.fetch_course(API, "do_c", tmp_path, refresh=False)
    calls = len(fake_api.calls)
    prep.fetch_course(API, "do_c", tmp_path, refresh=False)
    assert len(fake_api.calls) == calls
    prep.fetch_course(API, "do_c", tmp_path, refresh=True)
    assert len(fake_api.calls) > calls


def test_a_course_with_a_failed_lookup_is_left_to_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, "api_request", FakeApi(fail_search_of={"do_v"}))
    row = prep.fetch_course(API, "do_c", tmp_path, refresh=False)
    assert row["error"] == "1 leaf lookups failed"
    assert not (tmp_path / "do_c" / "_fetch_status.json").exists()


def test_an_unknown_course_is_recorded_as_not_found(fake_api, tmp_path):
    assert prep.fetch_course(API, "do_missing", tmp_path, refresh=False)["status"] == "course_not_found"
    assert (tmp_path / "do_missing" / "_fetch_status.json").is_file()


def test_fetch_transcripts_writes_summary_csv_in_the_order_of_the_ids(fake_api, tmp_path):
    rows = prep.fetch_transcripts(["do_missing", "do_c"], tmp_path, api=API)
    assert [row["course_id"] for row in rows] == ["do_missing", "do_c"]
    with (tmp_path / "summary.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert [(row["course_id"], row["status"]) for row in summary] == [
        ("do_missing", "course_not_found"),
        ("do_c", "transcript"),
    ]


# --- to-json -------------------------------------------------------------------------------------


def test_to_json_writes_one_record_per_video_with_a_transcript(fake_api, tmp_path):
    fetched = tmp_path / "fetched"
    prep.fetch_transcripts(["do_c"], fetched, api=API)
    out = tmp_path / "out.json"

    records = prep.transcripts_to_json(fetched, out)

    assert records == [{
        "resource_id": "do_v",
        "resource_name": "Video V",
        "course_id": "do_c",
        "course_name": "Course C",
        "transcriptions": "Welcome to the course. [music] Let us begin.",
    }]
    assert json.loads(out.read_text(encoding="utf-8")) == records


def test_to_json_leaves_out_videos_without_a_transcript_unless_asked(fake_api, tmp_path):
    prep.fetch_transcripts(["do_c"], tmp_path, api=API)
    (tmp_path / "do_c" / "do_v" / "english_subtitles.vtt").unlink()
    assert prep.fetched_transcript_records(tmp_path) == []
    assert [r["transcriptions"] for r in prep.fetched_transcript_records(tmp_path, include_empty=True)] == [""]


# ===============================================================================================
# PDF text: readability and cleaning
# ===============================================================================================


PROSE = (
    "The Postal Life Insurance scheme is one of the oldest schemes of the Department of Posts and it is "
    "sold at the post office counters for the benefit of the employees of the government. The premium is "
    "paid by the policyholder to the post office and the bonus is added to the sum assured at the end of "
    "the term of the policy."
)
HINDI_PROSE = "यह योजना भारत सरकार के डाक विभाग की है और इसके लिए कर्मचारियों को लाभ मिलता है। " * 4
# Letters that read as no language at all: what OCR makes of a page in a script it was not set up for.
GIBBERISH = "qzx wvb mnk plo rty uio hjk bnm cdf ghj " * 12
# Slides written in bullet fragments: hardly any very common words, but real long words.
SLIDES = "Growth Trajectory Submarine Cable Market Drivers Global Consortium Connectivity Islands Learning Objectives Define Optical Fiber Explain Historical Development " * 3
# Long fragments of random letters: not enough long words to be text, but not none either.
LONG_FRAGMENTS = "qzxwv mnkplo rtyui hjk bnm cdf ghj wr st " * 12
# One common word in ten: some readable text among damaged text.
MIXED = "the qzx wvb mnk plo rty uio hjk bnm cdf " * 12


# --- readability -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [None, "", "   \n "])
def test_no_text_has_no_readability(text):
    assert pdf_readability(text) is None


def test_ordinary_text_is_good():
    assert pdf_readability(PROSE) == GOOD


def test_hindi_text_is_good_too():
    assert pdf_readability(HINDI_PROSE) == GOOD


def test_text_of_random_letters_is_unreadable():
    assert pdf_readability(GIBBERISH) == UNREADABLE


def test_text_with_some_readable_words_is_poor():
    assert pdf_readability(MIXED) == POOR


def test_bullet_point_slides_are_poor_not_unreadable():
    # Few very common words, but the words are long and real: skipping them would lose the content.
    assert pdf_readability(SLIDES) == POOR


def test_random_fragments_are_unreadable_even_when_some_are_long():
    assert pdf_readability(LONG_FRAGMENTS) == UNREADABLE


def test_the_long_word_rule_only_rescues_text_that_is_short_of_common_words():
    # With a fair share of common words the text is good, whatever the length of its other words.
    assert pdf_readability("the of and " * 20 + SLIDES) == GOOD


def test_too_few_words_are_unreadable_whatever_they_say():
    assert pdf_readability("The scheme is for the staff of the department.") == UNREADABLE


def test_numbers_and_symbols_do_not_count_as_words():
    assert pdf_readability("1234 5678 9012 ... ### 42 " * 50) == UNREADABLE


# --- cleaning ----------------------------------------------------------------------------------


def test_control_characters_and_form_feeds_are_removed():
    assert clean_pdf_text("one\x00 two\x07\fthree") == "one two\nthree"


def test_extra_spaces_and_blank_lines_are_collapsed():
    assert clean_pdf_text("  a   b  \n\n\n\n  c\t\td \n") == "a b\n\nc d"


def test_lines_with_only_symbols_are_dropped_but_lines_with_any_letter_or_digit_stay():
    assert clean_pdf_text("heading\n= = = ~ |\n___\n= = = or\n** 7 **\n") == "heading\n= = = or\n** 7 **"


def test_a_running_footer_is_kept_once():
    footer = "CENTUM LEARNING - For Executives"
    page = f"Some content of the page\n{footer}\n"
    cleaned = clean_pdf_text(page * 6)
    assert cleaned.count(footer) == 1
    assert cleaned.count("Some content of the page") == 1  # also a line repeated six times
    assert clean_pdf_text(page * 3).count(footer) == 3  # three times is not a running footer


def test_short_repeated_lines_such_as_table_cells_are_kept():
    assert clean_pdf_text("Yes\nNo\n" * 6).count("Yes") == 6


def test_content_is_never_repaired():
    damaged = "Govemment of lndia, Ministry of Fi nance, Rs 5O00 and www.gem.gov.in/ab c"
    assert clean_pdf_text(damaged) == damaged


def test_a_very_long_text_is_not_cut():
    text = "word " * 300_000  # 1.5 million characters
    assert len(clean_pdf_text(text)) == len(text) - 1  # only the trailing space goes


def test_no_text_cleans_to_an_empty_string():
    assert clean_pdf_text(None) == ""
    assert clean_pdf_text(" \n\x00 ") == ""


# ===============================================================================================
# combine
# ===============================================================================================


RESOURCE_LIST = (
    "content_id,content_name,resource_id,resource_name,resource_type,mime_type,content_status\n"
    "c1,Course One,vtt1,VTT One,Learning Resource,Video MP4,Live\n"
    "c1,Course One,vtt_empty,VTT Empty,Learning Resource,Video MP4,Live\n"
    "c1,Course One,vtt_retired,VTT Retired,Learning Resource,Video MP4,Retired\n"
    "c1,Course One,pdf1,PDF One,Learning Resource,PDF,Live\n"
    "c1,Course One,pdf_mime,PDF Mime,Learning Resource,application/pdf,Live\n"
    "c1,Course One,pdf_empty,PDF Empty,Learning Resource,PDF,Live\n"
    "c1,Course One,pdf_retired,PDF Retired,Learning Resource,PDF,Retired\n"
    "c1,Course One,pdf_draft,PDF Draft,Learning Resource,PDF,Live\n"
    "c1,Course One,pdf_no_status,PDF No Status,Learning Resource,PDF,Live\n"
)


def write_inputs(tmp_path, resource_list=True):
    video = [
        {"identifier": "v1", "status": "Live", "mimeType": "video/mp4", "course_id": "c0",
         "name": "Video One", "duration_in_sec": "60", "full_transcript": "video text"},
        {"identifier": "v_draft", "status": "Draft", "mimeType": "video/mp4", "full_transcript": "x"},
        {"identifier": "c0", "status": "Live", "mimeType": COLLECTION_MIME_TYPE},
    ]
    language = [{"resource_id": "vtt1", "source_language": ["English"]}]
    audio = [
        {"resource_id": "vtt1", "resource_name": "VTT One", "course_id": "c1",
         "course_name": "Course One", "transcriptions": "audio text"},
        {"resource_id": "vtt_empty", "course_id": "c1", "transcriptions": ""},
        {"resource_id": "vtt_retired", "course_id": "c1", "transcriptions": "old"},
        {"resource_id": "vtt_unlisted", "course_id": "c2", "transcriptions": "text"},
    ]
    pdf = [
        {"resource_id": "pdf1", "resource_name": "PDF One", "course_id": "c1", "status": "Live",
         "content": "pdf text", "mimetype": "application/pdf"},
        {"resource_id": "pdf_mime", "course_id": "c1", "status": "Live", "content": "more pdf text",
         "mimetype": "application/pdf"},
        {"resource_id": "pdf_empty", "course_id": "c1", "status": "Live", "content": "  ",
         "mimetype": "application/pdf"},
        {"resource_id": "pdf_retired", "course_id": "c1", "status": "Live", "content": "old",
         "mimetype": "application/pdf"},
        # Not in the resource list at all.
        {"resource_id": "pdf_unlisted", "resource_name": "PDF Unlisted", "course_id": "c2", "status": "Review",
         "content": "text", "mimetype": "application/pdf"},
        # The resource list says Live for these; the PDF file's status is not Live / missing (ignored).
        {"resource_id": "pdf_draft", "course_id": "c1", "status": "Draft", "content": "draft text",
         "mimetype": "application/pdf"},
        {"resource_id": "pdf_no_status", "course_id": "c1", "content": "text", "mimetype": "application/pdf"},
    ]
    paths = {}
    for name, records in [("video", video), ("language", language), ("audio", audio), ("pdf", pdf)]:
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(records))
    paths["list"] = tmp_path / "resources.csv"
    paths["list"].write_text(RESOURCE_LIST)
    paths["out"] = tmp_path / "out.json"
    return paths


def combine(paths, with_list=True, with_pdf=True):
    combine_transcripts(
        paths["video"], paths["language"], paths["audio"], paths["out"],
        paths["list"] if with_list else None,
        paths["pdf"] if with_pdf else None,
    )
    return {r["resource_id"]: r for r in json.loads(paths["out"].read_text())}


def test_live_video_resources_are_kept_and_others_dropped(tmp_path):
    records = combine(write_inputs(tmp_path))
    assert "v1" in records
    assert "v_draft" not in records  # not Live
    assert "c0" not in records  # a course row


def test_vtt_only_resource_listed_as_live_is_kept_with_its_list_details(tmp_path):
    record = combine(write_inputs(tmp_path))["vtt1"]
    assert record["course_id"] == "c1"
    assert record["mimeType"] == "video/mp4"  # from the label "Video MP4"
    assert record["status"] == "Live"
    assert record["audio_transcript"] == "audio text"
    assert record["source_language"] == ["English"]
    assert record["video_transcript"] is None
    assert record["duration_in_sec"] is None


def test_vtt_only_resource_without_text_not_live_or_not_listed_is_dropped(tmp_path):
    records = combine(write_inputs(tmp_path))
    assert "vtt_empty" not in records
    assert "vtt_retired" not in records
    assert "vtt_unlisted" not in records


def test_without_a_resource_list_only_video_resources_are_kept(tmp_path):
    # (leaving the PDF file out: PDF resources do not depend on the resource list)
    assert set(combine(write_inputs(tmp_path), with_list=False, with_pdf=False)) == {"v1"}


def test_course_id_and_name_come_from_the_same_file(tmp_path):
    # The resource is in a course and in a program; the video export names the program, the
    # audio export the course. The id must not come from one and the name from the other.
    paths = write_inputs(tmp_path)
    video = json.loads(paths["video"].read_text())
    video.append({"identifier": "shared", "status": "Live", "mimeType": "video/mp4",
                  "course_id": "program", "full_transcript": "video text"})
    paths["video"].write_text(json.dumps(video))
    audio = json.loads(paths["audio"].read_text())
    audio.append({"resource_id": "shared", "course_id": "course", "course_name": "The Course",
                  "transcriptions": "audio text"})
    paths["audio"].write_text(json.dumps(audio))

    record = combine(paths)["shared"]
    assert (record["course_id"], record["course_name"]) == ("course", "The Course")


def test_video_only_resource_keeps_its_course_id_without_a_name(tmp_path):
    record = combine(write_inputs(tmp_path))["v1"]
    assert (record["course_id"], record["course_name"]) == ("c0", None)


# --- PDF data ----------------------------------------------------------------------------------


def test_pdf_only_resource_listed_as_live_is_kept_with_pdf_data_and_no_transcripts(tmp_path):
    record = combine(write_inputs(tmp_path))["pdf1"]
    assert record["pdf_data"] == "pdf text"
    assert record["mimeType"] == "application/pdf"  # from the label "PDF"
    assert record["name"] == "PDF One"
    assert record["status"] == "Live"
    assert (record["course_id"], record["course_name"]) == ("c1", "Course One")  # from the list
    assert record["video_transcript"] is None
    assert record["audio_transcript"] is None
    assert record["source_language"] is None
    assert record["duration_in_sec"] is None


def test_resource_list_may_name_the_pdf_type_by_its_mime_type(tmp_path):
    record = combine(write_inputs(tmp_path))["pdf_mime"]
    assert record["mimeType"] == "application/pdf"
    assert record["pdf_data"] == "more pdf text"


def test_pdf_resource_with_blank_text_is_dropped(tmp_path):
    assert "pdf_empty" not in combine(write_inputs(tmp_path))


def test_a_pdf_resource_is_kept_whether_or_not_the_resource_list_has_it(tmp_path):
    records = combine(write_inputs(tmp_path))
    # Not in the resource list: kept, with its course, name and mime type from the PDF file.
    unlisted = records["pdf_unlisted"]
    assert unlisted["pdf_data"] == "text"
    assert (unlisted["course_id"], unlisted["course_name"]) == ("c2", None)
    assert unlisted["mimeType"] == "application/pdf"
    assert unlisted["name"] == "PDF Unlisted"
    # The resource list says Retired: it is not consulted for a PDF.
    assert records["pdf_retired"]["pdf_data"] == "old"


def test_the_pdf_files_own_status_is_ignored(tmp_path):
    records = combine(write_inputs(tmp_path))
    # Draft / Review / no status in the PDF file: kept all the same.
    assert records["pdf_draft"]["pdf_data"] == "draft text"
    assert records["pdf_no_status"]["pdf_data"] == "text"
    assert records["pdf_unlisted"]["pdf_data"] == "text"  # status Review in the file
    # The status column is the resource list's, never the PDF file's: None when it is not listed.
    assert records["pdf_draft"]["status"] == "Live"
    assert records["pdf_unlisted"]["status"] is None


def test_without_a_resource_list_pdf_resources_are_still_kept(tmp_path):
    records = combine(write_inputs(tmp_path), with_list=False)
    assert {"pdf1", "pdf_mime", "pdf_retired", "pdf_unlisted", "pdf_draft", "pdf_no_status"} <= set(records)
    assert "pdf_empty" not in records
    assert "vtt1" not in records  # a VTT-only resource still needs the list
    assert records["pdf1"]["mimeType"] == "application/pdf"  # from the PDF file


def test_without_a_pdf_file_every_record_has_a_null_pdf_data(tmp_path):
    records = combine(write_inputs(tmp_path), with_pdf=False)
    assert set(records) == {"v1", "vtt1"}
    assert all(r["pdf_data"] is None for r in records.values())


def test_a_missing_source_leaves_its_field_null(tmp_path):
    records = combine(write_inputs(tmp_path))
    # The video resource has no audio transcript and no PDF; the VTT-only one has no video and no PDF.
    assert records["v1"]["audio_transcript"] is None
    assert records["v1"]["pdf_data"] is None
    assert records["vtt1"]["pdf_data"] is None
    assert all("pdf_data" in r for r in records.values())


def test_a_blank_pdf_text_is_null_not_an_empty_string(tmp_path):
    paths = write_inputs(tmp_path)
    video = json.loads(paths["video"].read_text())
    video.append({"identifier": "v2", "status": "Live", "mimeType": "video/mp4", "course_id": "c0",
                  "full_transcript": "text"})
    paths["video"].write_text(json.dumps(video))
    pdf = json.loads(paths["pdf"].read_text())
    pdf.append({"resource_id": "v2", "status": "Live", "content": "", "mimetype": "application/pdf"})
    paths["pdf"].write_text(json.dumps(pdf))
    assert combine(paths)["v2"]["pdf_data"] is None


def test_every_source_present_for_one_resource_fills_every_field(tmp_path):
    # Not expected in the real data (a resource has one type), but the join must not lose a source.
    paths = write_inputs(tmp_path)
    pdf = json.loads(paths["pdf"].read_text())
    pdf.append({"resource_id": "v1", "status": "Live", "content": "pdf of v1", "mimetype": "application/pdf"})
    paths["pdf"].write_text(json.dumps(pdf))
    record = combine(paths)["v1"]
    assert (record["video_transcript"], record["pdf_data"]) == ("video text", "pdf of v1")
    assert record["mimeType"] == "video/mp4"  # the video export wins


# --- PDF extraction, order and readability -----------------------------------------------------

PDF_PROSE = (
    "The Postal Life Insurance scheme is one of the oldest schemes of the Department of Posts and it is "
    "sold at the post office counters for the benefit of the employees of the government. The premium is "
    "paid by the policyholder to the post office and the bonus is added to the sum assured at the end of "
    "the term of the policy."
)


def with_extra_pdfs(tmp_path, *records):
    paths = write_inputs(tmp_path)
    pdf = json.loads(paths["pdf"].read_text())
    pdf.extend(records)
    paths["pdf"].write_text(json.dumps(pdf))
    return paths


def test_a_pdf_resource_carries_its_extraction_order_and_readability(tmp_path):
    paths = with_extra_pdfs(
        tmp_path,
        {"resource_id": "pdf_good", "course_id": "c1", "content": PDF_PROSE, "mimetype": "application/pdf",
         "order_quality": "unreliable_order"},
    )
    record = combine(paths)["pdf_good"]
    assert record["pdf_extraction"] == "ocr"  # the PDF file does not say: today's text is OCR
    assert record["pdf_order_quality"] == "unreliable_order"
    assert record["pdf_readability"] == "good"


def test_a_pdf_file_that_names_its_extraction_is_believed(tmp_path):
    paths = with_extra_pdfs(
        tmp_path,
        {"resource_id": "pdf_llm", "course_id": "c1", "content": PDF_PROSE, "mimetype": "application/pdf",
         "order_quality": "clean", "extraction": "llm"},
    )
    assert combine(paths)["pdf_llm"]["pdf_extraction"] == "llm"


def test_unreadable_pdf_text_is_kept_and_marked_unreadable(tmp_path):
    paths = with_extra_pdfs(
        tmp_path,
        {"resource_id": "pdf_junk", "course_id": "c1", "content": "qzx wvb mnk " * 80, "mimetype": "application/pdf"},
    )
    record = combine(paths)["pdf_junk"]
    assert record["pdf_data"].startswith("qzx")
    assert record["pdf_readability"] == "unreadable"
    assert record["pdf_order_quality"] is None  # the file did not say


def test_text_too_short_to_describe_is_unreadable(tmp_path):
    assert combine(write_inputs(tmp_path))["pdf1"]["pdf_readability"] == "unreadable"  # "pdf text"


def test_a_resource_without_pdf_text_has_no_pdf_extraction_order_or_readability(tmp_path):
    record = combine(write_inputs(tmp_path))["v1"]
    assert (record["pdf_extraction"], record["pdf_order_quality"], record["pdf_readability"]) == (None, None, None)
    # also when a PDF file has a record with blank text for it
    paths = with_extra_pdfs(tmp_path, {"resource_id": "v1", "content": " ", "order_quality": "clean",
                                       "mimetype": "application/pdf"})
    record = combine(paths)["v1"]
    assert (record["pdf_extraction"], record["pdf_order_quality"], record["pdf_readability"]) == (None, None, None)


def test_the_summary_counts_pdf_readability(tmp_path, capsys):
    paths = with_extra_pdfs(
        tmp_path,
        {"resource_id": "pdf_good", "course_id": "c1", "content": PDF_PROSE, "mimetype": "application/pdf"},
    )
    combine(paths)
    assert "PDF text: 1 good, 0 poor" in capsys.readouterr().out


# ===============================================================================================
# load
# ===============================================================================================


RECORD = {
    "resource_id": "r1", "name": "N", "course_id": "c1", "course_name": "C", "status": "Live",
    "mimeType": "application/pdf", "duration_in_sec": None, "latest_created_timestamp": None,
    "chunk_count": None, "video_transcript": None, "source_language": None, "audio_transcript": None,
    "pdf_data": "pdf text",
}


def test_to_row_has_resource_id_then_one_value_per_column():
    row = to_row(RECORD)
    assert row[0] == "r1"
    assert len(row) == 1 + len(COLUMNS)
    assert row[1 + COLUMNS.index("pdf_data")] == "pdf text"
    assert row[1 + COLUMNS.index("mime_type")] == "application/pdf"


def test_a_missing_or_empty_source_is_null():
    row = to_row(RECORD)
    for column in ("video_transcript", "audio_transcript", "source_languages", "source_language",
                   "duration_in_sec", "latest_created_timestamp"):
        assert row[1 + COLUMNS.index(column)] is None


def test_a_file_written_before_pdf_data_existed_still_loads_with_null_pdf_data():
    old = {k: v for k, v in RECORD.items() if k != "pdf_data"}
    assert to_row(old)[1 + COLUMNS.index("pdf_data")] is None


def test_languages_fill_the_list_and_the_first_one():
    row = to_row({**RECORD, "source_language": ["English", "Hindi"]})
    assert row[1 + COLUMNS.index("source_languages")] == ["English", "Hindi"]
    assert row[1 + COLUMNS.index("source_language")] == "English"


def test_the_insert_overwrites_every_column_of_an_existing_resource():
    assert "ON CONFLICT (resource_id) DO UPDATE SET" in INSERT_SQL
    for column in COLUMNS:
        assert f"{column} = EXCLUDED.{column}" in INSERT_SQL


def test_pdf_data_is_in_the_create_statement_and_added_to_an_existing_table():
    assert "pdf_data" in CREATE_SQL and "IF NOT EXISTS" in CREATE_SQL
    assert "ADD COLUMN IF NOT EXISTS pdf_data" in ADD_COLUMNS_SQL


# --- PDF extraction, order and readability -----------------------------------------------------

def value(row, column):
    return row[1 + COLUMNS.index(column)]


def test_the_pdf_columns_follow_pdf_data():
    assert COLUMNS[-4:] == ["pdf_data", "pdf_extraction", "pdf_order_quality", "pdf_readability"]


def test_to_row_keeps_the_pdf_extraction_order_and_readability_of_the_record():
    row = to_row({**RECORD, "pdf_extraction": "llm", "pdf_order_quality": "clean", "pdf_readability": "poor"})
    assert value(row, "pdf_extraction") == "llm"
    assert value(row, "pdf_order_quality") == "clean"
    assert value(row, "pdf_readability") == "poor"  # not worked out again


def test_readability_is_worked_out_for_a_file_written_without_it():
    assert value(to_row({**RECORD, "pdf_data": PROSE}), "pdf_readability") == "good"
    assert value(to_row({**RECORD, "pdf_data": "qzx wvb " * 100}), "pdf_readability") == "unreadable"
    assert value(to_row(RECORD), "pdf_readability") == "unreadable"  # "pdf text": too short to describe


def test_a_resource_without_pdf_text_has_null_pdf_columns():
    row = to_row({**RECORD, "pdf_data": None})
    for column in ("pdf_data", "pdf_extraction", "pdf_order_quality", "pdf_readability"):
        assert value(row, column) is None


def test_the_new_columns_are_created_and_added_to_an_existing_table():
    for column in ("pdf_extraction", "pdf_order_quality", "pdf_readability"):
        assert column in CREATE_SQL
        assert f"ADD COLUMN IF NOT EXISTS {column} TEXT" in ADD_COLUMNS_SQL
    assert ADD_COLUMNS_SQL.count("ALTER TABLE") == 1  # one statement: it is run with one execute


# --- command line --------------------------------------------------------------------------------


def test_every_step_is_a_subcommand():
    parser = prep.build_arg_parser()
    assert parser.parse_args(["combine"]).step == "combine"
    assert parser.parse_args(["load"]).json_path == prep.COMBINED_TRANSCRIPTS_PATH
    table = parser.parse_args(["table", "in.json", "out.csv"])
    assert (table.json_path, table.csv_path) == ("in.json", "out.csv")
    fetch = parser.parse_args(["fetch", "--ids", "ids.txt", "--out", "folder", "--refresh"])
    assert (fetch.refresh, fetch.course_concurrency) == (True, prep.DEFAULT_COURSE_CONCURRENCY)
    assert parser.parse_args(["to-json", "--src", "a", "--out", "b"]).include_empty is False
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_the_table_subcommand_writes_the_csv(tmp_path, capsys):
    source = tmp_path / "in.json"
    source.write_text(json.dumps([{"resource_id": "r1", "course_id": "c1", "name": "R", "mimeType": "video/mp4"}]))
    out = tmp_path / "t.csv"
    assert prep.main(["table", str(source), str(out)]) == 0
    with out.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["resource_name"] == "R" and rows[0]["pdf_data"] == ""
    assert "Wrote 1 rows" in capsys.readouterr().out


# --- courses: catalogue metadata, routed by id ---------------------------------------------------

SETTINGS = prep.ApiSettings(base_url="https://example.test", authorization="Bearer x", timeout_seconds=5)


def cios_page(*items):
    """A CIOS request function that answers with `items` as one short page."""
    return lambda settings, body: {"data": list(items), "totalCount": len(items)}


def test_partner_courses_are_kept_when_wanted_and_active_in_input_order():
    request = cios_page(
        {"contentId": "ext_a", "name": "A"},
        {"contentId": "ext_b", "name": "B", "isActive": False},
        {"contentId": "ext_c", "name": "C"},
        {"contentId": "ext_other", "name": "Not asked for"},
    )

    courses, missing = prep.fetch_partner_courses_by_ids(
        ["ext_c", "ext_b", "ext_a", "ext_gone"], SETTINGS, request=request
    )

    assert [course["course_id"] for course in courses] == ["ext_c", "ext_a"]
    assert missing == ["ext_b", "ext_gone"]  # inactive, and not returned at all


def test_igot_courses_are_read_first_then_partner_courses():
    calls = []

    def fetch_igot(ids):
        calls.append(("igot", ids))
        return [{"course_id": ids[0]}], ids[1:]

    def fetch_partner(ids):
        calls.append(("partner", ids))
        return [{"course_id": ids[0]}], []

    courses, failed = prep.fetch_course_metadata(
        ["ext_1", "do_1", "do_2"], fetch_igot=fetch_igot, fetch_partner=fetch_partner
    )

    assert calls == [("igot", ["do_1", "do_2"]), ("partner", ["ext_1"])]
    assert courses == [{"course_id": "do_1"}, {"course_id": "ext_1"}]
    assert failed == ["do_2"]


def test_the_cios_search_is_not_called_without_partner_ids():
    def fetch_partner(ids):
        raise AssertionError("must not be called")

    courses, failed = prep.fetch_course_metadata(
        ["do_1"], fetch_igot=lambda ids: ([{"course_id": "do_1"}], []), fetch_partner=fetch_partner
    )

    assert (courses, failed) == ([{"course_id": "do_1"}], [])


def test_the_courses_subcommand_takes_ids_and_an_optional_out():
    args = prep.build_arg_parser().parse_args(["courses", "--ids", "ids.txt"])
    assert (str(args.ids), args.out) == ("ids.txt", prep.DEFAULT_COURSES_OUT)


def test_course_ids_are_split_by_their_prefix():
    igot, partner, unknown = prep.split_by_source(
        ["do_1", "ext_a", '"do_2"', "123", "do_1_rc", "course_id", "ext_a", "do_3.img", ""]
    )
    assert igot == ["do_1", "do_2", "do_123", "do_1_rc", "do_3.img"]  # quotes removed, bare id given its do_
    assert partner == ["ext_a"]
    assert unknown == ["course_id", ""]


def test_a_partner_page_is_posted_through_api_request_and_checked(monkeypatch):
    calls = []

    def fake_api_request(method, url, **kwargs):
        calls.append((method, url, kwargs["body"]["pageNumber"], kwargs["headers"]["authorization"]))
        return json.dumps({"data": [{"contentId": "ext_1"}], "totalCount": 1}).encode()

    monkeypatch.setattr(prep, "api_request", fake_api_request)
    page = prep.request_partner_page(SETTINGS, prep.partner_search_body(0, 100))

    assert page["data"] == [{"contentId": "ext_1"}]
    assert calls == [("POST", "https://example.test/api/cios/v1/search/content", 0, "Bearer x")]

    monkeypatch.setattr(prep, "api_request", lambda method, url, **kwargs: b'{"result": {}}')
    with pytest.raises(prep.PartnerCourseApiError):
        prep.request_partner_page(SETTINGS, prep.partner_search_body(1, 100))


def test_the_partner_courses_subcommand_has_the_old_script_defaults():
    args = prep.build_arg_parser().parse_args(["partner-courses"])
    assert (args.out, args.ids_out, args.page_size) == (
        prep.DEFAULT_PARTNER_COURSES_OUT, prep.DEFAULT_PARTNER_IDS_OUT, prep.PARTNER_PAGE_SIZE
    )


# --- courses: partner (CIOS) courses ------------------------------------------------------------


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
    course = prep.partner_course_metadata(ITEM)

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
    course = prep.partner_course_metadata({"contentId": "ext_2"})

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

    assert prep.learning_outcomes(objectives) == [
        "Upon completion, learners will:",
        "Explain the DFT initiative.",
        "Design networks & pipes' layout.",
        "Use R.",
        "Plot data.",
    ]


def test_html_is_removed_from_keywords_and_description():
    course = prep.partner_course_metadata(
        {"contentId": "x", "searchTags": ["ccba<sup>®</sup>"], "description": "<p>One</p>\n\n<p>Two&nbsp;lines</p>"}
    )

    assert course["keywords"] == ["ccba®"]
    assert course["description"] == "One Two lines"


def test_learning_outcomes_keeps_a_list():
    assert prep.learning_outcomes([" a ", "b", "a", ""]) == ["a", "b"]


def test_fetch_all_courses_pages_until_a_short_page_and_drops_duplicates():
    pages = [
        {"data": [{"contentId": "a"}, {"contentId": "b"}], "totalCount": 3},
        {"data": [{"contentId": "b"}], "totalCount": 3},
    ]
    bodies = []

    def request(settings, body):
        bodies.append(body)
        return pages[body["pageNumber"]]

    items = prep.fetch_all_partner_courses(SETTINGS, page_size=2, request=request)

    assert [item["contentId"] for item in items] == ["a", "b"]
    assert [body["pageNumber"] for body in bodies] == [0, 1]
    assert all(body["filterCriteriaMap"] == {"contentPartner.isActive": True} for body in bodies)


def test_fetch_all_courses_stops_at_total_count():
    calls = []

    def request(settings, body):
        calls.append(body["pageNumber"])
        return {"data": [{"contentId": f"c{body['pageNumber']}"}, {"contentId": f"d{body['pageNumber']}"}], "totalCount": 4}

    items = prep.fetch_all_partner_courses(SETTINGS, page_size=2, request=request)

    assert calls == [0, 1]
    assert len(items) == 4


def test_partner_courses_subcommand_writes_active_courses_only(tmp_path, monkeypatch):
    inactive = {**ITEM, "contentId": "ext_off", "isActive": False}
    monkeypatch.setattr(prep, "load_api_settings", lambda: SETTINGS)
    monkeypatch.setattr(prep, "fetch_all_partner_courses", lambda settings, page_size, request: [ITEM, inactive])
    out = tmp_path / "transcriptions" / "external_courses.json"
    ids_out = tmp_path / "external_course_ids.txt"

    assert prep.main(["partner-courses", "--out", str(out), "--ids-out", str(ids_out)]) == 0

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [course["course_id"] for course in saved] == ["ext_1"]
    assert ids_out.read_text(encoding="utf-8") == "ext_1\n"


# --- courses: iGOT courses and the not-processed CSV ----------------------------------------------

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
    assert prep.unprocessed_course_ids(path) == ["do_a", "do_c_rc"]
    assert prep.unprocessed_course_ids(path, include_rolled_up=True) == ["do_a", "do_b", "do_c_rc"]


def test_api_fields_are_mapped_to_the_external_courses_shape():
    course = prep.igot_course_metadata("do_c_rc", CONTENT)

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
    from src.utils.preparing_the_transcription_data import partner_course_metadata as external_shape

    external = external_shape({"contentId": "ext_1", "name": "X"})
    assert list(prep.igot_course_metadata("do_x", {"name": "X"})) == list(external)


def test_missing_fields_get_defaults():
    course = prep.igot_course_metadata("do_x", {"name": "X", "organisation": "Org", "keywords": "a, b"})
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

    courses, failed = prep.fetch_igot_courses(["do_a", "do_gone", "do_b"], fetch=fake_fetch)
    assert [course["course_id"] for course in courses] == ["do_a", "do_b"]
    assert failed == ["do_gone"]


def test_main_writes_the_json_list(tmp_path, monkeypatch):
    csv_path = tmp_path / "not_processed.csv"
    csv_path.write_text(CSV_TEXT, encoding="utf-8")
    out = tmp_path / "unprocessed_courses.json"
    monkeypatch.setattr(prep, "fetch_igot_courses", lambda ids: ([{"course_id": i} for i in ids], []))

    assert prep.main(["courses", "--csv", str(csv_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == [{"course_id": "do_a"}, {"course_id": "do_c_rc"}]


def test_ids_file_courses_are_taken_once_in_file_order(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("do_x\n\n do_y \ndo_x\ndo_z_rc", encoding="utf-8")
    assert prep.read_course_ids(path) == ["do_x", "do_y", "do_z_rc"]


def test_main_reads_the_ids_file_instead_of_the_csv(tmp_path, monkeypatch):
    ids = tmp_path / "ids.txt"
    ids.write_text("do_x\ndo_y\n", encoding="utf-8")
    out = tmp_path / "pending.json"
    monkeypatch.setattr(prep, "fetch_igot_courses", lambda ids: ([{"course_id": i} for i in ids], []))

    assert prep.main(["courses", "--ids", str(ids), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == [{"course_id": "do_x"}, {"course_id": "do_y"}]


def test_include_rolled_up_needs_the_csv(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("do_x\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        prep.main(["courses", "--ids", str(ids), "--include-rolled-up"])


def test_csv_alone_reads_the_default_not_processed_csv():
    args = prep.build_arg_parser().parse_args(["courses", "--csv"])
    assert args.csv == prep.DEFAULT_NOT_PROCESSED_CSV and args.ids is None
