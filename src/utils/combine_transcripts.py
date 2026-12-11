import csv
import json
import os

from src.utils.pdf_text import EXTRACTION_OCR, GOOD, POOR, UNREADABLE, pdf_readability

# The video export also lists courses themselves, with this mimeType and resource_id == course_id.
COLLECTION_MIME_TYPE = "application/vnd.ekstep.content-collection"

# The resource list names mime types by their label; the video export uses the mime type itself.
# A row that already holds a mime type (e.g. "application/pdf") is kept as it is.
MIME_TYPE_OF_LABEL = {"Video MP4": "video/mp4", "PDF": "application/pdf"}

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
    order) and `pdf_readability` ("good", "poor" or "unreadable", see src/utils/pdf_text.py). An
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

    print_summary(result, vtt_only, pdf_only)
    return len(result)


def print_summary(result, vtt_only, pdf_only):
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


if __name__ == "__main__":
    d = "data/input/"
    n = combine_transcripts(
        d + "transcripts/video_mp4_transcripts.json",
        d + "transcripts/resource_language_from_audio_transcription.json",
        d + "transcripts/audio_vtt_transcripts_en.json",
        d + "resource_transcripts.json",
        RESOURCE_LIST_PATH if os.path.exists(RESOURCE_LIST_PATH) else None,
        PDF_PATH if os.path.exists(PDF_PATH) else None,
    )
    print(f"Wrote {n} records")
