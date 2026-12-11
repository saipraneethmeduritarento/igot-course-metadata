import json

from src.utils.combine_transcripts import COLLECTION_MIME_TYPE, combine_transcripts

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
