from src.utils.load_transcripts_to_postgres import ADD_COLUMNS_SQL, COLUMNS, CREATE_SQL, INSERT_SQL, to_row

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

PROSE = (
    "The Postal Life Insurance scheme is one of the oldest schemes of the Department of Posts and it is "
    "sold at the post office counters for the benefit of the employees of the government. The premium is "
    "paid by the policyholder to the post office and the bonus is added to the sum assured at the end of "
    "the term of the policy."
)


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
