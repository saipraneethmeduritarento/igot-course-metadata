import json
import os

import psycopg2
from dotenv import load_dotenv
from psycopg2 import sql
from psycopg2.extensions import make_dsn, parse_dsn
from psycopg2.extras import execute_values

from src.utils.pdf_text import pdf_readability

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
# reading order; pdf_readability: "good", "poor" or "unreadable" (src/utils/pdf_text.py). The resource
# extraction and the course roll-up only use a PDF whose readability is good or poor.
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


if __name__ == "__main__":
    load_transcripts_to_postgres("data/input/resource_transcripts.json")
