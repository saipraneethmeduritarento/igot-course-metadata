# igot-course-metadata

Generates metadata for iGOT courses with Gemini on Vertex AI: descriptions, learning outcomes,
keywords, competencies (KCM and SGOS), STO level, target roles and more. It works at two levels:

- **Resource level.** One LLM call per resource, made from its transcripts (a video) or from its
  extracted text (a PDF document).
- **Course level.** The resource results are combined into one record per course. Code decides
  the fields that depend on duration (weighted by duration × confidence). The LLM writes only the
  text fields: description, course coverage, keywords and so on.

Courses that have no transcripts (content-partner courses such as Coursera, and iGOT courses whose
resources could not be used) get their metadata from their catalogue data instead, with one LLM
call per course.

Results are stored in Postgres and also written as JSON files.

**Contents:** [Quick start](#quick-start) · [How it fits together](#how-it-fits-together) ·
[Running the pipeline](#running-the-pipeline) · [Courses without transcripts](#courses-without-transcripts) ·
[Checking the results](#checking-the-results) · [Common tasks](#common-tasks) ·
[Command reference](#command-reference) · [Recent changes](#recent-changes) · [Configuration](#configuration) ·
[Data reference](#data-reference) · [How each step works](#how-each-step-works) ·
[Project layout](#project-layout) · [Working on the code](#working-on-the-code) · [Tests](#tests) ·
[Troubleshooting](#troubleshooting) · [Glossary](#glossary)

## Quick start

### What you need

- **Python 3.11 or newer**, and [uv](https://docs.astral.sh/uv/) (or plain `pip`). `uv` installs the
  exact versions pinned in `uv.lock`, so everyone runs the same packages.
- **A Postgres database.** Any recent version works. For a local one, with Docker:

      docker run -d --name igot-postgres -p 5432:5432 \
          -e POSTGRES_USER=igot -e POSTGRES_PASSWORD=igot postgres:16

  and set `DB_DSN=postgresql://igot:igot@localhost:5432/karmayogi_db` in `.env`. The `load` step
  creates the `karmayogi_db` database the first time (the user needs the right to create databases;
  the Docker superuser has it). Every table is created by the step that first writes to it.
- **Google Cloud access to Gemini.** A project with the Vertex AI API enabled, and a service account
  in it with the **Vertex AI User** role. Download the account's JSON key, keep it outside the repo
  (or in `.creds/`, which is gitignored) and put its absolute path in
  `GOOGLE_APPLICATION_CREDENTIALS`. Every model call is billed to that project.
- **A Karmayogi API key** (`KARMAYOGI_API_KEY`). The course roll-up uses it to read each course's
  structure, and the `fetch`, `courses` and `partner-courses` steps use it to read transcripts and
  catalogue data. API responses for
  the roll-up are cached in `data/input/course_api/`, so each course is fetched once.

### Setup


1. **Install.**

       uv sync --extra dev           # or: python -m venv .venv && .venv/bin/pip install -e '.[dev]'
       source .venv/bin/activate     # or prefix every command below with `uv run`

2. **Configure.** Copy the example and fill in every value (each one is explained in the file and
   in [Environment variables](#environment-variables)):

       cp .env.example .env

3. **Add the input data** to `data/input/`. It is gitignored, so ask the previous owner for it:

   | File | Needed by | What it is |
   | --- | --- | --- |
   | `KCM_competency.json` | every LLM step | the KCM competencies (Behavioural / Functional) |
   | `sgos_sectors.json` | every LLM step | SGOS sectors, subsectors and themes (Domain) |
   | `igot_designations.txt` | every LLM step | one designation name per line |
   | `transcripts/video_mp4_transcripts.json` | step 1 | the video transcript export |
   | `transcripts/resource_language_from_audio_transcription.json` | step 1 | spoken language of each video |
   | `transcripts/audio_vtt_transcripts_en.json` | step 1 | English VTT transcripts |
   | `transcripts/pdf_data_ectracted.json` | step 1 (optional) | text of PDF resources (spelled as on disk) |
   | `courses_run_1_vtt.csv` | step 1 (optional), `src.pipeline` | the resource list: which resources make up each course |
   | the CSV named by `SAMPLE_IDS_PATH` in [src/config.py](src/config.py) | steps 3 and 4 | the default IDs to process |

4. **Check the install.** The tests need no database, network or credentials:

       pytest

5. **Do a small test run** (2 courses, steps 1 to 4):

       python -m src.utils.preparing_the_transcription_data combine
       python -m src.utils.preparing_the_transcription_data load
       python -m src.pipeline --limit 2

   Look at the rows in `resource_metadata_v4_1` and `course_metadata_rollup_v4_1`, and the JSON files
   under `data/output/`.

Run every command from the project root.

## How it fits together

```text
                     (optional) fetch + to-json: video transcripts from the API
                                        │
data/input/transcripts/*.json ──► 1. combine ──► resource_transcripts.json ──► 2. load ──► table resource_transcripts
                                                                                                    │
                       ┌────────────────────────────────────────────────────────────────────────────┘
                       ▼
        3. resource extraction (1 LLM call per resource) ──► table resource_metadata_v4_1
                       │
                       ▼
        4. course roll-up (code + 1 LLM call per course) ──► table course_metadata_rollup_v4_1
                       │
                       ▼
        5. flat copy (optional) ──► table course_metadata_llm

   Steps 3 and 4 can also run together, course by course: python -m src.pipeline

Courses without transcripts:
   preparing_the_transcription_data courses / partner-courses ──► catalogue JSON
        ──► external_course_metadata.extraction (1 LLM call per course) ──► table course_metadata_rollup_v5 (or --table)
```

Every LLM step skips what it has already done with the same model and prompt version, so a rerun
of the same command only does what is left. `--force` redoes it, **and bills it again**.

## Running the pipeline

### Step 0 (optional): fetch video transcripts from the API

For courses whose transcripts are not in the exports yet:

    python -m src.utils.preparing_the_transcription_data fetch --ids data/input/new_pending_courses.txt --out data/input/new_pending_transcripts
    python -m src.utils.preparing_the_transcription_data to-json --src data/input/new_pending_transcripts --out data/input/transcripts/new_pending_audio_vtt_transcripts_en.json

`fetch` writes one folder per course and video, with the English subtitles of each video and a
`summary.csv` of what each course had. Re-running skips the courses already done; `--refresh`
fetches them again. `to-json` turns that folder into one record per video, in the shape of
`audio_vtt_transcripts_en.json`.

> **`combine` does not read this file by itself.** It only reads the fixed file names listed in
> [Quick start](#quick-start). To use the new transcripts, merge the records into
> `data/input/transcripts/audio_vtt_transcripts_en.json` (keep a copy of the original first). The
> spoken language of these videos is not carried over, and a video missing from the video export
> is kept only if `courses_run_1_vtt.csv` lists it as Live.

### Steps 1 and 2: prepare the transcripts

    python -m src.utils.preparing_the_transcription_data combine     # writes data/input/resource_transcripts.json
    python -m src.utils.preparing_the_transcription_data load        # loads it into table resource_transcripts

`combine` joins the transcript files into one record per Live resource and rates each PDF's text
as `good`, `poor` or `unreadable`. `load` creates the database and table if needed and upserts the
records. Rerun both whenever the transcript files change; nothing has to be dropped.

Optional: `python -m src.utils.preparing_the_transcription_data table` exports
`resource_transcripts.json` to `data/input/resource_transcripts_table.csv`, to read in Excel. No
step reads it.

### Steps 3 and 4: generate the metadata

Either course by course (recommended: a course's roll-up is ready as soon as its own resources are
done):

    python -m src.pipeline                                    # every course in data/input/courses_run_1_vtt.csv
    python -m src.pipeline --ids do_1,do_2                    # only these courses of the CSV
    python -m src.pipeline --concurrency 8 --parallel-courses 2

or as two separate runs, all resources first:

    python -m src.resource_metadata.extraction                # step 3: the resource_id column of the sample CSV
    python -m src.course_metadata.extraction                  # step 4: the course_id column of the sample CSV
    python -m src.resource_metadata.extraction --all --concurrency 8 --batch-size 100
    python -m src.course_metadata.extraction --all --concurrency 8 --batch-size 20

### Step 5 (optional): the flat table

    python -m src.utils.create_course_metadata_llm            # every rolled-up course
    python -m src.utils.create_course_metadata_llm do_1 do_2  # only these courses

Builds `course_metadata_llm`, a copy of the roll-up that is easy to query: values only (no
confidence or rationale), one theme and sub-theme per course. Running it again overwrites rows.

> **Not switched to the new tables yet:** this script still reads the old `course_metadata_rollup`
> table (`SOURCE_TABLE` in [src/utils/create_course_metadata_llm.py](src/utils/create_course_metadata_llm.py)),
> not `course_metadata_rollup_v4_1`.

## Courses without transcripts

Two kinds of course have no usable transcripts. Both get their metadata from their catalogue data,
with one LLM call per course and no roll-up.

**External (content-partner) courses** such as Coursera, Simplilearn and eCornell:

    python -m src.utils.preparing_the_transcription_data partner-courses   # every one: data/input/transcripts/external_courses.json
    python -m src.external_course_metadata.extraction          # every course in that file
    python -m src.external_course_metadata.extraction --limit 5   # a test run

**A list of courses of both kinds** (`do_...` and `ext_...` ids in one text file): each id goes to
the API that holds it, the iGOT courses first, and all of them are written to one file.

    python -m src.utils.preparing_the_transcription_data courses --ids data/input/mixed_ids.txt --out data/input/transcripts/mixed_courses.json
    python -m src.external_course_metadata.extraction --input data/input/transcripts/mixed_courses.json

The ids file has one course id per line:

```text
# blank lines, lines starting with # and repeated ids are ignored
do_113855976856707072151
do_113855976856707072151_rc
"do_1134128990012129281243"
113817686266544128171
ext_1a2b3c
```

| Id | Read from |
| --- | --- |
| `do_...` (also `do_..._rc` and `do_....img`) | the Extended Content Read API, one course at a time, cached in `data/input/course_api/` |
| digits only, e.g. `1138...` | the same, as `do_1138...` |
| `ext_...` | the CIOS search API (`/api/cios/v1/search/content`). It cannot look up one id, so every active content-partner course is fetched (about a dozen pages) and the wanted ones kept |
| anything else (e.g. a `course_id` header line) | nothing: skipped and reported |

Quotes around an id are removed. Ids are case-sensitive (`EXT_...` is not recognised).

The output file always holds every course that could be read. The log ends with the ids that were
not (an unknown id, an iGOT course the API could not read, a partner course that is missing or
inactive), and the command then exits with 1.

**iGOT courses that were never rolled up** (none of their resources could be used):

    python -m src.utils.preparing_the_transcription_data courses --csv --out data/input/transcripts/unprocessed_courses.json
    python -m src.external_course_metadata.extraction --input data/input/transcripts/unprocessed_courses.json --table course_metadata_rollup_v4_1

`courses --csv` reads `data/output/not_processed_resources.csv` (the resources that got no
metadata, with a `course_rolled_up` column) and takes the courses marked `no`. No script in this
repo writes that file; it is produced separately. Use `courses --ids FILE` to give the course ids
directly instead.

What the model generates and what is taken from the catalogue:

- **Prompt:** `EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT` in [src/prompts/prompts_v4_1.py](src/prompts/prompts_v4_1.py),
  filled with the KCM, SGOS and designation reference data. The user message is the course's
  catalogue fields, renamed to the prompt's names: `name` becomes `title` and `keywords` becomes
  `search_tags`. `course_coverage`, a copy of `description`, is not sent.
- **Generated by the model:** prerequisites, Bloom levels, primary competency area, the three
  competency lists, STO level, responsibilities, activities, employee groups, target roles and
  exclusions. The model's competencies replace the catalogue's. As in the roll-up, only the primary
  area's list is kept and it is never empty: an answer with an empty one is asked again, and any
  other list the model fills is emptied. Unknown designations are dropped, as for resources.
- **Taken from the catalogue:** description, course coverage, learning outcomes, keywords,
  presenters (the provider names), language, learning level and learning mode. The level and the
  mode are stored as `{rationale, value, confidence: 1.0}`, so they read like rolled-up rows.
- **Where the results go:** table `course_metadata_rollup_v5` by default, or the table `--table`
  names (`course_metadata_rollup_v4`, `course_metadata_rollup_v4_1` or `course_metadata_rollup_v5`),
  with `prompt_version = 'v4_1'`, `resource_prompt_version` = the `--resource-label` (default
  `pending_courses`; earlier runs used `external`) and `resource_ids = []`. Each row is also written
  to `data/output/external_course_metadata_output/<model>_v4_1/<course_id>.json`.
- **`source` column:** every roll-up table says where a row's input came from: `metadata_api` for
  these catalogue-only rows, `transcriptions` for courses rolled up from their resources. Either
  pipeline adds the column to an older table on its next run and fills it in from `resource_ids`
  (empty means `metadata_api`).

## Checking the results

Both scripts read a course metadata CSV exported from a roll-up table (one row per course), are
rule based (no LLM, no database) and write their findings to a CSV in `data/output/`. Each finding
is an `error` or a `warning`. The default `--input` is a dated export; pass your own file.

    python -m src.utils.check_duplicate_courses --input data/my_export.csv
    python -m src.utils.check_duplicate_courses --input data/my_export.csv --dedupe          # also write a cleaned copy
    python -m src.utils.validate_course_competencies --input data/my_export.csv
    python -m src.utils.validate_course_competencies --input data/my_export.csv --errors-only

- **check_duplicate_courses** finds the same `course_id` on several rows, draft or copy ids of the
  same course (`do_X.img`, `do_X_rc`), different courses with the same resources or the same text,
  and items repeated inside one list cell (e.g. a presenter listed twice). `--dedupe` keeps one row
  per `course_id` (the one whose `resource_prompt_version` is `--keep-version`, default `v4_1`) and
  each repeated list item once.
- **validate_course_competencies** checks every competency against the KCM catalogue and the SGOS
  tree: unknown ids, a competency in the wrong list, theme or sub-theme mismatches, invalid
  proficiency levels or confidences, an empty primary list, too many items, and more (the full list
  is at the top of the script).

## Common tasks

### Add new courses, from transcripts to metadata

1. **Get their transcripts into the input files.** Either add them to the exports in
   `data/input/transcripts/`, or fetch the English video subtitles from the API
   ([Step 0](#step-0-optional-fetch-video-transcripts-from-the-api)) and merge the `to-json` output
   into `audio_vtt_transcripts_en.json`.
2. **List their resources in `data/input/courses_run_1_vtt.csv`**, one row per resource (columns
   `content_id`, `content_name`, `resource_id`, `resource_name`, `mime_type`, `content_status`).
   `combine` needs this for a resource that is not in the video export, and `src.pipeline` reads it
   to know which resources make up each course.
3. **Rebuild the transcripts table:**

       python -m src.utils.preparing_the_transcription_data combine
       python -m src.utils.preparing_the_transcription_data load

   Check `combine`'s printed counts: a resource missing from them gets no metadata.
4. **Put the course ids in a file**, one per line, and run both LLM steps for them:

       python -m src.pipeline --ids-file data/input/new_courses.txt --limit 2   # try two first
       python -m src.pipeline --ids-file data/input/new_courses.txt

5. **Check the results** (see [Look at the results](#look-at-the-results) and
   [Checking the results](#checking-the-results)).

### Get metadata for courses without transcripts

1. **Put the course ids in a text file**, one per line. `do_...` and `ext_...` ids can be mixed
   (see [Courses without transcripts](#courses-without-transcripts) for the format).
2. **Fetch their catalogue data:**

       python -m src.utils.preparing_the_transcription_data courses --ids data/input/my_courses.txt --out data/input/transcripts/my_courses.json

   Check the end of the log: it lists any id that could not be fetched.
3. **Generate the metadata**, trying a few first:

       python -m src.external_course_metadata.extraction --input data/input/transcripts/my_courses.json --limit 2
       python -m src.external_course_metadata.extraction --input data/input/transcripts/my_courses.json

   Rows go to `course_metadata_rollup_v5` unless `--table` names another roll-up table.

### Rerun what failed

Every LLM run ends by writing the IDs that failed or were not started to
`failed_<timestamp>.txt` in its output folder (the path is printed at the end of the run). Pass it
back to the same command:

    python -m src.pipeline --ids-file data/output/course_metadata_output/<run folder>/failed_<timestamp>.txt

Finished IDs are skipped, so rerunning a whole command is also safe; it only does what is left.

### Look at the results

Every metadata field is a column: `description` and `course_coverage` are text, every other field is
JSONB (see [Database tables](#database-tables)). For example, in `psql "$DB_DSN"`:

```sql
-- how far a run has got
SELECT model_used, count(*) FROM resource_metadata_v4_1 GROUP BY model_used;
SELECT model_used, source, count(*) FROM course_metadata_rollup_v4_1 GROUP BY model_used, source;

-- one course, its level and its competencies
SELECT course_id, description,
       learning_level->>'value'          AS level,
       primary_competency_area->>'value' AS area,
       functional_competencies
FROM course_metadata_rollup_v4_1
WHERE course_id = 'do_...';
```

The same rows are in the JSON files under `data/output/` (see [Output files](#output-files)), which
are easier to read one at a time.

### Export a roll-up table for the checks

The check scripts read a CSV with one row per course. One way to make it:

    psql "$DB_DSN" -c "\copy (SELECT * FROM public.course_metadata_rollup_v4_1) TO 'data/rollup_v4_1.csv' CSV HEADER"
    python -m src.utils.check_duplicate_courses --input data/rollup_v4_1.csv
    python -m src.utils.validate_course_competencies --input data/rollup_v4_1.csv

### Try another model

Add a variable for it to `.env` (for example `GEMINI_FLASH_MODEL_NAME=<model id>`) and pass its
name with `--model-env`:

    python -m src.pipeline --model-env GEMINI_FLASH_MODEL_NAME --limit 5

Rows are keyed by `model_used`, so they are stored next to the other model's rows, never over them.
The course roll-up only reads resource rows of the same model, so run the resource step with the
same `--model-env` first (`src.pipeline` does both).

### Change a prompt

- **Small fix, nothing generated with it yet:** edit `src/prompts/prompts_v4_1.py` and run.
- **Anything else:** make a new prompt version (see [Prompt versions](#prompt-versions)). Rows
  already stored under `v4_1` are never redone without `--force`, so editing `v4_1` in place would
  leave old and new answers under the same version, and they could no longer be told apart. A new
  version gets its own tables, and the old results stay for comparison.
- Run `pytest` after any prompt change: the tests check that each prompt's JSON example still
  matches the output schema.

## Command reference

Every command is run as `python -m <module>` from the project root. `--help` on any of them prints
the same options.

### `src.utils.preparing_the_transcription_data` (steps 0 to 2, and catalogue data)

| Subcommand | Arguments | Default |
| --- | --- | --- |
| `fetch` | `--ids FILE` (required): course ids, one per line, `#` for comments | |
| | `--out DIR` (required): output folder | |
| | `--refresh`: fetch the courses already done again | off |
| | `--course-concurrency N`: courses fetched at a time | 4 |
| `to-json` | `--src DIR` (required): the folder `fetch` wrote | |
| | `--out FILE` (required): JSON file to write | |
| | `--include-empty`: also write videos with no transcript | off |
| `combine` | none: reads the fixed files under `data/input/` | writes `data/input/resource_transcripts.json` |
| `load` | `[JSON_PATH]` | `data/input/resource_transcripts.json` |
| `table` | `[JSON_PATH] [CSV_PATH]` | `data/input/resource_transcripts.json`, `data/input/resource_transcripts_table.csv` |
| `courses` | `--ids FILE`: course ids (`do_...` and `ext_...`), one per line, `#` for comments | one of `--ids`, `--csv` is required |
| | `--csv [PATH]`: the not-processed resources CSV; takes its courses not rolled up | `data/output/not_processed_resources.csv` |
| | `--include-rolled-up`: with `--csv`, also the courses rolled up without some of their resources | off |
| | `--out FILE`: the catalogue JSON | `data/input/transcripts/courses.json` |
| `partner-courses` | `--out FILE`: the catalogue JSON of every active content-partner course | `data/input/transcripts/external_courses.json` |
| | `--ids-out FILE`: their ids, one per line | `data/input/external_course_ids.txt` |
| | `--page-size N`: courses per API request | 100 |

### `src.resource_metadata.extraction` (step 3) and `src.course_metadata.extraction` (step 4)

Both take the same options. Without `--all`, `--ids` or `--ids-file` they process the IDs of the
sample CSV (`SAMPLE_IDS_PATH` in [src/config.py](src/config.py)): its `resource_id` column for
step 3, its `course_id` column for step 4.

| Option | What it does | Default |
| --- | --- | --- |
| `--all` | ignore the CSV: every resource with a transcript but no metadata yet, or every complete course without a roll-up | |
| `--ids a,b,c` | process these IDs | |
| `--ids-file PATH` | process the IDs in this file, one per line (`#` starts a comment), e.g. a `failed_*.txt` | |
| `--limit N` | process at most N, after the finished ones are left out | all |
| `--force` | also redo IDs that already have a result from this model and prompt version. **Bills them again** | off |
| `--concurrency N` | model calls in flight at the same time; this sets the speed | `MAX_CONCURRENCY` |
| `--batch-size N` | items read from the database at a time, and how often progress is logged | 20 (resources), 5 (courses) |
| `--model-env VAR` | the `.env` variable that names the model | `GEMINI_PRO_MODEL_NAME` |

### `src.pipeline` (steps 3 and 4 together)

| Option | What it does | Default |
| --- | --- | --- |
| `--csv PATH` | the courses and the resources of each (columns `content_id`, `resource_id`, `mime_type`) | `data/input/courses_run_1_vtt.csv` |
| `--ids a,b` / `--ids-file PATH` | only these courses of the CSV | every course |
| `--limit N` | at most N courses, after the done ones are left out | all |
| `--concurrency N` | model calls in flight, resource and course calls together | `MAX_CONCURRENCY` |
| `--parallel-courses N` | courses worked on at the same time; with 1, each is finished before the next | 1 |
| `--force` | redo courses that already have a roll-up, extracting all their resources again. **Bills them again** | off |
| `--model-env VAR` | the `.env` variable that names the model | `GEMINI_PRO_MODEL_NAME` |
| `--resource-label LABEL` | store the rows under this label instead of the resource prompt version (same prompts) | the prompt version |

### `src.external_course_metadata.extraction`

| Option | What it does | Default |
| --- | --- | --- |
| `--input PATH` | the catalogue JSON | `data/input/transcripts/external_courses.json` |
| `--ids a,b` / `--ids-file PATH` | only these courses | every course in the input |
| `--limit N` | at most N, after the done ones are left out | all |
| `--force` | redo courses that already have a row. **Bills them again** | off |
| `--concurrency N` | model calls in flight | `MAX_CONCURRENCY` |
| `--batch-size N` | courses prepared at a time, and how often progress is logged | 20 |
| `--model-env VAR` | the `.env` variable that names the model | `GEMINI_PRO_MODEL_NAME` |
| `--table NAME` | `course_metadata_rollup_v4`, `course_metadata_rollup_v4_1` or `course_metadata_rollup_v5` | `course_metadata_rollup_v5` |
| `--resource-label LABEL` | stored in `resource_prompt_version` (part of the row key); with `--force`, the label of an earlier run replaces its rows | `pending_courses` |

### Other scripts in `src/utils/`

| Command | Arguments | Default |
| --- | --- | --- |
| `create_course_metadata_llm` | `[COURSE_ID ...]` | every rolled-up course |
| `export_course_transcripts` | `TRANSCRIPTS` (required): the resource transcripts CSV export | |
| | `--ids PATH`: course ids file | `data/input/course_ids.txt` |
| | `--out PATH`: output path without extension (writes `.csv`, `.xlsx` and `.json`) | `data/output/course_transcripts` |
| `check_duplicate_courses` | `--input PATH`: course metadata CSV | a dated export in `data/` |
| | `--out PATH`: findings CSV | `data/output/<input>_duplicates.csv` |
| | `--text-fields COL ...`: columns compared for the same text | `description course_coverage learning_outcomes` |
| | `--skip-list-items`: leave out the within-row list check | off |
| | `--dedupe [PATH]`: also write a cleaned CSV | `data/output/<input>_deduped.csv` |
| | `--keep-version V`: with `--dedupe`, the `resource_prompt_version` of the row kept per course | `v4_1` |
| `validate_course_competencies` | `--input PATH`: course metadata CSV | a dated export in `data/` |
| | `--kcm PATH` / `--sgos PATH`: the reference files | `data/input/KCM_competency.json`, `data/input/sgos_sectors.json` |
| | `--out PATH`: issues CSV | `data/output/<input>_competency_issues.csv` |
| | `--errors-only`: leave warnings out | off |
| | `--kcm-only`: check only Behavioural and Functional (no Domain) | off |

`export_course_transcripts` exports the transcripts of chosen courses. It uses each course's tree
from the content API to decide which resources belong to the course and their order, because the
export's own `course_id` column holds only one of a resource's courses.

## Recent changes

December 2026. The old commands no longer exist; use the new ones.

**Catalogue data now comes from one script.** The two fetch scripts were folded into
`src/utils/preparing_the_transcription_data.py` (section 6, "COURSES"), which can now also take a
list that mixes iGOT and content-partner courses.

| Before | Now |
| --- | --- |
| `python -m src.utils.fetch_external_course_metadata` | `python -m src.utils.preparing_the_transcription_data partner-courses` |
| `python -m src.utils.fetch_unprocessed_course_metadata` | `python -m src.utils.preparing_the_transcription_data courses --csv --out data/input/transcripts/unprocessed_courses.json` |
| `python -m src.utils.fetch_unprocessed_course_metadata --include-rolled-up` | `... courses --csv --include-rolled-up` |
| `python -m src.utils.fetch_unprocessed_course_metadata --ids-file FILE` | `... courses --ids FILE` |
| (none) | `... courses --ids FILE` with `do_...` and `ext_...` ids mixed (see [Courses without transcripts](#courses-without-transcripts)) |

`partner-courses` keeps the old defaults. `courses` writes `data/input/transcripts/courses.json`
unless `--out` says otherwise (the old script wrote `unprocessed_courses.json`), and its ids file
may now hold `#` comments. The CIOS search now goes through the same
retrying API client as `fetch` (`API_MAX_ATTEMPTS`, `API_CONCURRENCY`).

**Files moved, nothing deleted.**

| Before | Now |
| --- | --- |
| `src/utils/fetch_external_course_metadata.py`, `src/utils/fetch_unprocessed_course_metadata.py` | `src/utils/previous_code/` (replaced, no longer imported, still runnable for reference) |
| their tests | `tests/previous_tests/` (they still run, against the archived scripts); the tests of the new code are in `tests/test_preparing_the_transcription_data.py` |
| `src/prompts/prompts_v1.py` ... `prompts_v4.py` (v1, v2, v3, v3.1, v4) | `src/prompts/previous_iterations/`; only `prompts_v4_1.py`, the version in use, stays in `src/prompts/` |
| `tests/sql_text.py`, `tests/fixtures/learning_pathway_content.json` | `tests/conftest.py` (`sql_text()` and the `learning_pathway_content` fixture) |

Nothing changes for the LLM steps: the same prompt (`v4_1`), tables and output files.

## Configuration

### Environment variables

All live in `.env` (copy [.env.example](.env.example)). Required unless marked optional.

| Variable | Used by | What it is |
| --- | --- | --- |
| `GOOGLE_APPLICATION_CREDENTIALS` | LLM steps | path to the service-account JSON (Vertex AI User role) |
| `GOOGLE_PROJECT_ID`, `GOOGLE_PROJECT_LOCATION` | LLM steps | the Vertex AI project and location (`global` for the 3.1 preview models) |
| `GEMINI_PRO_MODEL_NAME` | LLM steps | the model; `--model-env` can point at another variable |
| `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_TIMEOUT_SECONDS_META` | LLM steps | generation settings and the timeout of one request |
| `MAX_CONCURRENCY` | LLM steps | default for `--concurrency` |
| `LLM_RETRY_*`, `LLM_QUOTA_GIVE_UP_AFTER` | LLM steps (optional) | retry behaviour, see [Troubleshooting](#troubleshooting) |
| `DB_DSN` | everything that touches Postgres | libpq DSN; `load` creates the database if it is missing |
| `KARMAYOGI_API_KEY`, `KARMAYOGI_BASE_URL` | course roll-up, `fetch`, `courses`, `partner-courses` | the content APIs; the key with or without the `Bearer` prefix |
| `API_REQUEST_TIMEOUT` | API calls (optional) | seconds, default 30 |
| `LEARNING_AI_BASE_URL` | `fetch` (optional) | the transcoder API that lists a video's subtitles |
| `API_MAX_ATTEMPTS`, `API_CONCURRENCY` | `fetch`, `courses`, `partner-courses` (optional) | attempts per API call (default 4) and API calls in flight (default 8) |

### `src/config.py`

- Input and output paths (`INPUT_DIR`, `OUTPUT_DIR`, `SAMPLE_IDS_PATH`, the reference files).
- The course roll-up thresholds:
  - `COURSE_MIN_SHARE`: the minimum share of course duration an item needs to be kept
  - `COURSE_LEARNING_MODE_MIN_SHARE`: the share that decides Online, Offline or Hybrid
  - `COURSE_EXCLUSION_MIN_SHARE`: the stricter minimum share for excluded roles
  - `COURSE_MAX_ITEMS`: the maximum number of items kept in each list field
  - `PDF_READING_WORDS_PER_MINUTE`, `PDF_CHARS_PER_WORD`, `PDF_MIN_SECONDS`, `PDF_MAX_SECONDS`: how a
    PDF's duration is estimated from its text (a PDF has no duration)
- `RESOURCE_PROMPT_VERSION` and `COURSE_PROMPT_VERSION`: which prompt file runs. See below.

### Prompt versions

The prompts are in [src/prompts/](src/prompts/), one file per version: the one in use at the top,
the earlier ones in [src/prompts/previous_iterations/](src/prompts/previous_iterations/) (still
loaded, since their rows name them).
`RESOURCE_PROMPT_VERSION` and `COURSE_PROMPT_VERSION` in [src/config.py](src/config.py) are both
**`v4_1`**, [src/prompts/prompts_v4_1.py](src/prompts/prompts_v4_1.py): the v4 prompts plus the
external-course prompt. The external-course pipeline always uses `v4_1`.

| Version | File | Notes |
| --- | --- | --- |
| `v4_1` | `prompts_v4_1.py` | **in use** |
| `v4` | `previous_iterations/prompts_v4.py` | added PDF input; the existing `_v4` rows came from it |
| `v3.1` | `previous_iterations/prompts_v3_1.py` | a test checks v4_1 against it |
| `v1`, `v2`, `v3` | `previous_iterations/prompts_v1.py`, `_v2.py`, `_v3.py` | history |

Each version writes to its own tables, `resource_metadata_<version>` and
`course_metadata_rollup_<version>` (with `.` written as `_`), so switching versions never touches
another version's rows. A new version has no rows yet: every resource is extracted again with it.

**To make a new prompt version:** move the current file to `src/prompts/previous_iterations/`,
copy it to `src/prompts/prompts_<version>.py`, set
its `PROMPT_VERSION`, add it to `PROMPT_MODULES` in
[src/prompts/prompt_versions.py](src/prompts/prompt_versions.py), point the two settings in
`src/config.py` at it, and update [tests/test_prompts_v4_1.py](tests/test_prompts_v4_1.py) (it
checks which version the pipelines use). If the output fields change, change the Pydantic schemas
too: tests check each prompt's JSON example against them.

### Video and PDF prompts

From `v4` on, a prompt file has one resource system prompt per kind of content, so videos and PDFs
can be changed separately (`system_prompt()` in [src/prompts/prompt_versions.py](src/prompts/prompt_versions.py)
picks one; older versions have a single prompt for both). The course roll-up keeps one prompt: the
course model only sees the resources' metadata, which has the same shape for videos and PDFs.

| Prompt in `src/prompts/prompts_v4_1.py` | Used for |
| --- | --- |
| `RESOURCE_METADATA_SYSTEM_PROMPT_VIDEO` | a resource with a video or audio transcript (only its transcripts are sent). The v3.1 prompt, except that a Behavioural or Functional proficiency level is the one the KCM catalogue defines (its label goes in the rationale) |
| `RESOURCE_METADATA_SYSTEM_PROMPT_PDF` | a resource with only PDF text (sent in `<pdf_text>`) |
| `COURSE_METADATA_SYSTEM_PROMPT` | every course: videos and/or PDF documents |
| `EXTERNAL_COURSE_METADATA_SYSTEM_PROMPT` | a course with catalogue data only (see [Courses without transcripts](#courses-without-transcripts)) |

Both kinds of resource store their rows under the same `prompt_version` and in the same table. Each
resource prompt has its own (billed) cache, created on the first call that needs it: a run without
PDFs never creates the PDF cache.

## Data reference

### Input files

All in `data/input/` (gitignored). Each JSON file can be a JSON array or JSON Lines (one object per
line).

| File | One record per | Fields used |
| --- | --- | --- |
| `transcripts/video_mp4_transcripts.json` | video (and course rows, skipped) | `identifier` (the resource id), `name`, `course_id`, `status`, `mimeType`, `duration_in_sec`, `latest_created_timestamp`, `chunk_count`, `full_transcript` |
| `transcripts/resource_language_from_audio_transcription.json` | video | `resource_id`, `source_language` (a list, e.g. `["English"]`; the first is the main language) |
| `transcripts/audio_vtt_transcripts_en.json` | video with English subtitles | `resource_id`, `resource_name`, `course_id`, `course_name`, `transcriptions` |
| `transcripts/pdf_data_ectracted.json` | PDF | `resource_id`, `resource_name`, `course_id`, `course_name`, `content` (the text), `mimetype`, `order_quality`, `extraction` (optional). Its own `status` is not used |
| `courses_run_1_vtt.csv` | resource of a course | `content_id` (the course), `content_name`, `resource_id`, `resource_name`, `mime_type` (`Video MP4`, `PDF` or a mime type), `content_status` |
| the sample CSV (`SAMPLE_IDS_PATH`) | resource of a course | `course_id`, `resource_id` (other columns are ignored) |
| `KCM_competency.json` | KCM competency (list) | `competency_id`, `type` (`Behavioural` or `Functional`), `theme`, `sub_theme`, their descriptions, `proficiency_levels` |
| `sgos_sectors.json` | sector (object) | `{sector: {subsector: [{theme, description}, ...]}}` |
| `igot_designations.txt` | designation | one name per line; the model may only use these as target roles |
| an ids file for `fetch`, `courses`, `src.pipeline --ids-file` | course | one id per line; `#` comments, blank lines and repeats are ignored (see [Courses without transcripts](#courses-without-transcripts) for what `courses` accepts) |
| `external_course_ids.txt` (written by `partner-courses`) | content-partner course | its `ext_...` id |
| `transcripts/external_courses.json`, `transcripts/courses.json`, `transcripts/unprocessed_courses.json` (written by `partner-courses` / `courses`) | course (catalogue only) | `course_id`, `name`, `description`, `course_coverage`, `learning_outcomes`, `keywords`, `presenters`, `language`, `learning_level`, `learning_mode`, `topic`, and the competency fields the catalogue has |

### Database tables

All in the `public` schema. `<version>` is the prompt version with `.` written as `_` (today
`v4_1`).

| Table | Written by | Key | What a row is |
| --- | --- | --- | --- |
| `resource_transcripts` | `load` | `resource_id` | one resource: its course, mime type, duration, transcripts, PDF text and the PDF columns. Never written by the LLM steps |
| `resource_metadata_<version>` | step 3 | `resource_id`, `model_used`, `prompt_version` | one resource's metadata: one column per field below, plus `extracted_at` |
| `course_metadata_rollup_<version>` | step 4 | `course_id`, `model_used`, `prompt_version`, `resource_prompt_version` | one course's metadata: one column per field below, plus `resource_ids` (the resources it was built from), `language`, `list_of_languages`, `keywords` and `source` (`transcriptions` or `metadata_api`) |
| `course_metadata_rollup_v5` | external courses | same as above | one catalogue-only course |
| `course_metadata_llm` | step 5 | `course_id` | a flat copy of the roll-up: values only |

Because the key includes the model and the prompt versions, runs with another model or prompt
never overwrite each other: they add rows. To compare two runs, select the same `course_id` with
both `model_used` values.

### Metadata fields

Every resource row and every course row has these fields. Each judged value comes with a
`rationale` and a `confidence` (0 to 1). At course level, some fields are decided by code from the
resources' values (see [How the roll-up decides a value](#how-the-roll-up-decides-a-value)), and
the others are written by the course LLM call.

| Field | What it holds | At course level |
| --- | --- | --- |
| `description` | a plain-language summary | LLM |
| `course_coverage` | the topics covered | LLM |
| `learning_outcomes` | what a learner can do afterwards (5-7 short sentences for a course) | LLM |
| `keywords_list` | keywords with a type, importance and variants; `keywords` is a plain list built from it by code | LLM |
| `prerequisites` | knowledge needed to follow the content, each `recommended_by` the speaker or the AI | LLM |
| `responsibilities_addressed`, `activities_enabled` | the job duties and activities the content supports, in the style of a government job description (FRAC) | LLM |
| `presenters` | name, designation and organisation of each speaker or author | code: merged |
| `reference_resources` | schemes, laws, portals and documents mentioned | code: merged |
| `learning_level` | `Beginner`, `Intermediate` or `Advanced` | code: highest share |
| `learning_mode` | `Online`, `Offline` or `Hybrid` | code: `COURSE_LEARNING_MODE_MIN_SHARE` |
| `bloom_taxonomy` | Bloom levels (`Remember` ... `Create`) | code: share threshold |
| `primary_competency_area` | `Behavioural`, `Functional` or `Domain` | code: highest share |
| `behavioural_competencies`, `functional_competencies` | KCM competencies: `competency_id`, `theme`, `sub_theme`, `proficiency_level` | code: primary area only |
| `domain_competencies` | SGOS paths: `sector`, `subsector`, `theme` | code: primary area only |
| `sto_level` | `Strategic`, `Tactical` or `Operational`, with the phrases that show it | code: highest share |
| `target_employee_groups` | `Group A` to `Group D` | code: share threshold |
| `target_roles`, `target_roles_exclusions` | designations from `igot_designations.txt` the content is for, or clearly not for | code: share threshold (`COURSE_EXCLUSION_MIN_SHARE` for exclusions) |

The exact shapes are the Pydantic models in [src/resource_metadata/schema.py](src/resource_metadata/schema.py)
and [src/course_metadata/schema.py](src/course_metadata/schema.py).

### Output files

| Path | Written by | Contents |
| --- | --- | --- |
| `data/output/resource_metadata_output/<model>_<prompt version>/<resource_id>.json` | step 3 | the full answer for one resource |
| `data/output/course_metadata_output/<model>_course-<version>_resource-<version>/<course_id>.json` | step 4 | the stored row of one course |
| `data/output/external_course_metadata_output/<model>_v4_1/<course_id>.json` | external courses | the stored row of one course |
| `failed_<timestamp>.txt` in each of those folders | every LLM run | the IDs that failed or were not started |
| `data/input/course_api/<course_id>.json` | step 4, `export_course_transcripts` | cached content API responses; delete one to fetch that course again |

## How each step works

1. **combine** joins the transcript files on `resource_id`, keeping every resource that appears in
   any of them. It keeps only resources whose status is `Live`, and skips the course rows in the
   video file (`mimeType` `application/vnd.ekstep.content-collection`). A resource missing from the
   video file and with only a VTT transcript is kept when it has an audio transcript and
   `data/input/courses_run_1_vtt.csv` lists it as Live; its mime type and status come from that CSV,
   and its duration is unknown. The CSV's `mime_type` may be a label (`Video MP4`, `PDF`) or the mime
   type itself (`application/pdf`).
   **A resource with PDF text is kept without the CSV**, whether or not the CSV lists it, and
   whatever its own `status` in the PDF file says (that field is not used). Its `status` column is
   then NULL, unless the CSV lists it (the CSV's status is used). Each resource gets one course: the
   audio file's, or the CSV's, or the PDF file's, or the video file's when none of the others has
   one. Course ids ending in `_rc` are restricted courses and are kept as is. Each input file can be
   a JSON array or JSON Lines.
2. **load** creates the database if it doesn't exist, then creates `public.resource_transcripts` if
   needed, adds any column it lacks (`pdf_data` and the `pdf_*` columns below) and upserts the
   records: a resource that is already in the table is overwritten with the file's values, a new
   one is added. So adding a course means rerunning steps 1 and 2; no table drop is needed. A row
   is never deleted: a resource that is no longer in the JSON stays in the table until you remove
   it.
3. **resource_metadata.extraction** builds one prompt per resource from its transcripts, or from its
   PDF text (cleaned of control characters, blank runs and repeated page headers and footers, never
   cut: a long document is sent whole), sends it with the system prompt of its kind (see
   [Video and PDF prompts](#video-and-pdf-prompts)) filled with the KCM, SGOS and designations
   reference data, and drops any designation that isn't in the master list. Resources that already
   have metadata are skipped, so a rerun picks up where the last one stopped.
4. **course_metadata.extraction** rolls up a course only after every resource in it that has a
   transcript or readable PDF text also has metadata; otherwise the course is skipped. It orders the
   resources the way a learner sees them, using the Karmayogi Extended Content Read API (for a
   moderated course, id ending in `_rc`, which that API returns without its tree: the private
   hierarchy API with `mode=edit`). A PDF has no known duration (the content API gives most PDFs a
   placeholder of 10 seconds), so it counts as its estimated reading time: its text length at
   `PDF_READING_WORDS_PER_MINUTE`, kept between `PDF_MIN_SECONDS` and `PDF_MAX_SECONDS` (all in
   `src/config.py`). That time is its weight in every duration-weighted decision of the roll-up.
   `resource_transcripts.duration_in_sec` itself stays NULL. Every course, of videos, PDFs or both,
   is rolled up with the same course prompt. API responses are cached in
   `data/input/course_api/<course_id>.json`. If the API can't be reached, the course is skipped.
5. **create_course_metadata_llm** builds a flat copy of the roll-up that is easy to query. It keeps
   only the values (no confidence or rationale) and one theme/sub-theme per course.

**src.pipeline** does steps 3 and 4 one course at a time, writing the same tables and files. The
courses, and the resources of each course, come from its CSV:

- Only the CSV's `video/mp4` ("Video MP4") and `application/pdf` ("PDF") resources are processed,
  and of those only the ones `resource_transcripts` has a transcript or readable PDF text for. The
  others (including unreadable PDFs and other types such as question sets) are logged and left out.
- A course is rolled up from its CSV resources alone. A resource the database has under the course
  but the CSV does not list is not used.
- A course with no such resource is skipped.
- If a resource fails, its course is not rolled up and is listed in `failed_*.txt`. The course's
  other resources are kept, so a rerun only redoes the missing ones.

**PDF text.** The text of a PDF (`pdf_data`) is machine-extracted today (Tesseract OCR), so it can
be badly damaged and out of reading order. Three more columns say what to expect of it:

- `pdf_extraction`: how the text was made. `ocr` unless the PDF file says otherwise (for example
  `llm`, once the text is extracted by a language model).
- `pdf_order_quality`: the PDF file's `order_quality` (`clean`, `reordered_by_page` or
  `unreliable_order`). In the prompt it becomes `order="reliable" | "by_page" | "unreliable"`.
- `pdf_readability`: `good`, `poor` or `unreadable`, worked out by `combine` (and by `load` for a
  JSON written without it) with `pdf_readability()` in
  [src/utils/preparing_the_transcription_data.py](src/utils/preparing_the_transcription_data.py):
  fewer than 30 words, or almost no very common words ("the", "of", "and", and a few Hindi ones) and
  few long words too, means `unreadable`; few common words but real long words (slides written in
  bullet fragments) or somewhat few common words means `poor`. The check is lenient, because
  skipping a PDF loses its content. **An unreadable PDF stays in the table but is neither extracted
  nor rolled up** (a course is rolled up without it, as it is for a resource with no transcript), so
  the model never pays for, or invents from, damaged text. A `poor` PDF is processed, and the prompt
  tells the model to trust it less. When the text is later extracted by a language model, load it
  again with the new `pdf_extraction`; the unreadable ones are then picked up on the next run.

**When a source is missing.** Nothing is filled in. `video_transcript`, `audio_transcript` and
`pdf_data` are each NULL when their source has no (or blank) text for the resource. A video
resource has NULL `pdf_data`, a PDF resource has NULL transcripts, and a video that has no VTT
transcript has a NULL `audio_transcript`. `combine` prints how many resources have each source, and
how many have none of the three.

### How the roll-up decides a value

For every field decided by code, each value gets a **share**: the sum, over the resources that give
it, of (resource duration × confidence), divided by the course duration (the sum of all its
resources' durations). A PDF's duration is its estimated reading time: its text length ÷ 6
characters per word ÷ 200 words per minute, kept between 60 and 1200 seconds.

A worked example. A course has two videos and a PDF:

| Resource | Duration | `learning_level` | `target_roles` |
| --- | --- | --- | --- |
| Video A | 600 s | Intermediate (0.9) | Section Officer (0.8) |
| Video B | 300 s | Beginner (0.9) | Section Officer (0.9), Assistant (0.7) |
| PDF C, 6,000 characters | 6000 ÷ 6 ÷ 200 × 60 = **300 s** | Beginner (1.0) | Assistant (0.5) |

The course lasts 600 + 300 + 300 = 1200 s.

- **`learning_level`** (one value: the highest share wins). Intermediate: 600 × 0.9 = 540, share
  0.45. Beginner: 300 × 0.9 + 300 × 1.0 = 570, share 0.475. **Beginner wins**, although the longest
  resource says Intermediate: the two shorter resources together outweigh it.
- **`target_roles`** (a list: every item with a share of at least `COURSE_MIN_SHARE`, 0.20, up to
  `COURSE_MAX_ITEMS`). Section Officer: (600 × 0.8 + 300 × 0.9) ÷ 1200 = 0.63, kept. Assistant:
  (300 × 0.7 + 300 × 0.5) ÷ 1200 = 0.30, kept. An item said only by video B with confidence 0.7
  would get 0.18 and be dropped.
- **`target_roles_exclusions`** use the stricter `COURSE_EXCLUSION_MIN_SHARE` (0.60): a role is
  excluded only when most of the course says so.
- **Competencies** come from one area only, the primary area. Its strongest competency is always
  kept, and the others need 0.20.

The `rationale` of a course-level value says its share and quotes the strongest resources'
rationales, so you can see why a value was chosen. To make the roll-up stricter or looser, change
the thresholds in [src/config.py](src/config.py); no prompt change is needed.

## Project layout

```text
src/
  config.py                  settings: paths, .env loading, thresholds, prompt versions, LLM, API and DB settings
  llm.py                     Gemini client: caches the system prompt, runs calls concurrently, validates each
                             answer against a Pydantic model, retries failures that can go away
  runner.py                  the worker pool the extraction scripts run on, their shared options, failed_*.txt
  pipeline.py                steps 3 and 4 together, one course at a time
  reference_data.py          KCM, SGOS and designations formatted as text for the prompts
  prompts/                   prompts_v4_1.py (in use), previous_iterations/ (v1 to v4), and
                             prompt_versions.py (version -> file, and the video or PDF prompt for
                             each resource)
  resource_metadata/         step 3: extraction.py, schema.py (what a resource answer must look like)
  course_metadata/           step 4: extraction.py, schema.py, course_structure.py (learner order of a
                             course's resources, from the content API)
  external_course_metadata/  courses without transcripts: extraction.py, schema.py
  utils/
    preparing_the_transcription_data.py   steps 0 to 2 (fetch, to-json, combine, load, table), the
                                          PDF text helpers (readability, cleaning), and the catalogue
                                          data of courses without transcripts (courses,
                                          partner-courses)
    text_matching.py                      when two presenters, references or abbreviations are the same
    create_course_metadata_llm.py         step 5
    export_course_transcripts.py          export the transcripts of chosen courses
    check_duplicate_courses.py            duplicate checks on an exported CSV
    validate_course_competencies.py       competency checks on an exported CSV
    previous_code/                        replaced scripts, no longer imported, kept for reference
tests/                       unit tests (one file per module); conftest.py holds the shared helpers
                             and sample data, previous_tests/ the tests of src/utils/previous_code/
data/input/, data/output/    inputs and generated metadata (gitignored)
```

## Working on the code

### Where to change what

| To change | Edit |
| --- | --- |
| what the model is asked | the prompt in `src/prompts/` (new version, see [Change a prompt](#change-a-prompt)) |
| the fields the model returns | the Pydantic schema **and** the prompt's output section and JSON example (tests check that they agree) |
| how a course value is decided | the decision functions in [src/course_metadata/extraction.py](src/course_metadata/extraction.py), and the thresholds in [src/config.py](src/config.py) |
| which resources are sent, and how | `fetch_user_prompts`, `build_user_prompt` and the SQL in [src/resource_metadata/extraction.py](src/resource_metadata/extraction.py) |
| retries, caching, the model client | [src/llm.py](src/llm.py) and `RetryPolicy` in [src/config.py](src/config.py) |
| concurrency, `--ids`, `failed_*.txt` | [src/runner.py](src/runner.py) |
| transcript preparation, PDF readability | [src/utils/preparing_the_transcription_data.py](src/utils/preparing_the_transcription_data.py) |
| which API a course id goes to, how catalogue fields are mapped | section 6 of [src/utils/preparing_the_transcription_data.py](src/utils/preparing_the_transcription_data.py): `split_by_source`, `igot_course_metadata`, `partner_course_metadata` |

### Adding an output field

1. Add it to the schema ([src/resource_metadata/schema.py](src/resource_metadata/schema.py), and the
   course schema if the course has it).
2. Add it to the prompt's output section and to its JSON example, in the same position.
3. Decide how the course gets it: a text field for the course LLM call (`CourseTextMetadata`), or a
   decision in code.
4. Make it a new prompt version. A new version creates its tables with every column, whereas an
   existing roll-up table does not gain new columns by itself.
5. Run `pytest`.

### Adding a script

- Put it in `src/utils/<name>.py` with a module docstring that says what it reads, what it writes
  and how to run it, and an `argparse` command line, so it runs as `python -m src.utils.<name>`.
- Take paths and settings from [src/config.py](src/config.py) rather than hard-coding them.
- Add `tests/test_<name>.py`. Fake the network and the database (see how existing tests use
  `monkeypatch`), and use the shared fixtures in `tests/conftest.py`.
- Add the command and its arguments to this README.
- When a script is replaced, move it to `src/utils/previous_code/` and its tests to
  `tests/previous_tests/` rather than deleting them, and say in its docstring what replaced it.

### Conventions

- Build SQL with `psycopg2.sql` (`sql.Identifier` for table names), never by formatting strings. Tests
  check the SQL text with `sql_text()` from `tests/conftest.py`.
- Every LLM step must be safe to rerun: skip what is done (same model and prompt version), save each
  result as soon as it arrives, and record failures in `failed_*.txt`.
- Comments and docstrings say why something is done, not only what.

## Tests

    pytest                                     # everything, in about a second
    pytest tests/test_course_structure.py      # one file
    pytest -k pdf                              # tests whose name contains "pdf"
    pytest tests/previous_tests                # only the tests of the archived scripts
    pytest --ignore=tests/previous_tests       # everything except them

The tests need no database, network or credentials: API calls and database connections are
faked. Shared helpers and sample data are in [tests/conftest.py](tests/conftest.py):

- `sql_text(query)`: a psycopg2 `sql` query as plain text, to check the SQL the code builds
  (`from tests.conftest import sql_text`)
- `learning_pathway_content`: a content API response for a Learning Pathway (a fixture: name it as
  a test parameter)

## Troubleshooting

- **A run stopped with "quota exhausted" (exit code 1).** Every result finished so far is saved.
  Run the same command again later; it carries on from where it stopped. Lower `--concurrency` if
  it happens often. Model calls are retried on quota errors (429), server errors (5xx), timeouts and
  network errors, waiting 5s, 10s, 20s, ... up to 120s, for 6 attempts in all; an empty or
  off-schema answer is retried up to 3 attempts; 400, 403 and 404 are never retried. A quota error
  pauses every call, and after 3 requests in a row fail on quota the run stops. The numbers are set
  by the optional `LLM_RETRY_*` and `LLM_QUOTA_GIVE_UP_AFTER` variables.
- **Some IDs failed.** At the end of a run, the IDs that failed or were not started are written to
  `failed_<timestamp>.txt` in the run's output folder. Rerun them with `--ids-file <that file>`. The
  script exits with 0 when every ID was saved or skipped, and 1 otherwise.
- **A course is not rolled up.** One of its resources with a transcript or readable PDF text has no
  metadata yet (run step 3, or `src.pipeline`), or the content API could not be reached (check
  `KARMAYOGI_API_KEY`).
- **New transcripts are not picked up.** `combine` reads fixed file names only; see
  [Step 0](#step-0-optional-fetch-video-transcripts-from-the-api). After changing the transcript
  files, rerun `combine` and `load`.
- **No PDF is processed after an upgrade.** `pdf_readability` must be filled first: rerun `combine`
  and `load`.
- **404 from Vertex AI.** The model name or location is wrong; the 3.1 preview models are served
  only from `GOOGLE_PROJECT_LOCATION=global`.
- **Nothing happens, everything is "skipped".** Those IDs already have a result from this model and
  prompt version. That is expected on a rerun; use `--force` only to redo them (it bills again).

## Glossary

| Term | Meaning |
| --- | --- |
| **iGOT** | the Mission Karmayogi learning platform for government employees, where these courses live |
| **Resource** | one item of a course: a video or a PDF document (other types are not processed) |
| **Course** | a collection of resources, as a learner sees it in the portal |
| **Learning Pathway** | a course made of milestones, each with its own courses |
| **`do_...` id** | the platform's identifier of a course or resource |
| **`ext_...` id** | the identifier of a content-partner (marketplace) course |
| **CIOS** | the search API for content-partner courses (`/api/cios/v1/search/content`) |
| **`_rc` course** | a moderated (restricted) course; the content API returns it without its structure, so another API is used |
| **External course** | a course from a content partner (Coursera, ...): catalogue data only, no transcripts |
| **KCM** | the Karmayogi Competency Model: the Behavioural and Functional competencies, each with themes and sub-themes |
| **SGOS** | the sector > subsector > theme tree used for Domain competencies |
| **Primary competency area** | which of Behavioural, Functional or Domain a course is mainly about; a course keeps competencies from that area only |
| **STO level** | Strategic, Tactical or Operational: the level of work the content is for |
| **Bloom's taxonomy** | the levels of learning (Remember, Understand, Apply, Analyse, Evaluate, Create) |
| **FRAC** | the Framework of Roles, Activities and Competencies; responsibilities and activities are written in its style |
| **Roll-up** | combining a course's resource metadata into one course record |
| **Share** | a value's weight in the roll-up: duration × confidence of the resources that give it, over the course duration |
| **Prompt version** | the prompt file a row was made with (`prompt_version`); a course row also stores the resource prompt version (`resource_prompt_version`) |
| **`model_used`** | the Gemini model a row was made with |
