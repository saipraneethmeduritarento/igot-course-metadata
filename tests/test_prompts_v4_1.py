"""The v4_1 prompts, which every pipeline uses: a VIDEO resource prompt that is v3.1 with one rule
changed, a PDF resource prompt that says the same as the code that feeds it about the PDF input, and
one course prompt for videos and/or PDFs. (The external-course prompt is tested in
test_external_course_metadata_extraction.py.)"""

import json
import re

import pytest

from src.prompts import prompts_v4_1
from src.prompts.previous_iterations import prompts_v3_1
from src.config import COURSE_PROMPT_VERSION, RESOURCE_PROMPT_VERSION
from src.course_metadata import extraction as course_extraction
from src.course_metadata.schema import CourseTextMetadata
from src.prompts.prompt_versions import (
    KINDS,
    PDF,
    RESOURCE_SYSTEM_PROMPT,
    VIDEO,
    prompts_for,
    system_prompt,
)
from src.resource_metadata import extraction as resource_extraction
from src.resource_metadata.extraction import PDF_ORDER
from src.resource_metadata.schema import ResourceMetadata
from src.utils.preparing_the_transcription_data import EXTRACTIONS, POOR, USABLE_READABILITIES

RESOURCE_VIDEO = prompts_v4_1.RESOURCE_METADATA_SYSTEM_PROMPT_VIDEO
RESOURCE_PDF = prompts_v4_1.RESOURCE_METADATA_SYSTEM_PROMPT_PDF
COURSE = prompts_v4_1.COURSE_METADATA_SYSTEM_PROMPT


def example(prompt):
    return re.search(r"```json\n(.*?)\n```", prompt, re.S).group(1)


def test_v4_1_is_registered_under_its_own_version():
    assert prompts_v4_1.PROMPT_VERSION == "v4_1"
    assert prompts_for("v4_1") is prompts_v4_1


def test_the_resource_and_course_pipelines_use_v4_1():
    assert RESOURCE_PROMPT_VERSION == COURSE_PROMPT_VERSION == "v4_1"
    assert resource_extraction.RESOURCE_PROMPTS is prompts_v4_1
    assert course_extraction.COURSE_PROMPTS is prompts_v4_1
    assert resource_extraction.METADATA_TABLE == "resource_metadata_v4_1"
    assert course_extraction.ROLLUP_TABLE == "course_metadata_rollup_v4_1"


def test_v4_1_has_one_resource_prompt_per_kind_and_no_shared_one():
    assert not hasattr(prompts_v4_1, RESOURCE_SYSTEM_PROMPT)
    assert system_prompt(prompts_v4_1, RESOURCE_SYSTEM_PROMPT, VIDEO) is RESOURCE_VIDEO
    assert system_prompt(prompts_v4_1, RESOURCE_SYSTEM_PROMPT, PDF) is RESOURCE_PDF


def test_v4_1_has_a_single_course_prompt():
    assert not hasattr(prompts_v4_1, "COURSE_METADATA_SYSTEM_PROMPT_VIDEO")
    assert not hasattr(prompts_v4_1, "COURSE_METADATA_SYSTEM_PROMPT_PDF")


# --- VIDEO: videos are processed as in v3.1, but for the proficiency level ---------------------


def test_the_video_prompt_differs_from_v3_1_only_in_the_proficiency_level_rule():
    old_lines = prompts_v3_1.RESOURCE_METADATA_SYSTEM_PROMPT.splitlines()
    new_lines = RESOURCE_VIDEO.splitlines()
    assert len(old_lines) == len(new_lines)
    changed = [new for old, new in zip(old_lines, new_lines, strict=True) if old != new]
    assert len(changed) == 1
    assert changed[0].startswith("1. Behavioural or Functional:")
    assert "defined in KCM catalogue" in changed[0]
    assert "include the label in the 'rationale'" in changed[0]


def test_the_video_prompt_knows_nothing_about_pdfs():
    assert "<pdf_text" not in RESOURCE_VIDEO
    assert "PDF" not in RESOURCE_VIDEO


# --- Both kinds ---------------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", [RESOURCE_VIDEO, RESOURCE_PDF], ids=KINDS)
def test_resource_example_matches_the_schema_and_its_key_order(prompt):
    document = example(prompt)
    ResourceMetadata.model_validate_json(document)
    assert list(json.loads(document)) == list(ResourceMetadata.model_fields)


def test_course_example_matches_the_text_schema_and_its_key_order():
    document = example(COURSE)
    CourseTextMetadata.model_validate_json(document)
    assert list(json.loads(document)) == list(CourseTextMetadata.model_fields)


@pytest.mark.parametrize("prompt", [RESOURCE_VIDEO, RESOURCE_PDF], ids=KINDS)
def test_the_reference_data_placeholders_are_unchanged(prompt):
    assert set(re.findall(r"\{\{[A-Z_]+\}\}", prompt)) == {
        "{{KCM_CATALOGUE}}",
        "{{SGOS_TREE}}",
        "{{DESIGNATION_LIST}}",
    }


def test_the_course_prompt_has_no_placeholders():
    assert not re.findall(r"\{\{[A-Z_]+\}\}", COURSE)


def test_user_prompts_are_filled_the_same_way_as_in_v3_1():
    assert prompts_v4_1.RESOURCE_METADATA_USER_PROMPT == prompts_v3_1.RESOURCE_METADATA_USER_PROMPT
    assert prompts_v4_1.COURSE_METADATA_USER_PROMPT == prompts_v3_1.COURSE_METADATA_USER_PROMPT


# --- PDF ------------------------------------------------------------------------------------------


def test_the_pdf_prompt_describes_the_pdf_input_and_its_attributes():
    assert "<pdf_text" in RESOURCE_PDF
    assert "## 1.3 PDF text" in RESOURCE_PDF
    # Every value the code can put in an attribute is explained to the model, and the other way round.
    for value in {*EXTRACTIONS, *PDF_ORDER.values(), *USABLE_READABILITIES}:
        assert f'"{value}"' in RESOURCE_PDF, value


def test_the_pdf_prompt_says_nothing_about_video_inputs():
    for video_only in ("<video_transcript>", "<audio_transcript>", "on-screen", "spoken URL", "watching"):
        assert video_only not in RESOURCE_PDF, video_only


def test_the_poor_quality_cap_is_in_the_instructions_and_in_the_final_check():
    assert RESOURCE_PDF.count("0.70") >= 2
    assert POOR == "poor"


def test_presenters_of_a_pdf_come_from_its_title_page_only():
    assert "title page" in RESOURCE_PDF
    assert "authors" in RESOURCE_PDF


def test_the_course_prompt_covers_videos_and_or_pdfs_and_a_pdfs_estimated_duration():
    assert "videos and/or PDF documents" in COURSE
    assert "estimated reading time" in COURSE


def test_the_course_prompt_differs_from_v3_1_only_in_the_two_pdf_sentences():
    old_lines = prompts_v3_1.COURSE_METADATA_SYSTEM_PROMPT.splitlines()
    new_lines = COURSE.splitlines()
    assert len(old_lines) == len(new_lines)
    changed = [new for old, new in zip(old_lines, new_lines, strict=True) if old != new]
    assert len(changed) == 2
    assert "videos and/or PDF documents" in changed[0]
    assert "estimated reading time" in changed[1]


# --- system_prompt() on older, single-prompt modules -------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_an_older_module_uses_its_single_prompt_for_every_kind(kind):
    assert (
        system_prompt(prompts_v3_1, RESOURCE_SYSTEM_PROMPT, kind) is prompts_v3_1.RESOURCE_METADATA_SYSTEM_PROMPT
    )


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="Unknown kind"):
        system_prompt(prompts_v4_1, RESOURCE_SYSTEM_PROMPT, "audio")
