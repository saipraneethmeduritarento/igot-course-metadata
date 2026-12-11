"""Helpers for the text of PDF resources (`pdf_data`).

Two jobs, both independent of how the text was extracted (today with Tesseract OCR, later perhaps
with an LLM):

- `pdf_readability` says whether the text is worth sending to the model. It is computed when the
  transcripts are loaded and stored in `resource_transcripts.pdf_readability`, so that the resource
  extraction and the course roll-up (both read that column in SQL) agree on which PDFs count.
- `clean_pdf_text` removes noise from the text of a PDF that is sent. It never repairs or removes
  content: damaged passages are the model's to ignore (see "PDF text" in the prompt).

The readability check is a heuristic: in running text, a fair share of the words are very common
words ("the", "of", "and", ...). Text damaged by OCR (a regional-language page read as English,
a stylised page) has almost none. But slides written in bullet fragments are short of those words
too, so a text with few of them is only called unreadable if it also has few long words (damaged
text is mostly short fragments). Skipping a PDF loses its content, so the check is lenient:
when in doubt the text is POOR, which is still processed. Thresholds are set from a look at the
extracted PDFs; see the constants below.
"""

import re
from collections import Counter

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


# --- Cleaning ----------------------------------------------------------------------------------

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
