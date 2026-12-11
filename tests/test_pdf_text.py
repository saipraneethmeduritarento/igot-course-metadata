import pytest

from src.utils.pdf_text import GOOD, POOR, UNREADABLE, clean_pdf_text, pdf_readability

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
