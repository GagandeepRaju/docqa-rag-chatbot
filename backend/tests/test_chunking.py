from app.chunking import chunk_pages, clean_text, page_units, split_sentences


def test_clean_text_rejoins_hyphenated_line_breaks():
    assert clean_text("docu-\nment  search\n\nworks") == "document search works"


def test_split_sentences_handles_punctuation_and_long_runs():
    assert split_sentences("One. Two! Three? Four") == ["One.", "Two!", "Three?", "Four"]
    # Decimals and abbreviations followed by lowercase are not sentence ends.
    assert split_sentences("It costs 3.5 dollars e.g. per day.") == [
        "It costs 3.5 dollars e.g. per day."
    ]
    pieces = split_sentences("word " * 400, max_chars=100)
    assert all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces).split() == ["word"] * 400


def test_headings_become_their_own_units():
    raw = (
        "Time off\n"
        "Annual leave\n"
        "Employees receive 25 days of paid leave per\n"
        "year. Unused days carry over.\n"
        "Sick leave\n"
        "A note is required."
    )
    assert [(u.text, u.heading) for u in page_units(raw)] == [
        ("Time off", True),
        ("Annual leave", True),
        ("Employees receive 25 days of paid leave per year.", False),
        ("Unused days carry over.", False),
        ("Sick leave", True),
        ("A note is required.", False),
    ]


def test_short_lines_inside_a_sentence_are_not_headings():
    # A wrapped line that happens to be short, and a line ending in a comma.
    raw = "The policy applies to all\nstaff in Canada,\nincluding contractors."
    assert [u.text for u in page_units(raw)] == [
        "The policy applies to all staff in Canada, including contractors."
    ]
    assert not any(u.heading for u in page_units(raw))


def test_chunks_stay_on_their_page_and_are_numbered_in_order():
    pages = ["Alpha one. Alpha two.", "", "Gamma one."]
    chunks = chunk_pages(pages, target_chars=900)
    assert [(c.index, c.page, c.text) for c in chunks] == [
        (0, 1, "Alpha one. Alpha two."),
        (1, 3, "Gamma one."),
    ]


def test_long_pages_split_with_one_sentence_of_overlap():
    sentences = [f"Sentence number {i} is here." for i in range(12)]
    chunks = chunk_pages([" ".join(sentences)], target_chars=100)
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert current.sentences[0] == previous.sentences[-1]
        assert len(current.sentences) > 1  # never a bare repeat of the overlap
    # Every sentence survives, in order.
    seen = [s for c in chunks for s in c.sentences]
    assert list(dict.fromkeys(seen)) == sentences


def test_a_heading_moves_to_the_chunk_of_the_text_below_it():
    body = "This sentence fills up the chunk nicely. "
    raw = f"First part\n{body * 3}\nSecond part\n{body * 3}"
    chunks = chunk_pages([raw], target_chars=140)
    starts = [c for c in chunks if c.headings]
    assert [c.sentences[0] for c in starts] == ["First part", "Second part"]
    # A new section starts clean: no overlap sentence before its heading.
    assert all(c.headings == (0,) for c in starts)
    # No chunk ends on a heading.
    assert all(len(c.sentences) - 1 not in c.headings for c in chunks)
