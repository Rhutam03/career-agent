"""Chunking is pure string work, so it gets tested without any index or API."""

from career_agent import knowledge


def test_blocks_split_on_blank_lines():
    units = knowledge.blocks("first paragraph\n\nsecond paragraph")
    assert units == ["first paragraph", "second paragraph"]


def test_blocks_fall_back_to_lines_for_oversized_text():
    # PDF extraction often yields one huge block with no blank lines at all.
    text = "\n".join(f"line {i}" for i in range(200))
    units = knowledge.blocks(text)
    assert len(units) > 1
    assert all(len(u) <= knowledge.CHUNK_SIZE for u in units)


def test_chunks_respect_the_size_limit():
    text = "\n\n".join(f"paragraph number {i} with a bit of padding text" for i in range(60))
    for chunk in knowledge.chunk(text):
        assert len(chunk) <= knowledge.CHUNK_SIZE


def test_chunks_keep_every_paragraph():
    paragraphs = [f"unique-marker-{i}" for i in range(40)]
    joined = "\n".join(knowledge.chunk("\n\n".join(paragraphs)))
    for marker in paragraphs:
        assert marker in joined


def test_empty_text_gives_no_chunks():
    assert knowledge.chunk("") == []
    assert knowledge.chunk("\n\n\n") == []


def test_read_sources_finds_the_profile_documents():
    sources = knowledge.read_sources()
    assert "summary" in sources
    assert any("Linkedin" in name for name in sources)
    assert all(text.strip() for text in sources.values())
