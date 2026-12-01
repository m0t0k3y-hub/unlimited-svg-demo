from unlimited_svg.svg_utils import close_partial_svg, extract_complete_svg, is_valid_svg

COMPLETE = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><g><rect width="5" height="5"/></g></svg>'


def test_extract_complete_svg():
    assert extract_complete_svg("noise " + COMPLETE + " tail") == COMPLETE
    assert extract_complete_svg('<svg><g></svg>') is None
    assert extract_complete_svg("no svg here") is None


def test_close_partial_svg():
    raw = '<svg xmlns="http://www.w3.org/2000/svg"><g fill="red"><path d="M0 0L5 5"/><rect wid'
    fixed = close_partial_svg(raw)
    assert fixed.endswith('<path d="M0 0L5 5"/></g></svg>')
    assert is_valid_svg(fixed)


def test_close_partial_svg_with_text_and_comments():
    raw = '<svg xmlns="http://www.w3.org/2000/svg"><!-- <g> --><text x="1">Hello</text><g><text>Wor'
    fixed = close_partial_svg(raw)
    assert is_valid_svg(fixed)


def test_close_partial_svg_none():
    assert close_partial_svg("thinking...") is None
