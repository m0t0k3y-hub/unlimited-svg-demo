"""Helpers for extracting, repairing, and rendering SVG text produced by the model."""

import base64
import re
from xml.etree import ElementTree

_SVG_COMPLETE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
_TAG = re.compile(r"<(/?)([A-Za-z_][\w:.-]*)[^<>]*?(/?)>", re.DOTALL)
_SKIP = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<!DOCTYPE[^>]*>", re.DOTALL | re.IGNORECASE)


def extract_complete_svg(raw: str) -> str | None:
    """Return the first well-formed <svg>...</svg> block, or None."""
    match = _SVG_COMPLETE.search(raw)
    if match is None:
        return None
    svg = match.group()
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return None
    return svg


def close_partial_svg(raw: str) -> str | None:
    """Turn an in-progress SVG stream into renderable XML.

    Truncates after the last complete tag and appends closing tags for any
    elements that are still open, so the partial drawing can be previewed.
    """
    start = raw.find("<svg")
    if start < 0:
        return None
    body = raw[start:]
    end = body.rfind(">")
    if end < 0:
        return None
    body = body[: end + 1]

    stack: list[str] = []
    for match in _TAG.finditer(_SKIP.sub("", body)):
        closing, name, self_closing = match.groups()
        if self_closing:
            continue
        if closing:
            if name in stack:
                while stack and stack.pop() != name:
                    pass
        else:
            stack.append(name)
    if not stack:
        return body
    return body + "".join(f"</{name}>" for name in reversed(stack))


def is_valid_svg(svg: str) -> bool:
    try:
        return ElementTree.fromstring(svg).tag.endswith("svg")
    except ElementTree.ParseError:
        return False


def svg_to_img_tag(svg: str, alt: str = "SVG preview") -> str:
    """Render SVG through a data URI so any embedded scripts cannot execute."""
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{data}" />'
