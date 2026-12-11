"""Shared quote parsing / text cleaning (used by bot.py and bootstrap.py)."""
import re


QUOTE_RE = re.compile(
    r'^\s*[“"”„«]+\s*(.+?)\s*[”"“»]+\s*[-–—―]+\s*(.+?)\s*$', re.S)
LOOSE_RE = re.compile(r"^(.+?)\s+(?:--|—|–)\s*(.{1,40})$")


def clean(s):
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"<[@#!&]+\d+>", "", s)
    return " ".join(s.split())


def parse_line(line):
    """“quote” --Name  (any quote marks, -, --, —). None if it isn't a quote."""
    m = QUOTE_RE.match(line.strip()) or LOOSE_RE.match(line.strip())
    if not m:
        return None
    text, author = m.group(1).strip(), m.group(2).strip()
    return (text, author) if text and author else None


def parse_quote(desc):
    """For the old bot's embeds: fall back to the whole text with no author."""
    desc = (desc or "").strip()
    return parse_line(desc) or (desc.strip("“”\" "), "")
