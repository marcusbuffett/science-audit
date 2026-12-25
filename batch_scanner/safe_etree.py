import re
from xml.etree import ElementTree as _fast

from defusedxml import ElementTree as _defused
from defusedxml.ElementTree import ParseError

__all__ = ["ParseError", "accelerate_openpyxl", "fromstring", "iterparse", "parse"]

_HEAD = 16 * 1024
_NO_ENTITIES = re.compile(
    rb"""(?:\xef\xbb\xbf)?
    (?:<\?(?:(?!\?>).)*\?>|<!--(?:(?!--).)*-->|\s)*+
    (?:<!DOCTYPE\s(?:[^\[<>"']|"[^"]*"|'[^']*')*+>
       (?:<\?(?:(?!\?>).)*\?>|<!--(?:(?!--).)*-->|\s)*+)?
    <[A-Za-z_]""",
    re.VERBOSE | re.DOTALL,
)
_ENCODING = re.compile(rb"""<\?xml\s[^>]*?encoding\s*=\s*["']([^"']*)""")


def _entity_free(head):
    if isinstance(head, str):
        head = head[:_HEAD].encode("utf-8", "replace")
    elif not isinstance(head, bytes):
        return False
    if not _NO_ENTITIES.match(head):
        return False
    encoding = _ENCODING.search(head)
    return encoding is None or encoding[1].lower() in (b"utf-8", b"us-ascii", b"ascii")


class _Replay:
    def __init__(self, head, source):
        self._head = head
        self._source = source

    def read(self, size=-1):
        if self._head:
            head, self._head = self._head, None
            return head if size is None or size >= 0 else head + self._source.read()
        return self._source.read(size)


def fromstring(text):
    return (_fast if _entity_free(text[:_HEAD]) else _defused).fromstring(text)


def parse(source):
    if not hasattr(source, "read"):
        with open(source, "rb") as stream:
            return parse(stream)
    head = source.read(_HEAD)
    return (_fast if _entity_free(head) else _defused).parse(_Replay(head, source))


def iterparse(source, events=None):
    if not hasattr(source, "read"):
        raise TypeError("iterparse needs an open stream")
    head = source.read(_HEAD)
    return (_fast if _entity_free(head) else _defused).iterparse(
        _Replay(head, source), events
    )


def accelerate_openpyxl():
    from openpyxl.reader import strings
    from openpyxl.worksheet import _reader

    strings.iterparse = _reader.iterparse = iterparse
