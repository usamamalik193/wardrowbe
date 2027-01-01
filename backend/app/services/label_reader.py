"""Reads the vision model's answer to "what do this garment's labels say".

Asked for a brand and a size, small models make them up rather than answer null. So the model first
writes down the text it can see, and a brand or size that text does not back up is thrown away.
Nothing here touches the network or the database.
"""

import re
from dataclasses import dataclass

from app.services.garment_detector import json_values

# Longest values an item can hold (ClothingItem.brand, ItemTags.size).
BRAND_MAX_LENGTH = 100
SIZE_MAX_LENGTH = 32

_WORD = re.compile(r"\w+")
# What models write in a free-text field instead of null. They would pass as read if the model
# copied them into the text as well.
_NOT_READ = re.compile(
    r"(?:null|none|n/?a|unknown|unreadable|illegible|brand|size|not \w+|no (?:brand|size|label))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LabelText:
    brand: str | None = None
    size: str | None = None


def _plain(value: object) -> str:
    """The value as one line of text; empty for anything that is not text or a number."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return ""
    return " ".join(str(value).replace("\x00", "").split()).strip("\"'")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _answer(value: object, max_length: int) -> str | None:
    """Too long a value is dropped rather than cut: it is a sentence, not a brand or a size."""
    answer = _plain(value)
    if not _words(answer) or len(answer) > max_length or _NOT_READ.fullmatch(answer):
        return None
    return answer


def _brand(value: object, read: set[str]) -> str | None:
    """One real word of it is enough: models read a logo whole but often copy out a part of it
    ("Polo" for Polo Ralph Lauren)."""
    answer = _answer(value, BRAND_MAX_LENGTH)
    words = set(_words(answer or ""))
    backed_up = words <= read or any(len(word) >= 3 for word in words & read)
    return answer if backed_up else None


def _size(value: object, read: set[str]) -> str | None:
    answer = _answer(value, SIZE_MAX_LENGTH)
    return answer if set(_words(answer or "")) <= read else None


def parse_label(response_text: str) -> LabelText:
    for value in reversed(json_values(response_text)):
        if isinstance(value, dict) and "text" in value:
            break
    else:
        return LabelText()
    lines = value["text"] if isinstance(value["text"], list) else [value["text"]]
    read = {word for line in lines for word in _words(_plain(line))}
    return LabelText(brand=_brand(value.get("brand"), read), size=_size(value.get("size"), read))
