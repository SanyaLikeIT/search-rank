import re
import unicodedata
from html.parser import HTMLParser


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = False

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean(value: str | None) -> str:
    if not value:
        return ""
    if "<" in value or "&" in value:
        parser = PlainText()
        parser.feed(value)
        parser.close()
        value = " ".join(parser.parts)
    return " ".join(value.split())


def tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+(?:[.-][^\W_]+)*", value)


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def document(product: dict) -> str:
    return " ".join(product[k] for k in ("title", "brand", "color", "bullet")).strip()
