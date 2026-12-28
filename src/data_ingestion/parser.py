"""Structure-aware parser for legal acts published by the Sejm ELI API.

The API serves acts as HTML in which every editorial unit (article, paragraph,
section, point) is a separate ``div.unit``. The parser uses that structure instead
of cutting the text every N characters, so each chunk belongs to exactly one
provision and can be cited precisely ("art. 15zq ust. 1").
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lxml import html as lxml_html

from src.data_ingestion.chunking import split_lines

# Elements that carry no legal content or duplicate it (table of contents, footnote
# tooltips, hidden journal references, scripts).
_NOISE_XPATH = (
    "//script|//style|//head|//*[@id='toc']|//*[@id='show-all']"
    "|//*[contains(concat(' ',normalize-space(@class),' '),' gloss-section ')]"
    "|//*[contains(concat(' ',normalize-space(@class),' '),' gloss-link ')]"
    "|//*[contains(concat(' ',normalize-space(@class),' '),' xHidden ')]"
)
_BLOCK_TAGS = {"div", "p", "section", "tr", "li", "ul", "ol", "table", "h1", "h2", "h3", "h4", "br"}
# Titles of omnibus acts run to hundreds of characters and would crowd out the provision.
_MAX_TITLE_CHARS = 160
_GROUPING_UNITS = {"unit_part", "unit_book", "unit_titl", "unit_bran", "unit_chpt", "unit_schp"}
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_CELL_END = "\x1f"
_BARE_MARKER = re.compile(r"^(?:[-–]|\d+[a-z]*[.)]|[a-z]{1,2}\))$")
_CONSOLIDATED = re.compile(r"Tekst jednolity (.+)", re.IGNORECASE)
_CONSOLIDATED_TITLE = re.compile(r"ogłoszenia jednolitego tekstu (.+)", re.IGNORECASE)


@dataclass
class ActInfo:
    """Act-level metadata, taken from the file name and the API listing."""

    publisher: str
    year: int
    pos: int
    title: str = ""
    type: str = ""
    status: str = ""
    promulgation: str = ""

    @property
    def act_id(self) -> str:
        return f"{self.publisher}_{self.year}_{self.pos}"


@dataclass
class Chunk:
    """A searchable fragment of a single provision."""

    chunk_id: str
    act_id: str
    provision_id: str
    label: str
    act_title: str
    section: str
    amends: str
    text: str
    seq: int
    extra: dict = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        """Text that is embedded and indexed: the fragment plus its legal context."""
        title = self.act_title[:_MAX_TITLE_CHARS]
        header = " | ".join(p for p in (title, self.amends, self.section, self.label) if p)
        return f"{header}\n{self.text}"

    def as_dict(self) -> dict:
        return asdict(self)


def _classes(el) -> set[str]:
    return set((el.get("class") or "").split())


def _unit_type(el) -> str | None:
    if not isinstance(el.tag, str):
        return None
    classes = _classes(el)
    if "unit" not in classes:
        return None
    return next((c for c in classes if c.startswith("unit_")), None)


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    return re.sub(r"\s+([.,;:)⁰¹²³⁴⁵⁶⁷⁸⁹])", r"\1", text)


def _table_row(raw: str) -> str:
    """Render cells as "a | b"; an empty cell is kept as "-", because its position matters."""
    cells = [_clean(cell) for cell in raw.split(_CELL_END)][:-1]
    if not any(cells):
        return ""
    if not cells[0]:  # the API puts an empty spacer in the first column
        cells = cells[1:]
    return " | ".join(cell or "-" for cell in cells)


def _is_provision(el) -> bool:
    """Articles are provisions; "§" is one only outside an article (regulations)."""
    kind = _unit_type(el)
    if kind == "unit_arti":
        return True
    return kind == "unit_para" and not any(_unit_type(a) == "unit_arti" for a in el.iterancestors())


def _heading(el) -> str:
    """Heading of a unit. The HTML parser closes ``<h3>`` before a nested ``<p>``, so a
    chapter title may end up in the siblings between ``<h3>`` and the unit body."""
    texts = []
    for child in el:
        if not isinstance(child.tag, str) or "unit-inner" in _classes(child):
            break
        texts.append(child.text_content() + " " + (child.tail or ""))
    return _clean(" ".join(texts))


def _render(el, stop_at_provisions: bool = True) -> list[str]:
    """Render an element to lines, one per editorial unit, leaving out nested provisions."""
    lines: list[str] = [""]

    def newline() -> None:
        if lines[-1].strip():
            lines.append("")

    def walk(node, is_root: bool) -> None:
        if not isinstance(node.tag, str):
            return
        if not is_root and stop_at_provisions and _is_provision(node):
            return
        # A label ("1)") stays on the same line as the text that follows it.
        is_label = node.tag == "h3" and node.getparent() is not None and _unit_type(node.getparent())
        is_unit = _unit_type(node) is not None
        if is_unit or (node.tag in _BLOCK_TAGS and node.tag != "div" and not is_label):
            newline()
        elif node.get("data-template") == "xText" and not _follows_label(node):
            newline()
        lines[-1] += node.text or ""
        for child in node:
            walk(child, False)
            lines[-1] += child.tail or ""
        if node.tag == "td":
            lines[-1] += _CELL_END
        if is_label:
            lines[-1] += " "
        elif is_unit:
            newline()

    def _follows_label(node) -> bool:
        parent = node.getparent()
        return parent is not None and "unit-inner" in _classes(parent) and node.getprevious() is None

    walk(el, True)
    merged: list[str] = []
    for line in (_table_row(raw) if _CELL_END in raw else _clean(raw) for raw in lines):
        if not line:
            continue
        if merged and _BARE_MARKER.match(merged[-1]):
            merged[-1] += " " + line
        else:
            merged.append(line)
    return merged


def _section_path(el) -> str:
    """Names of the enclosing chapters, outermost first."""
    names = []
    for anc in el.iterancestors():
        if _unit_type(anc) in _GROUPING_UNITS:
            heading = _heading(anc)
            if heading:
                names.append(heading)
    return " > ".join(reversed(names))[:160]


def _amended_act(el) -> str:
    """For a provision quoted inside an amending act, name the act it amends."""
    top = None
    for anc in el.iterancestors():
        if _is_provision(anc):
            top = anc
    if top is None:
        return ""
    lines = _render(top)
    match = re.search(r"\b[Ww] ((?:ustawie|rozporządzeniu|uchwale|obwieszczeniu)\b.+)", " ".join(lines[:2]))
    if not match:
        return ""
    name = re.split(r"\s\((?=Dz\.|M\.)|\swprowadza się|\sw art\.|\sw §|\spo art\.", match.group(1))[0]
    return f"zmiana w {name.strip(' :,;')}"[:160]


def _label(el) -> str:
    return _heading(el).rstrip(". ") or (el.get("data-id") or "").replace("_", " ")


def act_display_title(info: ActInfo, part_title: str = "") -> str:
    """Readable title: a consolidated text is shown under the name of the act itself."""
    match = _CONSOLIDATED.search(part_title) or _CONSOLIDATED_TITLE.search(info.title)
    title = match.group(1) if match else info.title
    title = re.sub(
        r"^(ustawy|rozporządzenia)\b",
        lambda m: {"ustawy": "Ustawa", "rozporządzenia": "Rozporządzenie"}[m.group(1)],
        title.strip(),
    )
    return title


def parse_act(html: str, info: ActInfo, max_chars: int = 700) -> list[Chunk]:
    """Split one act into chunks aligned with its articles and paragraphs."""
    root = lxml_html.fromstring(html)
    for node in root.xpath(_NOISE_XPATH):
        if node.getparent() is not None:
            node.drop_tree()
    # "Art. 151<sup>1</sup>" is a different article than "Art. 1511".
    for sup in root.xpath("//sup"):
        if sup.text:
            sup.text = sup.text.strip().translate(_SUPERSCRIPT)
    if not info.title:
        info.title = _clean(" ".join(t.text_content() for t in root.xpath("//h1/span")))

    parts = root.xpath("//section[starts-with(@id,'part_')]") or [root]
    titles = [_clean(" ".join(h.text_content() for h in p.xpath(".//h2[contains(@class,'part')]")[:1])) for p in parts]
    # A consolidated text comes as an attachment to an announcement. The announcement only
    # repeats transitional rules of other acts, which would pollute the search results.
    if any("tekst jednolity" in t.lower() for t in titles):
        keep = [i for i, t in enumerate(titles) if "treść obwieszczenia" not in t.lower()]
        parts, titles = [parts[i] for i in keep], [titles[i] for i in keep]

    chunks: list[Chunk] = []
    used_ids: dict[str, int] = {}

    def add(provision_id: str, label: str, title: str, section: str, amends: str, lines: list[str]) -> None:
        n = used_ids.get(provision_id, 0)
        used_ids[provision_id] = n + 1
        if n:
            provision_id = f"{provision_id}~{n}"
        full_id = f"{info.act_id}#{provision_id}"
        for seq, text in enumerate(split_lines(lines, max_chars)):
            chunks.append(Chunk(f"{full_id}:{seq}", info.act_id, full_id, label, title, section, amends, text, seq))

    for part, part_title in zip(parts, titles):
        part_id = part.get("id") or "part"
        title = act_display_title(info, part_title)
        provisions = [el for el in part.iter("div") if _is_provision(el)]
        for el in provisions:
            lines = _render(el)
            body = " ".join(lines)
            # Skip empty shells: "Art. 5. (uchylony)" carries nothing to retrieve.
            if len(re.sub(r"^(Art\.|§)\s*\S+\s*", "", body)) < 25:
                continue
            add(f"{part_id}/{el.get('id')}", _label(el), title, _section_path(el), _amended_act(el), lines)
        rest = _render(part)
        if sum(map(len, rest)) >= 200 or not provisions:
            is_attachment = "załącznik" in part_title.lower()
            add(f"{part_id}/text", "załącznik" if is_attachment else "treść", title, "", "", rest)
    return chunks


def info_from_filename(path: Path, metadata: dict[str, dict] | None = None) -> ActInfo:
    """Build ActInfo for a ``DU_2020_374.html`` file, enriched with API metadata."""
    publisher, year, pos = path.stem.split("_")
    meta = (metadata or {}).get(path.stem, {})
    return ActInfo(
        publisher=publisher,
        year=int(year),
        pos=int(pos),
        title=meta.get("title", ""),
        type=meta.get("type", ""),
        status=meta.get("status", ""),
        promulgation=meta.get("promulgation", ""),
    )
