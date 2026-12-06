"""Patent data: reads USPTO weekly grant full-text files (ipgYYMMDD.zip) or the Harvard
USPTO Patent Dataset (HUPD) into records.

A record holds what the evaluation needs, following section VII of the paper: the
specification text standing in for the invention disclosure (summary plus detailed
description), the first independent method claim, and a technology domain from the CPC code.
"""
from __future__ import annotations

import html.entities
import json
import re
import tarfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET

# CPC prefixes for the paper's eight domains. The paper does not list its CPC subclasses;
# this mapping is this project's choice. More specific prefixes are listed first.
DOMAINS = [
    ("Energy Systems", ("H01M", "H02J", "F03D", "F24S", "Y02E")),
    ("Industrial Automation", ("B25J", "G05B")),
    ("Medical Devices", ("A61B", "A61M", "A61F", "A61N")),
    ("Consumer Electronics", ("H04R", "H04N", "A47L", "G09G")),
    ("Telecommunications", ("H04",)),
    ("Computer Science", ("G06",)),
    ("Electrical Engineering", ("H01", "H02", "H03", "H05")),
    ("Mechanical Engineering", ("F16", "F15", "B60", "B62", "F01", "F02")),
]

_METHOD = re.compile(r"^\s*(\d+\s*\.\s*)?(A|An)\s+([\w\-]+\s+){0,3}(method|process)\b", re.I)


@dataclass
class PatentRecord:
    number: str
    title: str
    cpc: str
    domain: str
    disclosure: str          # summary + detailed description, possibly truncated
    method_claim: str        # first independent method claim, as issued
    disclosure_words: int    # length before truncation
    summary_words: int = 0   # the disclosure's first summary_words words are the summary

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def domain_of(cpc: str) -> str | None:
    compact = cpc.replace(" ", "")
    for name, prefixes in DOMAINS:
        if compact.startswith(prefixes):
            return name
    return None


def _text(elem) -> str:
    return " ".join("".join(elem.itertext()).split()) if elem is not None else ""


def _parser() -> ET.XMLParser:
    """A parser that knows the HTML named entities the grant DTD declares."""
    parser = ET.XMLParser()
    parser.entity.update({name: chr(code) for name, code in html.entities.name2codepoint.items()})
    return parser


def _main_cpc(root) -> str:
    c = root.find(".//classifications-cpc/main-cpc/classification-cpc")
    if c is None:
        return ""
    get = lambda tag: (c.findtext(tag) or "").strip()  # noqa: E731
    return f"{get('section')}{get('class')}{get('subclass')}{get('main-group')}/{get('subgroup')}"


def _sections(description) -> tuple[list[str], list[str]]:
    """Paragraphs under the SUMMARY and DETAILED DESCRIPTION headings."""
    summary, detailed, current = [], [], None
    for child in description:
        if child.tag == "heading":
            title = _text(child).upper()
            current = ("summary" if "SUMMARY" in title else
                       "detailed" if "DETAILED DESCRIPTION" in title or "DESCRIPTION OF EMBODIMENTS" in title
                       else None)
        elif child.tag == "p" and current:
            (summary if current == "summary" else detailed).append(_text(child))
    return summary, detailed


def _first_method_claim(root) -> str:
    for claim in root.findall(".//claims/claim"):
        if claim.find(".//claim-ref") is not None:
            continue                     # dependent claim
        text = _text(claim)
        if _METHOD.match(text):
            return re.sub(r"^\d+\s*\.\s*", "", text)
    return ""


def parse_grant(xml: str, max_words: int = 6000) -> PatentRecord | None:
    """One us-patent-grant document; None if it is not usable for the evaluation."""
    # The DOCTYPE stays: with it, expat hands undeclared entities to the parser's table.
    root = ET.fromstring(xml, parser=_parser())
    if root.tag != "us-patent-grant":
        return None
    kind = root.findtext(".//publication-reference/document-id/kind") or ""
    if not kind.startswith("B"):
        return None                      # utility patents only (B1/B2)
    cpc = _main_cpc(root)
    domain = domain_of(cpc)
    claim = _first_method_claim(root)
    description = root.find(".//description")
    if not (domain and claim and description is not None):
        return None
    summary, detailed = _sections(description)
    if not summary or not detailed:
        return None                      # the paper keeps patents with complete specifications
    words = " ".join(summary + detailed).split()
    return PatentRecord(
        number=root.findtext(".//publication-reference/document-id/doc-number") or "",
        title=_text(root.find(".//invention-title")),
        cpc=cpc, domain=domain,
        disclosure=" ".join(words[:max_words]),
        method_claim=claim,
        disclosure_words=len(words),
        summary_words=min(len(" ".join(summary).split()), max_words))


def iter_grant_documents(path: str | Path) -> Iterator[str]:
    """The XML documents concatenated in a weekly grant file (.zip or .xml)."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".xml"))
            raw = z.read(name).decode("utf-8", errors="replace")
    else:
        raw = path.read_text(encoding="utf-8", errors="replace")
    for chunk in raw.split("<?xml ")[1:]:
        yield "<?xml " + chunk


def select(paths: list[str | Path], per_domain: int, max_words: int = 6000) -> list[PatentRecord]:
    """The first `per_domain` usable patents of each domain, in file order."""
    chosen: dict[str, list[PatentRecord]] = {name: [] for name, _ in DOMAINS}
    for path in paths:
        for doc in iter_grant_documents(path):
            try:
                record = parse_grant(doc, max_words)
            except ET.ParseError:
                continue
            if record and len(chosen[record.domain]) < per_domain:
                chosen[record.domain].append(record)
            if all(len(v) >= per_domain for v in chosen.values()):
                break
    return [r for name, _ in DOMAINS for r in chosen[name]]


# ---- Harvard USPTO Patent Dataset (HUPD): one JSON file per application in a .tar.gz ----

# A claim number follows the start of the text or the period that ends the previous claim.
_CLAIM_START = re.compile(r"(?:^\s*|(?<=\.)\s+)(\d{1,3})\s?\.\s+(?=[A-Z])")
_DEPENDENT = re.compile(r"\bclaims?\s+\d+", re.I)


def split_claims(text: str) -> list[str]:
    """The numbered claims of a claim block. A number starts a claim only if it is the next
    number expected, so numbers inside a claim ("step 2. The ...") do not split it."""
    starts, expected = [], 1
    for m in _CLAIM_START.finditer(text):
        if int(m.group(1)) == expected:
            starts.append((m.start(1), m.end()))
            expected += 1
    return [" ".join(text[end:(starts[i + 1][0] if i + 1 < len(starts) else len(text))].split())
            for i, (_, end) in enumerate(starts)]


def _detailed_part(description: str) -> str:
    """The detailed description: the text after its heading, or all of it without one."""
    m = (re.search(r"DETAILED DESCRIPTION(?:[A-Z ,]*[A-Z])?(?=\s+[A-Z][a-z])", description)
         or re.search(r"DETAILED DESCRIPTION", description))
    return description[m.end():] if m else description


def parse_hupd(doc: dict, max_words: int = 6000) -> PatentRecord | None:
    """One HUPD application. It is kept only if it was later granted, falls in one of the
    eight domains, has a summary and a description, and has an independent method claim.
    HUPD holds the claims as filed, not as issued."""
    if doc.get("decision") != "ACCEPTED" or not doc.get("patent_number"):
        return None
    domain = domain_of(doc.get("main_cpc_label") or "")
    summary, description = doc.get("summary") or "", doc.get("full_description") or ""
    if not (domain and summary.strip() and description.strip()):
        return None
    claim = next((c for c in split_claims(doc.get("claims") or "")
                  if _METHOD.match(c) and not _DEPENDENT.search(c[:200])), "")
    if not claim:
        return None
    words = (summary + " " + _detailed_part(description)).split()
    return PatentRecord(
        number=str(doc["patent_number"]), title=" ".join((doc.get("title") or "").split()),
        cpc=doc.get("main_cpc_label") or "", domain=domain,
        disclosure=" ".join(words[:max_words]), method_claim=claim,
        disclosure_words=len(words), summary_words=min(len(summary.split()), max_words))


def iter_hupd(path: str | Path) -> Iterator[dict]:
    """The application documents of a HUPD archive, read without extracting it to disk."""
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".json"):
                yield json.load(tf.extractfile(member))


def select_hupd(path: str | Path, per_domain: int, max_words: int = 6000) -> list[PatentRecord]:
    """The first `per_domain` usable applications of each domain, in archive order."""
    chosen: dict[str, list[PatentRecord]] = {name: [] for name, _ in DOMAINS}
    for doc in iter_hupd(path):
        record = parse_hupd(doc, max_words)
        if record and len(chosen[record.domain]) < per_domain:
            chosen[record.domain].append(record)
        if all(len(v) >= per_domain for v in chosen.values()):
            break
    return [r for name, _ in DOMAINS for r in chosen[name]]


def load_jsonl(path: str | Path) -> list[PatentRecord]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [PatentRecord(**json.loads(line)) for line in lines if line.strip()]
