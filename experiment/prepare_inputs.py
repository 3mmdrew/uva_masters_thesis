"""Convert the three source papers to plain-text model inputs."""

import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "papers"
OUT = ROOT / "data" / "inputs"

DROP = re.compile(
    r"^(acknowledg|author contribution|author information|funding|"
    r"conflicts? of interest|competing interest|declarations?|"
    r"ethics declaration|data availability|code availability|"
    r"supplementary|supporting information|footnotes|associated data|"
    r"publisher|additional information|rights and permissions|"
    r"change history|background information on researchers|abbreviations|"
    r"inline recommendations|similar content|about this article|"
    r"cite this article|share this article)",
    re.I,
)
REFS = re.compile(r"^references?$", re.I)

HYPHENS = {0x2010: "-", 0x2011: "-", 0x2012: "-"}


def clean(s):
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "").translate(HYPHENS)
    return re.sub(r"\s+", " ", s).strip()


def jats_inline(el):
    parts = [el.text or ""]
    for child in el:
        if child.tag == "xref" and child.get("ref-type") in ("bibr", "ref"):
            ref_text = clean("".join(child.itertext()))
            parts.append(f"[{ref_text}]")
        elif child.tag in ("fig", "table-wrap", "disp-formula-group"):
            pass
        elif child.tag in ("disp-formula", "inline-formula"):
            parts.append("[equation]")
        else:
            parts.append(jats_inline(child))
        parts.append(child.tail or "")

    text = clean("".join(parts))
    return text.replace("[[", "[").replace("]]", "]").replace("], [", ", ")


def jats_table(tw):
    label = clean(tw.findtext("label") or "Table")
    cap = tw.find("caption")
    cap_text = jats_inline(cap) if cap is not None else ""
    header = f"[{label}: {cap_text}]".replace(": ]", "]")
    lines = [header]
    for tr in tw.iter("tr"):
        cells = [jats_inline(td) for td in tr if td.tag in ("td", "th")]
        if any(cells):
            lines.append(" | ".join(cells))
    foot = tw.find("table-wrap-foot")
    if foot is not None:
        lines.append(jats_inline(foot))
    return "\n".join(lines)


def jats_blocks(sec, depth, out):
    for child in sec:
        if child.tag == "title":
            continue
        if child.tag == "sec":
            title = clean("".join(child.findtext("title") or ""))
            if DROP.match(title) or REFS.match(title):
                continue
            title_el = child.find("title")
            if title_el is not None:
                prefix = "#" * min(depth + 1, 4)
                out.append(f"{prefix} {jats_inline(title_el)}")
            jats_blocks(child, depth + 1, out)
        elif child.tag == "p":
            txt = jats_inline(child)
            if txt:
                out.append(txt)
            for block in child:
                if block.tag in ("fig", "table-wrap"):
                    jats_blocks_one(block, out)
        elif child.tag in ("fig", "table-wrap"):
            jats_blocks_one(child, out)
        elif child.tag == "list":
            for li in child.iter("list-item"):
                out.append("- " + jats_inline(li))
        elif child.tag in ("disp-quote", "boxed-text"):
            jats_blocks(child, depth, out)


def jats_blocks_one(block, out):
    if block.tag == "fig":
        label = clean(block.findtext("label") or "Figure")
        cap = block.find("caption")
        cap_text = jats_inline(cap) if cap is not None else ""
        out.append(f"[{label}: {cap_text}]")
    else:
        out.append(jats_table(block))


def jats_refs(root):
    refs = []
    for ref in root.iter("ref"):
        label = clean(ref.findtext("label") or "")
        cit = None
        for child in ref:
            if child.tag in ("mixed-citation", "element-citation", "citation"):
                cit = child
                break
        if cit is not None:
            cit_text = clean(" ".join(cit.itertext()))
            if label:
                refs.append(f"[{label}] {cit_text}")
            else:
                refs.append(cit_text)
    return refs


def from_jats(path):
    root = ET.parse(path).getroot()
    title = jats_inline(root.find(".//front//article-title"))
    out = [f"# {title}"]
    for ab in root.findall(".//front//abstract"):
        kind = ab.get("abstract-type")
        heading = "## Key summary points" if kind == "highlights" else "## Abstract"
        out.append(heading)
        jats_blocks(ab, 2, out)
    jats_blocks(root.find(".//body"), 1, out)
    return [b for b in out if b], jats_refs(root)


def html_inline(el):
    for sup in el.find_all("sup"):
        if sup.find("a", attrs={"data-test": "citation-ref"}) is not None:
            nums = re.sub(r",+", ",", clean(sup.get_text(",")))
            sup.replace_with(f" [{nums}]")
    return clean(el.get_text(" "))


def html_table(path, caption):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    lines = [f"[{caption}]"]
    for tr in soup.find("table").find_all("tr"):
        cells = [clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        if any(cells):
            lines.append(" | ".join(cells))
    foot = soup.find(class_=re.compile("c-article-table-footer"))
    if foot is not None:
        lines.append(clean(foot.get_text(" ")))
    return "\n".join(lines)


def from_nature(path, table_paths):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    title = clean(soup.find("h1", class_=re.compile("c-article-title")).get_text(" "))
    out = [f"# {title}"]
    refs = []

    for sec in soup.find_all("section", attrs={"data-title": True}):
        name = sec["data-title"]
        if REFS.match(name):
            raw_refs = [
                clean(li.get_text(" "))
                for li in sec.find_all("p", class_="c-article-references__text")
            ]
            refs = [f"[{i + 1}] {r}" for i, r in enumerate(raw_refs)]
            continue
        if DROP.match(name):
            continue

        out.append(f"## {name}")
        body = sec.find(class_="c-article-section__content") or sec
        tags = ["h3", "h4", "p", "figure", "ul", "ol"]
        for el in body.find_all(tags, recursive=True):
            if el.name in ("h3", "h4"):
                prefix = "### " if el.name == "h3" else "#### "
                out.append(prefix + clean(el.get_text(" ")))
            elif el.name == "p":
                in_nested = el.find_parent(["figure", "li"]) is not None
                in_table = el.find_parent(class_=re.compile("c-article-table")) is not None
                if not in_nested and not in_table:
                    txt = html_inline(el)
                    if txt:
                        out.append(txt)
            elif el.name == "figure":
                cap = el.find("figcaption")
                head = clean(cap.get_text(" ")) if cap else "Figure"
                m = re.match(r"Table (\d+)\s*(.*)", head)
                if m:
                    table_num = int(m.group(1))
                    caption = f"Table {m.group(1)}: {m.group(2)}"
                    out.append(html_table(table_paths[table_num], caption))
                    continue
                desc = el.find(class_=re.compile("c-article-section__figure-description"))
                suffix = " " + html_inline(desc) if desc else ""
                out.append(f"[{head}{suffix}]")
            elif el.name in ("ul", "ol") and not el.find_parent(["figure"]):
                for li in el.find_all("li", recursive=False):
                    out.append("- " + html_inline(li))

    return [b for b in out if b], refs


def write(doc_id, blocks, refs):
    OUT.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(blocks) + "\n"
    (OUT / f"{doc_id}.txt").write_text(body)
    with_refs = body + "\n## References\n\n" + "\n".join(refs) + "\n"
    (OUT / f"{doc_id}.with_refs.txt").write_text(with_refs)
    print(f"{doc_id}: {len(body.split())} words, {len(refs)} references")


if __name__ == "__main__":
    sha_lines = []
    for f in sorted(RAW.iterdir()):
        if f.is_file():
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            sha_lines.append(f"{digest}  {f.name}")
    (OUT / "SOURCES.sha256").write_text("\n".join(sha_lines) + "\n")

    write("social_norms", *from_jats(RAW / "crielaard2020_social_norms.jats.xml"))
    write("emergency_department", *from_jats(RAW / "smeekes2023_emergency.jats.xml"))
    write(
        "depressive_symptoms",
        *from_nature(
            RAW / "uleman2024_depressive.html",
            {
                1: RAW / "uleman2024_table1.html",
                2: RAW / "uleman2024_table2.html",
            },
        ),
    )
