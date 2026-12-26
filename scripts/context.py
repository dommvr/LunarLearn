"""Print chosen sections and entries of docs/PLAN.md and docs/STATUS.md in full.

    python scripts/context.py status:1/intro plan:F6.6 plan:"Faza F6/intro" plan:5.1 --refs
    python scripts/context.py D-189 K-829..K-834 Z-241
    python scripts/context.py status:"Przegląd F6.5N-C"
    python scripts/context.py --list status

What to print:
    D-189, K-829, Z-241   the whole entry, also from docs/archive/
    K-829..K-834          every entry of a range
    plan:TITLE            the section of docs/PLAN.md whose heading starts with TITLE
    status:TITLE          the same for docs/STATUS.md
    plan:TITLE/intro      only the text before the first subsection

TITLE ends at a word boundary: plan:F6.6 is not F6.6a or F6.6-C. --refs adds
every D, K and Z entry that the chosen plan sections mention, with ranges. An
identifier or section that does not exist, or a title that fits more than one
section, is an error: the rest is printed, and the exit code is 1.
"""

import argparse
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
ENTRY = re.compile(r"\|\s*\**([DKZ]-\d+)\**\s*\|")
RANGE = re.compile(r"([DKZ])-(\d+)(?:\s*(?:\.\.|–|-)\s*(?:\1-)?(\d+))?")


def read_entries():
    """Map every identifier to (place, table row). Each entry is one table row."""
    entries = {}
    for path in [DOCS / "STATUS.md", *sorted((DOCS / "archive").glob("*.md"))]:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = ENTRY.match(line)
            if match:
                place = f"{path.relative_to(DOCS.parent).as_posix()}:{number}"
                entries.setdefault(match[1], []).append((place, line))
    return entries


def read_headings(lines):
    """Return (line index, level, title) of the headings outside code blocks."""
    headings, fence = [], None
    for index, line in enumerate(lines):
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and fence is None:
            fence = mark[1]
        elif mark and line.strip().startswith(fence) and not line.strip().strip(fence[0]):
            fence = None
        elif fence is None and (match := re.match(r"(#{1,6})\s+(.*)", line)):
            headings.append((index, len(match[1]), match[2].strip()))
    return headings


def section(document, query):
    """Return (place, text) of the one section whose heading starts with the query."""
    path = DOCS / f"{document.upper()}.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    headings = read_headings(lines)
    title, _, part = query.partition("/")
    if part not in ("", "intro"):
        raise LookupError(f"{document}:{query}: only /intro can follow the title")
    # "F6.6" must not match F6.6a or F6.6-C, and "5" must not match 5.1.
    start = re.compile(re.escape(title.strip()) + r"(?![\w-]|\.\w)", re.I)
    found = [h for h in headings if title.strip() and start.match(h[2])]
    if len(found) != 1:
        near = found or [h for h in headings if title.strip().lower() in h[2].lower()][:8]
        problem = f"{len(found)} sections match" if found else "no such section"
        hint = "".join(f"\n    line {i + 1}: {t}" for i, _, t in near)
        raise LookupError(f"{document}:{query}: {problem}{hint}")
    first, level, _ = found[0]
    limit = 7 if part == "intro" else level
    end = next((i for i, lvl, _ in headings if i > first and lvl <= limit), len(lines))
    return f"docs/{path.name}:{first + 1}", "\n".join(lines[first:end]).rstrip()


def identifiers(text, entries, strict=False):
    """List the identifiers in a text in order and expand ranges such as K-829–K-834."""
    names = []
    for letter, first, last in RANGE.findall(text):
        low, high = int(first), int(last or first)
        if high < low or high - low > 200:
            high = low  # not a range, for example "D-147 - 2 min"
        for number in range(low, high + 1):
            name = f"{letter}-{number:03d}"
            if strict or name in entries:
                names.append(name)
    return list(dict.fromkeys(names))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="*", help="D-189, K-829..K-834, plan:TITLE, status:TITLE")
    parser.add_argument("--refs", action="store_true", help="add the entries that the plan sections mention")
    parser.add_argument("--list", choices=("plan", "status"), help="print the headings with their size")
    args = parser.parse_args(argv)
    if not args.what and not args.list:
        parser.error("say what to print, for example: status:1/intro K-829")

    if args.list:
        lines = (DOCS / f"{args.list.upper()}.md").read_text(encoding="utf-8").splitlines()
        headings = read_headings(lines)
        for (index, level, title), following in zip(headings, [*headings[1:], (len(lines), 0, "")], strict=True):
            size = sum(map(len, lines[index:following[0]]))
            print(f"{index + 1:6} {size:7} {'  ' * (level - 1)}{title}")

    entries, wanted, blocks, errors = read_entries(), [], [], []
    for item in args.what:
        document, colon, query = item.partition(":")
        if colon and document in ("plan", "status"):
            try:
                place, text = section(document, query)
            except LookupError as exc:
                errors.append(str(exc))
                continue
            blocks.append((place, text))
            if args.refs and document == "plan":
                wanted += identifiers(text, entries)
        elif RANGE.fullmatch(item):
            wanted += identifiers(item, entries, strict=True)
        else:
            errors.append(f"{item}: expected D-, K- or Z- and a number, plan:TITLE or status:TITLE")
    for name in dict.fromkeys(wanted):
        if name in entries:
            blocks += entries[name]
        else:
            errors.append(f"{name}: no entry in docs/STATUS.md or docs/archive/")

    for place, text in blocks:
        print(f"--- {place} ({len(text)} characters)\n{text}\n")
    for error in errors:
        print(f"context: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
