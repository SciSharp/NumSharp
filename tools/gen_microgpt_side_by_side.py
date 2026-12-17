"""Generates microGPT's side-by-side docs page and the README's poster of it, from microgpt.py and microgpt.cs.

examples/gist/karpathy/microgpt.cs is Andrej Karpathy's microgpt.py translated statement for statement onto NumSharp:
his names, his comments, his order, and the same printed output byte for byte (KarpathyMicroGptTests holds it to his
recorded run). This script shows the two files next to each other in two places:

    docs/website-src/docs/microgpt.md
        Both files whole, as a parallel text: one row per group of statements, his lines on the left and the C# lines
        that translate them on the right (each file's own line numbers), a note under the C# wherever it is not a
        literal translation, and what only C# has (its vector helpers, Python's `random`) at the end, where the C# file
        keeps it. The model, Adam, training and inference come first and the setup they run on after them (SECTIONS
        holds the order). The script owns the lines between BLOCK_BEGIN and BLOCK_END; the front matter above them is
        hand-written.
    docs/website-src/images/microgpt-side-by-side-light.png and -dark.png
        The README's poster: four panels (Adam, softmax and rmsnorm, attention, the training step) in GitHub's own code
        colours, one picture per GitHub theme. The README's <picture> shows the one that matches the reader's theme and
        links to the page.

How the rows are paired. SECTIONS lists every row as (Python lines, C# lines, note, placeholder). The two ranges of a
row are written by hand, because which C# lines translate which of his lines is a reading of the code that no diff can
make. To keep that reading in step with the files, the script checks coverage before it writes anything: every
non-blank line of each file belongs to exactly one row, and no two rows of a file overlap. A line added to or removed
from either file therefore stops the script with the lines it can no longer place, instead of silently shifting every
row below it by one.

Colours. Both languages are coloured by role, decided the same way on each side (role(), below): keywords, control
flow, strings, numbers, comments, calls and definitions, types, members and variables. A call is a call in either
language, so a reader can match the two sides by colour as well as by position. The page and the poster take the role
colours from GitHub's light and dark code themes (PALETTES), so the README's picture, GitHub's own code blocks and the
page read alike.

The poster. A panel's rows are aligned statement by statement: a C# line that holds only a brace faces an empty Python
row, so each statement sits on the same line as the one it translates. All panels share one grid, so every Python sheet
and every C# sheet starts and ends at the same x. A headless Google Chrome with a throwaway profile renders the
poster's HTML, and the picture is cropped to its content.

microgpt.py is read from the repository's pinned copy, the interop tests' fixture
test/NumSharp.Tests.Interop/Fixtures/Karpathy/karpathy.microgpt.py; when that file is missing, the script downloads the
pinned raw revision from Karpathy's gist. Either way it refuses a file whose SHA-256 differs from the one
examples/gist/karpathy/sources.json pins, so the page can only ever show the revision the test's recording came from.

Run with Python 3.9 or newer and pygments (`poster` also needs Pillow, Google Chrome and a network connection for the
poster's web fonts):
    python tools/gen_microgpt_side_by_side.py page      rewrite the page's generated block
    python tools/gen_microgpt_side_by_side.py poster    render both poster PNGs into docs/website-src/images
    python tools/gen_microgpt_side_by_side.py check     exit 1 when the rows no longer cover both files, a poster panel
                                                        no longer pairs up, or the page's block differs from a fresh
                                                        render
Options: --py PATH (another copy of the pinned microgpt.py), --chrome PATH (the Chrome executable, for `poster`).
After changing microgpt.cs, run `check`; when it names lines in no row, fix SECTIONS (and PANELS), then run `page` and
`poster` and commit the page and both PNGs with the change.
"""
import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import urllib.request

from pygments.lexers import CSharpLexer, PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KARPATHY = os.path.join(ROOT, "examples", "gist", "karpathy")
CS_PATH = os.path.join(KARPATHY, "microgpt.cs")
# The repository's pinned copy of microgpt.py (the interop tests' fixture, the same bytes sources.json pins).
PY_FIXTURE = os.path.join(ROOT, "test", "NumSharp.Tests.Interop", "Fixtures", "Karpathy", "karpathy.microgpt.py")
# His recorded run (the pinned microgpt.py run unmodified on input.txt); the page's "what both programs print" panel and
# the poster's byte count are read from it, so they can never disagree with what the test compares against.
OUTPUT_PATH = os.path.join(KARPATHY, "microgpt-output.txt")
SOURCES_PATH = os.path.join(KARPATHY, "sources.json")
PAGE_PATH = os.path.join(ROOT, "docs", "website-src", "docs", "microgpt.md")
IMAGES = os.path.join(ROOT, "docs", "website-src", "images")
# One picture per GitHub theme; the README's <picture> names both files, so a rename here needs the README changed too.
POSTER_FILE = "microgpt-side-by-side-{theme}.png"

# The page's generated block sits between these two lines. Everything between them is rewritten by `page`, so a hand
# edit inside is lost; the text names the script so a reader of the Markdown finds where to change it.
BLOCK_BEGIN = ("<!-- microgpt-side-by-side:begin (generated by tools/gen_microgpt_side_by_side.py: edit the script, "
               "not this block) -->")
BLOCK_END = "<!-- microgpt-side-by-side:end -->"

CS_URL = "https://github.com/SciSharp/NumSharp/blob/master/examples/gist/karpathy/microgpt.cs"
FOLDER_URL = "https://github.com/SciSharp/NumSharp/tree/master/examples/gist/karpathy"
TEST_URL = "https://github.com/SciSharp/NumSharp/blob/master/test/NumSharp.Tests/Examples/KarpathyMicroGptTests.cs"

# Measured on 2026-12-15 on Windows 11 x64, one core: the pinned microgpt.py under CPython 3.12.12 ran 126 s (the run
# sources.json records); microgpt.cs as a Release `dotnet run` ran 8.1 s. After the 1,000 Adam steps the two runs'
# parameters differ by at most 6.1e-15 (every parameter compared). These are measurements, not something this script
# can recompute; re-measure before changing them.
PYTHON_TIME = "126 s"
CSHARP_TIME = "8 s"
WEIGHT_GAP_HTML = "6.1 &times; 10<sup>&minus;15</sup>"

# The row map. Each section is (heading id, heading, rows); each row is (his lines, the C# lines, note, placeholder):
# inclusive 1-based line ranges in each file's own numbering. A row with no Python range is C#-only and shows its
# placeholder on the Python side. A note is HTML and explains the C# where it is not a literal translation; it closes
# the C# cell. check_coverage() refuses a map that leaves a non-blank line out or puts a line in two rows.
# The page shows the sections in this tuple's order, which is the owner's, not the files': the model, Adam, the training
# loop and inference first (what a reader comes for), then the setup they run on (the parameters first, then the file's
# header, the dataset, the tokenizer and autograd), and what only C# has last, where the C# file keeps it. The rows of a
# section keep both files' order, and every line number stays its file's own, so the jumps between sections are real.
SECTIONS = (
    ("model", "Define the model architecture", (
        ((92, 93), (50, 51), None, None),
        ((94, 95), (52, 53), "One matrix-vector product instead of a list of dot products.", None),
        ((97, 101), (55, 60), None, None),
        ((103, 106), (62, 66), None, None),
        ((108, 112), (68, 72), None, None),
        ((114, 123), (74, 83), None, None),
        ((124, 126), (84, 86), None, None),
        ((127, 128), (87, 88), "The keys and values so far, stacked into one matrix per head.", None),
        ((129, 131), (89, 91), "The dot products and the weighted sum are matrix products.", None),
        ((132, 134), (92, 95), None, None),
        ((135, 141), (96, 103), None, None),
        ((143, 144), (105, 107), None, None),
    )),
    ("adam", "Let there be Adam", (
        ((146, 149), (109, 112), None, None),
    )),
    ("training", "Repeat in sequence", (
        ((151, 153), (114, 116), None, None),
        ((155, 158), (118, 121), None, None),
        ((160, 168), (123, 132), None, None),
        ((169, 169), (133, 133), "<code>1.0 / n</code>: with two C# integers, <code>1 / n</code> is 0.", None),
        ((171, 172), (135, 136), None, None),
        ((174, 175), (138, 139), None, None),
        ((176, 182), (140, 147), None, None),
        ((184, 184), (149, 150), None, None),
    )),
    ("inference", "Inference", (
        ((186, 188), (152, 154), None, None),
        ((189, 192), (155, 158), None, None),
        ((193, 196), (159, 162), None, None),
        ((197, 200), (163, 168), None, None),
    )),
    ("parameters", "Initialize the parameters", (
        ((74, 79), (31, 36), None, None),
        ((80, 88), (37, 46), None, None),
        ((89, 90), (47, 48), None, None),
    )),
    ("file", "The file", (
        ((1, 7), (1, 5), None, None),
        (None, (6, 8), "Build instructions for <code>dotnet run</code>. C# requires them first, so they cannot move to "
                       "the bottom.", "Python needs none."),
        ((9, 11), (10, 13), "<code>import random</code> is an object here, <code>PythonRandom</code>, at the end of "
                            "the file.", None),
        ((12, 12), (14, 14), None, None),
    )),
    ("dataset", "Let there be a Dataset", (
        ((14, 14), (16, 16), None, None),
        ((15, 18), (17, 20), None, None),
        ((19, 21), (21, 23), None, None),
    )),
    ("tokenizer", "Let there be a Tokenizer", (
        ((23, 27), (25, 29), None, None),
    )),
    ("autograd", "Let there be Autograd", (
        ((29, 31), (170, 171), "C# declares types after the top-level statements, so this class is at lines 170&ndash;"
                               "214 of the C# file. The one change: a Value holds an NDArray (a vector, a matrix or a "
                               "number), not one float.", None),
        ((33, 37), (172, 175), "A local derivative is a function of the node's gradient: a matrix product's derivative "
                               "is not one number per element.", None),
        ((39, 41), (177, 178), None, None),
        ((43, 45), (180, 181), None, None),
        ((47, 50), (183, 186), None, None),
        ((51, 51), (187, 187), None, None),
        ((52, 52), (188, 188), None, None),
        ((53, 53), (189, 190), None, None),
        ((54, 54), (191, 191), None, None),
        ((55, 55), (192, 192), None, None),
        ((56, 56), (193, 194), None, None),
        ((57, 57), (195, 195), None, None),
        ((59, 72), (197, 214), None, None),
    )),
    ("vector", "Only in C#: vector forms and Python's sum", (
        (None, (216, 257), "Used by the rows above: <code>matmul</code> (linear, attention), indexing, slicing, "
                           "<code>sum</code>, <code>stack</code>, <code>concat</code>.",
         "His code does this one number at a time."),
    )),
    ("random", "Only in C#: Python's random", (
        (None, (259, 348), "What <code>import random</code> gives Python, ported from CPython 3.12 so the same seed draws "
                           "the same numbers.", "Python's standard library, imported on line 11."),
    )),
)

# The poster's panels: (heading, his lines, the C# lines). Each pair must line up statement for statement once the C#
# brace lines are set aside (align() refuses one that does not). Adam comes first: the owner's pick, and the panel where
# the two languages look most alike.
PANELS = (
    ("Adam", (174, 182), (138, 147)),
    ("softmax and rmsnorm", (97, 106), (55, 66)),
    ("Attention, one head at a time", (124, 134), (84, 95)),
    ("Forward, loss, backward", (162, 172), (125, 136)),
)
# The widest a poster column may grow, in characters; a longer line wraps with a hanging indent. 84 keeps the poster's
# two columns inside about 1,500 CSS pixels, so it still reads when GitHub shrinks it to the README's width.
POSTER_CAP_CH = 84
# Device pixels per CSS pixel of the poster PNG. GitHub shows the README at about 850 CSS pixels wide, so 1.25 (about
# 1,900 pixels across) stays sharp on a 2x screen while each PNG stays near a quarter of the size a 2x render has.
POSTER_SCALE = 1.25
# The poster's own padding (right, bottom) in CSS pixels: the crop keeps this much beyond the content's bounding box, so
# the four margins match.
POSTER_PAD_RIGHT, POSTER_PAD_BOTTOM = 44, 34

# GitHub's code colours (Primer's light and dark "prettylights" themes) plus the sheet, rule and accent colours around
# them. bg/ink/muted only paint the poster: on the docs page the site's own Bootstrap colours surround the sheets, so
# the page follows the site's light/dark switch. py/cs mark which side is which (Python's yellow, C#'s violet), each
# darkened or lightened to read on its theme.
PALETTES = {
    "light": {
        "bg": "#ffffff", "sheet": "#f6f8fa", "edge": "#d1d9e0", "rule": "#e3e8ee", "hover": "#eef1f4", "hatch": "#e6eaef",
        "ink": "#1f2328", "muted": "#59636e", "faint": "#8c959f",
        "py": "#9a6700", "py-tint": "#fff8c5", "cs": "#8250df", "cs-tint": "#f6f0ff",
        "k": "#cf222e", "kc": "#cf222e", "s": "#0a3069", "n": "#0550ae", "c": "#59636e",
        "f": "#6639ba", "t": "#953800", "m": "#1f2328", "v": "#1f2328",
    },
    "dark": {
        "bg": "#0d1117", "sheet": "#151b23", "edge": "#3d444d", "rule": "#262c36", "hover": "#1b222c", "hatch": "#1f262f",
        "ink": "#e6edf3", "muted": "#9198a1", "faint": "#656c76",
        "py": "#e3b341", "py-tint": "#2c2512", "cs": "#ab7df8", "cs-tint": "#241b38",
        "k": "#ff7b72", "kc": "#ff7b72", "s": "#a5d6ff", "n": "#79c0ff", "c": "#9198a1",
        "f": "#d2a8ff", "t": "#ffa657", "m": "#e6edf3", "v": "#e6edf3",
    },
}
# The palette keys that become CSS custom properties on the docs page (bg/ink/muted are left to the site's theme).
PAGE_TOKENS = ("sheet", "edge", "rule", "hover", "hatch", "faint", "py", "py-tint", "cs", "cs-tint",
               "k", "kc", "s", "n", "c", "f", "t", "m", "v")

# Control-flow keywords get their own role (kc), so a palette may colour `for`/`foreach`/`return` apart from the
# declaring keywords (`def`, `var`, `class`). GitHub's themes give both the same red; other themes do not.
CONTROL_FLOW = frozenset({"for", "foreach", "in", "return", "if", "elif", "else", "while", "break", "continue"})

# A Windows Chrome first, then the names Chrome and Chromium go by on macOS and Linux.
CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
)


class MapError(Exception):
    """The row map or a poster panel no longer matches the files; the message lists every line it cannot place."""


def load_source_pin():
    """Reads microgpt.py's pin (raw URL, revision, SHA-256, gist URL) from examples/gist/karpathy/sources.json.

    Returns:
        dict: the "microgpt" entry of sources.json's "sources" list.

    Raises:
        OSError: sources.json cannot be read.
        KeyError: sources.json has no "microgpt" entry (the example was renamed or the file restructured).
    """
    with open(SOURCES_PATH, encoding="utf-8") as stream:
        sources = json.load(stream)["sources"]
    for source in sources:
        if source.get("key") == "microgpt":
            return source
    raise KeyError(f"{SOURCES_PATH} has no source with key 'microgpt'")


def read_python(pin, local_path):
    """Returns the text of the pinned microgpt.py: a given copy, else the repository's fixture, else a download.

    The SHA-256 is checked on the bytes as they arrive, before any newline normalisation, so a copy that git or an
    editor rewrote with CRLF line ends is refused rather than shown as his file (the fixture is checked out with LF:
    .gitattributes gives it eol=lf).

    Args:
        pin: the sources.json entry from load_source_pin(); its raw_url and sha256 are used.
        local_path: a path to a copy of microgpt.py, or None to read PY_FIXTURE (or, without it, download
            pin["raw_url"]).

    Returns:
        str: the file's text, LF line ends.

    Raises:
        OSError: the copy cannot be read.
        urllib.error.URLError: the download fails (no network, or GitHub refuses).
        ValueError: the bytes are not the pinned revision (SHA-256 mismatch).
    """
    if not local_path and os.path.isfile(PY_FIXTURE):
        local_path = PY_FIXTURE
    if local_path:
        with open(local_path, "rb") as stream:
            data = stream.read()
    else:
        # A plain client name: raw.githubusercontent.com needs no credentials and the request carries none.
        request = urllib.request.Request(pin["raw_url"], headers={"User-Agent": "NumSharp-docs-generator"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != pin["sha256"]:
        raise ValueError(f"microgpt.py has SHA-256 {digest}, but sources.json pins {pin['sha256']} "
                         f"(raw revision {pin['raw_file_revision']}); pass the pinned file with --py")
    return data.decode("utf-8")


def read_text(path):
    """Reads a UTF-8 text file with LF line ends (CRLF folded, so a Windows checkout reads the same as Linux's).

    Args:
        path: the file to read.

    Returns:
        str: its text.

    Raises:
        OSError: the file cannot be read.
        UnicodeDecodeError: the file is not UTF-8.
    """
    with open(path, encoding="utf-8", newline="") as stream:
        return stream.read().replace("\r\n", "\n")


def read_run():
    """Parses his recorded run into what the page and the poster quote from it.

    The recording keeps Python's own record separators: each training step's line ends in "\\r" (print(..., end="\\r")
    overwrites one line on a terminal), the others in "\\n", and the last step's "\\r" meets the inference header's
    leading "\\n" as one "\\r\\n".

    Returns:
        dict: bytes (the recording's size), sha256, head (the three header lines), steps (how many step lines),
        last_step (the last of them), inference (the header above the samples) and samples (the sampled names).

    Raises:
        OSError: the recording cannot be read.
        ValueError: the recording does not have the shape described above.
    """
    with open(OUTPUT_PATH, "rb") as stream:
        data = stream.read()
    records = re.split(r"\r\n|\r|\n", data.decode("utf-8"))
    steps = [r for r in records if r.startswith("step ")]
    samples = [r.split(": ", 1)[1] for r in records if r.startswith("sample ")]
    inference = [r for r in records if r.startswith("--- inference")]
    if len(records) < 4 or not steps or not samples or len(inference) != 1:
        raise ValueError(f"{OUTPUT_PATH} does not look like microgpt.py's output")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "head": records[:3],
            "steps": len(steps), "last_step": steps[-1], "inference": inference[0], "samples": samples}


def role(tokens, index, previous_significant, next_significant):
    """The colour role of one token, decided by the same rules for Python and C#.

    Keywords split into control flow (kc) and the rest (k). Among names: a class declaration's name is a type (t); a
    name followed by "(" is a call or a definition (f); a capitalised name is a type (t); a name after "." is a member
    (m); any other name is a variable (v). The rules look at neighbouring tokens because the two lexers disagree on
    what they call a function or a builtin, and a reader should see `softmax(` coloured the same on both sides.

    Args:
        tokens: the whole file's (token type, text) pairs from a pygments lexer.
        index: the token to classify.
        previous_significant: token index -> the index of the nearest earlier token that is not whitespace.
        next_significant: token index -> the index of the nearest later token that is not whitespace.

    Returns:
        str or None: the role's class name, or None for operators, punctuation and whitespace (drawn in the ink colour).
    """
    token_type, value = tokens[index]
    if token_type in Comment or token_type in String.Doc:
        return "c"
    if token_type in String:
        return "s"
    if token_type in Number:
        return "n"
    if token_type in Keyword or token_type in Operator.Word:
        return "kc" if value in CONTROL_FLOW else "k"
    if token_type in Name.Class:
        # C#'s primary constructor (`class Value(NDArray data, ...)`) puts "(" after the class name; it is still a type.
        return "t"
    if token_type in Name:
        after = tokens[next_significant[index]][1] if index in next_significant else ""
        before = tokens[previous_significant[index]][1] if index in previous_significant else ""
        if after.startswith("("):
            return "f"
        if value[:1].isupper():
            return "t"
        if before == ".":
            return "m"
        return "v"
    return None


def highlight(text, lexer):
    """Colours a whole file by role and splits it into lines of HTML.

    The file is lexed whole (not line by line) so multi-line tokens such as a docstring keep their type, and so role()
    can see the token after a name even when it opens the next line.

    Args:
        text: the file's text, LF line ends.
        lexer: a pygments lexer built with stripnl=False and ensurenl=False, so lines map one to one.

    Returns:
        list[str]: one HTML string per line of `text` (index 0 is line 1); each coloured token is a
        <span class="ROLE">, and every character is HTML-escaped.

    Raises:
        AssertionError: the lexer added or dropped a line (built without stripnl=False / ensurenl=False).
    """
    tokens = list(lexer.get_tokens(text))
    significant = [i for i, (_, value) in enumerate(tokens) if value.strip()]
    next_significant = dict(zip(significant, significant[1:]))
    previous_significant = dict(zip(significant[1:], significant))
    lines = [[]]
    for index, (_, value) in enumerate(tokens):
        css = role(tokens, index, previous_significant, next_significant)
        # A token may span lines (a docstring, a run of newlines): each of its lines closes its own span.
        for part_index, part in enumerate(value.split("\n")):
            if part_index:
                lines.append([])
            if part:
                escaped = html.escape(part, quote=False)
                lines[-1].append(f'<span class="{css}">{escaped}</span>' if css else escaped)
    rendered = ["".join(parts) for parts in lines]
    assert len(rendered) == len(text.split("\n")), "the lexer changed the line count"
    # A C# 14 file-based app's `#:project` / `#:property` lines predate pygments' C# lexer, which splits them into
    # stray names and keywords. Draw them as an editor does: the directive as a keyword, its argument as a string.
    for number, raw in enumerate(text.split("\n") if isinstance(lexer, CSharpLexer) else ()):
        directive = re.match(r"#:(\w+)(\s+)(.*)$", raw)
        if directive:
            name, space, argument = directive.groups()
            rendered[number] = (f'<span class="k">#:{html.escape(name)}</span>{space}'
                                f'<span class="s">{html.escape(argument, quote=False)}</span>')
    return rendered


def check_coverage(py_lines, cs_lines):
    """Refuses a row map that no longer matches the files: a line outside its file, in two rows, or in none.

    Blank lines may stay outside every row (they separate rows). Any other line must belong to exactly one row of its
    file. A line inserted into either file breaks this for every row below it, which is the point: the rows are line
    numbers, and a silent shift would pair the wrong statements.

    Args:
        py_lines: microgpt.py split on "\\n".
        cs_lines: microgpt.cs split on "\\n".

    Raises:
        MapError: one message listing every problem found, so a shifted file is fixed in one pass.
    """
    problems = []
    for name, lines, ranges in (
            ("microgpt.py", py_lines, [row[0] for _, _, rows in SECTIONS for row in rows if row[0]]),
            ("microgpt.cs", cs_lines, [row[1] for _, _, rows in SECTIONS for row in rows])):
        owner = {}
        for first, last in ranges:
            if not 1 <= first <= last <= len(lines):
                problems.append(f"{name}: rows {first}-{last} fall outside its {len(lines)} lines")
                continue
            for number in range(first, last + 1):
                if number in owner:
                    problems.append(f"{name}: line {number} is in two rows ({owner[number]} and {first}-{last})")
                owner[number] = f"{first}-{last}"
        for number, text in enumerate(lines, 1):
            if text.strip() and number not in owner:
                problems.append(f"{name}: line {number} is in no row: {text.strip()[:70]}")
    if problems:
        raise MapError("the row map no longer matches the files:\n  " + "\n  ".join(problems))


def code_lines(raw, rendered, first, last, language):
    """The page's HTML for lines first..last of one file: numbered rows whose wrapped lines hang under their statement.

    Args:
        raw: the file's lines, for the indentation of each.
        rendered: the file's highlighted lines from highlight().
        first: the first line number, 1-based.
        last: the last line number, inclusive.
        language: "py" or "cs", for the group's accessible name.

    Returns:
        tuple[str, str]: the HTML of the group and the range as text ("12" or "12-15" with an en dash).
    """
    out = []
    for number in range(first, last + 1):
        text = raw[number - 1]
        indent = len(text) - len(text.lstrip(" "))
        # A zero-width space gives an empty line its height; --i is the indentation the hanging indent starts from.
        body = rendered[number - 1] or "&#8203;"
        out.append(f'<div class="mg-ln" style="--i:{indent}"><span class="mg-no" aria-hidden="true">{number}</span>'
                   f'<code>{body}</code></div>')
    label = "Python" if language == "py" else "C#"
    span = f"{first}" if first == last else f"{first}&ndash;{last}"
    return f'<div class="mg-code" role="group" aria-label="{label} lines {span}">' + "".join(out) + "</div>", span


def page_style():
    """The page's stylesheet: every rule scoped under .ns-microgpt, the colours as custom properties per theme.

    The docs site switches themes with data-bs-theme on <html> (DocFX's modern template resolves "auto" to light or dark
    before the page paints), so a [data-bs-theme="dark"] rule is the whole dark mode; no prefers-color-scheme query is
    needed. Class names carry an mg- prefix because Bootstrap styles common names (.row, .code) site-wide.

    Returns:
        str: a <style> element without blank lines (a blank line would end Markdown's raw-HTML block and turn the rest
        of the page into Markdown).
    """
    def tokens(theme):
        """One theme's PAGE_TOKENS as CSS custom-property declarations (--mg-k:#cf222e;...).

        Args:
            theme: "light" or "dark", a key of PALETTES.

        Returns:
            str: the declarations joined with ";" and no trailing ";", ready for a rule's body.
        """
        return ";".join(f"--mg-{key}:{PALETTES[theme][key]}" for key in PAGE_TOKENS)

    css = """
/* A parallel-text edition: his Python on the left sheet, its C# translation on the right, one row per group of
   statements in his order; a note under the C# marks where it is not literal. Code colours are GitHub's, as in the
   README's poster; everything around the sheets takes the site's own theme colours. */
.ns-microgpt{LIGHT;--mg-mono:"JetBrains Mono","Cascadia Mono","SF Mono",Menlo,Consolas,"DejaVu Sans Mono","Liberation Mono",monospace;--mg-muted:var(--bs-secondary-color);display:grid;gap:22px;font-size:15px;line-height:1.55}
[data-bs-theme="dark"] .ns-microgpt{DARK}
/* The page has no table of contents and no "In this article" column, so the code may use a wide screen. */
body:has(.ns-microgpt) .container-xxl{max-width:1680px}
.ns-microgpt a{color:var(--mg-cs);text-underline-offset:2px}
.ns-microgpt :focus-visible{outline:2px solid var(--mg-cs);outline-offset:2px}
.ns-microgpt code{font-family:var(--mg-mono);color:inherit;background:none;padding:0}
.ns-microgpt p code,.ns-microgpt dd code{font-size:.88em}
.ns-microgpt .mg-top{display:grid;gap:22px;grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);align-items:start}
.ns-microgpt .mg-eyebrow{margin:0 0 6px;font-size:11.5px;font-weight:600;line-height:1.3;letter-spacing:.09em;text-transform:uppercase;color:var(--mg-muted)}
.ns-microgpt h1{margin:0;font-size:clamp(1.7rem,1.2rem + 1.6vw,2.35rem);font-weight:600;line-height:1.1;letter-spacing:-.01em;text-wrap:balance}
.ns-microgpt h1 .mg-ext-py{color:var(--mg-py)}
.ns-microgpt h1 .mg-ext-cs{color:var(--mg-cs)}
.ns-microgpt .mg-lead{margin:12px 0 0;max-width:68ch}
.ns-microgpt .mg-run{margin:10px 0 0;max-width:68ch;font-size:14px;color:var(--mg-muted)}
.ns-microgpt .mg-facts{margin:18px 0 0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px 18px;max-width:980px}
.ns-microgpt .mg-facts div{display:grid;gap:2px;align-content:start}
.ns-microgpt .mg-facts dt{font-size:11px;font-weight:600;line-height:1.3;letter-spacing:.08em;text-transform:uppercase;color:var(--mg-muted)}
.ns-microgpt .mg-facts dd{margin:0;font-size:15px;font-weight:600;line-height:1.35;font-variant-numeric:tabular-nums}
.ns-microgpt .mg-facts dd small{display:block;font-size:12.5px;font-weight:400;line-height:1.4;color:var(--mg-muted)}
.ns-microgpt .mg-output{background:var(--mg-sheet);border:1px solid var(--mg-edge);border-radius:10px;padding:14px 16px 12px;display:grid;gap:10px}
.ns-microgpt .mg-output h2{margin:0;font-size:12px;font-weight:600;line-height:1.3;letter-spacing:.08em;text-transform:uppercase;color:var(--mg-muted)}
.ns-microgpt .mg-output pre{margin:0;padding:0;background:none;border:0;font:12.5px/1.55 var(--mg-mono);white-space:pre-wrap;color:inherit}
.ns-microgpt .mg-names{margin:0;padding:0;list-style:none;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px 14px;font:12.5px/1.6 var(--mg-mono)}
.ns-microgpt .mg-names li{display:flex;gap:8px;white-space:nowrap}
.ns-microgpt .mg-names li span{color:var(--mg-faint);font-variant-numeric:tabular-nums;min-width:2ch;text-align:right}
.ns-microgpt .mg-output p{margin:0;font-size:12.5px;color:var(--mg-muted)}
/* The column names stay in view while the rows scroll; the site's own header is sticky (60 px) from 768 px up. */
.ns-microgpt .mg-bar{position:sticky;top:0;z-index:5;background:var(--bs-body-bg);border-bottom:1px solid var(--bs-border-color);display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:14px;padding-block:10px 8px}
@media (min-width:768px){.ns-microgpt .mg-bar{top:60px}}
.ns-microgpt .mg-colname{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;min-width:0}
.ns-microgpt .mg-colname b{font:600 15px/1.2 var(--mg-mono)}
.ns-microgpt .mg-colname.mg-py b{color:var(--mg-py)}
.ns-microgpt .mg-colname.mg-cs b{color:var(--mg-cs)}
.ns-microgpt .mg-colname span{font-size:12.5px;color:var(--mg-muted)}
.ns-microgpt .mg-colname.mg-cs{justify-content:space-between}
.ns-microgpt .mg-colname-text{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.ns-microgpt .mg-toggle{display:inline-flex;align-items:center;gap:6px;margin:0;font-size:12.5px;color:var(--mg-muted);cursor:pointer;user-select:none}
.ns-microgpt .mg-toggle input{accent-color:var(--mg-cs);margin:0}
.ns-microgpt .mg-sec{display:grid;gap:8px}
.ns-microgpt .mg-sec-h{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;padding-top:10px}
.ns-microgpt .mg-sec-h h2{margin:0;font-size:1.08rem;font-weight:600;line-height:1.25;text-wrap:balance}
/* A link to a section (#adam) must land its heading below the sticky column bar, and from 768 px up below the site's
   60 px header as well. [id] outranks DocFX's own "body>main>.content>article [id]" (scroll-margin-top: 60px). */
.ns-microgpt .mg-sec-h h2[id]{scroll-margin-top:64px}
@media (min-width:768px){.ns-microgpt .mg-sec-h h2[id]{scroll-margin-top:118px}}
.ns-microgpt .mg-range{font:12px/1.3 var(--mg-mono);color:var(--mg-faint);font-variant-numeric:tabular-nums}
.ns-microgpt .mg-rows{display:grid}
.ns-microgpt .mg-row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:14px}
.ns-microgpt .mg-cell{background:var(--mg-sheet);min-width:0;border-inline:1px solid var(--mg-edge);border-top:1px solid var(--mg-rule);padding:7px 0;display:grid;align-content:start;gap:6px}
.ns-microgpt .mg-row:first-child .mg-cell{border-top:2px solid var(--mg-edge);border-radius:10px 10px 0 0}
.ns-microgpt .mg-row:first-child .mg-cell.mg-py{border-top-color:var(--mg-py)}
.ns-microgpt .mg-row:first-child .mg-cell.mg-cs{border-top-color:var(--mg-cs)}
.ns-microgpt .mg-row:last-child .mg-cell{border-bottom:1px solid var(--mg-edge);border-radius:0 0 10px 10px}
.ns-microgpt .mg-row:only-child .mg-cell{border-radius:10px}
.ns-microgpt .mg-row:hover .mg-cell{background:var(--mg-hover)}
.ns-microgpt .mg-cell.mg-empty{background:repeating-linear-gradient(135deg,var(--mg-sheet) 0 10px,var(--mg-hatch) 10px 11px)}
.ns-microgpt .mg-row:hover .mg-cell.mg-empty{background:repeating-linear-gradient(135deg,var(--mg-hover) 0 10px,var(--mg-hatch) 10px 11px)}
.ns-microgpt .mg-placeholder{margin:2px 14px;font-size:12.5px;font-style:italic;color:var(--mg-muted);max-width:52ch}
.ns-microgpt .mg-tag{display:none;margin:0 12px;font:600 11px/1.3 var(--mg-mono);letter-spacing:.04em}
.ns-microgpt .mg-cell.mg-py .mg-tag{color:var(--mg-py)}
.ns-microgpt .mg-cell.mg-cs .mg-tag{color:var(--mg-cs)}
.ns-microgpt .mg-chip{justify-self:start;margin:0 12px;padding:1px 7px;border-radius:999px;background:var(--mg-cs-tint);color:var(--mg-cs);font-size:10.5px;font-weight:600;line-height:1.6;letter-spacing:.07em;text-transform:uppercase}
/* Code lines: a number gutter, then the text; a wrapped line hangs (indent + 4) columns in, so the statement it
   continues stays readable. */
.ns-microgpt .mg-code{font:13px/1.6 var(--mg-mono);overflow-x:auto;color:var(--mg-v)}
.ns-microgpt .mg-ln{display:grid;grid-template-columns:4.5ch minmax(0,1fr)}
.ns-microgpt .mg-no{color:var(--mg-faint);text-align:right;padding-right:1.6ch;user-select:none;font-variant-numeric:tabular-nums}
.ns-microgpt .mg-ln code{display:block;font-size:inherit;white-space:pre-wrap;overflow-wrap:anywhere;padding-right:12px;padding-left:calc((var(--i) + 4) * 1ch);text-indent:calc((var(--i) + 4) * -1ch)}
.ns-microgpt:has(#mg-wrap:not(:checked)) .mg-ln code{white-space:pre;overflow-wrap:normal}
.ns-microgpt:has(#mg-wrap:not(:checked)) .mg-ln{grid-template-columns:4.5ch max-content}
.ns-microgpt .k{color:var(--mg-k)}
.ns-microgpt .kc{color:var(--mg-kc)}
.ns-microgpt .s{color:var(--mg-s)}
.ns-microgpt .n{color:var(--mg-n)}
.ns-microgpt .c{color:var(--mg-c)}
.ns-microgpt .f{color:var(--mg-f)}
.ns-microgpt .t{color:var(--mg-t)}
.ns-microgpt .m{color:var(--mg-m)}
.ns-microgpt .v{color:var(--mg-v)}
.ns-microgpt .mg-note{margin:0 12px 2px;padding:7px 10px;border-radius:6px;background:var(--mg-cs-tint);font-size:12.5px;line-height:1.5;max-width:86ch}
.ns-microgpt .mg-note-mark{font-size:10.5px;font-weight:600;line-height:1;letter-spacing:.08em;text-transform:uppercase;color:var(--mg-cs);margin-right:4px}
.ns-microgpt .mg-foot{color:var(--mg-muted);font-size:12.5px;max-width:110ch;display:grid;gap:6px;border-top:1px solid var(--bs-border-color);padding-top:14px}
.ns-microgpt .mg-foot p{margin:0}
/* Narrow screens: each row stacks, his lines above the C#, and every cell names its file and lines. */
@media (max-width:1040px){.ns-microgpt .mg-top{grid-template-columns:minmax(0,1fr)}.ns-microgpt .mg-facts{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:880px){.ns-microgpt .mg-bar{grid-template-columns:minmax(0,1fr)}.ns-microgpt .mg-colname.mg-py,.ns-microgpt .mg-colname.mg-cs .mg-colname-text{display:none}.ns-microgpt .mg-row{grid-template-columns:minmax(0,1fr);row-gap:6px;padding-block:0 10px}.ns-microgpt .mg-row .mg-cell,.ns-microgpt .mg-row:first-child .mg-cell,.ns-microgpt .mg-row:last-child .mg-cell{border:1px solid var(--mg-edge);border-radius:10px}.ns-microgpt .mg-row .mg-cell.mg-py{border-top:2px solid var(--mg-py)}.ns-microgpt .mg-row .mg-cell.mg-cs{border-top:2px solid var(--mg-cs)}.ns-microgpt .mg-tag{display:block}.ns-microgpt .mg-names{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:460px){.ns-microgpt .mg-facts{grid-template-columns:minmax(0,1fr)}}
"""
    return "<style>" + css.replace("LIGHT", tokens("light")).replace("DARK", tokens("dark")).strip("\n") + "\n</style>"


def render_block(py_text, cs_text, pin, run):
    """The page's generated block: its style, the header, the column bar, every section's rows and the provenance.

    Args:
        py_text: microgpt.py's text (the pinned revision).
        cs_text: microgpt.cs's text.
        pin: the sources.json entry (gist URL, raw revision, SHA-256).
        run: his recorded run, from read_run().

    Returns:
        str: the block from BLOCK_BEGIN to BLOCK_END inclusive, with no blank line inside (a blank line would end
        Markdown's raw-HTML block).

    Raises:
        MapError: the row map no longer covers both files (check_coverage()).
        ValueError: microgpt.py no longer sets `temperature` at the top level (the output panel quotes it).
    """
    py_lines = py_text.split("\n")
    cs_lines = cs_text.split("\n")
    check_coverage(py_lines, cs_lines)
    py_html = highlight(py_text, PythonLexer(stripnl=False, ensurenl=False))
    cs_html = highlight(cs_text, CSharpLexer(stripnl=False, ensurenl=False))
    temperature = re.search(r"^temperature = ([0-9.]+)", py_text, re.M)
    if not temperature:
        raise ValueError("microgpt.py no longer sets `temperature = ...` at the top level")
    py_count = len(py_text.rstrip("\n").split("\n"))
    cs_count = len(cs_text.rstrip("\n").split("\n"))
    gist = html.escape(pin["gist_url"])

    names = "".join(f"<li><span>{i}</span>{html.escape(name)}</li>" for i, name in enumerate(run["samples"], 1))
    printed = "\n".join(html.escape(line) for line in run["head"] + [run["last_step"], run["inference"]])
    top = (
        '<div class="mg-top">'
        '<div class="mg-intro">'
        '<p class="mg-eyebrow">NumSharp examples &middot; Python and C#, side by side</p>'
        '<h1 id="microgpt">microgpt<span class="mg-ext-py">.py</span> and microgpt<span class="mg-ext-cs">.cs</span></h1>'
        f'<p class="mg-lead">Andrej Karpathy\'s <a href="{gist}">microgpt.py</a> trains and samples a GPT in '
        f'{py_count} lines of dependency-free Python. <a href="{CS_URL}">microgpt.cs</a> is its C# translation on '
        'NumSharp: each of his statements has its C# statement in the same order, with his names and his comments. '
        'Each row below pairs them. A note marks the places where the C# is not a literal translation.</p>'
        f'<p class="mg-run">Run both from <a href="{FOLDER_URL}">examples/gist/karpathy</a>, which holds his dataset '
        'as <code>input.txt</code>: <code>python microgpt.py</code> (any Python 3, no packages) and '
        '<code>dotnet run microgpt.cs</code> (the .NET 10 SDK).</p>'
        '<dl class="mg-facts">'
        f'<div><dt>Output</dt><dd>Identical<small>{run["bytes"]:,} bytes, sha256 {run["sha256"][:8]}&hellip;</small>'
        '</dd></div>'
        f'<div><dt>Run time</dt><dd>{PYTHON_TIME} &rarr; {CSHARP_TIME}<small>Python, then C#, one core</small></dd>'
        '</div>'
        f'<div><dt>Trained weights</dt><dd>Within {WEIGHT_GAP_HTML}<small>of his, after {run["steps"]:,} Adam steps'
        '</small></dd></div>'
        '<div><dt>One change</dt><dd>Value holds an array<small>a vector or a matrix, not one float</small></dd></div>'
        '</dl>'
        '</div>'
        '<aside class="mg-output" aria-labelledby="mg-out-h">'
        '<h2 id="mg-out-h">What both programs print</h2>'
        f'<pre>{printed}</pre>'
        f'<ol class="mg-names">{names}</ol>'
        f'<p>Each of the {run["steps"]:,} loss lines ends in <code>\\r</code>, so on screen each overwrites the one '
        f'before; the last is shown. The {len(run["samples"])} names are samples, hallucinated by the trained model at '
        f'temperature {temperature.group(1)}.</p>'
        '</aside>'
        '</div>'
    )
    bar = (
        '<div class="mg-bar">'
        f'<div class="mg-colname mg-py"><b>microgpt.py</b><span>Python &middot; Andrej Karpathy &middot; {py_count} '
        'lines</span></div>'
        f'<div class="mg-colname mg-cs"><span class="mg-colname-text"><b>microgpt.cs</b><span>C# 14 + NumSharp '
        f'&middot; {cs_count} lines</span></span>'
        '<label class="mg-toggle" for="mg-wrap"><input type="checkbox" id="mg-wrap" checked> Wrap long lines</label>'
        '</div>'
        '</div>'
    )
    sections = []
    for section_id, title, rows in SECTIONS:
        python_ranges = [row[0] for row in rows if row[0]]
        cs_first = min(row[1][0] for row in rows)
        cs_last = max(row[1][1] for row in rows)
        if python_ranges:
            py_range = f"py {min(r[0] for r in python_ranges)}&ndash;{max(r[1] for r in python_ranges)}"
        else:
            py_range = "py &mdash;"
        parts = [f'<section class="mg-sec" aria-labelledby="{section_id}"><div class="mg-sec-h">'
                 f'<h2 id="{section_id}">{html.escape(title)}</h2>'
                 f'<span class="mg-range">{py_range} &middot; cs {cs_first}&ndash;{cs_last}</span></div>'
                 '<div class="mg-rows">']
        for py_range_row, cs_range_row, note, placeholder in rows:
            if py_range_row:
                block, span = code_lines(py_lines, py_html, *py_range_row, "py")
                py_cell = f'<div class="mg-cell mg-py"><span class="mg-tag">py {span}</span>{block}</div>'
            else:
                py_cell = (f'<div class="mg-cell mg-py mg-empty"><span class="mg-tag">py</span>'
                           f'<p class="mg-placeholder">{placeholder}</p></div>')
            block, span = code_lines(cs_lines, cs_html, *cs_range_row, "cs")
            chip = "" if py_range_row else '<span class="mg-chip">C# only</span>'
            # The note explains the C#, so it closes the C# cell and the right-hand sheet stays one piece.
            note_html = f'<p class="mg-note"><span class="mg-note-mark">Note</span> {note}</p>' if note else ""
            cs_cell = f'<div class="mg-cell mg-cs"><span class="mg-tag">cs {span}</span>{chip}{block}{note_html}</div>'
            parts.append(f'<div class="mg-row">{py_cell}{cs_cell}</div>')
        parts.append("</div></section>")
        sections.append("".join(parts))
    foot = (
        '<div class="mg-foot">'
        f'<p>Python: microgpt.py is Andrej Karpathy\'s, from his gist <a href="{gist}">{html.escape(pin["gist_id"][:8])}'
        f'&hellip;</a> (raw file revision {html.escape(pin["raw_file_revision"][:8])}, sha256 '
        f'{html.escape(pin["sha256"][:8])}&hellip;), shown as published. C#: <a href="{CS_URL}">'
        '<code>examples/gist/karpathy/microgpt.cs</code></a> in NumSharp. Line numbers are each file\'s own. Everything '
        'only C# has sits at the end of the C# file and at the end of this page.</p>'
        f'<p>The NumSharp test <a href="{TEST_URL}"><code>KarpathyMicroGptTests</code></a> compiles microgpt.cs, runs it '
        'beside his dataset (makemore\'s names.txt) and compares everything it prints with his recorded run, character '
        'for character. The trained weights are not bit-identical, because a NumSharp Value sums a whole vector where '
        f'his graph adds one product at a time. The gap stays below {WEIGHT_GAP_HTML}, too small to change a printed '
        'digit or name.</p>'
        '</div>'
    )
    block = "\n".join([BLOCK_BEGIN, page_style(), '<div class="ns-microgpt">', top, bar, *sections, foot, "</div>",
                       BLOCK_END])
    # Markdown ends a raw-HTML block at the first blank line and reads what follows as Markdown (an indented code line
    # would turn into a code block), so the block must not contain one.
    assert "\n\n" not in block and "\n \n" not in block, "the generated block contains a blank line"
    return block


def replace_block(document, block):
    """Puts a freshly rendered block in place of the one between the markers of the page's Markdown.

    Args:
        document: the page's current text.
        block: the new block from render_block(), markers included.

    Returns:
        str: the page's text with the block replaced; the text outside the markers is kept as it is.

    Raises:
        ValueError: the page does not hold exactly one BLOCK_BEGIN followed by one BLOCK_END.
    """
    if document.count(BLOCK_BEGIN) != 1 or document.count(BLOCK_END) != 1 or \
            document.index(BLOCK_BEGIN) > document.index(BLOCK_END):
        raise ValueError(f"{PAGE_PATH} must hold exactly one begin marker followed by one end marker")
    start = document.index(BLOCK_BEGIN)
    end = document.index(BLOCK_END) + len(BLOCK_END)
    return document[:start] + block + document[end:]


def snippet(lines, first, last, lexer):
    """A poster panel's side: lines first..last, de-indented by their common indentation and highlighted by role.

    Args:
        lines: the file's lines.
        first: the first line number, 1-based.
        last: the last line number, inclusive.
        lexer: the pygments lexer class for the file's language.

    Returns:
        list[tuple[int, str, str]]: (line number, de-indented text, highlighted HTML) per line.
    """
    raw = lines[first - 1:last]
    indent = min(len(s) - len(s.lstrip(" ")) for s in raw if s.strip())
    body = "\n".join(s[indent:] if s.strip() else "" for s in raw)
    rendered = highlight(body, lexer(stripnl=False, ensurenl=False))
    return [(first + i, raw[i][indent:] if raw[i].strip() else "", rendered[i]) for i in range(len(raw))]


def align(py, cs, title):
    """Pairs a panel's rows statement by statement: a brace-only C# line faces an empty Python row.

    Args:
        py: the Python side from snippet().
        cs: the C# side from snippet().
        title: the panel's heading, for the error message.

    Returns:
        list[tuple]: (Python entry or None, C# entry or None) per row.

    Raises:
        MapError: the two sides do not pair up (the C# has more statements than his lines, or fewer).
    """
    rows, taken = [], 0
    for entry in cs:
        if entry[1].strip() in ("{", "}"):
            rows.append((None, entry))
        else:
            rows.append((py[taken] if taken < len(py) else None, entry))
            taken += 1
    if taken != len(py):
        raise MapError(f"poster panel '{title}': {len(py)} Python lines face {taken} C# statement lines")
    return rows


def poster_cell(entry, side, edge):
    """One grid cell of a poster panel: a line number and its code, or an empty row facing a C# brace.

    Args:
        entry: (line number, text, HTML) from snippet(), or None for an empty row.
        side: "py" or "cs".
        edge: " first", " last", both or "" (which sheet edges this cell draws).

    Returns:
        str: the cell's HTML.
    """
    if entry is None:
        inner = '<span class="no"></span><code></code>'
    else:
        number, text, rendered = entry
        indent = len(text) - len(text.lstrip(" "))
        inner = f'<span class="no">{number}</span><code style="--i:{indent}">{rendered or "&#8203;"}</code>'
    return f'<div class="cell {side}{edge}">{inner}</div>'


def render_poster_html(py_text, cs_text, run, theme):
    """The poster as a standalone HTML page in one theme's colours.

    Args:
        py_text: microgpt.py's text.
        cs_text: microgpt.cs's text.
        run: his recorded run, from read_run() (the byte count, steps and samples in the header).
        theme: "light" or "dark", a key of PALETTES.

    Returns:
        str: the page. It loads IBM Plex and Space Grotesk from Google Fonts, so rendering needs a network connection.

    Raises:
        MapError: a panel no longer pairs up statement by statement.
    """
    py_lines = py_text.split("\n")
    cs_lines = cs_text.split("\n")
    board = []
    for title, py_range, cs_range in PANELS:
        rows = align(snippet(py_lines, *py_range, PythonLexer), snippet(cs_lines, *cs_range, CSharpLexer), title)
        # Every panel's heading and cells go into ONE grid: the two columns are shared by all panels, so every Python
        # sheet and every C# sheet starts and ends at the same x, and each row keeps one height on both sides.
        cells = []
        for i, (py_entry, cs_entry) in enumerate(rows):
            edge = (" first" if i == 0 else "") + (" last" if i == len(rows) - 1 else "")
            cells.append(poster_cell(py_entry, "py", edge) + poster_cell(cs_entry, "cs", edge))
        board.append(f"<h2>{html.escape(title)}</h2>" + "".join(cells))
    palette = PALETTES[theme]
    variables = ";".join(f"--{key}:{value}" for key, value in palette.items())
    gist = html.escape(load_source_pin()["gist_url"].replace("https://", ""))
    header = textwrap.dedent(f"""\
        <header>
          <h1><span class="py">microgpt.py</span> <span class="and">and</span> <span class="cs">microgpt.cs</span></h1>
          <p>Karpathy's GPT in pure Python (left) and its statement-for-statement C# port on NumSharp (right): same data, same random numbers, the same {run["bytes"]:,} bytes of output.</p>
          <p class="facts"><span><b>Identical output</b> &middot; {run["steps"]:,} training steps, {len(run["samples"])} sampled names</span><span><b>{PYTHON_TIME}</b> Python &middot; <b>{CSHARP_TIME}</b> C# + NumSharp, one core</span><span>Line numbers are each file's own</span><span>microgpt.py: {gist}</span></p>
        </header>""")
    return textwrap.dedent("""\
        <!doctype html>
        <html lang="en"><head><meta charset="utf-8">
        <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,400;0,500;1,400&family=IBM+Plex+Sans:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">
        <style>
        :root { VARIABLES }
        * { box-sizing:border-box; }
        body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 "IBM Plex Sans", "Segoe UI", sans-serif; }
        /* The poster is as wide as its widest panel; the header wraps inside that width instead of setting it. */
        .poster { width:max-content; padding:40px 44px 34px; display:grid; gap:16px; }
        header { contain:inline-size; display:grid; gap:6px; }
        h1 { margin:0; font:600 40px/1.1 "Space Grotesk", "Segoe UI", sans-serif; letter-spacing:-.01em; }
        h1 .py { color:var(--py); } h1 .cs { color:var(--cs); } h1 .and { color:var(--muted); font-weight:500; }
        header p { margin:0; color:var(--muted); font-size:17px; }
        /* One grid for all panels: each column hugs the longest line of any panel, up to the cap; longer lines wrap. */
        .board { display:grid; grid-template-columns:fit-content(CAPch) fit-content(CAPch); column-gap:10px; font:14px/1.58 "IBM Plex Mono", Consolas, monospace; }
        .board h2 { grid-column:1 / -1; margin:16px 0 5px; font:600 13px/1.2 "IBM Plex Sans", sans-serif; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); }
        .board h2:first-child { margin-top:0; }
        .cell { display:grid; grid-template-columns:4ch auto; background:var(--sheet); border-inline:1px solid var(--edge); padding:0 16px 0 4px; color:var(--v); }
        .cell.py { --lang:var(--py); } .cell.cs { --lang:var(--cs); }
        .cell.first { border-top:2px solid var(--lang); border-radius:8px 8px 0 0; padding-top:7px; }
        .cell.last { border-bottom:1px solid var(--edge); border-radius:0 0 8px 8px; padding-bottom:7px; }
        .no { color:var(--faint); text-align:right; padding-right:1.4ch; }
        code { font:inherit; white-space:pre-wrap; overflow-wrap:anywhere; padding-left:calc((var(--i) + 4) * 1ch); text-indent:calc((var(--i) + 4) * -1ch); }
        .k { color:var(--k); } .kc { color:var(--kc); } .s { color:var(--s); } .c { color:var(--c); } .n { color:var(--n); }
        .f { color:var(--f); } .t { color:var(--t); } .m { color:var(--m); } .v { color:var(--v); }
        .facts { display:flex; flex-wrap:wrap; gap:6px 26px; margin:2px 0 0; color:var(--muted); font-size:14px; }
        .facts b { color:var(--ink); font-weight:500; }
        </style></head><body><div class="poster">
        HEADER
        BOARD
        </div></body></html>
        """).replace("VARIABLES", variables).replace("CAPch", f"{POSTER_CAP_CH}ch").replace(
        "HEADER", header).replace("BOARD", '<div class="board">' + "".join(board) + "</div>")


def find_chrome(explicit):
    """Finds a Chrome or Chromium executable for the headless render.

    Args:
        explicit: the --chrome path, or None to search CHROME_CANDIDATES.

    Returns:
        str: a path that exists, or a name found on PATH.

    Raises:
        FileNotFoundError: no Chrome was found (pass --chrome).
    """
    for candidate in ([explicit] if explicit else CHROME_CANDIDATES):
        if os.path.isfile(candidate):
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError("Google Chrome was not found; pass its executable with --chrome")


def render_poster(py_text, cs_text, run, theme, chrome):
    """Renders one theme's poster to docs/website-src/images, cropped to its content.

    Chrome runs headless with a throwaway profile (so the user's own profile, extensions and cookies are never
    touched), into a window taller and wider than the poster; the crop then keeps the content's bounding box plus the
    poster's own right and bottom padding.

    Args:
        py_text: microgpt.py's text.
        cs_text: microgpt.cs's text.
        run: his recorded run, from read_run().
        theme: "light" or "dark".
        chrome: the Chrome executable from find_chrome().

    Returns:
        str: the PNG's path.

    Raises:
        MapError: a panel no longer pairs up.
        subprocess.CalledProcessError: Chrome failed.
        OSError: a file could not be written or read.
        ImportError: Pillow is not installed.
    """
    from PIL import Image, ImageChops  # only `poster` needs Pillow; `page` and `check` run without it

    work = tempfile.mkdtemp(prefix="microgpt-poster-")
    try:
        page_path = os.path.join(work, f"poster-{theme}.html")
        with open(page_path, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(render_poster_html(py_text, cs_text, run, theme))
        raw_png = os.path.join(work, "raw.png")
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        "--no-default-browser-check", f"--user-data-dir={os.path.join(work, 'profile')}",
                        f"--force-device-scale-factor={POSTER_SCALE}", "--window-size=2200,2600",
                        # Time for the web fonts to arrive before the screenshot is taken.
                        "--virtual-time-budget=8000", f"--screenshot={raw_png}",
                        "file:///" + page_path.replace("\\", "/")],
                       check=True, capture_output=True)
        image = Image.open(raw_png).convert("RGB")
        background = image.getpixel((image.width - 2, image.height - 2))
        content = ImageChops.difference(image, Image.new("RGB", image.size, background)).getbbox()
        right = min(image.width, content[2] + round(POSTER_PAD_RIGHT * POSTER_SCALE))
        bottom = min(image.height, content[3] + round(POSTER_PAD_BOTTOM * POSTER_SCALE))
        out_path = os.path.join(IMAGES, POSTER_FILE.format(theme=theme))
        # A 256-colour palette without dithering: the poster is flat colours plus anti-aliased text, so the palette
        # keeps every pixel within a few levels of the render (mean error 0.13 of 255, measured) at about 40% of the
        # bytes of a full-colour PNG, which every README visitor downloads.
        image.crop((0, 0, right, bottom)).quantize(
            colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(out_path, optimize=True)
        image.close()
        return out_path
    finally:
        # Chrome may still hold a profile file for a moment after it exits; a leftover temp folder is harmless.
        shutil.rmtree(work, ignore_errors=True)


def main(argv):
    """Runs one command (page, poster or check) and returns the process exit code.

    Args:
        argv: the command line without the program name.

    Returns:
        int: 0 on success; 1 when `check` finds the page stale or the map broken, or a command cannot complete.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("command", choices=("page", "poster", "check"))
    parser.add_argument("--py", help="another copy of the pinned microgpt.py (default: the repository's test fixture)")
    parser.add_argument("--chrome", help="the Chrome executable for `poster` (default: search the usual places)")
    args = parser.parse_args(argv)
    try:
        pin = load_source_pin()
        py_text = read_python(pin, args.py).replace("\r\n", "\n")
        cs_text = read_text(CS_PATH)
        run = read_run()
        if args.command == "poster":
            chrome = find_chrome(args.chrome)
            for theme in PALETTES:
                print(render_poster(py_text, cs_text, run, theme, chrome))
            return 0
        block = render_block(py_text, cs_text, pin, run)
        # The panels are checked by `page` and `check` too, so a shifted file is caught without rendering pictures.
        for title, py_range, cs_range in PANELS:
            align(snippet(py_text.split("\n"), *py_range, PythonLexer),
                  snippet(cs_text.split("\n"), *cs_range, CSharpLexer), title)
        document = read_text(PAGE_PATH)
        fresh = replace_block(document, block)
        if args.command == "check":
            if fresh != document:
                print(f"{PAGE_PATH} differs from a fresh render: run `python tools/gen_microgpt_side_by_side.py page`",
                      file=sys.stderr)
                return 1
            print("microgpt side-by-side: the rows cover both files and the page is current")
            return 0
        with open(PAGE_PATH, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(fresh)
        print(f"{PAGE_PATH}: {len(block):,} characters, {sum(len(rows) for _, _, rows in SECTIONS)} rows")
        return 0
    except (MapError, ValueError, KeyError, OSError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
