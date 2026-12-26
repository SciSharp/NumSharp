"""Generates the split editor of the docs home page (docs/website-src/index.md) and proves every pair in it.

The home page shows a NumPy program beside its NumSharp translation, line for line, with what both print under each.
The first pair is plain HTML (it shows without JavaScript and belongs to no topic). The rest are grouped into topics:
the editor's "Pick" button opens a ring of up to six topic buttons around itself, picking one shows the topic's first
pair, and the button, now "Crazier", steps through the topic's pairs, mildest first, up to eight of them; after the
last it says "Pick" again. The page claims that both sides print the same text, so every pair is recorded here with its
output, and --verify runs both sides and compares them byte for byte: the Python side under NumPy, the C# side with
`dotnet run` against this repository's src/NumSharp.Core.

The script writes everything between the home-examples markers of the home page, inside the editor's frame after its
tabs: the first pair's rows and its two terminal strips, then one inert <template data-ns-example data-topic
data-title> per topic pair, which docs/website-src/templates/numsharp/public/home.js reads. Each row holds one line of
each program, so a pair must have the same number of lines on both sides: where one language needs a line the other
does not (a closing brace), the other program carries a blank line there, which keeps the rows aligned on purpose
rather than by accident.

Topics are the button labels of the ring, in the order of their first pair in EXAMPLES (the ring's slots: top-left,
top-right, left, right, bottom-left, bottom-right), and each topic's pairs keep their order in EXAMPLES. The limits
check_examples() enforces are the editor's: six topics (the ring's slots), eight pairs per topic, ten lines per program,
a title that keeps the caption on one line on desktop and two on a phone, a topic name that keeps the ring inside a
phone's column, and code lines that fit the widest editor without a scrollbar.

To change a pair, edit EXAMPLES, run --verify (it needs NumPy in the interpreter that runs the script and the .NET 10
SDK, whose `dotnet run` builds file-based apps), then run the script and commit the home page. --verify prints the first
difference of each failing pair and exits 1; a recorded output that drifts with a NumPy release is updated the same way.

Run with Python 3.8 or newer (standard library only, plus NumPy for --verify):
    python tools/gen_home_examples.py             write the editor block of the home page
    python tools/gen_home_examples.py --check     exit 1 when the committed block differs from a fresh render
    python tools/gen_home_examples.py --verify    run every pair in both languages; exit 1 on any output difference
"""
import html
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HOME = os.path.join(ROOT, "docs", "website-src", "index.md")
CORE = os.path.join(ROOT, "src", "NumSharp.Core")
KEY = os.path.join(ROOT, "Open.snk")

# The editor's generated content lives between these two lines of index.md, inside the editor's frame after its tabs;
# everything between them is rewritten on each run. Each marker must stand on a line of its own, exactly once.
HOME_EXAMPLES_BEGIN = "<!-- home-examples:begin -->"
HOME_EXAMPLES_END = "<!-- home-examples:end -->"

# What separates the programs' outputs in one verification run; a line no example prints.
SEPARATOR = "=====ns-home-example====="

# The ring has six slots around the button (home.js RING_SLOTS); a seventh topic would never be offered.
TOPIC_LIMIT = 6

# The pairs one topic holds: "Crazier" steps through at most this many, and the button's meter shows one cell each
# (eight cells fit its face; see main.css .ns-crazier-meter). The owner's figure of 2026-12-03.
TOPIC_SIZE = 8

# The lines one program may have: the editor reserves the tallest pair of a topic, so a longer program would push the
# whole topic's terminal strip down.
LINE_LIMIT = 10

# The characters a code line may have. 74 fit a pane without a scrollbar at the smallest code size of the widest editor
# (1440 px windows and up, a classic 17 px page scrollbar included) in the widest monospace fonts the page's stack
# reaches, Menlo on macOS and DejaVu Sans Mono on Linux (0.602 em per character); 64 fit from 1280 px and 54 everywhere
# side by side, so shorter is better. Measured 2026-12-03: a 76-character line overflowed its pane by 2 px at 1920 px in
# DejaVu Sans Mono, while Windows' Cascadia Mono (0.586 em) and Consolas (0.55 em) still fit it.
CODE_WIDTH_LIMIT = 74

# The characters a title may have: the caption "<topic> k/n <title>" then stays on one line on every desktop width and
# within two lines on a 390 px phone; home.js reserves the tallest caption's height, so a longer one only lowers the
# editor, never moves the button between pairs.
TITLE_LIMIT = 60

# The characters a topic name may have: the ring's two option columns and the button must fit side by side in a
# 390 px phone's column ("Linear algebra", 14, leaves no pixel to spare there).
TOPIC_NAME_LIMIT = 14

# The lines a printed result may have; the editor reserves the tallest result of a topic in both terminals.
OUTPUT_LINE_LIMIT = 10


@dataclass(frozen=True)
class Example:
    """One Python/C# pair of the editor.

    Attributes:
        topic: The label of the ring button that holds this pair; empty for the first pair, which the page shows before
            any pick and which belongs to no topic.
        title: The caption the page shows above the editor for this pair ("<topic> k/n <title>"); empty for the first
            pair, whose caption is written in the page itself.
        python: The NumPy program, starting with `import numpy as np`.
        csharp: The C# program, starting with its `using` line(s); the same number of lines as the Python program.
        output: What both programs print, without the final newline.
    """
    topic: str
    title: str
    python: str
    csharp: str
    output: str


def program(text):
    """A program written as an indented triple-quoted block, as plain lines.

    Args:
        text: The block: a leading newline, then the program's lines, then the closing quotes' indentation.

    Returns:
        The program without blank lines at either end, trailing whitespace, or the common indentation. A blank line
        inside the program stays: it is how a pair aligns a line one language needs and the other does not.
    """
    lines = text.split("\n")
    # The block's first line is empty (the newline after the opening quotes) and its last holds only the closing
    # quotes' indentation; neither is part of the program, and leaving one would add an empty row to the editor.
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    indent = min((len(line) - len(line.lstrip(" ")) for line in lines if line.strip()), default=0)
    return "\n".join(line[indent:].rstrip() for line in lines)


# The first pair, then every topic pair. The topics and their pairs are placeholders (the page's examples of
# 2026-11-21, grouped into six topics) until the owner picks eight pairs per topic.
EXAMPLES = [
    Example("", "", program("""
        import numpy as np
        a = np.arange(12).reshape(3, 4)
        v = a[1:, ::2]  # a view, no copy
        v[0, 0] = 100   # writes through to a
        print(a.sum(axis=0))
        """), program("""
        using NumSharp;
        var a = np.arange(12).reshape(3, 4);
        var v = a["1:, ::2"];  // a view, no copy
        v[0, 0] = 100;         // writes through to a
        Console.WriteLine(a.sum(axis: 0));
        """), "[108  15  18  21]"),

    Example("Arrays", "A slice is a view that writes through", program("""
        import numpy as np
        a = np.arange(12).reshape(3, 4)
        v = a[1:, ::2]  # a view, no copy
        v[0, 0] = 100   # writes through to a
        print(a.sum(axis=0))
        """), program("""
        using NumSharp;
        var a = np.arange(12).reshape(3, 4);
        var v = a["1:, ::2"];  // a view, no copy
        v[0, 0] = 100;         // writes through to a
        Console.WriteLine(a.sum(axis: 0));
        """), "[108  15  18  21]"),

    Example("Arrays", "A multiplication table by broadcasting", program("""
        import numpy as np
        row = np.arange(1, 10)
        table = row[:, np.newaxis] * row
        print(table[6:, 6:])
        """), program("""
        using NumSharp;
        var row = np.arange(1, 10);
        var table = row[":, np.newaxis"] * row;
        Console.WriteLine(table["6:, 6:"]);
        """), "[[49 56 63]\n"
              " [56 64 72]\n"
              " [63 72 81]]"),

    Example("Text", "Rank names by score with argsort", program("""
        import numpy as np
        names = np.array(["Ada", "Bo", "Cy", "Di", "Ed"])
        scores = np.array([88, 92, 79, 95, 60])
        print(names[np.argsort(-scores)][:3])
        """), program("""
        using NumSharp;
        var names = np.array(["Ada", "Bo", "Cy", "Di", "Ed"]);
        var scores = np.array([88, 92, 79, 95, 60]);
        Console.WriteLine(names[np.argsort(-scores)][":3"]);
        """), "['Di' 'Bo' 'Ada']"),

    Example("Text", "FizzBuzz without a loop", program("""
        import numpy as np
        n = np.arange(1, 16)
        fb = n.astype(str)
        fb = np.where(n % 3 == 0, "Fizz", fb)
        fb = np.where(n % 5 == 0, "Buzz", fb)
        fb = np.where(n % 15 == 0, "FizzBuzz", fb)
        print(fb)
        """), program("""
        using NumSharp;
        var n = np.arange(1, 16);
        var fb = n.astype(np.str_);
        fb = np.where(n % 3 == 0, "Fizz", fb);
        fb = np.where(n % 5 == 0, "Buzz", fb);
        fb = np.where(n % 15 == 0, "FizzBuzz", fb);
        Console.WriteLine(fb);
        """), "['1' '2' 'Fizz' '4' 'Buzz' 'Fizz' '7' '8' 'Fizz' 'Buzz' '11' 'Fizz' '13'\n"
              " '14' 'FizzBuzz']"),

    Example("Random", "Seed 42 draws NumPy's exact numbers", program("""
        import numpy as np
        np.random.seed(42)
        hands = np.array(["rock", "paper", "scissors"])
        print(np.random.randint(0, 100, size=8))
        print(np.random.choice(hands, 4))
        """), program("""
        using NumSharp;
        np.random.seed(42);
        var hands = np.array(["rock", "paper", "scissors"]);
        Console.WriteLine(np.random.randint(0, 100, size: 8));
        Console.WriteLine(np.random.choice(hands, 4));
        """), "[51 92 14 71 60 20 82 86]\n"
              "['scissors' 'scissors' 'rock' 'scissors']"),

    Example("Random", "A million random points, the same π", program("""
        import numpy as np
        np.random.seed(7)
        xy = np.random.rand(2, 1_000_000)
        inside = np.square(xy).sum(axis=0) <= 1
        print(4 * inside.mean())
        """), program("""
        using NumSharp;
        np.random.seed(7);
        var xy = np.random.rand(2, 1_000_000);
        var inside = np.square(xy).sum(axis: 0) <= 1;
        Console.WriteLine(4 * inside.mean());
        """), "3.139796"),

    Example("Linear algebra", "Every pairwise distance from one einsum", program("""
        import numpy as np
        pts = np.array([[0, 0], [3, 4], [6, 8]])
        d = pts[:, np.newaxis] - pts
        dist = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        print(dist)
        """), program("""
        using NumSharp;
        var pts = np.array(new[,] { { 0, 0 }, { 3, 4 }, { 6, 8 } });
        var d = pts[":, np.newaxis"] - pts;
        var dist = np.sqrt(np.einsum("ijk,ijk->ij", d, d));
        Console.WriteLine(dist);
        """), "[[ 0.  5. 10.]\n"
              " [ 5.  0.  5.]\n"
              " [10.  5.  0.]]"),

    Example("Linear algebra", "The long-run weather of a Markov chain", program("""
        import numpy as np
        # today sunny or rainy -> odds for tomorrow
        P = np.array([[0.9, 0.1],
                      [0.5, 0.5]])
        print(np.linalg.matrix_power(P, 64)[0])
        """), program("""
        using NumSharp;
        // today sunny or rainy -> odds for tomorrow
        var P = np.array(new[,] { { 0.9, 0.1 },
                                  { 0.5, 0.5 } });
        Console.WriteLine(np.linalg.matrix_power(P, 64)[0]);
        """), "[0.83333333 0.16666667]"),

    Example("Signals", "Find two tones in a signal with an FFT", program("""
        import numpy as np
        t = np.arange(512) / 512
        wave = (np.sin(2 * np.pi * 50 * t)
                + 0.5 * np.sin(2 * np.pi * 120 * t))
        spectrum = np.abs(np.fft.rfft(wave))
        top2 = np.argsort(spectrum)[-2:]
        print(np.sort(top2))
        """), program("""
        using NumSharp;
        var t = np.arange(512) / 512;
        var wave = np.sin(2 * np.pi * 50 * t)
                 + 0.5 * np.sin(2 * np.pi * 120 * t);
        var spectrum = np.abs(np.fft.rfft(wave));
        var top2 = np.argsort(spectrum)["-2:"];
        Console.WriteLine(np.sort(top2));
        """), "[ 50 120]"),

    Example("Simulations", "A glider crosses the Game of Life", program("""
        import numpy as np
        b = np.zeros((6, 6), dtype=int)
        np.put(b, [1, 8, 12, 13, 14], 1)
        for step in range(4):
            n = -b
            for s in np.ndindex(3, 3):
                n += np.roll(b, np.array(s) - 1, (0, 1))
            b = np.where((n == 3) | (b & (n == 2)), 1, 0)

        print(b)
        """), program("""
        using NumSharp;
        var b = np.zeros((6, 6), np.int64);
        np.put(b, new[] { 1, 8, 12, 13, 14 }, 1);
        for (int step = 0; step < 4; step++) {
            var n = -b;
            foreach (var s in np.ndindex(3, 3))
                n += np.roll(b, np.array(s) - 1, new[] { 0, 1 });
            b = np.where((n == 3) | (b & (n == 2)), 1, 0);
        }
        Console.WriteLine(b);
        """), "[[0 0 0 0 0 0]\n"
              " [0 0 1 0 0 0]\n"
              " [0 0 0 1 0 0]\n"
              " [0 1 1 1 0 0]\n"
              " [0 0 0 0 0 0]\n"
              " [0 0 0 0 0 0]]"),

    Example("Simulations", "The Mandelbrot set in complex128", program("""
        import numpy as np
        x = np.linspace(-2.0, 0.5, 26)
        y = np.linspace(-1.0, 1.0, 9)[:, np.newaxis]
        c = x + 1j * y
        z, n = 0 * c, np.zeros(c.shape, dtype=int)
        for _ in range(9):
            z = np.where(np.abs(z) <= 2, z * z + c, z)
            n += np.abs(z) <= 2

        print(n)
        """), program("""
        using NumSharp; using System.Numerics;
        var x = np.linspace(-2.0, 0.5, 26);
        var y = np.linspace(-1.0, 1.0, 9)[":, np.newaxis"];
        var c = x + Complex.ImaginaryOne * y;
        var (z, n) = (0 * c, np.zeros(c.shape, np.int64));
        for (int i = 0; i < 9; i++) {
            z = np.where(np.abs(z) <= 2, z * z + c, z);
            n += np.abs(z) <= 2;
        }
        Console.WriteLine(n);
        """), "[[0 0 0 1 1 1 2 2 2 2 2 2 2 2 3 3 3 4 6 8 9 3 3 2 2 1]\n"
              " [0 0 1 2 2 2 2 2 2 2 2 3 3 3 4 5 6 8 9 9 9 6 5 4 3 2]\n"
              " [0 1 2 2 2 2 2 3 4 4 4 4 5 7 9 9 9 9 9 9 9 9 9 9 6 4]\n"
              " [0 2 3 3 3 4 4 6 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 4]\n"
              " [9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 6 4]\n"
              " [0 2 3 3 3 4 4 6 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 4]\n"
              " [0 1 2 2 2 2 2 3 4 4 4 4 5 7 9 9 9 9 9 9 9 9 9 9 6 4]\n"
              " [0 0 1 2 2 2 2 2 2 2 2 3 3 3 4 5 6 8 9 9 9 6 5 4 3 2]\n"
              " [0 0 0 1 1 1 2 2 2 2 2 2 2 2 3 3 3 4 6 8 9 3 3 2 2 1]]"),
]


def topics(examples):
    """The topics of some pairs, in the order of each topic's first pair.

    Args:
        examples: The pairs, the first (topicless) one included.

    Returns:
        A dict from each topic's name to its pairs, in their order in `examples`; the first pair is in none.
    """
    grouped = {}
    for example in examples[1:]:
        grouped.setdefault(example.topic, []).append(example)
    return grouped


def check_examples(examples=None):
    """Refuses a pair, a topic or a page the editor cannot show as designed.

    Args:
        examples: The pairs to check; EXAMPLES when omitted.

    Raises:
        ValueError: When the first pair has a topic or a title, or a topic pair lacks either; a program does not start
            with its import or using line; the two programs of a pair differ in line count; a program has more than
            LINE_LIMIT lines or a code line more than CODE_WIDTH_LIMIT characters; a title, a topic name or a result
            outgrows TITLE_LIMIT, TOPIC_NAME_LIMIT or OUTPUT_LINE_LIMIT; a result holds an empty line (in the page it
            would end DocFX's raw-HTML block, and the rest of the editor would render as Markdown); or the page holds
            more than TOPIC_LIMIT topics or a topic more than TOPIC_SIZE pairs.
    """
    examples = EXAMPLES if examples is None else examples
    if not examples:
        raise ValueError("EXAMPLES is empty: the page needs at least its first pair")
    for number, example in enumerate(examples):
        name = f"example {number} ({example.title or 'the first pair'})"
        if number == 0:
            if example.topic or example.title:
                raise ValueError(f"{name}: the first pair belongs to no topic and has no title (the page writes its "
                                 f"caption)")
        elif not example.topic or not example.title:
            raise ValueError(f"{name}: every pair after the first needs a topic and a title")
        if not example.python.startswith("import numpy as np"):
            raise ValueError(f"{name}: the Python program must start with `import numpy as np`")
        if not example.csharp.startswith("using "):
            raise ValueError(f"{name}: the C# program must start with its using line")
        py, cs = example.python.split("\n"), example.csharp.split("\n")
        if len(py) != len(cs):
            raise ValueError(f"{name}: {len(py)} Python lines against {len(cs)} C# lines; pad the shorter with a blank "
                             f"line where the other needs one, so each row pairs a line with its translation")
        if len(py) > LINE_LIMIT:
            raise ValueError(f"{name}: {len(py)} lines; a pair holds at most {LINE_LIMIT}")
        for line in py + cs:
            if len(line) > CODE_WIDTH_LIMIT:
                raise ValueError(f"{name}: a code line of {len(line)} characters (at most {CODE_WIDTH_LIMIT} fit a "
                                 f"pane without a scrollbar): {line!r}")
        if len(example.title) > TITLE_LIMIT:
            raise ValueError(f"{name}: a title of {len(example.title)} characters; at most {TITLE_LIMIT}")
        if len(example.topic) > TOPIC_NAME_LIMIT:
            raise ValueError(f"{name}: topic {example.topic!r} has {len(example.topic)} characters; at most "
                             f"{TOPIC_NAME_LIMIT} fit the ring on a phone")
        printed = example.output.split("\n")
        if len(printed) > OUTPUT_LINE_LIMIT:
            raise ValueError(f"{name}: prints {len(printed)} lines; at most {OUTPUT_LINE_LIMIT}")
        if any(not line.strip() for line in printed):
            raise ValueError(f"{name}: prints an empty line, which would end the page's raw-HTML block in DocFX's "
                             f"Markdown; print something on it")
    grouped = topics(examples)
    if len(grouped) > TOPIC_LIMIT:
        raise ValueError(f"{len(grouped)} topics ({', '.join(grouped)}); the ring has {TOPIC_LIMIT} slots")
    for topic, pairs in grouped.items():
        if len(pairs) > TOPIC_SIZE:
            raise ValueError(f"topic {topic!r} holds {len(pairs)} pairs; at most {TOPIC_SIZE}")


def rows(example):
    """The editor rows of one pair: one line of each language per row.

    Args:
        example: The pair.

    Returns:
        The rows as HTML lines.
    """
    py, cs = example.python.split("\n"), example.csharp.split("\n")
    return [f'<div class="ns-ed-row" role="row"><code role="cell">{html.escape(a, quote=False)}</code>'
            f'<code role="cell">{html.escape(b, quote=False)}</code></div>' for a, b in zip(py, cs)]


def render_block(examples=None):
    """The editor's generated content: the first pair, its terminal strips, then one template per topic pair.

    Args:
        examples: The pairs to render; EXAMPLES when omitted.

    Returns:
        The HTML lines between the markers, without the markers, ending in a newline; the same bytes for one input.
    """
    examples = EXAMPLES if examples is None else examples
    first, rest = examples[0], examples[1:]
    out = html.escape(first.output, quote=False)
    lines = ["<!-- Generated by tools/gen_home_examples.py from its EXAMPLES; edit the script, then run it. Each "
             "template's data-topic is the label of its button in the ring around \"Pick\": topics take the ring's "
             "slots in the order of their first template (top-left, top-right, left, right, bottom-left, "
             "bottom-right), and \"Crazier\" steps through a topic's templates in document order. -->",
             '<div class="ns-ed-body" data-ns-body>', *rows(first), "</div>",
             '<div class="ns-ed-run" role="row">'
             f'<div role="cell"><span class="ns-ed-cmd">&gt; python example.py</span><pre data-ns-out>{out}</pre></div>'
             f'<div role="cell"><span class="ns-ed-cmd">&gt; dotnet run</span><pre data-ns-out>{out}</pre></div></div>']
    for example in rest:
        lines.append(f'<template data-ns-example data-topic="{html.escape(example.topic)}" '
                     f'data-title="{html.escape(example.title)}">')
        lines.extend(rows(example))
        lines.append(f"<pre data-ns-out>{html.escape(example.output, quote=False)}</pre>")
        lines.append("</template>")
    return "\n".join(lines) + "\n"


def splice_home(text, block):
    """The home page with its editor block replaced by a fresh one.

    Args:
        text: The home page's current Markdown.
        block: The new block (render_block()), which goes between the two marker lines.

    Returns:
        The home page with everything between the markers replaced; the rest of the file is untouched.

    Raises:
        ValueError: When a marker is missing or appears more than once, or the begin marker does not end its line:
            rewriting a guess would destroy hand-written content, so the script stops instead.
    """
    begin, end = text.count(HOME_EXAMPLES_BEGIN), text.count(HOME_EXAMPLES_END)
    if begin != 1 or end != 1:
        raise ValueError(f"{os.path.relpath(HOME, ROOT)} must hold {HOME_EXAMPLES_BEGIN} and {HOME_EXAMPLES_END} "
                         f"exactly once each (found {begin} and {end})")
    head, rest = text.split(HOME_EXAMPLES_BEGIN)
    old, tail = rest.split(HOME_EXAMPLES_END)
    # The block's line ending is the file's (main() converts it); the begin marker must end its own line in either.
    if not old.startswith("\n") and not old.startswith("\r\n"):
        raise ValueError(f"{HOME_EXAMPLES_BEGIN} must end its line in {os.path.relpath(HOME, ROOT)}")
    eol = "\r\n" if old.startswith("\r\n") else "\n"
    return f"{head}{HOME_EXAMPLES_BEGIN}{eol}{block}{HOME_EXAMPLES_END}{tail}"


def run_python(examples):
    """Runs every Python program under this interpreter's NumPy, each in its own process.

    Args:
        examples: The pairs whose Python side runs.

    Returns:
        Each program's standard output, with Windows line endings normalized and the final newline removed.

    Raises:
        subprocess.CalledProcessError: When a program fails; its error output is printed first.
    """
    outputs = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for example in examples:
        # -I keeps the user's site and the current directory out of the run, so only NumPy's own behavior counts.
        done = subprocess.run([sys.executable, "-I", "-c", example.python], capture_output=True, text=True,
                              encoding="utf-8", env=env)
        if done.returncode:
            print(done.stderr, file=sys.stderr)
            done.check_returncode()
        outputs.append(done.stdout.replace("\r\n", "\n").rstrip("\n"))
    return outputs


def run_csharp(examples):
    """Runs every C# program in one file-based app built against this repository's src/NumSharp.Core.

    Each program becomes a block of its own (its lines after the using line), so names may repeat across programs; the
    using lines are collected once at the top. The app prints SEPARATOR before each program, so the build's own output
    (warnings print to the same stream) is cut off at the first separator.

    Args:
        examples: The pairs whose C# side runs.

    Returns:
        Each program's standard output, with Windows line endings normalized and the final newline removed.

    Raises:
        subprocess.CalledProcessError: When the build or the run fails; its output is printed first.
        ValueError: When the run prints a different number of programs than `examples` holds.
    """
    usings, blocks = set(), []
    for example in examples:
        first, *body = example.csharp.split("\n")
        usings.update(part.strip() + ";" for part in first.split(";") if part.strip())
        blocks.append(f'Console.WriteLine("{SEPARATOR}");\n{{\n' + "\n".join(body) + "\n}")
    # The project reference and the signing properties are those a script outside the repository needs; the analyzer
    # warnings NumSharp.Build raises about these short programs are noise here.
    source = "\n".join([
        f"#:project {CORE}",
        "#:property PublishAot=false",
        "#:property SignAssembly=true",
        f"#:property AssemblyOriginatorKeyFile={KEY}",
        "#:property NoWarn=" + ";".join(f"NDW{n:03}" for n in range(1, 100)),
        *sorted(usings), "", *blocks, ""])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "home_examples.cs")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(source)
        done = subprocess.run(["dotnet", "run", "--no-cache", path], capture_output=True, text=True, encoding="utf-8",
                              cwd=folder)
    if done.returncode:
        print(done.stdout, done.stderr, file=sys.stderr)
        done.check_returncode()
    text = done.stdout.replace("\r\n", "\n")
    parts = text.split(SEPARATOR + "\n")[1:]
    if len(parts) != len(examples):
        print(text, file=sys.stderr)
        raise ValueError(f"the C# run printed {len(parts)} programs, expected {len(examples)}")
    return [part.rstrip("\n") for part in parts]


def verify(examples=None):
    """Runs every pair in both languages and compares each side with the recorded output.

    Args:
        examples: The pairs to run; EXAMPLES when omitted.

    Returns:
        The process exit code: 0 when every side of every pair prints its recorded output, 1 otherwise.

    Raises:
        subprocess.CalledProcessError: From run_python() or run_csharp() when a program fails to build or run.
        ValueError: From run_csharp() when the run's output cannot be split into one part per program.
    """
    examples = EXAMPLES if examples is None else examples
    python, csharp = run_python(examples), run_csharp(examples)
    failures = 0
    for number, (example, py, cs) in enumerate(zip(examples, python, csharp)):
        for side, got in (("Python", py), ("C#", cs)):
            if got != example.output:
                failures += 1
                print(f"example {number} ({example.title or 'the first pair'}), {side} side:\n"
                      f"  recorded: {example.output!r}\n  printed:  {got!r}")
    import numpy  # only --verify needs NumPy, so the import stays here
    print(f"{len(examples)} pairs, NumPy {numpy.__version__}: "
          + ("every side prints its recorded output" if not failures else f"{failures} side(s) differ"))
    return 1 if failures else 0


def summary(examples=None):
    """One line per topic: its name, how many of its TOPIC_SIZE pairs it holds, and their titles.

    Args:
        examples: The pairs to summarize; EXAMPLES when omitted.

    Returns:
        The lines, joined with newlines.
    """
    examples = EXAMPLES if examples is None else examples
    return "\n".join(f"  {topic}: {len(pairs)}/{TOPIC_SIZE} - " + "; ".join(pair.title for pair in pairs)
                     for topic, pairs in topics(examples).items())


def main(argv):
    """Writes the home page's editor block, or checks it (--check), or runs every pair (--verify).

    Args:
        argv: The command-line arguments after the script name.

    Returns:
        The process exit code: 0 on success, 1 when --check finds the block out of date or --verify finds a difference.

    Raises:
        ValueError: From check_examples() or splice_home() when a pair or the home page's markers are unusable.
        OSError: When the home page cannot be read or written.
    """
    check_examples()
    if "--verify" in argv:
        return verify()
    with open(HOME, encoding="utf-8", newline="") as f:
        home = f.read()
    # newline="" keeps the file's own line endings outside the block, and the block uses the same ending.
    eol = "\r\n" if "\r\n" in home else "\n"
    fresh = splice_home(home, render_block().replace("\n", eol))
    if "--check" in argv:
        if fresh != home:
            print(f"{os.path.relpath(HOME, ROOT)} is out of date: run python tools/gen_home_examples.py")
            return 1
        print(f"the editor block of {os.path.relpath(HOME, ROOT)} is up to date")
        return 0
    with open(HOME, "w", encoding="utf-8", newline="") as f:
        f.write(fresh)
    print(f"wrote the editor block of {os.path.relpath(HOME, ROOT)} ({len(EXAMPLES)} pairs)\n{summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
