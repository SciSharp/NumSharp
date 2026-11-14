"""Generates the split editor of the docs home page (docs/website-src/index.md) and proves every pair in it.

The home page shows a NumPy program beside its NumSharp translation, line for line, with what both print under each.
The first pair is plain HTML (it shows without JavaScript); the "Crazier" button then steps through ten more, ordered
from mild to wild, each a dense real-world program of at most ten lines. The page claims that both sides print the
same text, so every pair is recorded here with its output, and --verify runs both sides and compares them byte for
byte: the Python side under NumPy, the C# side with `dotnet run` against this repository's src/NumSharp.Core.

The script writes everything between the HOME_EXAMPLES markers of the home page, inside the editor's frame: the first
pair's rows and its two terminal strips, then one inert <template data-ns-example> per rung, which
docs/website-src/templates/numsharp/public/home.js reads. Each row holds one line of each program, so a pair must have
the same number of lines on both sides: where one language needs a line the other does not (a closing brace), the other
program carries a blank line there, which keeps the rows aligned on purpose rather than by accident.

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


@dataclass(frozen=True)
class Example:
    """One Python/C# pair of the editor.

    Attributes:
        title: The caption the page shows above the editor for this rung ("Crazy n/10 <title>"); empty for the first
            pair, whose caption is written in the page itself.
        python: The NumPy program, starting with `import numpy as np`.
        csharp: The C# program, starting with its `using` line(s); the same number of lines as the Python program.
        output: What both programs print, without the final newline.
    """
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


EXAMPLES = [
    Example("", program("""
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

    Example("Revenue by region, ranked", program("""
        import numpy as np
        region = np.array(["EU", "US", "EU", "AS", "US", "EU"])
        sales = np.array([120.5, 80.0, 99.9, 45.0, 230.0, 15.5])
        names, idx = np.unique(region, return_inverse=True)
        total = np.bincount(idx, weights=sales)
        share = np.round(100 * total / total.sum(), 1)
        rank = names[np.argsort(-total)]
        print(names, total, share)
        print(f"best: {rank[0]}, ranking: {rank}")
        """), program("""
        using NumSharp;
        var region = np.array(["EU", "US", "EU", "AS", "US", "EU"]);
        var sales = np.array([120.5, 80.0, 99.9, 45.0, 230.0, 15.5]);
        var (names, idx) = np.unique(region, return_inverse: true);
        var total = np.bincount(idx, weights: sales);
        var share = np.round(100 * total / total.sum(), 1);
        var rank = names[np.argsort(-total)];
        Console.WriteLine($"{names} {total} {share}");
        Console.WriteLine($"best: {rank[0]}, ranking: {rank}");
        """), "['AS' 'EU' 'US'] [ 45.  235.9 310. ] [ 7.6 39.9 52.5]\n"
              "best: US, ranking: ['US' 'EU' 'AS']"),

    Example("Buy and sell signals from two moving averages", program("""
        import numpy as np
        price = 100 + np.random.default_rng(3).normal(0, 1.5, 60).cumsum()
        fast = np.convolve(price, np.ones(5) / 5, mode="valid")[15:]
        slow = np.convolve(price, np.ones(20) / 20, mode="valid")
        cross = np.diff(np.sign(fast - slow))
        days = np.flatnonzero(cross) + 20
        side = np.where(cross[cross != 0] > 0, "BUY", "SELL")
        print(np.round(price[-5:], 2))
        print(days, side)
        """), program("""
        using NumSharp;
        var price = 100 + np.random.default_rng(3).normal(0, 1.5, 60).cumsum();
        var fast = np.convolve(price, np.ones(5) / 5, mode: "valid")["15:"];
        var slow = np.convolve(price, np.ones(20) / 20, mode: "valid");
        var cross = np.diff(np.sign(fast - slow));
        var days = np.flatnonzero(cross) + 20;
        var side = np.where(cross[cross != 0] > 0, "BUY", "SELL");
        Console.WriteLine(np.round(price["-5:"], 2));
        Console.WriteLine($"{days} {side}");
        """), "[100.42 100.76  97.02  98.06  98.8 ]\n"
              "[22 40 50 59] ['BUY' 'SELL' 'BUY' 'SELL']"),

    Example("Repair a sensor feed: gaps, spikes and noise", program("""
        import numpy as np
        temp = np.array([21.0, 21.4, np.nan, 22.1, 35.9, np.nan, 23.0])
        t, ok = np.arange(temp.size), ~np.isnan(temp)
        temp = np.interp(t, t[ok], temp[ok])  # fill the gaps
        dev = np.abs(temp - np.median(temp))
        temp[dev > 5 * np.median(dev)] = np.median(temp)  # flatten spikes
        smooth = np.convolve(temp, np.ones(3) / 3, mode="valid")
        print(np.round(temp, 2))
        print(np.round(smooth, 2))
        """), program("""
        using NumSharp;
        var temp = np.array([21.0, 21.4, np.nan, 22.1, 35.9, np.nan, 23.0]);
        var (t, ok) = (np.arange(temp.size), !np.isnan(temp));
        temp = np.interp(t, t[ok], temp[ok]);  // fill the gaps
        var dev = np.abs(temp - np.median(temp));
        temp[dev > 5 * np.median(dev)] = np.median(temp);  // flatten spikes
        var smooth = np.convolve(temp, np.ones(3) / 3, mode: "valid");
        Console.WriteLine(np.round(temp, 2));
        Console.WriteLine(np.round(smooth, 2));
        """), "[21.   21.4  21.75 22.1  22.1  22.1  23.  ]\n"
              "[21.38 21.75 21.98 22.1  22.4 ]"),

    Example("Recommend products by cosine similarity", program("""
        import numpy as np
        R = np.array([[5, 4, 0, 1, 0], [4, 5, 1, 0, 0],
                      [0, 1, 5, 4, 5], [1, 0, 4, 5, 4],
                      [5, 5, 0, 0, 1]])  # users x products
        U = R / np.linalg.norm(R, axis=1, keepdims=True)
        sim = U @ U.T
        np.fill_diagonal(sim, -1)
        peer = sim.argmax(axis=1)  # most similar user
        pick = np.where(R == 0, R[peer], -1).argmax(axis=1)  # best unseen
        print(peer, pick, np.round(sim.max(axis=1), 3))
        """), program("""
        using NumSharp;
        var R = np.array(new[,] {{5, 4, 0, 1, 0}, {4, 5, 1, 0, 0},
                                 {0, 1, 5, 4, 5}, {1, 0, 4, 5, 4},
                                 {5, 5, 0, 0, 1}});  // users x products
        var U = R / np.linalg.norm(R, axis: 1, keepdims: true);
        var sim = U.dot(U.T);
        np.fill_diagonal(sim, -1);
        var peer = sim.argmax(axis: 1);  // most similar user
        var pick = np.where(R == 0, R[peer], -1).argmax(axis: 1);  // best unseen
        Console.WriteLine($"{peer} {pick} {np.round(sim.max(axis: 1), 3)}");
        """), "[4 4 3 2 0] [4 4 0 1 3] [0.972 0.972 0.962 0.962 0.972]"),

    Example("Price an option over a million simulated futures", program("""
        import numpy as np
        S0, K, r, vol, T = 100.0, 110.0, 0.03, 0.25, 0.5  # market data
        z = np.random.default_rng(42).standard_normal(1_000_000)
        ST = S0 * np.exp((r - vol**2 / 2) * T + vol * np.sqrt(T) * z)
        pay = np.exp(-r * T) * np.maximum(ST - K, 0)  # discounted payoff
        price, err = pay.mean(), 1.96 * pay.std() / np.sqrt(z.size)
        itm = 100 * np.mean(ST > K)
        print(f"call {np.round(price, 4)} +/- {np.round(err, 4)}")
        print(f"in the money in {np.round(itm, 1)}% of futures")
        """), program("""
        using NumSharp;
        var (S0, K, r, vol, T) = (100.0, 110.0, 0.03, 0.25, 0.5);  // market data
        var z = np.random.default_rng(42).standard_normal(1_000_000);
        var ST = S0 * np.exp((r - vol * vol / 2) * T + vol * Math.Sqrt(T) * z);
        var pay = Math.Exp(-r * T) * np.maximum(ST - K, 0);  // discounted payoff
        var (price, err) = (pay.mean(), 1.96 * pay.std() / Math.Sqrt(z.size));
        var itm = 100 * np.mean(ST > K);
        Console.WriteLine($"call {np.round(price, 4)} +/- {np.round(err, 4)}");
        Console.WriteLine($"in the money in {np.round(itm, 1)}% of futures");
        """), "call 3.9017 +/- 0.0171\n"
              "in the money in 29.4% of futures"),

    Example("Rank web pages with PageRank", program("""
        import numpy as np
        links = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 0, 0],
                          [1, 0, 0, 1, 1], [0, 0, 1, 0, 1],
                          [0, 0, 0, 1, 0]])  # page i links to j
        M = (links / links.sum(axis=1, keepdims=True)).T
        rank = np.full(5, 1 / 5)
        for _ in range(100):
            rank = 0.15 / 5 + 0.85 * (M @ rank)
        print(np.round(rank, 4), "order:", np.argsort(-rank))
        """), program("""
        using NumSharp;
        var links = np.array(new[,] {{0, 1, 1, 0, 0}, {0, 0, 1, 0, 0},
                                     {1, 0, 0, 1, 1}, {0, 0, 1, 0, 1},
                                     {0, 0, 0, 1, 0}});  // page i links to j
        var M = (links / links.sum(axis: 1, keepdims: true)).T;
        var rank = np.full(5, 1.0 / 5);
        for (int i = 0; i < 100; i++)
            rank = 0.15 / 5 + 0.85 * M.dot(rank);
        Console.WriteLine($"{np.round(rank, 4)} order: {np.argsort(-rank)}");
        """), "[0.1067 0.0754 0.2708 0.3091 0.2381] order: [3 2 4 0 1]"),

    Example("Find two tones buried in noise with an FFT", program("""
        import numpy as np
        fs, rng = 1000, np.random.default_rng(1)  # 1 s at 1 kHz
        w = 2 * np.pi * np.arange(fs) / fs
        wave = np.sin(50 * w) + 0.5 * np.sin(120 * w)  # two tones...
        wave += rng.normal(0, 1.5, fs)  # ...buried in noise
        amp = np.abs(np.fft.rfft(wave)) * 2 / fs
        freq = np.fft.rfftfreq(fs, 1 / fs)
        top = np.argsort(amp)[::-1][:2]
        print(freq[top], np.round(amp[top], 2))
        """), program("""
        using NumSharp;
        var (fs, rng) = (1000, np.random.default_rng(1));  // 1 s at 1 kHz
        var w = 2 * np.pi * np.arange(fs) / fs;
        var wave = np.sin(50 * w) + 0.5 * np.sin(120 * w);  // two tones...
        wave += rng.normal(0, 1.5, fs);  // ...buried in noise
        var amp = np.abs(np.fft.rfft(wave)) * 2 / fs;
        var freq = np.fft.rfftfreq(fs, 1.0 / fs);
        var top = np.argsort(amp)["::-1"][":2"];
        Console.WriteLine($"{freq[top]} {np.round(amp[top], 2)}");
        """), "[ 50. 120.] [1.14 0.55]"),

    Example("Detect edges with a Sobel filter", program("""
        import numpy as np
        yy, xx = np.arange(12)[:, np.newaxis], np.arange(16)
        img = ((xx - 8) ** 2 + (yy - 6) ** 2 < 20) * 1.0  # a disk
        win = np.lib.stride_tricks.sliding_window_view(img, (3, 3))
        sobel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        gx = np.einsum("ijkl,kl->ij", win, sobel)
        gy = np.einsum("ijkl,kl->ij", win, sobel.T)
        print((np.hypot(gx, gy) > 1).astype(int))
        """), program("""
        using NumSharp;
        var (yy, xx) = (np.arange(12)[":, np.newaxis"], np.arange(16));
        var img = (np.square(xx - 8) + np.square(yy - 6) < 20) * 1.0;  // a disk
        var win = np.lib.stride_tricks.sliding_window_view(img, (3, 3));
        var sobel = np.array(new[,] {{1, 0, -1}, {2, 0, -2}, {1, 0, -1}});
        var gx = np.einsum("ijkl,kl->ij", win, sobel);
        var gy = np.einsum("ijkl,kl->ij", win, sobel.T);
        Console.WriteLine((np.hypot(gx, gy) > 1).astype(np.int64));
        """), "[[0 0 0 0 0 1 1 1 1 1 0 0 0 0]\n"
              " [0 0 0 1 1 1 1 1 1 1 1 1 0 0]\n"
              " [0 0 0 1 1 1 1 0 1 1 1 1 0 0]\n"
              " [0 0 1 1 1 0 0 0 0 0 1 1 1 0]\n"
              " [0 0 1 1 1 0 0 0 0 0 1 1 1 0]\n"
              " [0 0 1 1 0 0 0 0 0 0 0 1 1 0]\n"
              " [0 0 1 1 1 0 0 0 0 0 1 1 1 0]\n"
              " [0 0 1 1 1 0 0 0 0 0 1 1 1 0]\n"
              " [0 0 0 1 1 1 1 0 1 1 1 1 0 0]\n"
              " [0 0 0 1 1 1 1 1 1 1 1 1 0 0]]"),

    Example("Segment customers with k-means", program("""
        import numpy as np
        rng = np.random.default_rng(7)
        mid = np.array([[20, 30], [45, 80], [60, 20]])  # age, spend
        X = np.repeat(mid, 60, axis=0) + rng.normal(0, 6, (180, 2))
        C = X[rng.choice(180, 3, replace=False)]
        for _ in range(20):
            label = ((C ** 2).sum(1) - 2 * X @ C.T).argmin(1)
            hot = (label[:, np.newaxis] == np.arange(3)) * 1.0
            C = hot.T @ X / hot.sum(0)[:, np.newaxis]
        print(np.round(C, 1), np.bincount(label))
        """), program("""
        using NumSharp;
        var rng = np.random.default_rng(7);
        var mid = np.array(new[,] {{20, 30}, {45, 80}, {60, 20}});  // age, spend
        var X = np.repeat(mid, 60, axis: 0) + rng.normal(0, 6, (180, 2));
        NDArray C = X[rng.choice(180, 3, replace: false)], label = null;
        for (int i = 0; i < 20; i++) {
            label = (np.square(C).sum(1) - 2 * X.dot(C.T)).argmin(1);
            var hot = (label[":, np.newaxis"] == np.arange(3)) * 1.0;
            C = hot.T.dot(X) / hot.sum(0)[":, np.newaxis"]; }
        Console.WriteLine($"{np.round(C, 1)} {np.bincount(label)}");
        """), "[[18.9 29.4]\n"
              " [59.7 20.2]\n"
              " [44.4 78.8]] [60 60 60]"),

    Example("Train a neural network from scratch", program("""
        import numpy as np
        X = np.random.default_rng(0).uniform(-1, 1, (256, 2))
        y = (X[:, :1] * X[:, 1:] > 0) * 1.0  # signs agree
        W1 = np.random.default_rng(1).normal(0, 1, (2, 32))
        W2 = np.random.default_rng(2).normal(0, 0.1, (32, 1))
        for step in range(2000):
            h = np.maximum(X @ W1, 0); p = 1 / (1 + np.exp(-h @ W2))
            W1 -= X.T @ ((p - y) @ W2.T * (h > 0)) / len(X)
            W2 -= h.T @ (p - y) / len(X)
        print(f"accuracy {100 * np.mean((p > 0.5) == y)}%")
        """), program("""
        using NumSharp;
        var X = np.random.default_rng(0).uniform(-1, 1, (256, 2));
        NDArray y = (X[":, :1"] * X[":, 1:"] > 0) * 1.0, p = y, h;  // signs agree
        var W1 = np.random.default_rng(1).normal(0, 1, (2, 32));
        var W2 = np.random.default_rng(2).normal(0, 0.1, (32, 1));
        for (int step = 0; step < 2000; step++) {
            h = np.maximum(X.dot(W1), 0); p = 1 / (1 + np.exp(-h.dot(W2)));
            W1 -= X.T.dot((p - y).dot(W2.T) * (h > 0)) / X.shape[0];
            W2 -= h.T.dot(p - y) / X.shape[0]; }
        Console.WriteLine($"accuracy {100 * np.mean((p > 0.5) == y)}%");
        """), "accuracy 100.0%"),
]


def check_examples():
    """Refuses a pair the editor cannot show row for row.

    Raises:
        ValueError: When the first pair has a title or a rung has none, a program does not start with its import or
            using line, the two programs of a pair differ in line count, or a pair has more than ten lines.
    """
    for number, example in enumerate(EXAMPLES):
        name = f"example {number} ({example.title or 'the first pair'})"
        if (number == 0) != (example.title == ""):
            raise ValueError(f"{name}: only the first pair has no title")
        if not example.python.startswith("import numpy as np"):
            raise ValueError(f"{name}: the Python program must start with `import numpy as np`")
        if not example.csharp.startswith("using "):
            raise ValueError(f"{name}: the C# program must start with its using line")
        py, cs = example.python.split("\n"), example.csharp.split("\n")
        if len(py) != len(cs):
            raise ValueError(f"{name}: {len(py)} Python lines against {len(cs)} C# lines; pad the shorter with a blank "
                             f"line where the other needs one, so each row pairs a line with its translation")
        if len(py) > 10:
            raise ValueError(f"{name}: {len(py)} lines; a rung holds at most ten")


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


def render_block():
    """The editor's generated content: the first pair, its terminal strips, then one template per rung.

    Returns:
        The HTML lines between the markers, without the markers, ending in a newline; the same bytes for one input.
    """
    first, rungs = EXAMPLES[0], EXAMPLES[1:]
    out = html.escape(first.output, quote=False)
    lines = ["<!-- Generated by tools/gen_home_examples.py from its EXAMPLES; edit the script, then run it. -->",
             '<div class="ns-ed-body" data-ns-body>', *rows(first), "</div>",
             '<div class="ns-ed-run" role="row">'
             f'<div role="cell"><span class="ns-ed-cmd">&gt; python example.py</span><pre data-ns-out>{out}</pre></div>'
             f'<div role="cell"><span class="ns-ed-cmd">&gt; dotnet run</span><pre data-ns-out>{out}</pre></div></div>']
    for example in rungs:
        lines.append(f'<template data-ns-example data-title="{html.escape(example.title)}">')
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
    if not old.startswith("\n"):
        raise ValueError(f"{HOME_EXAMPLES_BEGIN} must end its line in {os.path.relpath(HOME, ROOT)}")
    return f"{head}{HOME_EXAMPLES_BEGIN}\n{block}{HOME_EXAMPLES_END}{tail}"


def run_python():
    """Runs every Python program under this interpreter's NumPy, each in its own process.

    Returns:
        Each program's standard output, with Windows line endings normalized and the final newline removed.

    Raises:
        subprocess.CalledProcessError: When a program fails; its error output is printed first.
    """
    outputs = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for example in EXAMPLES:
        # -I keeps the user's site and the current directory out of the run, so only NumPy's own behavior counts.
        done = subprocess.run([sys.executable, "-I", "-c", example.python], capture_output=True, text=True,
                              encoding="utf-8", env=env)
        if done.returncode:
            print(done.stderr, file=sys.stderr)
            done.check_returncode()
        outputs.append(done.stdout.replace("\r\n", "\n").rstrip("\n"))
    return outputs


def run_csharp():
    """Runs every C# program in one file-based app built against this repository's src/NumSharp.Core.

    Each program becomes a block of its own (its lines after the using line), so names may repeat across programs; the
    using lines are collected once at the top. The app prints SEPARATOR before each program, so the build's own output
    (warnings print to the same stream) is cut off at the first separator.

    Returns:
        Each program's standard output, with Windows line endings normalized and the final newline removed.

    Raises:
        subprocess.CalledProcessError: When the build or the run fails; its output is printed first.
        ValueError: When the run prints a different number of programs than EXAMPLES holds.
    """
    usings, blocks = set(), []
    for example in EXAMPLES:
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
        "#:property NoWarn=" + ";".join(f"NDW{n:03}" for n in range(1, 40)),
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
    if len(parts) != len(EXAMPLES):
        print(text, file=sys.stderr)
        raise ValueError(f"the C# run printed {len(parts)} programs, expected {len(EXAMPLES)}")
    return [part.rstrip("\n") for part in parts]


def verify():
    """Runs every pair in both languages and compares each side with the recorded output.

    Returns:
        The process exit code: 0 when every side of every pair prints its recorded output, 1 otherwise.
    """
    python, csharp = run_python(), run_csharp()
    failures = 0
    for number, (example, py, cs) in enumerate(zip(EXAMPLES, python, csharp)):
        for side, got in (("Python", py), ("C#", cs)):
            if got != example.output:
                failures += 1
                print(f"example {number} ({example.title or 'the first pair'}), {side} side:\n"
                      f"  recorded: {example.output!r}\n  printed:  {got!r}")
    import numpy  # only --verify needs NumPy, so the import stays here
    print(f"{len(EXAMPLES)} pairs, NumPy {numpy.__version__}: "
          + ("every side prints its recorded output" if not failures else f"{failures} side(s) differ"))
    return 1 if failures else 0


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
    print(f"wrote the editor block of {os.path.relpath(HOME, ROOT)} ({len(EXAMPLES)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
