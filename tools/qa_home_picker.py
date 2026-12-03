"""Browser QA of the docs home page's example picker ("Pick" / "Crazier"), and the eight-per-topic build it can run on.

The picker (docs/website-src/templates/numsharp/public/home.js) must never move under the reader's pointer, open its
ring only for a resting pointer, and step through a topic of up to eight pairs; this script drives it the way readers
do, in headless Chromium with real input (mouse moves and clicks, touch taps, key presses), and prints one named check
per promise, with its evidence.

Two commands:
    python tools/qa_home_picker.py fixture <docs-copy>
        Copy docs/website-src to <docs-copy> with every topic of tools/gen_home_examples.py filled to eight pairs: the
        real pairs first, then synthetic ones that between them hit every limit the generator allows (ten rows,
        74-character code lines, ten printed lines, 60-character titles). The repository's page is never touched.
    python tools/qa_home_picker.py run <url> <out-dir> [--only <scenario>]
        Run every scenario (or one: 1920, 1440, 1280, 1024, 800, touch, touch360, resize, keyboard, reduced, dark)
        against a served build of the page, print the failed checks and the tally, and write every check to
        <out-dir>/qa-results.txt and screenshots of the key states to <out-dir>. Exit 1 when a check fails.

Build and serve with DocFX, then run (the page's scripts are ES modules, which a file:// URL cannot load):
    docfx build <docs-copy or docs/website-src>/docfx.json -o <site>
    python -m http.server 8767 --bind 127.0.0.1 --directory <site>
    python tools/qa_home_picker.py run http://127.0.0.1:8767/index.html <out-dir>

The checks read each topic's size from the page, so they run on any page the generator writes; a topic needs four or
more pairs for the mid-topic checks, which are skipped (and say so) on a smaller one. Requires Python 3.8 or newer and
Playwright for Python (`pip install playwright`, then `python -m playwright install chromium`).
"""
import importlib.util
import json
import os
import shutil
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SITE_SRC = os.path.join(ROOT, "docs", "website-src")

# Every check as (name, passed, evidence), in the order the scenarios ran.
RESULTS = []

# Installed in the page before any input: a log of every change of the ring's data-open attribute, which the state
# probe drains, so an open-and-close between two probes (a flicker) is still seen.
INSTALL = """
(() => {
  document.documentElement.style.scrollBehavior = 'auto';
  window.__ringLog = [];
  const picker = document.querySelector('[data-ns-pick]');
  new MutationObserver(() => window.__ringLog.push([Math.round(performance.now()), picker.hasAttribute('data-open')]))
    .observe(picker, { attributes: true, attributeFilter: ['data-open'] });
})()
"""

# Everything a check compares, read in one evaluation: the picker's state, the boxes that must not move, the code cells
# and results that scroll, the type sizes and reserves home.js sets, and the page's horizontal overflow.
STATE = """
(() => {
  const R = e => { if (!e) return null; const b = e.getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; };
  const picker = document.querySelector('[data-ns-pick]');
  const button = document.querySelector('[data-ns-crazier]');
  const frame = document.querySelector('.ns-ed-frame');
  const cells = [...frame.querySelectorAll('.ns-ed-row code')];
  const pres = [...frame.querySelectorAll('.ns-ed-run [data-ns-out]')];
  const over = e => e.scrollWidth > e.clientWidth + 1;
  const opts = [...document.querySelectorAll('.ns-pick-opt')];
  return {
    hidden: picker.hidden,
    open: picker.hasAttribute('data-open'),
    mode: button.dataset.mode,
    meter: [...document.querySelectorAll('[data-ns-meter] i')].map(i => i.className === 'on' ? 1 : 0).join(''),
    caption: document.querySelector('[data-ns-caption]').textContent,
    button: R(button),
    captionBox: R(document.querySelector('[data-ns-caption]')),
    frame: R(frame),
    run: R(frame.querySelector('.ns-ed-run > div')),
    codeOverflow: cells.filter(over).map(c => c.textContent.length),
    font: frame.style.getPropertyValue('--ns-ed-font'),
    outFont: frame.style.getPropertyValue('--ns-ed-out-font'),
    bodyMin: frame.querySelector('[data-ns-body]').style.minHeight,
    docW: document.documentElement.scrollWidth, vw: innerWidth, vh: innerHeight,
    current: opts.filter(o => o.getAttribute('aria-current') === 'true').map(o => o.textContent),
    optVisible: opts.filter(o => getComputedStyle(o).visibility === 'visible').length,
    optBoxes: opts.map(o => R(o)),
    focus: document.activeElement ? (document.activeElement.className + '|' + (document.activeElement.textContent || '').trim().slice(0, 16)) : '',
    log: window.__ringLog.splice(0),
  };
})()
"""

# Each topic's name (its option's label) and its pair count, counted from the page's templates the way home.js groups
# them (by data-topic, in the order of each topic's first template).
TOPICS_JS = """
(() => {
  const counts = new Map();
  for (const t of document.querySelectorAll('template[data-ns-example]')) {
    const name = (t.dataset.topic || '').trim();
    if (name) counts.set(name, (counts.get(name) || 0) + 1);
  }
  return [...document.querySelectorAll('.ns-pick-opt')].map(o => [o.textContent, counts.get(o.textContent) || 0]);
})()
"""


def check(name, ok, detail=""):
    """Records one named check.

    Args:
        name: What the check promises, prefixed with its scenario.
        ok: Whether the promise held.
        detail: The evidence: measured values, kept short.
    """
    RESULTS.append((name, bool(ok), detail))


def center(box):
    """The center of a box.

    Args:
        box: [left, top, width, height] in CSS px.

    Returns:
        (x, y) of its center.
    """
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def same_box(a, b, tol=0.5):
    """Whether two boxes are the same within a tolerance.

    Args:
        a: [left, top, width, height].
        b: [left, top, width, height].
        tol: The largest difference allowed per number, in CSS px (subpixel layout rounds).

    Returns:
        True when every number differs by at most `tol`.
    """
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def new_page(p, width, height, touch=False, reduced=False, url=None):
    """Opens the page in a fresh browser at one viewport, with the ring log installed and the editor in view.

    Args:
        p: The running Playwright.
        width: The viewport's width in CSS px.
        height: The viewport's height in CSS px.
        touch: Emulate a phone (touch events, mobile viewport).
        reduced: Ask for reduced motion.
        url: The page's URL.

    Returns:
        (browser, page, errors): `errors` collects page errors and console errors as they happen.
    """
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": width, "height": height}, has_touch=touch, is_mobile=touch,
                              reduced_motion="reduce" if reduced else "no-preference")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.goto(url, wait_until="networkidle")
    page.evaluate(INSTALL)
    # The editor high in the viewport, as a reader who scrolled to it sees it; the ring's top row still fits above.
    page.evaluate("document.querySelector('[data-ns-caption]').scrollIntoView({block: 'start'}); window.scrollBy(0, -140)")
    time.sleep(0.4)
    return browser, page, errors


def state(page):
    """The page's state, read in one evaluation; reading it drains the ring log, so each read sees only new changes.

    Args:
        page: The page.

    Returns:
        A dict with the keys STATE builds (open, mode, meter, caption, the boxes, overflow, sizes, log, ...).
    """
    return page.evaluate(STATE)


def rest_on_center(page, seconds=0.5):
    """Moves the mouse away, then onto the button's center in a few steps, and rests there.

    Args:
        page: The page.
        seconds: How long to rest after arriving.
    """
    s = state(page)
    bx, by = center(s["button"])
    page.mouse.move(bx + 260, by + 260)
    time.sleep(0.35)
    page.mouse.move(bx, by, steps=6)
    time.sleep(seconds)


def click_center(page):
    """Clicks the button's center with the mouse: a real press and release where the button is now.

    Args:
        page: The page.
    """
    bx, by = center(state(page)["button"])
    page.mouse.move(bx, by, steps=2)
    page.mouse.down()
    page.mouse.up()


def click_option(page, name):
    """Moves the mouse onto a topic's option and clicks it.

    Args:
        page: The page, with the ring open.
        name: The option's label.
    """
    box = page.locator(".ns-pick-opt", has_text=name).first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=6)
    page.mouse.down()
    page.mouse.up()


def walk(page, tag, topic, count, b0, side_by_side, tap=None):
    """Steps through a topic picked a moment ago, from 1/count to count/count, and checks every step.

    Args:
        page: The page, showing the topic's first pair.
        tag: The scenario's name, for the checks.
        topic: The topic's name.
        count: Its pair count.
        b0: The button's box at load, which must hold at every step.
        side_by_side: Whether the panes stand side by side, where the terminal strip must not move either.
        tap: For touch scenarios, a function that taps the button; None clicks it with the mouse.

    Returns:
        The page's state at the topic's last pair.
    """
    s = state(page)
    cap0, run0, font0 = s["captionBox"], s["run"], s["font"]
    moved, reopened, overflow = [], [], set()
    for step in range(2, count + 1):
        if tap is None:
            click_center(page)
        else:
            tap()
        time.sleep(0.3)
        s = state(page)
        if not same_box(s["button"], b0):
            moved.append(("button", step, s["button"]))
        if not same_box(s["captionBox"], cap0):
            moved.append(("caption", step, s["captionBox"]))
        # Side by side the code body reserves the topic's tallest pair, so the terminal strip stays put; stacked the
        # body dissolves into the frame's column and only the button and the caption must stay.
        if side_by_side and not same_box(s["run"], run0, 0.6):
            moved.append(("terminal", step, s["run"]))
        if s["font"] != font0:
            moved.append(("font", step, s["font"]))
        if s["open"]:
            reopened.append(step)
        overflow.update(s["codeOverflow"])
        want_mode = "step" if step < count else "pick"
        if not (s["caption"].startswith(f"{topic} {step}/{count}") and s["mode"] == want_mode
                and s["meter"] == "1" * step + "0" * (count - step)):
            moved.append(("state", step, s["caption"][:24], s["mode"], s["meter"]))
    check(f"{tag} {topic}: {count - 1} steps reach {count}/{count}; button, caption, font"
          f"{', terminal' if side_by_side else ''} never move", not moved, json.dumps(moved)[:300])
    check(f"{tag} {topic}: the ring never opens while stepping", not reopened, f"{reopened}")
    check(f"{tag} {topic}: no page overflow at {count}/{count}", s["docW"] <= s["vw"], f'{s["docW"]} vs {s["vw"]}')
    if overflow:
        check(f"{tag} {topic}: code lines that scroll at this width (allowed: longer than this width fits)", True,
              f"lengths {sorted(overflow)}")
    return s


def mouse_suite(p, url, out, width, height):
    """The picker by mouse at one desktop or tablet width: load, crossing, resting, every topic walked, the picked
    topic's two behaviors, the hover intent's timing, a click burst and Escape.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder.
        width: The viewport's width.
        height: The viewport's height.
    """
    tag = f"{width}"
    side_by_side = width >= 992
    browser, page, errors = new_page(p, width, height, url=url)
    topics = page.evaluate(TOPICS_JS)
    s0 = state(page)
    b0 = s0["button"]
    check(f"{tag} load: picker shown, says Pick, ring closed", not s0["hidden"] and s0["mode"] == "pick" and not s0["open"],
          s0["mode"])
    check(f"{tag} load: the meter holds one unlit cell per topic", s0["meter"] == "0" * len(topics), s0["meter"])
    check(f"{tag} load: no horizontal page overflow", s0["docW"] <= s0["vw"], f'{s0["docW"]} vs {s0["vw"]}')
    page.screenshot(path=os.path.join(out, f"{tag}-1-load.png"))

    # A pointer crossing the tab bar on its way elsewhere opens nothing.
    fr = s0["frame"]
    bx, by = center(b0)
    for moves in (12, 30):
        page.mouse.move(fr[0] + 30, by + 3)
        time.sleep(0.3)
        state(page)
        page.mouse.move(fr[0] + fr[2] - 30, by + 3, steps=moves)
        time.sleep(0.4)
        s = state(page)
        check(f"{tag} crossing the tab bar ({moves} moves) opens nothing", not s["log"] and not s["open"], json.dumps(s["log"]))

    # Resting on "Pick" opens the ring at once (120 ms of rest), inside the viewport, the button unmoved.
    page.mouse.move(bx + 200, by + 200)
    time.sleep(0.3)
    state(page)
    page.mouse.move(bx, by, steps=5)
    t0 = time.time()
    opened = None
    while time.time() - t0 < 1.0:
        if state(page)["open"]:
            opened = time.time() - t0
            break
        time.sleep(0.02)
    check(f"{tag} resting on Pick opens the ring (< 0.4 s)", opened is not None and opened < 0.4, f"{opened}")
    time.sleep(0.4)
    s = state(page)
    inside = all(b[0] >= 0 and b[0] + b[2] <= s["vw"] for b in s["optBoxes"])
    check(f"{tag} ring: every option visible inside the viewport", s["optVisible"] == len(topics) and inside,
          json.dumps([[round(v) for v in b] for b in s["optBoxes"]]))
    check(f"{tag} ring: the button never moved", same_box(s["button"], b0), f'{s["button"]} vs {b0}')
    page.screenshot(path=os.path.join(out, f"{tag}-2-ring.png"))

    for index, (topic, count) in enumerate(topics):
        if not state(page)["open"]:
            rest_on_center(page, 0.6)
        click_option(page, topic)
        time.sleep(0.35)
        s = state(page)
        ok = (s["caption"].startswith(f"{topic} 1/{count}") and s["mode"] == ("step" if count > 1 else "pick")
              and s["meter"] == "1" + "0" * (count - 1) and not s["open"] and same_box(s["button"], b0))
        check(f"{tag} {topic}: a pick shows 1/{count}, the meter, the ring closed, the button still", ok,
              f'{s["caption"][:30]!r} {s["mode"]} {s["meter"]} open={s["open"]} {s["button"]}')
        s = walk(page, tag, topic, count, b0, side_by_side)
        if index == 0:
            page.screenshot(path=os.path.join(out, f"{tag}-3-{topic}-last.png"))
        # At the topic's end the button says Pick: a click opens the ring with the topic marked.
        click_center(page)
        time.sleep(0.4)
        s = state(page)
        check(f"{tag} {topic}: at {count}/{count} a click on Pick opens the ring, the topic marked",
              s["open"] and s["current"] == [topic], f'open={s["open"]} current={s["current"]}')

    # The picked topic in a re-opened ring: at its end it starts over; mid-topic it moves on (the owner's 2026-12-03
    # rule). Needs a topic of four or more pairs.
    big = [(topic, count) for topic, count in topics if count >= 4]
    if not big:
        check(f"{tag} mid-topic checks skipped: no topic holds four pairs", True, json.dumps(topics))
    else:
        topic, count = big[-1]
        if not state(page)["open"]:
            rest_on_center(page, 0.6)
        click_option(page, topic)
        time.sleep(0.35)
        for _ in range(count - 1):
            click_center(page)
            time.sleep(0.25)
        rest_on_center(page, 0.3)
        click_center(page)
        time.sleep(0.35)
        click_option(page, topic)
        time.sleep(0.35)
        s = state(page)
        check(f"{tag} at {count}/{count}, clicking the picked topic starts it over at 1/{count}",
              s["caption"].startswith(f"{topic} 1/{count}"), s["caption"][:30])
        click_center(page)
        time.sleep(0.3)
        click_center(page)
        time.sleep(0.3)
        rest_on_center(page, 0.65)
        s = state(page)
        check(f"{tag} mid-topic (3/{count}), resting on Crazier re-opens the ring, the topic marked",
              s["open"] and s["current"] == [topic] and s["caption"].startswith(f"{topic} 3/{count}"),
              f'{s["open"]} {s["caption"][:24]}')
        page.screenshot(path=os.path.join(out, f"{tag}-4-reopened-mid-topic.png"))
        click_option(page, topic)
        time.sleep(0.35)
        s = state(page)
        check(f"{tag} mid-topic, clicking the picked topic moves on to 4/{count}, the ring closes",
              s["caption"].startswith(f"{topic} 4/{count}") and not s["open"], s["caption"][:24])
        # Hover intent on Crazier: 350 ms of rest; 200 ms is not enough.
        rest_on_center(page, 0.2)
        check(f"{tag} resting 0.2 s on Crazier does not open the ring", not state(page)["open"])
        time.sleep(0.4)
        check(f"{tag} resting 0.6 s on Crazier opens the ring", state(page)["open"])
        # A burst of clicks ends at the topic's end with the ring opened by the clicks on Pick; Escape closes it.
        page.mouse.move(5, 5)
        time.sleep(0.4)
        bx, by = center(state(page)["button"])
        page.mouse.move(bx, by, steps=2)
        for _ in range(count + 4):
            page.mouse.down()
            page.mouse.up()
        time.sleep(0.4)
        s = state(page)
        check(f"{tag} a burst of {count + 4} clicks ends at {count}/{count} with the ring open",
              s["caption"].startswith(f"{topic} {count}/{count}") and s["open"], f'{s["caption"][:24]} open={s["open"]}')
        page.keyboard.press("Escape")
        time.sleep(0.2)
        check(f"{tag} Escape closes the ring", not state(page)["open"])

    check(f"{tag} no console errors", not errors, "; ".join(errors)[:300])
    browser.close()


def resize_suite(p, url, out):
    """A topic on show while the window changes width: the sizes and reserves follow, the state stays, nothing overflows.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder (unused; the scenario's evidence is numbers).
    """
    browser, page, errors = new_page(p, 1440, 900, url=url)
    topics = page.evaluate(TOPICS_JS)
    topic, count = max(topics, key=lambda t: t[1])
    rest_on_center(page, 0.5)
    click_option(page, topic)
    time.sleep(0.3)
    target = min(count, 4)
    for _ in range(target - 1):
        click_center(page)
        time.sleep(0.25)
    s1440 = state(page)
    rows = []
    for w, h in [(1024, 768), (800, 1000), (1920, 1080), (390, 844), (1440, 900)]:
        page.set_viewport_size({"width": w, "height": h})
        time.sleep(0.5)
        s = state(page)
        rows.append((w, s["font"], s["outFont"], s["bodyMin"], s["docW"], s["vw"], s["caption"][:22], len(s["codeOverflow"])))
        check(f"resize to {w}: no page overflow, still {topic} {target}/{count}",
              s["docW"] <= s["vw"] and s["caption"].startswith(f"{topic} {target}/{count}"),
              f'{s["docW"]} vs {s["vw"]} {s["caption"][:20]}')
    s = state(page)
    check("resize back to 1440: the same font and reserves as before", s["font"] == s1440["font"] and s["bodyMin"] == s1440["bodyMin"],
          f'{s["font"]}/{s1440["font"]} {s["bodyMin"]}/{s1440["bodyMin"]}')
    check("resize: font and reserves per width", True, json.dumps(rows))
    check("resize: no console errors", not errors, "; ".join(errors)[:300])
    browser.close()


def touch_suite(p, url, out, width=390, height=844):
    """The picker by touch on a phone: a tap on Pick opens the ring inside the screen, taps step through a topic
    without moving anything, the ring never opens mid-topic, and Pick at the end opens it again.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder.
        width: The phone's width.
        height: The phone's height.
    """
    tag = f"touch{width}"
    browser, page, errors = new_page(p, width, height, touch=True, url=url)
    topics = page.evaluate(TOPICS_JS)
    topic, count = max(topics, key=lambda t: (t[1], len(t[0])))
    s0 = state(page)
    b0 = s0["button"]
    bx, by = center(b0)
    page.touchscreen.tap(bx, by)
    time.sleep(0.4)
    s = state(page)
    inside = all(b[0] >= 0 and b[0] + b[2] <= s["vw"] for b in s["optBoxes"])
    check(f"{tag} a tap on Pick opens the ring, every option inside the screen",
          s["open"] and s["optVisible"] == len(topics) and inside, json.dumps([[round(v) for v in b] for b in s["optBoxes"]]))
    page.screenshot(path=os.path.join(out, f"{tag}-1-ring.png"))
    box = page.locator(".ns-pick-opt", has_text=topic).first.bounding_box()
    page.touchscreen.tap(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    time.sleep(0.4)
    s = state(page)
    check(f"{tag} a tap on {topic} shows 1/{count}, the ring closed, the button still",
          s["caption"].startswith(f"{topic} 1/{count}") and not s["open"] and same_box(s["button"], b0),
          f'{s["caption"][:26]} {s["open"]} {s["button"]} vs {b0}')
    s = walk(page, tag, topic, count, b0, False, tap=lambda: page.touchscreen.tap(bx, by))
    check(f"{tag} at {count}/{count} the button says Pick", s["mode"] == "pick", s["mode"])
    page.screenshot(path=os.path.join(out, f"{tag}-2-last.png"))
    page.touchscreen.tap(bx, by)
    time.sleep(0.4)
    s = state(page)
    check(f"{tag} a tap on Pick at {count}/{count} opens the ring, the topic marked", s["open"] and s["current"] == [topic],
          f'{s["current"]}')
    page.touchscreen.tap(5, s["vh"] - 5)
    time.sleep(0.3)
    check(f"{tag} a tap elsewhere closes the ring", not state(page)["open"])
    check(f"{tag} no page overflow", s["docW"] <= s["vw"], f'{s["docW"]} vs {s["vw"]}')
    check(f"{tag} no console errors", not errors, "; ".join(errors)[:300])
    browser.close()


def keyboard_suite(p, url, out):
    """The picker by keyboard, and the mouse after it: Tab opens the ring, Enter picks and steps, Escape closes, and a
    mouse arriving after keyboard steps still opens the ring.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder (unused).
    """
    browser, page, errors = new_page(p, 1440, 900, url=url)
    topics = page.evaluate(TOPICS_JS)
    first, count = topics[0]
    page.focus("a.ns-btn:not(.ns-btn-primary)")
    page.keyboard.press("Tab")
    time.sleep(0.25)
    s = state(page)
    check("keyboard: Tab onto Pick opens the ring", s["open"] and s["focus"].startswith("ns-crazier"), s["focus"])
    page.keyboard.press("Tab")
    time.sleep(0.2)
    s = state(page)
    check("keyboard: the next Tab reaches the first topic", s["focus"].startswith(f"ns-pick-opt|{first[:16]}"), s["focus"])
    page.keyboard.press("Enter")
    time.sleep(0.3)
    s = state(page)
    check(f"keyboard: Enter picks it (1/{count}), focus back on the button, the ring closed",
          s["caption"].startswith(f"{first} 1/{count}") and s["focus"].startswith("ns-crazier") and not s["open"],
          f'{s["caption"][:12]} {s["focus"]} {s["open"]}')
    stepped = 1
    if count >= 3:
        page.keyboard.press("Enter")
        time.sleep(0.15)
        page.keyboard.press("Enter")
        time.sleep(0.15)
        stepped = 3
        # After stepping from the keyboard, the mouse arriving on the button still opens the ring (a keyboard click once
        # suppressed the next hover until the pointer had left and come back).
        rest_on_center(page, 0.65)
        s = state(page)
        check(f"keyboard then mouse: after Enter steps (3/{count}), resting the mouse on Crazier opens the ring",
              s["open"] and s["caption"].startswith(f"{first} 3/{count}"), f'{s["open"]} {s["caption"][:12]}')
        page.keyboard.press("Escape")
        time.sleep(0.2)
        page.mouse.move(5, 5)
        time.sleep(0.3)
        page.focus("[data-ns-crazier]")
    for _ in range(stepped, count):
        page.keyboard.press("Enter")
        time.sleep(0.15)
    s = state(page)
    check(f"keyboard: Enter reaches {count}/{count}, the button says Pick",
          s["caption"].startswith(f"{first} {count}/{count}") and s["mode"] == "pick", s["caption"][:12])
    page.keyboard.press("Enter")
    time.sleep(0.3)
    s = state(page)
    check("keyboard: Enter on Pick opens the ring with focus on the topic on show",
          s["open"] and s["focus"].startswith(f"ns-pick-opt|{first[:16]}"), s["focus"])
    page.keyboard.press("Escape")
    time.sleep(0.2)
    s = state(page)
    check("keyboard: Escape closes it, focus back on the button", not s["open"] and s["focus"].startswith("ns-crazier"), s["focus"])
    page.keyboard.press("Shift+Tab")
    time.sleep(0.2)
    check("keyboard: Shift+Tab leaves the picker, the ring stays closed", not state(page)["open"])
    check("keyboard: no console errors", not errors, "; ".join(errors)[:300])
    browser.close()


def reduced_motion_suite(p, url, out):
    """Reduced motion: the ring appears complete, without its flight, and the button does not breathe.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder (unused).
    """
    browser, page, errors = new_page(p, 1440, 900, reduced=True, url=url)
    bx, by = center(state(page)["button"])
    page.mouse.move(bx, by, steps=4)
    time.sleep(0.2)
    opacities = page.evaluate("[...document.querySelectorAll('.ns-pick-opt')].map(o => getComputedStyle(o).opacity)")
    check("reduced motion: the ring is complete 0.2 s after resting (no flight)", all(o == "1" for o in opacities),
          json.dumps(opacities))
    animation = page.evaluate("getComputedStyle(document.querySelector('.ns-crazier-face')).animationName")
    check("reduced motion: the button does not breathe", animation == "none", animation)
    browser.close()


def dark_suite(p, url, out):
    """The dark theme: a screenshot of the ring re-opened over a topic, for a reader's eye.

    Args:
        p: The running Playwright.
        url: The page's URL.
        out: The screenshot folder.
    """
    browser, page, errors = new_page(p, 1440, 900, url=url)
    page.evaluate("document.documentElement.setAttribute('data-bs-theme', 'dark')")
    topics = page.evaluate(TOPICS_JS)
    rest_on_center(page, 0.5)
    click_option(page, topics[min(2, len(topics) - 1)][0])
    time.sleep(0.3)
    rest_on_center(page, 0.7)
    page.screenshot(path=os.path.join(out, "dark-ring-open.png"))
    check("dark theme: the ring opens over the code", state(page)["open"])
    browser.close()


def run(url, out, only=None):
    """Runs the scenarios against a served page and reports.

    Args:
        url: The page's URL (a served docfx build of the home page).
        out: The folder for screenshots and qa-results.txt; created when missing.
        only: One scenario's name, or None for all.

    Returns:
        The process exit code: 0 when every check passed, 1 otherwise.

    Raises:
        ImportError: When Playwright for Python is not installed.
    """
    from playwright.sync_api import sync_playwright  # only `run` needs Playwright, so the import stays here
    os.makedirs(out, exist_ok=True)
    with sync_playwright() as p:
        scenarios = {
            "1920": lambda: mouse_suite(p, url, out, 1920, 969),
            "1440": lambda: mouse_suite(p, url, out, 1440, 900),
            "1280": lambda: mouse_suite(p, url, out, 1280, 800),
            "1024": lambda: mouse_suite(p, url, out, 1024, 768),
            "800": lambda: mouse_suite(p, url, out, 800, 1000),
            "touch": lambda: touch_suite(p, url, out),
            "touch360": lambda: touch_suite(p, url, out, 360, 740),
            "resize": lambda: resize_suite(p, url, out),
            "keyboard": lambda: keyboard_suite(p, url, out),
            "reduced": lambda: reduced_motion_suite(p, url, out),
            "dark": lambda: dark_suite(p, url, out),
        }
        for name, scenario in scenarios.items():
            if only and name != only:
                continue
            try:
                scenario()
            except Exception as e:  # a crashed scenario is a failed check with its reason, not a silent skip
                check(f"{name}: the scenario crashed", False, repr(e)[:300])
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"FAIL  {name}  ::  {detail}")
    print(f"\n{passed}/{len(RESULTS)} checks passed")
    with open(os.path.join(out, "qa-results.txt"), "w", encoding="utf-8") as f:
        for name, ok, detail in RESULTS:
            f.write(f"{'PASS' if ok else 'FAIL'}  {name}  ::  {detail}\n")
    return 0 if passed == len(RESULTS) else 1


def synthetic(gen, topic, number, rows, width, printed, title_length):
    """One synthetic pair for the fixture, shaped to a limit rather than to meaning.

    Args:
        gen: The loaded tools/gen_home_examples.py module.
        topic: The topic it joins.
        number: Its place in the topic (1-based), which varies its numbers and names its title.
        rows: How many lines each program has (the import or using line included).
        width: How many characters its longest code line has (the last line, padded by a comment).
        printed: How many lines it prints.
        title_length: How many characters its title has.

    Returns:
        The pair, as a gen_home_examples Example.
    """
    py, cs = ["import numpy as np"], ["using NumSharp;"]
    for r in range(1, rows - 1):
        py.append(f"x{r} = np.arange({number + r}).reshape(-1, 1) * {r}")
        cs.append(f"var x{r} = np.arange({number + r}).reshape(-1, 1) * {r};")
    # The last line carries the width: a comment pads the longer (C#) side to exactly `width` characters.
    base_py, base_cs = "print(x1.sum())", "Console.WriteLine(x1.sum());"
    pad = max(0, width - len(base_cs) - 4)
    py.append((base_py + "  # " + "w" * pad)[:width])
    cs.append((base_cs + "  // " + "w" * pad)[:width])
    output = "\n".join(f"[{number} {i} " + "7 " * (3 + i) + "]" for i in range(printed))
    title = (f"{topic} synthetic pair {number} " + "x" * 80)[:title_length].rstrip()
    return gen.Example(topic, title, "\n".join(py), "\n".join(cs), output)


def fixture(target):
    """Writes the eight-per-topic copy of the docs site for the QA run.

    Args:
        target: The folder to create; an existing one is replaced.

    Returns:
        The process exit code: 0.

    Raises:
        ValueError: From the generator's check_examples() when the fixture breaks one of its limits (the shapes below
            must stay within them).
        OSError: When the copy cannot be written.
    """
    spec = importlib.util.spec_from_file_location("gen_home_examples", os.path.join(ROOT, "tools", "gen_home_examples.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    # rows, longest code line, printed lines, title length: between them every limit of the generator, each shape
    # reused round-robin, offset per topic so each topic gets a different mix.
    shapes = [(3, 30, 1, 24), (gen.LINE_LIMIT, gen.CODE_WIDTH_LIMIT, gen.OUTPUT_LINE_LIMIT, gen.TITLE_LIMIT),
              (6, 64, 3, 40), (8, 56, 6, 52), (4, 72, 2, 33), (9, 40, 8, gen.TITLE_LIMIT), (5, gen.CODE_WIDTH_LIMIT, 1, 18)]
    examples = [gen.EXAMPLES[0]]
    for t, (topic, pairs) in enumerate(gen.topics(gen.EXAMPLES).items()):
        pairs = list(pairs)
        k = 0
        while len(pairs) < gen.TOPIC_SIZE:
            rows, width, printed, title_length = shapes[(k + t) % len(shapes)]
            pairs.append(synthetic(gen, topic, len(pairs) + 1, rows, width, printed, title_length))
            k += 1
        examples.extend(pairs)
    gen.check_examples(examples)
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(SITE_SRC, target)
    home = os.path.join(target, "index.md")
    with open(home, encoding="utf-8", newline="") as f:
        text = f.read()
    eol = "\r\n" if "\r\n" in text else "\n"
    with open(home, "w", encoding="utf-8", newline="") as f:
        f.write(gen.splice_home(text, gen.render_block(examples).replace("\n", eol)))
    print(f"wrote {len(examples) - 1} topic pairs into {home}\n{gen.summary(examples)}")
    return 0


def main(argv):
    """Dispatches the two commands (see the module's docstring).

    Args:
        argv: The command-line arguments after the script name.

    Returns:
        The process exit code: 0 on success, 1 when a QA check failed, 2 on a usage error.
    """
    if len(argv) == 2 and argv[0] == "fixture":
        return fixture(argv[1])
    if len(argv) >= 3 and argv[0] == "run":
        only = argv[argv.index("--only") + 1] if "--only" in argv and argv.index("--only") + 1 < len(argv) else None
        return run(argv[1], argv[2], only)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
