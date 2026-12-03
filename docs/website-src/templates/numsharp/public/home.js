// NumSharp docs home page behavior (docs/website-src/index.md).
//
// main.js imports this module and calls installHomePage() from the modern
// template's start hook on every page; it returns at once on pages without the
// home page's side menus and editor, so other pages pay two querySelectors.
//
// Four behaviors, all progressive: without JavaScript the page still shows the
// install command, the first Python/C# pair with its output, and every link.
//   0. The two side menus: copies of DocFX's table of contents beside the
//      page's first and last areas, kept in step with the real one.
//   1. The Copy button next to `dotnet add package NumSharp`.
//   2. The split editor: syntax colors for both languages, a font size that
//      fits the longest line of the shown pair into the narrower pane (within
//      bounds the stylesheet's --ns-ed-scale shrinks with the editor), and the
//      picker: a "Pick" button that opens a ring of up to six topics around
//      itself, then says "Crazier" and steps through the picked topic's pairs,
//      up to eight (tools/gen_home_examples.py writes them into the page and
//      its --verify proves each prints exactly what NumPy prints).
//   3. Nothing for the integrations picture: it is one file the home page
//      shares with the Interoperability guide
//      (includes/integrations-picture.md, its link layer written by
//      tools/gen_integrations_diagram.py), its hover layer is plain HTML and
//      CSS, and picture.js handles its links on both pages.

/**
 * Python tokens the editor colors, as one global, multiline regex whose
 * capture groups name the token kind: 1 comment, 2 string, 3 number,
 * 4 keyword. Order matters: a comment or string swallows any keyword-looking
 * text inside it. Numbers accept `_` separators and the `j` suffix of complex
 * literals; `\b` keeps digits inside names (`int64`, `rfft2`) uncolored.
 * @type {RegExp}
 */
const PYTHON_TOKENS = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?j?)\b|\b(import|from|as|for|in|if|elif|else|while|def|return|lambda|and|or|not|is|None|True|False|with|class|pass|yield)\b/gm

/**
 * C# tokens the editor colors, with the same group numbering as
 * {@link PYTHON_TOKENS}. Number suffixes (`f`, `d`, `m`, `L`, `u`) belong to
 * the literal.
 * @type {RegExp}
 */
const CSHARP_TOKENS = /(\/\/.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[fFdDmMlLuU]?)\b|\b(using|var|new|for|foreach|in|if|else|while|return|int|long|double|float|bool|string|true|false|null|class|static|void|public|private)\b/gm

/**
 * The token class each capture group of the token regexes maps to; the
 * stylesheet colors `.ns-tok-c` (comment), `.ns-tok-s` (string), `.ns-tok-n`
 * (number) and `.ns-tok-k` (keyword).
 * @type {string[]}
 */
const TOKEN_CLASSES = ['', 'c', 's', 'n', 'k']

/**
 * The editor never sets code smaller or larger than these sizes, in px, at
 * full scale. Below the minimum a long line scrolls inside its pane instead of
 * shrinking into illegibility; above the maximum the code would outgrow the
 * hero's type. Both bounds are multiplied by the editor's scale
 * ({@link editorScale}), so a smaller editor also caps its code smaller.
 * @type {{min: number, max: number}}
 */
const EDITOR_FONT_PX = { min: 11.5, max: 16 }

/**
 * How many times {@link fitSize} may step the size down before it settles. Each
 * step scales by the measured overshoot, so two usually suffice; the cap only
 * bounds a pathological font.
 * @type {number}
 */
const FIT_STEPS = 6

/**
 * Line-number gutter width plus the gap after it, in character widths. It must
 * match the stylesheet's `.ns-ed-row code::before` (3ch wide, 1.2ch margin),
 * because the font fitting counts it as part of every line.
 * @type {number}
 */
const GUTTER_CH = 4.2

/**
 * How long the Copy button says "Copied" (or "Press Ctrl+C") before it says
 * "Copy" again, in milliseconds.
 * @type {number}
 */
const COPY_FEEDBACK_MS = 1600

/**
 * The ring's slots, in the order topics fill them: the page's topics, in the
 * document order of their first template, take the top row (left, right), the
 * button's row (left, right), then the bottom row. The stylesheet places each
 * slot (`.ns-pick-opt[data-slot]`); a seventh topic has no slot and is not
 * offered.
 * @type {string[]}
 */
const RING_SLOTS = ['tl', 'tr', 'l', 'r', 'bl', 'br']

/**
 * The center button's two labels. "Pick" shows while no topic is on show and
 * on a topic's last pair, where a click opens the ring; "Crazier" shows while
 * the topic has a wilder pair left, where a click steps to it. The button
 * reserves the wider label's width (both words share one grid cell, the idle
 * one invisible), so a label change never resizes the button under the
 * reader's pointer: before 2026-12-03 "Crazier" was 7 px wider than "Pick",
 * and the shrink at a topic's end moved the button's edge off a resting
 * pointer and opened the ring by itself.
 * @type {{pick: string, step: string}}
 */
const LABELS = { pick: 'Pick', step: 'Crazier' }

/**
 * How long a mouse or pen must rest on "Pick" before the ring opens, in ms.
 * Short enough to feel immediate, long enough that a pointer crossing the
 * editor's tab bar on its way somewhere else opens nothing (it covers the
 * button's 90 px in a few events, each farther than {@link INTENT_SLOP_PX}
 * from the last, so the timer never runs out). A click opens it at once.
 * @type {number}
 */
const PICK_INTENT_MS = 120

/**
 * How long the pointer must rest on "Crazier" before the ring opens, in ms.
 * Long enough that clicking "Crazier" again and again never flashes the ring
 * over the code; short enough to read as hovering (the owner's "hovering on
 * top of the button shows the 6 again").
 * @type {number}
 */
const STEP_INTENT_MS = 350

/**
 * How far, in CSS px, a resting pointer may drift while a hover-intent timer
 * runs. A larger move restarts the timer from the new spot, so the ring opens
 * only for a pointer that stopped on the button: a hand on a mouse jitters a
 * pixel or two, while a pointer passing over the button moves farther than
 * this between two events.
 * @type {number}
 */
const INTENT_SLOP_PX = 6

/**
 * How long the ring stays open after the pointer leaves the picker, in ms, so
 * a pointer that overshoots an option or cuts a corner does not close it.
 * @type {number}
 */
const CLOSE_DELAY_MS = 220

/**
 * The property home.js sets to true on a click it forwards from a side-menu
 * copy to DocFX's real table of contents. The forwarded click is synthetic
 * (`isTrusted` false), so main.js's expand/collapse memory would discard it
 * like its own restore clicks; main.js checks this property and records the
 * toggle as the reader's choice, which it is.
 * @type {string}
 */
export const MIRRORED_TOC_CLICK = 'nsMirroredTocClick'

/**
 * Escape text for insertion as HTML element content.
 * @param {string} text raw source text.
 * @returns {string} the text with `&`, `<` and `>` replaced by entities.
 */
function escapeHtml(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

/**
 * Color one line of source code.
 * @param {string} text the line, as plain text.
 * @param {'python'|'csharp'} language which token set to use.
 * @returns {string} HTML: the escaped line with each token wrapped in a
 *   `span.ns-tok-*`.
 */
function highlightLine(text, language) {
  const tokens = language === 'python' ? PYTHON_TOKENS : CSHARP_TOKENS
  // The regexes are shared and global, so their scan position must start over
  // for every line.
  tokens.lastIndex = 0
  let html = ''
  let last = 0
  let match
  while ((match = tokens.exec(text)) !== null) {
    const group = match.findIndex((value, index) => index > 0 && value !== undefined)
    html += escapeHtml(text.slice(last, match.index))
    html += `<span class="ns-tok-${TOKEN_CLASSES[group]}">${escapeHtml(match[0])}</span>`
    last = tokens.lastIndex
  }
  return html + escapeHtml(text.slice(last))
}

/**
 * Color every row of the editor body: the first cell of a row is Python, the
 * second C#. Safe to call twice on the same row, because it reads textContent.
 * @param {Element} body the `[data-ns-body]` element.
 * @returns {void}
 */
function highlightBody(body) {
  for (const row of body.querySelectorAll('.ns-ed-row')) {
    const [python, csharp] = row.querySelectorAll('code')
    if (python) python.innerHTML = highlightLine(python.textContent, 'python')
    if (csharp) csharp.innerHTML = highlightLine(csharp.textContent, 'csharp')
  }
}

/**
 * Where an entry sits in a rendered table of contents: the index of each `li`
 * among its list's entries, from the top level down. Two renderings of the
 * same table state (DocFX's and a copy of it) have the same entry at the same
 * path, which is how a copy finds the real entry it stands for.
 * @param {Element|null} li the entry.
 * @param {Element} root the element whose `:scope > ul` is the top level (a
 *   table's `.flex-fill` list holder).
 * @returns {number[]} the indices, outermost first; empty when `li` is null or
 *   not inside `root`.
 */
function liPath(li, root) {
  const path = []
  for (let item = li; item && item !== root && root.contains(item); item = item.parentElement.closest('li')) {
    path.unshift(Array.prototype.indexOf.call(item.parentElement.children, item))
  }
  return path
}

/**
 * The entry at a {@link liPath} path in a rendering of a table of contents.
 * @param {Element} root the element whose `:scope > ul` is the top level.
 * @param {number[]} path the indices, outermost first.
 * @returns {Element|null} the `li`, or null for an empty path or when this
 *   rendering has no entry there (it changed since the path was taken).
 */
function liAt(root, path) {
  let scope = root
  for (const index of path) {
    const list = scope.querySelector(':scope > ul')
    const item = list ? list.children[index] : null
    if (!item) return null
    scope = item
  }
  return path.length > 0 ? scope : null
}

/**
 * Turn a `[data-ns-side]` element into a copy of DocFX's table of contents.
 *
 * The copy is a `.toc` (so DocFX's stylesheet draws it exactly as the docs
 * pages' menu) holding a filter box and a list. The list is re-cloned from the
 * real table at every {@link SideMenu.sync}; the filter box is cloned once and
 * kept, so typing in it never loses focus to a re-render. Nothing in the copy
 * has DocFX's handlers, so the copy forwards what the reader does to the real
 * table, whose re-render then reaches every copy:
 *   - a click on an expand arrow or on a section without a page of its own
 *     (`a[href="#"]`) becomes a click on the real table's same entry, marked
 *     with {@link MIRRORED_TOC_CLICK} so main.js remembers the toggle;
 *   - typing in the filter box sets the real box and fires its `input` event,
 *     DocFX's own filter (which also stores the text for the docs pages).
 * Page links are plain links in the copy and need nothing forwarded.
 * @param {HTMLElement} host the `[data-ns-side]` element; its children are
 *   replaced.
 * @param {HTMLElement} toc DocFX's `#toc`, the real table.
 * @returns {SideMenu} the copy's update hook.
 */
function createSideMenu(host, toc) {
  const root = document.createElement('div')
  root.className = 'toc'
  const list = document.createElement('div')
  list.className = 'flex-fill overflow-y-auto'
  root.append(list)
  host.replaceChildren(root)
  /** @type {HTMLInputElement|null} the copy's filter box, once DocFX has rendered its own. */
  let input = null

  /**
   * Bring the copy in line with the real table: its filter box (created on
   * the first call that finds DocFX's), its filter text (unless the reader is
   * typing in this copy) and its list. Keyboard focus on an entry survives
   * the list's replacement: the entry at the same path takes it back.
   * @returns {void}
   */
  function sync() {
    const realList = toc.querySelector(':scope > .flex-fill')
    // DocFX renders after fetching toc.json; the observer calls again then.
    if (!realList) return
    const realInput = toc.querySelector(':scope > form.filter input')
    if (realInput && realInput.form && !input) {
      // A copy of DocFX's form, whose placeholder and label come from the
      // page's localization metadata. A form with one text box submits on
      // Enter, which would reload the page.
      const form = /** @type {HTMLFormElement} */ (realInput.form.cloneNode(true))
      input = form.querySelector('input')
      form.addEventListener('submit', event => event.preventDefault())
      input.addEventListener('input', () => {
        realInput.value = input.value
        realInput.dispatchEvent(new Event('input', { bubbles: true }))
      })
      root.prepend(form)
    }
    if (input && realInput && document.activeElement !== input) input.value = realInput.value

    const focused = list.contains(document.activeElement) ? document.activeElement.closest('li') : null
    const path = focused ? liPath(focused, list) : null
    list.replaceChildren(...realList.cloneNode(true).childNodes)
    if (path) {
      const entry = liAt(list, path)
      const link = entry && entry.querySelector(':scope > a')
      if (link) link.focus({ preventScroll: true })
    }
  }

  list.addEventListener('click', event => {
    const target = event.target instanceof Element ? event.target.closest('.expand-stub, a[href="#"]') : null
    if (!target || !list.contains(target)) return
    // A section toggle: never let its '#' link scroll the page to the top.
    event.preventDefault()
    const realList = toc.querySelector(':scope > .flex-fill')
    const entry = realList && liAt(realList, liPath(target.closest('li'), list))
    const real = entry && entry.querySelector(target.matches('.expand-stub') ? ':scope > .expand-stub' : ':scope > a')
    if (!real) return
    const click = new MouseEvent('click', { bubbles: true, cancelable: true, view: window })
    click[MIRRORED_TOC_CLICK] = true
    real.dispatchEvent(click)
  })

  return { sync }
}

/**
 * A side-menu copy's update hook.
 * @typedef {object} SideMenu
 * @property {() => void} sync re-render the copy from the real table.
 */

/**
 * Mirror DocFX's table of contents into the home page's side menus.
 *
 * The real table lives in `#toc`, which the landing layout hides on wide
 * screens and phones open as a drawer; its model (expanded sections, the
 * title filter, the active entry) is DocFX's private state, rendered with
 * lit-html, so a copy cannot share it and instead follows its rendering: one
 * MutationObserver on `#toc` re-syncs every copy after each DocFX render
 * (its first, a toggle, a filter keystroke, main.js restoring the reader's
 * remembered sections). Mutations inside the copies are not observed, so a
 * sync never triggers itself. Does nothing when the page has no `#toc`
 * (a template without DocFX's table): the copies' columns stay empty.
 * @param {HTMLElement[]} hosts the `[data-ns-side]` elements.
 * @returns {void}
 */
function installSideMenus(hosts) {
  const toc = document.getElementById('toc')
  if (!toc || hosts.length === 0) return
  const menus = hosts.map(host => createSideMenu(host, toc))
  /**
   * Re-render every copy from the real table; the observer's callback, and the
   * first sync for a table DocFX rendered before this ran.
   * @returns {void}
   */
  const syncAll = () => { for (const menu of menus) menu.sync() }
  new MutationObserver(syncAll).observe(toc, { childList: true, subtree: true, attributes: true, characterData: true })
  // DocFX may have rendered before this ran.
  syncAll()
}

/**
 * Wire the Copy button beside the install command.
 *
 * The clipboard API needs a secure context and permission; where it is missing
 * or refused, the command's own text is selected and the button says
 * "Press Ctrl+C", so the reader can still copy it in one keystroke.
 * @param {HTMLButtonElement} button the button, with the text to copy in
 *   `data-ns-copy`.
 * @returns {void}
 */
function installCopyButton(button) {
  const label = button.textContent
  let timer = 0

  /** Show a short confirmation on the button, then restore its label. @param {string} text @returns {void} */
  function say(text) {
    button.textContent = text
    clearTimeout(timer)
    timer = setTimeout(() => { button.textContent = label }, COPY_FEEDBACK_MS)
  }

  /** Select the command text so a keyboard copy takes it. @returns {void} */
  function selectCommand() {
    const code = button.parentElement && button.parentElement.querySelector('code')
    const selection = window.getSelection()
    if (!code || !selection) return
    const range = document.createRange()
    range.selectNodeContents(code)
    selection.removeAllRanges()
    selection.addRange(range)
  }

  button.addEventListener('click', () => {
    const text = button.dataset.nsCopy || ''
    if (!navigator.clipboard || !navigator.clipboard.writeText) {
      selectCommand()
      say('Press Ctrl+C')
      return
    }
    navigator.clipboard.writeText(text).then(
      () => say('Copied'),
      () => { selectCommand(); say('Press Ctrl+C') })
  })
}

/**
 * The editor's size factor: the stylesheet's `--ns-ed-scale`, set on
 * `.ns-editor` and inherited by the frame. It also scales the editor's width
 * and fixed sizes, and the stylesheet resets it to 1 where the panes stack, so
 * reading it at every fit keeps the code bounds in step with the layout the
 * reader is looking at.
 * @param {HTMLElement} frame the `.ns-ed-frame` element.
 * @returns {number} the factor; 1 when the property is missing or not a
 *   positive number, which is full size.
 */
function editorScale(frame) {
  const value = parseFloat(getComputedStyle(frame).getPropertyValue('--ns-ed-scale'))
  return value > 0 ? value : 1
}

/**
 * The widest of some lines as the browser renders them in a host element's
 * font, at a given size.
 *
 * Measuring the rendered text, not a character count times a measured
 * advance, is what keeps a fitted line inside its pane: at some sizes a
 * browser rounds each glyph's advance to a whole pixel, and sixty glyphs then
 * outgrow the arithmetic by a few pixels, a scrollbar under the line.
 * @param {HTMLElement} host the element whose font family and weight the text
 *   takes (a code cell, or an output block for the bold result).
 * @param {string[]} lines the lines to measure.
 * @param {number} px the font size to measure at.
 * @returns {number} the widest line's width in px (0 for no lines).
 */
function widestLine(host, lines, px) {
  const probe = document.createElement('span')
  probe.textContent = lines.join('\n')
  // Absolutely positioned, the probe sizes to its widest line without
  // touching the cell's layout; it is removed before the browser paints.
  probe.style.cssText = `position:absolute;left:0;top:0;visibility:hidden;white-space:pre;text-indent:0;font-size:${px}px`
  host.appendChild(probe)
  const width = probe.getBoundingClientRect().width
  probe.remove()
  return width
}

/**
 * The largest size within some bounds at which the widest of some lines, plus
 * a gutter, fits a width.
 *
 * Starts at the upper bound and scales down by the measured overshoot,
 * measuring again after each step, so the result is checked against the real
 * rendering rather than predicted. At the lower bound it stops even if the
 * lines still do not fit: the cell then scrolls that line.
 * @param {HTMLElement} host the element whose font the lines take.
 * @param {string[]} lines the lines that must fit.
 * @param {number} gutterCh extra width before every line, in character widths
 *   (the line-number gutter for code, 0 for output).
 * @param {number} available the width the widest line plus its gutter may use, in px.
 * @param {{min: number, max: number}} bounds the smallest and largest size
 *   allowed, in px (the scaled {@link EDITOR_FONT_PX}).
 * @returns {number} the size to apply, in px, a multiple of a tenth.
 */
function fitSize(host, lines, gutterCh, available, bounds) {
  let size = bounds.max
  for (let step = 0; step < FIT_STEPS; step++) {
    // A fixed-pitch font makes ten identical glyphs exactly ten advances wide.
    const charWidth = widestLine(host, ['0000000000'], size) / 10
    const needed = widestLine(host, lines, size) + gutterCh * charWidth
    if (needed <= available || size <= bounds.min) break
    // Scale by the overshoot, but always move by at least a tenth so a width
    // that rounds the same way twice cannot stall the loop.
    const scaled = Math.floor(size * (available / needed) * 10) / 10
    size = Math.max(bounds.min, Math.min(scaled, Math.round((size - 0.1) * 10) / 10))
  }
  return size
}

/**
 * The lines an editor size must fit: every code line and every printed line
 * of one pair, or of every pair of a topic.
 * @typedef {object} EditorLines
 * @property {string[]} code the code lines, Python and C# alike (one size
 *   serves both panes).
 * @property {string[]} out the printed lines.
 */

/**
 * Size the editor's code so the longest code line fits its pane, and the
 * printed result so its longest line fits its terminal.
 *
 * One code size serves both panes, so a line and its translation always share
 * a size. The result gets its own size (`--ns-ed-out-font`), never larger than
 * the code's, because a wide printed array (FizzBuzz's 73 characters) would
 * otherwise shrink programs whose lines are short. Every width is measured in
 * the font the browser actually picked from the monospace stack, because the
 * fallbacks differ (Consolas is narrower than JetBrains Mono).
 *
 * While a topic is on show the caller passes every line of every pair of the
 * topic, so the whole topic shares one code size and one result size: stepping
 * through it never changes the type size under the reader's eyes, and the
 * heights {@link measureTopic} reserves hold for every pair.
 * @param {HTMLElement} frame the `.ns-ed-frame` element.
 * @param {EditorLines} [lines] the lines to fit; omitted, the lines on show
 *   (the page's first pair, which belongs to no topic).
 * @returns {void}
 */
function fitEditorFont(frame, lines) {
  const cells = Array.from(frame.querySelectorAll('.ns-ed-row code'))
  const outputs = Array.from(frame.querySelectorAll('[data-ns-out]'))
  if (cells.length === 0 || outputs.length === 0) return

  const scale = editorScale(frame)
  // Bounds on whole tenths, the grid fitSize steps on, so a size never lands a
  // hair under the lower bound and loops once more for nothing.
  const bounds = {
    min: Math.round(EDITOR_FONT_PX.min * scale * 10) / 10,
    max: Math.round(EDITOR_FONT_PX.max * scale * 10) / 10
  }
  // The cells on show still serve as the measuring hosts: every pair's lines
  // take the same monospace font, so any code cell measures any code line.
  const codeLines = lines ? lines.code : cells.map(code => code.textContent)
  const outLines = lines ? lines.out : outputs.flatMap(pre => pre.textContent.split('\n'))

  /**
   * An element's content-box width: its client width without its own padding.
   * @param {HTMLElement} element a code cell or an output block.
   * @returns {number} the width text may use, in px.
   */
  const inner = element => {
    const style = getComputedStyle(element)
    return element.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
  }
  // The two panes are not equally wide (the grid splits an odd width and the
  // divider takes a pixel from the right one), so the narrowest cell decides,
  // and one pixel more absorbs subpixel rounding: fitting the first (Python)
  // cell let the C# twin of a line overflow into a scrollbar.
  const codeWidth = Math.min(...cells.map(inner)) - 1
  const outWidth = Math.min(...outputs.map(inner)) - 1
  const codeSize = fitSize(cells[0], codeLines, GUTTER_CH, codeWidth, bounds)
  const outSize = Math.min(codeSize, fitSize(outputs[0], outLines, 0, outWidth, bounds))

  // Setting an unchanged value would still notify the ResizeObserver through
  // the reflow it starts; skipping it ends the observe-fit-observe cycle.
  const code = `${codeSize}px`
  const out = `${outSize}px`
  if (frame.style.getPropertyValue('--ns-ed-font') !== code) frame.style.setProperty('--ns-ed-font', code)
  if (frame.style.getPropertyValue('--ns-ed-out-font') !== out) frame.style.setProperty('--ns-ed-out-font', out)
}

/**
 * The heights a topic needs at the editor's current width and type sizes: its
 * tallest code body and its tallest printed result.
 *
 * The editor reserves both while the topic is on show (`min-height` on the
 * body and on both results), so stepping with "Crazier" never moves the
 * terminal strip or the page below it: before 2026-12-03 every step resized
 * the frame by up to eight printed lines, and the integrations band jumped
 * with it. Every pair is laid out once in an invisible copy of the frame's
 * body and terminal strip, inside the same stage and at the frame's width and
 * inline sizes, so the measure includes everything the real frame draws (line
 * height, paddings, a line that still needs a scrollbar at the smallest size)
 * without touching the live frame, whose ResizeObserver therefore stays quiet
 * and whose reader sees nothing.
 *
 * The editor asks only while its panes stand side by side (see installEditor's
 * fitTopic): stacked, the body dissolves into the frame's column (`display:
 * contents`) and would measure 0.
 * @param {HTMLElement} frame the `.ns-ed-frame` element, already sized for the
 *   topic by {@link fitEditorFont}.
 * @param {EditorTopic} topic the topic on show.
 * @returns {{body: number, out: number}} the tallest code body and the
 *   tallest result block, in px; zeros when the frame lacks its body, its
 *   terminal strip or its stage, which reserves nothing.
 */
function measureTopic(frame, topic) {
  const body = frame.querySelector('[data-ns-body]')
  const run = frame.querySelector('.ns-ed-run')
  const stage = frame.parentElement
  if (!body || !run || !stage) return { body: 0, out: 0 }

  // A shallow copy keeps the frame's class and its inline sizes (--ns-ed-font,
  // --ns-ed-out-font); its role and label go, and visibility:hidden keeps the
  // copy out of the accessibility tree for the instant it exists.
  const probe = /** @type {HTMLElement} */ (frame.cloneNode(false))
  probe.removeAttribute('role')
  probe.removeAttribute('aria-label')
  // The swap animation's offset would only shift the copy, but a copy has
  // nothing to animate.
  probe.classList.remove('ns-ed-swap')
  const probeBody = /** @type {HTMLElement} */ (body.cloneNode(false))
  probeBody.removeAttribute('data-ns-body')
  probeBody.style.minHeight = ''
  const probeRun = /** @type {HTMLElement} */ (run.cloneNode(true))
  // The copies' result blocks must neither keep the reserve being measured
  // nor answer to [data-ns-out] queries while they exist.
  const pres = Array.from(probeRun.querySelectorAll('[data-ns-out]'))
  for (const pre of pres) {
    pre.removeAttribute('data-ns-out')
    pre.style.minHeight = ''
  }
  probe.append(probeBody, probeRun)
  probe.style.cssText += `;position:absolute;left:0;top:0;width:${frame.getBoundingClientRect().width}px;` +
    'visibility:hidden;pointer-events:none;'
  stage.append(probe)

  let tallestBody = 0
  let tallestOut = 0
  for (const example of topic.examples) {
    probeBody.replaceChildren(...example.rows.map(row => row.cloneNode(true)))
    tallestBody = Math.max(tallestBody, probeBody.getBoundingClientRect().height)
    pres[0].textContent = example.output
    tallestOut = Math.max(tallestOut, pres[0].getBoundingClientRect().height)
  }
  probe.remove()
  return { body: tallestBody, out: tallestOut }
}

/**
 * Reserve the caption's height for the tallest caption the editor can show at
 * the caption's current width, so a title that wraps to one line more than
 * the last never pushes the button down under the reader's pointer or finger.
 *
 * Measured on stacked phones before 2026-12-03: titles took one or two lines
 * at 390 px and moved the button 24 px between topics. Each caption is laid
 * out once in an invisible copy of the caption, at its width; the result
 * becomes the caption's `min-height`.
 * @param {HTMLElement} caption the `[data-ns-caption]` element.
 * @param {string[]} htmls every caption the editor shows, as the HTML
 *   {@link captionHtml} writes (the page's own first caption included).
 * @returns {void}
 */
function reserveCaption(caption, htmls) {
  const parent = caption.parentElement
  if (!parent) return
  const probe = /** @type {HTMLElement} */ (caption.cloneNode(false))
  // The copy must not be a second live region or a second [data-ns-caption].
  probe.removeAttribute('data-ns-caption')
  probe.removeAttribute('aria-live')
  probe.style.cssText = `position:absolute;left:0;top:0;width:${caption.getBoundingClientRect().width}px;` +
    'min-height:0;margin:0;visibility:hidden;pointer-events:none;'
  parent.append(probe)
  let tallest = 0
  for (const html of htmls) {
    probe.innerHTML = html
    tallest = Math.max(tallest, probe.getBoundingClientRect().height)
  }
  probe.remove()
  const value = `${tallest}px`
  if (caption.style.minHeight !== value) caption.style.minHeight = value
}

/**
 * The caption of one pair of a topic: the topic and the pair's place in it in
 * bold, then the pair's title.
 * @param {EditorTopic} topic the topic.
 * @param {number} index the pair's index in the topic's examples.
 * @returns {string} HTML, with the topic's name and the title escaped.
 */
function captionHtml(topic, index) {
  return `<b>${escapeHtml(topic.name)} ${index + 1}/${topic.examples.length}</b> ` +
    escapeHtml(topic.examples[index].title)
}

/**
 * One pair the editor can show.
 * @typedef {object} EditorExample
 * @property {string} title what the pair does, for the caption.
 * @property {Node[]} rows the `.ns-ed-row` elements, uncolored; shown as
 *   clones, so the template's own nodes are never moved or colored.
 * @property {string} output what both programs print.
 */

/**
 * One topic the ring offers: its button's label and its pairs, mildest first.
 * @typedef {object} EditorTopic
 * @property {string} name the label, from the templates' `data-topic`.
 * @property {EditorExample[]} examples the topic's pairs in document order;
 *   "Crazier" steps through them in this order.
 * @property {EditorLines} lines every code line and every printed line of
 *   every pair of the topic, which {@link fitEditorFont} fits the topic's one
 *   code size and one result size to.
 */

/**
 * Read the page's topics from its `<template data-ns-example>` elements.
 *
 * A template's `data-topic` names the topic it belongs to; topics keep the
 * document order of their first template, and each topic's pairs keep their
 * own document order. A template without `data-topic` belongs to no topic and
 * is unreachable, so it is skipped rather than guessed into one.
 * @param {HTMLElement} editor the `[data-ns-editor]` element.
 * @returns {EditorTopic[]} at most {@link RING_SLOTS}.length topics (the ring
 *   has no slot for more); empty when the page has no topic templates.
 */
function collectTopics(editor) {
  /** @type {Map<string, EditorTopic>} */
  const byName = new Map()
  for (const template of editor.querySelectorAll('template[data-ns-example]')) {
    const name = (template.dataset.topic || '').trim()
    if (!name) continue
    let topic = byName.get(name)
    if (!topic) {
      topic = { name, examples: [], lines: { code: [], out: [] } }
      byName.set(name, topic)
    }
    const out = template.content.querySelector('[data-ns-out]')
    const rows = Array.from(template.content.querySelectorAll('.ns-ed-row'))
    const output = out ? out.textContent : ''
    topic.examples.push({ title: template.dataset.title || '', rows, output })
    // Collected once here, so fitting the topic's sizes after a resize reads
    // no template again.
    for (const row of rows) {
      for (const code of row.querySelectorAll('code')) topic.lines.code.push(code.textContent)
    }
    topic.lines.out.push(...output.split('\n'))
  }
  return Array.from(byName.values()).slice(0, RING_SLOTS.length)
}

/**
 * Wire the split editor and its picker: the "Pick" button and the ring of
 * topics around it.
 *
 * The first pair is whatever the page renders inside `[data-ns-body]`, so it
 * shows without JavaScript; every other pair is an inert `<template
 * data-ns-example data-topic>`. The button says "Pick": resting on it with a
 * mouse or pen, focusing it from the keyboard, or clicking it opens the ring
 * of up to six topics. Picking one shows its first pair, and the button says
 * "Crazier" for as long as the topic has a wilder pair left; on the last one it
 * says "Pick" again. Resting on "Crazier" opens the ring too, with the topic on
 * show marked, so a mouse or pen reader can change topic at any rung; the
 * marked topic's own option goes on to the next pair, as "Crazier" does. A
 * touch reader, who cannot hover, steps through the whole topic and picks
 * again at its end (the owner's choice of 2026-12-03 over a press-and-hold).
 * The picker stays hidden (its `hidden` attribute) when the page has no topic
 * templates, so it never offers an action that does nothing.
 *
 * Nothing the reader does moves the button under their pointer: it keeps one
 * size for both labels and every meter (the stylesheet breathes only its
 * face, which takes no pointer events, so its hit box never sweeps across a
 * resting pointer), the caption above it reserves the tallest title's height,
 * and while a topic is on show the code body and the results reserve the
 * topic's tallest pair (see {@link measureTopic}), at one type size for the
 * whole topic.
 * @param {HTMLElement} editor the `[data-ns-editor]` element.
 * @returns {void}
 */
function installEditor(editor) {
  const frame = editor.querySelector('.ns-ed-frame')
  const body = editor.querySelector('[data-ns-body]')
  const outputs = Array.from(editor.querySelectorAll('.ns-ed-run [data-ns-out]'))
  const caption = editor.querySelector('[data-ns-caption]')
  const picker = editor.querySelector('[data-ns-pick]')
  const button = editor.querySelector('[data-ns-crazier]')
  const label = editor.querySelector('[data-ns-crazier-label]')
  const meter = editor.querySelector('[data-ns-meter]')
  const ring = editor.querySelector('[data-ns-ring]')
  if (!frame || !body || outputs.length === 0) return

  const topics = collectTopics(editor)
  /** @type {EditorTopic|null} the topic on show; null until the first pick. */
  let current = null
  /** Index of the pair on show within {@link current}'s examples. */
  let level = 0
  /**
   * The frame width the type sizes and the reserved heights were last
   * computed at, in px. They depend on nothing else that a resize changes, so
   * a resize that keeps the width (the reserved heights themselves notify the
   * ResizeObserver) recomputes nothing, which also ends an observe-reserve
   * cycle before it starts.
   */
  let laidOutWidth = -1
  /**
   * Every caption the editor can show: the page's own first caption, then
   * each pair's "<topic> k/n <title>". Fixed for the page's life, so it is
   * built once for {@link reserveCaption}.
   * @type {string[]}
   */
  const captions = caption
    ? [caption.innerHTML, ...topics.flatMap(topic => topic.examples.map((_, index) => captionHtml(topic, index)))]
    : []

  /**
   * Fit the type sizes to the pair on show (the page's first pair) or to the
   * whole topic on show, and reserve the topic's tallest code body and result
   * (nothing while no topic is on show).
   *
   * Only side by side: there the button sits on the frame's top edge and the
   * terminal strip under the code, so the reserves keep the strip and the page
   * below still while the reader steps. Stacked (narrow screens), the button
   * has its own line above the frame, nothing the reader taps can move, and
   * the body dissolves into the frame's column (`display: contents`), so a
   * reserve could only pad the two terminals with empty lines: measured at
   * 820 px on 2026-12-03, a one-line result sat in ten lines of night.
   * @returns {void}
   */
  function fitTopic() {
    fitEditorFont(frame, current ? current.lines : undefined)
    const stacked = getComputedStyle(body).display === 'contents'
    const reserve = current && !stacked ? measureTopic(frame, current) : { body: 0, out: 0 }
    const bodyMin = reserve.body > 0 ? `${reserve.body}px` : ''
    const outMin = reserve.out > 0 ? `${reserve.out}px` : ''
    if (body.style.minHeight !== bodyMin) body.style.minHeight = bodyMin
    for (const pre of outputs) {
      if (pre.style.minHeight !== outMin) pre.style.minHeight = outMin
    }
  }

  /**
   * Recompute everything that depends on the editor's width: the type sizes,
   * the topic's reserved heights and the caption's reserved height.
   * @returns {void}
   */
  function layout() {
    laidOutWidth = frame.getBoundingClientRect().width
    fitTopic()
    if (caption) reserveCaption(caption, captions)
  }

  highlightBody(body)
  layout()
  // Lay out again when the panes change width (window resize, the panes
  // stacking on a narrow screen) and when a late web font changes the
  // character width.
  new ResizeObserver(() => {
    if (frame.getBoundingClientRect().width !== laidOutWidth) layout()
  }).observe(frame)
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(layout)

  if (!picker || !button || !label || !meter || !ring || topics.length === 0) return

  /** Whether the ring is open (mirrored to `data-open` and `aria-expanded`). */
  let open = false
  /** Pending hover-intent open, and pending delayed close (timer ids). */
  let openTimer = 0
  let closeTimer = 0
  /**
   * Where a mouse or pen stood when the pending hover-intent timer started;
   * null while no such timer runs. A move farther than {@link INTENT_SLOP_PX}
   * from it restarts the timer there, so only a resting pointer opens the
   * ring.
   * @type {{x: number, y: number}|null}
   */
  let intentAt = null
  /**
   * Set by a pointer's click on "Crazier" until the pointer leaves the
   * picker: the reader is stepping through the topic, and a ring opening
   * under the resting pointer would cover the code they just asked for. A
   * keyboard click leaves it unset (see the button's click handler).
   */
  let hoverSuppressed = false

  // The label holds both words in one grid cell and shows the one that
  // button[data-mode] names, so the button is always as wide as the wider
  // word (see LABELS). The idle word is visibility:hidden, which also keeps
  // it out of the button's accessible name.
  label.replaceChildren(...Object.entries(LABELS).map(([mode, word]) => {
    const span = document.createElement('span')
    span.dataset.word = mode
    span.textContent = word
    return span
  }))

  // One option per topic, in its slot. Each option keeps its place in the
  // ring as --i, which staggers the options' flight out of the button.
  const options = topics.map((topic, index) => {
    const option = document.createElement('button')
    option.type = 'button'
    option.className = 'ns-pick-opt'
    option.dataset.slot = RING_SLOTS[index]
    option.style.setProperty('--i', String(index))
    option.textContent = topic.name
    option.setAttribute('aria-current', 'false')
    option.addEventListener('click', () => choose(topic))
    return option
  })
  ring.replaceChildren(...options)

  /**
   * Whether the button's next click steps to a wilder pair (true) or opens
   * the ring (false: before the first pick, and on a topic's last pair).
   * @returns {boolean}
   */
  function canStep() {
    return current !== null && level < current.examples.length - 1
  }

  /**
   * Open or close the ring. Cancels any pending hover-intent open or delayed
   * close, so the latest decision wins.
   * @param {boolean} next true to open, false to close.
   * @returns {void}
   */
  function setOpen(next) {
    clearTimeout(openTimer)
    clearTimeout(closeTimer)
    intentAt = null
    if (open === next) return
    open = next
    picker.toggleAttribute('data-open', open)
    button.setAttribute('aria-expanded', String(open))
  }

  /**
   * Bring the button's label and meter, and the options' current-topic mark,
   * in line with {@link current} and {@link level}.
   * @returns {void}
   */
  function sync() {
    button.dataset.mode = canStep() ? 'step' : 'pick'
    // One meter cell per pair of the topic on show, lit up to the one on
    // show. Before the first pick the meter is never empty either: one unlit
    // cell per topic of the ring keeps the button its one height (an empty
    // meter took no room, so the first pick grew the button 10 px and moved
    // its top edge under the pointer) and hints at what "Pick" offers.
    const cells = current ? current.examples.length : topics.length
    meter.replaceChildren(...Array.from({ length: cells }, (_, index) => {
      const cell = document.createElement('i')
      if (current && index <= level) cell.className = 'on'
      return cell
    }))
    options.forEach((option, index) => option.setAttribute('aria-current', String(topics[index] === current)))
  }

  /**
   * Show the pair at {@link level} of {@link current}: its rows, its output in
   * both terminals and the caption "<topic> k/n <title>", then replay the swap
   * animation.
   * @param {boolean} topicChanged true when {@link current} just changed: the
   *   new topic's lines decide the type sizes and its pairs the reserved
   *   heights. A step inside the topic keeps both, because the topic's sizes
   *   and reserves already hold for every pair of it.
   * @returns {void}
   */
  function show(topicChanged) {
    const example = current.examples[level]
    body.replaceChildren(...example.rows.map(row => row.cloneNode(true)))
    highlightBody(body)
    for (const pre of outputs) pre.textContent = example.output
    if (caption) caption.innerHTML = captionHtml(current, level)
    if (topicChanged) fitTopic()
    // Restart the swap animation: removing the class, forcing a style flush,
    // and adding it again replays it even on two quick clicks.
    frame.classList.remove('ns-ed-swap')
    void frame.offsetWidth
    frame.classList.add('ns-ed-swap')
    sync()
  }

  /**
   * Show another pair of the topic on show.
   * @param {number} next the pair's index; the caller keeps it within the
   *   topic's examples.
   * @returns {void}
   */
  function stepTo(next) {
    level = next
    show(false)
  }

  /**
   * Answer a click on a topic's option, then close the ring. Another topic,
   * or the topic on show once its last pair is on show, starts from its first
   * pair. The topic on show, while it has a wilder pair left, goes on to that
   * pair, as "Crazier" does: the owner's 2026-12-03 rule, "clicking after
   * selection is not pick but moves to next example; after all 8 we pick
   * again" (before it, clicking the marked topic started it over). Focus moves
   * to the button, so a keyboard reader goes on with Enter ("Crazier") and the
   * option, about to be hidden, does not drop focus to the page.
   * @param {EditorTopic} topic the topic of the clicked option.
   * @returns {void}
   */
  function choose(topic) {
    if (topic === current && canStep()) {
      stepTo(level + 1)
    } else {
      const topicChanged = topic !== current
      current = topic
      level = 0
      show(topicChanged)
    }
    setOpen(false)
    button.focus({ preventScroll: true })
  }

  button.addEventListener('click', event => {
    if (canStep()) {
      stepTo(level + 1)
      setOpen(false)
      // Only a click from a pointer (detail > 0) leaves a pointer resting on
      // the button. Enter or Space (detail 0) leaves the mouse wherever it
      // was, and suppressing then made the mouse's next arrival on the button
      // open nothing until it had left and come back (found on 2026-12-03).
      if (event.detail > 0) hoverSuppressed = true
      return
    }
    // "Pick" opens the ring (a click never closes it: a hover may have opened
    // it a moment before). From the keyboard (a click with detail 0), focus
    // moves into the ring, onto the topic on show or the first one.
    setOpen(true)
    if (event.detail === 0) options[Math.max(0, topics.indexOf(current))].focus()
  })

  /**
   * Start, or start again from where the pointer is now, the wait after which
   * a resting mouse or pen opens the ring: {@link PICK_INTENT_MS} on "Pick",
   * {@link STEP_INTENT_MS} on "Crazier".
   * @param {PointerEvent} event the pointerenter or pointermove that (re)starts
   *   the wait.
   * @returns {void}
   */
  function armIntent(event) {
    clearTimeout(openTimer)
    intentAt = { x: event.clientX, y: event.clientY }
    openTimer = setTimeout(() => setOpen(true), canStep() ? STEP_INTENT_MS : PICK_INTENT_MS)
  }

  // Hover: only a mouse or pen hovers; a touch's pointerenter comes with its
  // tap, which the click handler already answers. While the ring is closed its
  // options take no pointer events, so the picker's hit box is the button's
  // own, which never moves or resizes (see the stylesheet's .ns-crazier-face).
  picker.addEventListener('pointerenter', event => {
    clearTimeout(closeTimer)
    if (event.pointerType === 'touch' || hoverSuppressed || open) return
    armIntent(event)
  })
  picker.addEventListener('pointermove', event => {
    if (!intentAt || event.pointerType === 'touch') return
    if (Math.hypot(event.clientX - intentAt.x, event.clientY - intentAt.y) > INTENT_SLOP_PX) armIntent(event)
  })
  picker.addEventListener('pointerleave', () => {
    clearTimeout(openTimer)
    intentAt = null
    hoverSuppressed = false
    // A keyboard reader inside the ring keeps it open whatever the mouse does.
    const focused = document.activeElement
    if (focused instanceof HTMLElement && picker.contains(focused) && focused.matches(':focus-visible')) return
    closeTimer = setTimeout(() => setOpen(false), CLOSE_DELAY_MS)
  })

  // Keyboard: Tab onto the button opens the ring so the next Tab reaches the
  // options; focus leaving the picker closes it; Escape closes it and returns
  // to the button. A mouse click also focuses the button, but without
  // :focus-visible, so it does not open the ring a second way.
  picker.addEventListener('focusin', event => {
    clearTimeout(closeTimer)
    if (event.target === button && !picker.contains(event.relatedTarget) && button.matches(':focus-visible')) {
      setOpen(true)
    }
  })
  picker.addEventListener('focusout', event => {
    if (!picker.contains(event.relatedTarget)) setOpen(false)
  })
  picker.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !open) return
    event.stopPropagation()
    setOpen(false)
    button.focus()
  })
  // A tap or click anywhere else closes the ring (a touch reader has no
  // pointer to move away).
  document.addEventListener('pointerdown', event => {
    if (open && !picker.contains(event.target)) setOpen(false)
  })

  sync()
  picker.hidden = false
}

/**
 * Install the home page's behaviors when this page is the home page.
 * @returns {void}
 */
export function installHomePage() {
  const sides = Array.from(document.querySelectorAll('[data-ns-side]'))
  if (sides.length > 0) installSideMenus(sides)
  const editor = document.querySelector('[data-ns-editor]')
  if (!editor) return
  for (const button of document.querySelectorAll('[data-ns-copy]')) installCopyButton(button)
  installEditor(editor)
}
