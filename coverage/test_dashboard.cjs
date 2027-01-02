// Run with: node --test coverage/test_dashboard.cjs
// Execute the shipped inline script so scope/filter regressions cannot hide in a
// second implementation. The small DOM harness records rendered markup; the
// DocFX/browser check remains responsible for layout and native interactions.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const markdown = fs.readFileSync(path.join(__dirname, '../docs/website-src/docs/coverage-support-dashboard.md'), 'utf8');
const inline = markdown.match(/<script>\s*([\s\S]*?)<\/script>/)[1];

function row(id, category, overrides = {}) {
  return {
    id, origin: 'numpy', name: id.split('.').at(-1), surface: 'np',
    category, kind: 'function', status: 'missing', availability: 'missing',
    in_default_scope: false, extended: true, numsharp_signatures: [],
    ...overrides,
  };
}

const fixture = [
  row('numpy.add', 'Arithmetic', { status: 'available', availability: 'exact', in_default_scope: true, extended: false }),
  row('numpy.subtract', 'Arithmetic', { status: 'partial', availability: 'exact', in_default_scope: true, extended: false }),
  row('numpy.random.Generator.normal', 'Random: generators', { surface: 'random.Generator', kind: 'method', status: 'available', availability: 'exact', disposition: 'object' }),
  row('numpy.random.Generator.integers', 'Random: generators', { surface: 'random.Generator', kind: 'method' }),
  row('numpy.add.reduce', 'Universal function objects', { surface: 'ufunc', name: 'add.reduce', kind: 'method', status: 'unsupported' }),
  row('numpy.strings.upper', 'String operations', { surface: 'strings' }),
  row('numpy.random.PCG64', 'Random bit generators', { surface: 'random', kind: 'class', status: 'available', availability: 'exact' }),
  row('numpy.pi', 'Constants', { kind: 'constant', extended: false, status: 'available', availability: 'exact' }),
  row('numpy.testing', 'Modules', { kind: 'module', extended: false }),
  row('NumSharp.NDArray.ToArray', 'Conversion extensions', { origin: 'numsharp', surface: 'ndarray', kind: 'method', extended: false, status: 'extension', availability: 'extension' }),
];

// Run the page's inline script against a stub DOM (one recording element per id in the page) and
// return its exposed functions with the fixture loaded; every function a test calls must be listed
// in the `globalThis.dashboard` replacement below.
function dashboard() {
  const elements = new Map();
  const ids = [...markdown.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
  for (const id of ids) {
    elements.set(id, {
      id, value: 'all', innerHTML: '', textContent: '', dataset: {}, options: [{ value: 'all' }],
      replaceChildren(first) { this.options = [first]; this.value = first.value; },
      appendChild(option) { this.options.push(option); },
      querySelectorAll() { return []; }, addEventListener() {}, scrollIntoView() {},
    });
  }
  const element = (id) => elements.get(id);
  element('cov-search').value = '';
  element('cov-scope').value = 'numpy';
  element('cov-sort').value = 'gap';
  const root = { querySelector: (selector) => element(selector.slice(1)), querySelectorAll: () => [] };
  const document = {
    getElementById: () => root,
    createElement: () => ({ value: '', textContent: '' }),
    addEventListener() {},
  };
  const context = vm.createContext({ document, window: {}, console });
  const exposed = inline.replace(/\n  initialize\(\);\s*\n\}\)\(\);\s*$/, '\n  globalThis.dashboard = { state, rowInScope, summarize, surfaceLabel, apiLabel, scopedRows, initializeMetadata, initializeFilters, renderSummary, filterRows, changeScope, resetFilters, applyPreset, tooltipContent, parityClass, signatureClass, signatureMarks };\n})();');
  assert.notEqual(exposed, inline, 'test harness must replace only the initialization call');
  new vm.Script(exposed).runInContext(context);
  const api = context.dashboard;
  api.state.rows = fixture.map((item) => ({ ...item }));
  api.initializeFilters();
  api.renderSummary();
  api.filterRows();
  return { api, element };
}

test('expanded API scope includes object methods and excludes supporting exports', () => {
  const { api } = dashboard();
  assert.equal(api.scopedRows().length, 6);
  assert.equal(api.summarize(api.scopedRows()).coverage, 100 / 3);
  const all = api.summarize(api.state.rows);
  assert.equal(all.numpy, 6);
  assert.equal(all.availableApis, 2);
  assert.equal(all.coverage, 100 / 3, 'constants/classes/extensions must not inflate API availability');
  assert.equal(api.state.rows.filter((item) => api.rowInScope(item, 'catalog')).length, 9);
  assert.equal(api.state.rows.filter((item) => api.rowInScope(item, 'extended')).length, 4);
});

test('scoreboards display every scoped surface and category', () => {
  const { api, element } = dashboard();
  for (const item of api.scopedRows()) {
    assert.ok(element('cov-surface-grid').innerHTML.includes(`data-surface="${item.surface}"`));
    assert.ok(element('cov-category-grid').innerHTML.includes(`data-category="${item.category}"`));
  }
  assert.match(element('cov-surface-grid').innerHTML, /np\.random\.Generator\.\*/);
  assert.match(element('cov-surface-grid').innerHTML, /np\.ufunc\.\*/);
  assert.match(element('cov-scope-note').textContent, /6 entries across 4 surfaces and 4 capability areas/);
});

test('scope changes update scoreboards, filters, tooltip rows and explorer together', () => {
  const { api, element } = dashboard();
  element('cov-search').value = 'stale';
  element('cov-surface').value = 'strings';
  element('cov-scope').value = 'default';
  api.changeScope();
  assert.equal(api.state.filtered.length, 2);
  assert.equal(element('cov-search').value, '');
  assert.equal(element('cov-surface').value, 'all');
  assert.deepEqual(Array.from(element('cov-surface').options, (item) => item.value), ['all', 'np']);
  assert.ok(!element('cov-surface-grid').innerHTML.includes('random.Generator'));
  assert.match(element('cov-metrics').innerHTML, /1 of 2 comparable NumPy APIs/);
  assert.match(api.tooltipContent({ dataset: { tooltipGroup: 'surface:np' } }), /2 entries/);
  assert.match(element('cov-result-count').textContent, /2 of 2 entries · Headline comparison/);
});

test('card presets clear conflicting explorer filters while preserving scope', () => {
  const { api, element } = dashboard();
  element('cov-search').value = 'np.strings.upper';
  element('cov-category').value = 'String operations';
  element('cov-status').value = 'missing';
  element('cov-kind').value = 'function';
  element('cov-mapping').value = 'missing';
  api.applyPreset('surface', 'random.Generator');
  assert.equal(element('cov-scope').value, 'numpy');
  assert.equal(api.state.filtered.length, 2);
  assert.ok(api.state.filtered.every((item) => item.surface === 'random.Generator'));
  api.applyPreset('gaps');
  assert.equal(api.state.filtered.length, 3);
  assert.ok(api.state.filtered.some((item) => item.status === 'unsupported'));
  api.applyPreset('exact');
  assert.equal(api.state.filtered.length, 3, 'exact mapping is independent of partial support');
});

test('search accepts displayed np aliases and qualified object identifiers', () => {
  const { api, element } = dashboard();
  element('cov-search').value = 'np.random.Generator.normal';
  api.filterRows();
  assert.equal(api.state.filtered.length, 1);
  assert.equal(api.apiLabel(api.state.filtered[0]), 'np.random.Generator.normal');
  assert.match(element('cov-detail').innerHTML, /Extended NumPy API · Object members/);
  element('cov-search').value = 'numpy.add.reduce';
  api.filterRows();
  assert.equal(api.state.filtered.length, 1);
  assert.match(element('cov-results').innerHTML, /np\.add\.reduce/);
});

test('extension-only scope has no NumPy percentage and gaps do not jump scopes', () => {
  const { api, element } = dashboard();
  element('cov-scope').value = 'extensions';
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /No comparable NumPy APIs in this scope/);
  assert.match(element('cov-status-track').innerHTML, /data-status="extension"/);
  api.applyPreset('gaps');
  assert.equal(element('cov-scope').value, 'extensions');
  assert.equal(api.state.filtered.length, 0);
  api.resetFilters();
  assert.equal(api.state.filtered.length, 1);
  assert.equal(element('cov-scope').value, 'extensions');
});

test('tooltips preserve colon category names and start on a populated tab', () => {
  const { api } = dashboard();
  const category = api.tooltipContent({ dataset: { tooltipGroup: 'category:Random: generators' } });
  assert.match(category, /2 entries/);
  assert.match(category, /np\.random\.Generator\.normal/);
  const gaps = api.tooltipContent({ dataset: { tooltipGroup: 'status:unsupported' } });
  assert.match(gaps, /aria-selected="true" data-tip-tab="gaps"/);
  assert.match(gaps, /np\.add\.reduce/);
});

test('headline metadata retains the published denominator and validates it', () => {
  const { api, element } = dashboard();
  const data = { numpy_version: '2.x', numsharp_assembly_version: 'test', schema_version: 1, summary: { default_scope: { total: 2, available: 1 }, catalog_rows: fixture.length } };
  api.initializeMetadata(data);
  assert.equal(element('cov-headline-reference').textContent, 'Headline comparison: 50.0% (1/2 APIs).');
  data.summary.default_scope.total = 100;
  assert.throws(() => api.initializeMetadata(data), /does not match its row inventory/);
});

test('declared but inapplicable ufunc methods stay searchable with a scoped disclosure', () => {
  const { api, element } = dashboard();
  // An artifact from before generator 1.17.0 counted a refused call as a gap; the page says so (excludesRows off).
  api.state.excludesRows = false;
  api.state.rows.push(row('numpy.sin.reduce', 'Universal function objects', { surface: 'ufunc', name: 'sin.reduce', kind: 'method', applicability: 'not_applicable' }));
  api.changeScope();
  assert.match(element('cov-applicability-note').textContent, /1 declared contract whose calls NumPy rejects \(ufunc methods/);
  assert.equal(api.scopedRows().length, 7, 'all declared API contracts remain countable');
  element('cov-search').value = 'np.sin.reduce';
  api.filterRows();
  assert.equal(api.state.filtered.length, 1);
  assert.match(element('cov-detail').innerHTML, /NumPy rejects this ufunc method/);
  element('cov-scope').value = 'default';
  api.changeScope();
  assert.equal(element('cov-applicability-note').textContent, '');
});

test('a refused Python protocol is disclosed as a protocol, not as a ufunc method', () => {
  const { api, element } = dashboard();
  api.state.excludesRows = false;  // the pre-1.17 disclosure; the 1.17 one is the test after this one
  api.state.rows.push(row('numpy.ndarray.__delitem__', 'Array protocols', { surface: 'ndarray', name: '__delitem__', kind: 'method', applicability: 'not_applicable', python_protocol: true }));
  api.state.rows.push(row('numpy.sin.reduce', 'Universal function objects', { surface: 'ufunc', name: 'sin.reduce', kind: 'method', applicability: 'not_applicable' }));
  api.changeScope();
  assert.match(element('cov-applicability-note').textContent, /2 declared contracts whose calls NumPy rejects/);
  element('cov-search').value = 'ndarray.__delitem__';
  api.filterRows();
  assert.equal(api.state.filtered.length, 1);
  assert.match(element('cov-detail').innerHTML, /NumPy rejects every call of this protocol/);
  assert.doesNotMatch(element('cov-detail').innerHTML, /ufunc method/);
});

test('refused calls and inherited repeats are listed in the API scopes but outside every count (generator 1.17)', () => {
  const { api, element } = dashboard();
  api.state.rows.push(
    row('numpy.sin.reduce', 'Universal function objects', { surface: 'ufunc', name: 'sin.reduce', kind: 'method', applicability: 'not_applicable' }),
    row('numpy.memmap.sum', 'Memory-mapped arrays', { surface: 'memmap', name: 'sum', kind: 'method', object_type: 'numpy.memmap', inherited_repeat: 'numpy.ndarray' }));
  api.changeScope();
  const scoped = api.summarize(api.scopedRows());
  assert.equal(api.scopedRows().length, 8, 'both rows stay listed');
  assert.equal(scoped.numpy, 6, 'neither enters the denominator');
  assert.equal(scoped.coverage, 100 / 3, 'the percentage is the six counted APIs');
  assert.equal(scoped.missing + scoped.unsupported, 3, 'neither is a gap');
  assert.deepEqual([scoped.excluded, scoped.excludedRefused, scoped.excludedInherited], [2, 1, 1]);
  assert.match(element('cov-status-track').innerHTML, /data-status="excluded"/);
  assert.match(element('cov-metrics').innerHTML, /2 not counted/);
  assert.match(element('cov-applicability-note').textContent, /2 entries that no percentage or gap count includes: 1 call NumPy itself rejects .* and 1 member inherited unchanged/);
  element('cov-status').value = 'excluded';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.memmap.sum', 'numpy.sin.reduce']);
  assert.match(element('cov-results').innerHTML, /is-excluded" title="Not counted: inherited unchanged from np\.ndarray/);
  element('cov-search').value = 'numpy.memmap.sum';
  api.filterRows();
  assert.match(element('cov-detail').innerHTML, /Not counted: inherited unchanged from np\.ndarray, whose own row counts it; NumSharp has no type for np\.memmap\./);
  element('cov-search').value = '';
  element('cov-status').value = 'gaps';
  api.filterRows();
  assert.ok(api.state.filtered.every((item) => !['numpy.memmap.sum', 'numpy.sin.reduce'].includes(item.id)), 'never a gap');
  const memmap = api.tooltipContent({ dataset: { tooltipGroup: 'surface:memmap' } });
  assert.match(memmap, /data-tip-tab="gaps">Gaps \(0\)/, 'the tooltip lists no gap');
  assert.match(memmap, /data-tip-tab="other">Partial \/ NumSharp-only \/ not counted \(1\)/);
  // An artifact from before generator 1.17.0 counted both rows; the page then counts them as its summary did.
  api.state.excludesRows = false;
  assert.equal(api.summarize(api.scopedRows()).numpy, 8);
});

test('reviewed Python runtime contracts show their own explanation outside the gap counts', () => {
  const { api, element } = dashboard();
  const id = 'numpy.random.PCG64.capsule';
  api.state.rows.push(row(id, 'Random', { surface: 'random', name: 'PCG64.capsule', kind: 'property',
    applicability: 'python_runtime', runtime_contract: 'A CPython PyCapsule wraps the native generator.' }));
  api.changeScope();
  const scoped = api.summarize(api.scopedRows());
  assert.deepEqual([scoped.numpy, scoped.excluded, scoped.excludedRuntime], [6, 1, 1]);
  assert.match(element('cov-applicability-note').textContent, /1 expose Python runtime objects/);
  element('cov-status').value = 'excluded';
  element('cov-search').value = 'native generator';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), [id]);
  assert.match(element('cov-detail').innerHTML, /A CPython PyCapsule wraps the native generator/);
});

test('the expanded scope is recounted against a generator 1.17 summary', () => {
  const { api } = dashboard();
  api.state.rows.push(row('numpy.sin.reduce', 'Universal function objects', { surface: 'ufunc', name: 'sin.reduce', kind: 'method', applicability: 'not_applicable' }));
  const data = { numpy_version: '2.x', numsharp_assembly_version: 'test', schema_version: 1,
    summary: { default_scope: { total: 2, available: 1 }, catalog_rows: 11,
      api_scope: { total: 6, available: 2, excluded: { total: 1, not_applicable: 1, inherited_repeat: 0 } } } };
  api.initializeMetadata(data);
  assert.equal(api.state.excludesRows, true);
  data.summary.api_scope.excluded.total = 0;
  assert.throws(() => api.initializeMetadata(data), /expanded summary does not match its row inventory/);
  data.summary.api_scope.excluded.total = 1;
  data.summary.api_scope.excluded.not_applicable = 0;
  data.summary.api_scope.excluded.python_runtime = 1;
  assert.throws(() => api.initializeMetadata(data), /expanded summary does not match its row inventory/);
  data.summary.api_scope.excluded.not_applicable = 1;
  data.summary.api_scope.excluded.python_runtime = 0;
  data.summary.api_scope.total = 7;
  assert.throws(() => api.initializeMetadata(data), /expanded summary does not match its row inventory/);
  // A pre-1.17 summary has no `excluded`: nothing is recounted and every row counts.
  delete data.summary.api_scope;
  api.initializeMetadata(data);
  assert.equal(api.state.excludesRows, false);
});

test('large card grids scroll without dropping any surfaces or categories', () => {
  const { api, element } = dashboard();
  for (let index = 0; index < 13; index++) {
    api.state.rows.push(row(`numpy.family${index}.operation`, `Capability ${index}`, { surface: `family${index}` }));
  }
  api.changeScope();
  assert.equal(element('cov-surface-grid').dataset.scrollable, 'true');
  assert.equal(element('cov-category-grid').dataset.scrollable, 'true');
  assert.match(element('cov-surface-count').textContent, /scroll to explore/);
  assert.match(element('cov-category-count').textContent, /scroll to explore/);
  assert.match(element('cov-surface-grid').innerHTML, /data-surface="family12"/);
  assert.match(element('cov-category-grid').innerHTML, /data-category="Capability 12"/);
  element('cov-scope').value = 'default';
  api.changeScope();
  assert.equal(element('cov-surface-grid').dataset.scrollable, 'false');
  assert.equal(element('cov-category-grid').dataset.scrollable, 'false');
});

test('projected polynomial and masked-array groups stay merged across cards, filters and tooltips', () => {
  const { api, element } = dashboard();
  const polynomialIds = [
    'numpy.polyfit', 'numpy.polyval', 'numpy.poly1d.roots',
    'numpy.polynomial.polynomial.polyval', 'numpy.polynomial.chebyshev.chebval',
    'numpy.polynomial.legendre.legval', 'numpy.polynomial.hermite.hermval',
    'numpy.polynomial.hermite_e.hermeval', 'numpy.polynomial.laguerre.lagval',
    'numpy.polynomial.chebyshev.Chebyshev.deriv',
    'numpy.polynomial.polyutils.as_series',
  ];
  api.state.rows = [
    ...polynomialIds.map((id, index) => row(id, 'Polynomials', {
      surface: 'polynomial', in_default_scope: index < 2, extended: index >= 2,
    })),
    row('numpy.polynomial.polynomial.Polynomial', 'Polynomials', { surface: 'polynomial', kind: 'class' }),
    // Object first: the shared label must not be inferred as np.ma.MaskedArray.*.
    row('numpy.ma.MaskedArray.sum', 'Masked arrays', { surface: 'ma', kind: 'method' }),
    row('numpy.ma.masked_where', 'Masked arrays', { surface: 'ma' }),
  ];
  for (const scope of ['numpy', 'catalog', 'all']) {
    element('cov-scope').value = scope;
    api.changeScope();
    assert.deepEqual(Array.from(element('cov-surface').options, (item) => item.value), ['all', 'ma', 'polynomial']);
    assert.deepEqual(Array.from(element('cov-category').options, (item) => item.value), ['all', 'Masked arrays', 'Polynomials']);
    assert.equal((element('cov-surface-grid').innerHTML.match(/data-surface="polynomial"/g) || []).length, 1);
    assert.equal((element('cov-surface-grid').innerHTML.match(/data-surface="ma"/g) || []).length, 1);
    assert.equal((element('cov-category-grid').innerHTML.match(/data-category="Polynomials"/g) || []).length, 1);
    assert.match(element('cov-surface-grid').innerHTML, /<code>np\.polynomial\.\*<\/code>/);
    assert.match(element('cov-surface-grid').innerHTML, /<code>np\.ma\.\*<\/code>/);
    assert.doesNotMatch(element('cov-surface-grid').innerHTML, /data-surface="(?:ma\.MaskedArray|poly1d|polynomial\.)/);
    api.applyPreset('surface', 'polynomial');
    const expectedPolynomials = polynomialIds.length + (scope === 'numpy' ? 0 : 1);
    assert.equal(api.state.filtered.length, expectedPolynomials);
    const polynomialTooltip = api.tooltipContent({ dataset: { tooltipGroup: 'surface:polynomial' } });
    assert.ok(polynomialTooltip.includes(`${expectedPolynomials} entries`));
    assert.match(polynomialTooltip, /np\.polyfit/);
    assert.match(polynomialTooltip, /np\.polynomial\.chebyshev\.Chebyshev\.deriv/);
    api.applyPreset('category', 'Polynomials');
    assert.equal(api.state.filtered.length, expectedPolynomials);
    api.applyPreset('surface', 'ma');
    assert.equal(api.state.filtered.length, 2);
    const maskedTooltip = api.tooltipContent({ dataset: { tooltipGroup: 'surface:ma' } });
    assert.match(maskedTooltip, /2 entries/);
    assert.match(maskedTooltip, /np\.ma\.MaskedArray\.sum/);
    assert.match(maskedTooltip, /np\.ma\.masked_where/);
  }
  element('cov-scope').value = 'default';
  api.changeScope();
  assert.deepEqual(Array.from(element('cov-surface').options, (item) => item.value), ['all', 'polynomial']);
  assert.equal(api.state.filtered.length, 2);
  assert.match(element('cov-results').innerHTML, /np\.polyfit/);
  assert.doesNotMatch(element('cov-results').innerHTML, /np\.polynomial\.polyfit/);
});

// ---- NumPy-oracle parity evidence (generator 1.10+: rows carry an `oracle` record) ----

function direct(contracts, extra = {}) {
  return {
    status: 'direct', contracts, error_contracts: 2, sources: { fuzz: contracts }, keys: ['sqrt'],
    files: ['unary.jsonl'], dtypes: ['float32', 'float64'], layouts: 26, pinned: false,
    pinned_contracts: 0, pins: [], ...extra,
  };
}

function aliasVia(id, contracts) {
  return {
    status: 'alias', contracts: 0, error_contracts: 0, sources: {}, keys: [], files: [], dtypes: [],
    layouts: 0, pinned: false, pinned_contracts: 0, pins: [],
    via: { id, contracts, rule: 'reviewed', reason: 'np.amax is an alias of np.max.', pinned: false },
  };
}

const oracleRows = () => [
  row('numpy.sqrt', 'Math', { status: 'available', availability: 'exact', in_default_scope: true, extended: false, oracle: direct(1200) }),
  row('numpy.exp', 'Math', { status: 'available', availability: 'exact', in_default_scope: true, extended: false,
    oracle: direct(40, { keys: ['exp'], files: ['unary.jsonl'], pinned: true, pinned_contracts: 40, pins: ['host-libm'] }) }),
  row('numpy.amax', 'Reductions', { status: 'available', availability: 'exact', in_default_scope: true, extended: false, oracle: aliasVia('numpy.max', 1648) }),
  row('numpy.histogram', 'Statistics', { status: 'available', availability: 'exact', in_default_scope: true, extended: false }),
  row('numpy.nextafter', 'Math', { status: 'missing', availability: 'missing', in_default_scope: true, extended: false }),
  row('numpy.ma.MaskedArray.flatten', 'Masked arrays', { surface: 'ma', kind: 'method', oracle: direct(408, { keys: ['ma.flatten'], files: ['ma_manip.jsonl'] }) }),
  row('numsharp.np.evaluate', 'NumSharp-only APIs', { origin: 'numsharp', kind: 'method', extended: false, status: 'extension', availability: 'extension', oracle: direct(29563, { keys: ['evaluate'], files: ['evaluate.jsonl'] }) }),
];

test('oracle parity classes mirror the generator classify() for every status', () => {
  const { api } = dashboard();
  const rows = oracleRows();
  const classes = Object.fromEntries(rows.map((item) => [item.id, api.parityClass(item)]));
  assert.deepEqual(classes, {
    'numpy.sqrt': 'verified-direct',
    'numpy.exp': 'verified-direct',
    'numpy.amax': 'verified-alias',
    'numpy.histogram': 'unverified',
    'numpy.nextafter': 'none',
    'numpy.ma.MaskedArray.flatten': 'uncredited',
    'numsharp.np.evaluate': 'verified-direct',
  });
  // Partial rows are credited too; a row the catalog calls missing is never "verified".
  assert.equal(api.parityClass(row('numpy.shape', 'X', { status: 'partial' })), 'unverified');
  assert.equal(api.parityClass(row('numpy.shape', 'X', { status: 'partial', oracle: direct(3) })), 'verified-direct');
  assert.equal(api.parityClass(row('numpy.x', 'X', { status: 'unsupported', oracle: direct(3) })), 'uncredited');
  const counts = api.summarize(rows);
  assert.equal(counts.oracle, 4, 'the NumSharp-only row counts as verified, the uncredited row does not');
  assert.equal(counts.oracleApis, 3, 'only comparable NumPy APIs enter the oracle percentage');
  assert.equal(counts.oracleDirect, 3);
  assert.equal(counts.oracleAlias, 1);
  assert.equal(counts.oracleUnverified, 1);
  assert.equal(counts.oracleUncredited, 1);
  assert.equal(counts.oracleCoverage, 50, '3 verified of 6 comparable APIs');
});

test('oracle metric, filter, badges and search follow the selected scope', () => {
  const { api, element } = dashboard();
  api.state.rows = oracleRows();
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /Oracle-verified parity/);
  assert.match(element('cov-metrics').innerHTML, /50\.0%/);
  assert.match(element('cov-metrics').innerHTML, /3 of 6 replay committed NumPy oracle contracts · 1 available without/);
  assert.match(element('cov-metrics').innerHTML, /data-metric-action="oracle"/);
  assert.deepEqual(Array.from(element('cov-oracle').options, (item) => item.value),
    ['all', 'verified', 'verified-direct', 'verified-alias', 'uncredited', 'unverified', 'none']);
  assert.match(element('cov-surface-grid').innerHTML, /3 oracle-verified/);
  api.applyPreset('oracle');
  assert.equal(element('cov-oracle').value, 'verified');
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.amax', 'numpy.exp', 'numpy.sqrt']);
  assert.equal((element('cov-results').innerHTML.match(/class="cov-result-oracle"/g) || []).length, 3);
  element('cov-oracle').value = 'unverified';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.histogram']);
  assert.doesNotMatch(element('cov-results').innerHTML, /cov-result-oracle/);
  api.resetFilters();
  assert.equal(element('cov-oracle').value, 'all');
  element('cov-search').value = 'ma_manip.jsonl';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.ma.MaskedArray.flatten'], 'oracle files are searchable');
  element('cov-scope').value = 'extensions';
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /1 oracle-verified entries in this scope/);
});

test('detail pane renders contracts, host pins, alias via and the two gap readings', () => {
  const { api, element } = dashboard();
  api.state.rows = oracleRows();
  api.changeScope();
  const show = (id) => { element('cov-search').value = id; api.filterRows(); return element('cov-detail').innerHTML; };
  const sqrt = show('numpy.sqrt');
  // The pane names no NumPy release (the page's NumPy pill names the pinned one, numpy-version.txt), so the text
  // survives a NumPy bump; the NumPy 2.5.4 bump made it pin-agnostic.
  assert.match(sqrt, /<strong>1,200<\/strong> committed NumPy oracle contracts replayed against NumSharp in CI/);
  assert.match(sqrt, /2 error-message contracts/);
  assert.match(sqrt, /<code>float32<\/code> <code>float64<\/code> · 26 memory layouts/);
  assert.doesNotMatch(sqrt, /pinned host/);
  const exp = show('numpy.exp');
  assert.match(exp, /40 of 40 contracts are hard-gated only on the pinned host \(the win-amd64 CRT libm\)/);
  assert.match(exp, /40 contracts · pinned host only/);
  const amax = show('numpy.amax');
  assert.match(amax, /Verified through <code>np\.max<\/code>'s 1,648 contracts \(reviewed delegation alias\)/);
  assert.match(amax, /Via np\.max/);
  const flatten = show('numpy.ma.MaskedArray.flatten');
  assert.match(flatten, /credits no NumSharp member under this NumPy name/);
  assert.match(flatten, /408 contracts, not credited/);
  const histogram = show('numpy.histogram');
  assert.match(histogram, /No committed NumPy-oracle contract exercises this API/);
  const nextafter = show('numpy.nextafter');
  assert.doesNotMatch(nextafter, /NumPy oracle evidence/, 'a missing API without contracts gets no evidence block');
  assert.match(nextafter, /No oracle evidence/);
});

test('metadata publishes oracle totals and rejects a classification drift', () => {
  const { api, element } = dashboard();
  api.state.rows = oracleRows();
  const data = {
    numpy_version: '2.4.2', numsharp_assembly_version: 'test', schema_version: 1,
    oracle: { contracts: 251498 },
    summary: { default_scope: { total: 5, available: 4, oracle_verified: 3 }, catalog_rows: 7 },
  };
  api.initializeMetadata(data);
  assert.match(element('cov-meta').innerHTML, /251,498 NumPy oracle contracts/);
  assert.equal(element('cov-oracle-reference').textContent,
    'Headline oracle-verified: 60.0% (3/5 APIs; 1 available APIs without contracts).');
  data.summary.default_scope.oracle_verified = 4;
  assert.throws(() => api.initializeMetadata(data), /oracle summary does not match/);
  delete data.summary.default_scope.oracle_verified;
  api.initializeMetadata(data);
  assert.equal(element('cov-oracle-reference').textContent, '', 'pre-1.10 artifacts render without the oracle line');
});

// The site renders whatever the data branch's inventory/latest holds, and master's CI publishes the
// inventory its own generator writes. A generator without the oracle join (master's 1.6.0) records no
// `oracle` field on any row: the page must not read that as "no contracts" for every API (it showed
// "Oracle-verified parity 0.0% (0 of 560)" and an "Available, no oracle contracts" filter).
test('an artifact without oracle evidence (generator < 1.10) hides every oracle element', () => {
  const { api, element } = dashboard();
  api.state.rows = oracleRows().map(({ oracle, ...rest }) => rest);
  api.initializeMetadata({
    numpy_version: '2.4.2', numsharp_assembly_version: '0.70.0.0', schema_version: 1,
    summary: { default_scope: { total: 5, available: 4 }, catalog_rows: 7 },
  });
  assert.equal(api.state.hasOracle, false);
  assert.ok(api.state.rows.every((item) => api.parityClass(item) === 'none'), 'no row reads as unverified');
  assert.equal(element('cov-oracle-reference').textContent, '');
  assert.equal(element('cov-lede-oracle').hidden, true, 'the lede no longer promises oracle contracts');
  assert.equal(element('cov-oracle-explainer').hidden, true, 'the reading guide drops the oracle paragraph');
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /Scoped API availability/);
  assert.doesNotMatch(element('cov-metrics').innerHTML, /Oracle-verified parity/);
  assert.doesNotMatch(element('cov-surface-grid').innerHTML, /oracle-verified/);
  assert.doesNotMatch(element('cov-category-grid').innerHTML, /oracle-verified/);
  assert.doesNotMatch(api.tooltipContent({ dataset: { tooltipGroup: 'surface:np' } }), /oracle-verified/);
  assert.deepEqual(Array.from(element('cov-oracle').options, (item) => item.value), ['all', 'none']);
  element('cov-search').value = 'numpy.histogram';
  api.filterRows();
  assert.equal(api.state.filtered.length, 1);
  assert.doesNotMatch(element('cov-detail').innerHTML, /[Oo]racle/, 'no oracle fact and no "no contracts" block');
  assert.doesNotMatch(element('cov-results').innerHTML, /cov-result-oracle/);
});

test('an artifact with oracle evidence keeps the oracle elements after metadata', () => {
  const { api, element } = dashboard();
  api.state.rows = oracleRows();
  api.initializeMetadata({
    numpy_version: '2.4.2', numsharp_assembly_version: 'test', schema_version: 1, oracle: { contracts: 251498 },
    summary: { default_scope: { total: 5, available: 4, oracle_verified: 3 }, catalog_rows: 7 },
  });
  assert.equal(api.state.hasOracle, true);
  assert.equal(element('cov-lede-oracle').hidden, false);
  assert.equal(element('cov-oracle-explainer').hidden, false);
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /Oracle-verified parity/);
  assert.match(element('cov-surface-grid').innerHTML, /3 oracle-verified/);
  assert.match(api.tooltipContent({ dataset: { tooltipGroup: 'surface:np' } }), /3 oracle-verified/);
});

// ---- Signature parity (generator 1.15+: credited calls carry a `signature` record) ----

// A credited headline row with the given signature record (coverage/signature_parity.py's shape).
function signed(id, signature, overrides = {}) {
  return row(id, 'Math', { status: 'available', availability: 'exact', in_default_scope: true, extended: false, signature, ...overrides });
}

// One row per record shape the generator emits: identical (with and without informational notes),
// each mark (M X O T N), a closest-overload-only difference, not compared, and an uncredited API.
const signatureRows = () => [
  signed('numpy.sum', { status: 'differs', spelling: 'exact', overloads: 7, missing: ['out', 'initial', 'where'],
    order: ['keepdims: NumPy #4, C# #3'], closest: 'NDArray sum(NDArray a, int? axis = null)', numpy: 'sum(a, axis=None, ...)' }),
  signed('numpy.transpose', { status: 'differs', spelling: 'exact', overloads: 1, missing: ['axes (C#: premute)'],
    foreign: ['premute'], closest: 'NDArray transpose(NDArray a, int[] premute = null)', numpy: 'transpose(a, axes=None)' }),
  signed('numpy.inner', { status: 'identical', spelling: 'exact', overloads: 1, closest: 'NDArray inner(NDArray a, NDArray b)', numpy: 'inner(a, b, /)' }),
  signed('numpy.acos', { status: 'differs', spelling: 'alias', overloads: 1, excluded: ['casting', 'order'],
    closest: 'NDArray arccos(NDArray x)', numpy: 'acos(x, /, out=None, ...)' }, { availability: 'alias' }),
  signed('numpy.zeros', { status: 'differs', spelling: 'exact', overloads: 1, typecode: ['System.Type dtype'],
    excluded: ['like'], closest: 'NDArray zeros(Shape shape, System.Type dtype = null)', numpy: 'zeros(shape, dtype=None, ...)' }),
  signed('numpy.full', { status: 'identical', spelling: 'exact', overloads: 1, null_default: ["order: 'C' vs null"],
    excluded: ['like'], closest: 'NDArray full(Shape shape, object fill_value)', numpy: 'full(shape, fill_value, ...)' }),
  signed('numpy.std', { status: 'differs', spelling: 'exact', overloads: 1, order: ['ddof: NumPy #4, C# #3'],
    required: ['ddof'], closest: 'NDArray std(NDArray a, int ddof)', numpy: 'std(a, axis=None, ...)' }),
  signed('numpy.astype', { status: 'not-compared', spelling: 'exact', reason: 'credited through NumSharp.NDArray.astype, whose receiver is an argument of the NumPy call or the other way round' }),
  row('numpy.nextafter', 'Math', { status: 'missing', availability: 'missing', in_default_scope: true, extended: false }),
];

test('signature classes, marks and counts mirror the generator for every record shape', () => {
  const { api } = dashboard();
  const rows = signatureRows();
  const shown = Object.fromEntries(rows.map((item) => [item.id, `${api.signatureClass(item)}:${api.signatureMarks(item)}`]));
  assert.deepEqual(shown, {
    'numpy.sum': 'differs:MO', 'numpy.transpose': 'differs:MX', 'numpy.inner': 'identical:',
    'numpy.acos': 'differs:N', 'numpy.zeros': 'differs:T', 'numpy.full': 'identical:',
    'numpy.std': 'differs:', 'numpy.astype': 'not-compared:', 'numpy.nextafter': 'none:',
  });
  // An alias that could not be compared still shows N: its spelling is another name either way.
  assert.equal(api.signatureMarks(signed('numpy.shape', { status: 'not-compared', spelling: 'alias', reason: 'credited to a property' })), 'N');
  const counts = api.summarize(rows);
  assert.equal(counts.signature, 2);
  assert.equal(counts.signatureApis, 2);
  assert.equal(counts.signatureDiffers, 5);
  assert.equal(counts.signatureNotCompared, 1);
  assert.deepEqual([counts.signatureMissing, counts.signatureForeign, counts.signatureOverloaded, counts.signatureTypecode, counts.signatureOtherName], [2, 1, 1, 1, 1]);
  assert.equal(counts.signatureCoverage, 100 * 2 / 9, 'identical over every comparable API of the scope, as the generator divides');
});

test('signature metric, filter, badges and search follow the selected scope', () => {
  const { api, element } = dashboard();
  api.state.rows = signatureRows();
  api.changeScope();
  assert.match(element('cov-metrics').innerHTML, /NumPy-identical signatures/);
  assert.match(element('cov-metrics').innerHTML, /22\.2%/);
  assert.match(element('cov-metrics').innerHTML, /2 of 9 take NumPy&#039;s exact parameters · 5 differ/);
  assert.match(element('cov-metrics').innerHTML, /data-metric-action="signature"/);
  assert.deepEqual(Array.from(element('cov-signature').options, (item) => item.value),
    ['all', 'identical', 'differs', 'mark:M', 'mark:X', 'mark:O', 'mark:T', 'mark:N', 'not-compared', 'none']);
  assert.match(element('cov-surface-grid').innerHTML, /2 identical signatures/);
  assert.match(api.tooltipContent({ dataset: { tooltipGroup: 'surface:np' } }), /2 identical signatures/);
  api.applyPreset('signature');
  assert.equal(element('cov-signature').value, 'differs');
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.acos', 'numpy.std', 'numpy.sum', 'numpy.transpose', 'numpy.zeros']);
  // One badge per differing row, its letters the marks (a closest-overload-only difference reads "sig").
  const badges = [...element('cov-results').innerHTML.matchAll(/class="cov-result-signature"[^>]*>([^<]*)</g)].map((match) => match[1]).sort();
  assert.deepEqual(badges, ['MO', 'MX', 'N', 'T', 'sig']);
  element('cov-signature').value = 'mark:M';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.sum', 'numpy.transpose']);
  element('cov-signature').value = 'identical';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.full', 'numpy.inner']);
  assert.doesNotMatch(element('cov-results').innerHTML, /cov-result-signature/, 'an identical row carries no badge');
  api.resetFilters();
  assert.equal(element('cov-signature').value, 'all');
  element('cov-search').value = 'premute';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.transpose']);
  // A foreign name that appears nowhere else in the row: only the `foreign` list can match it.
  api.state.rows.push(signed('numpy.flip', { status: 'differs', spelling: 'exact', overloads: 1, foreign: ['axis_list'] }));
  element('cov-search').value = 'axis_list';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.flip'], 'foreign parameter names are searchable');
  element('cov-search').value = 'initial';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.sum'], 'missing parameter names are searchable');
});

test('detail pane renders marks, closest-overload differences and the not-compared reason', () => {
  const { api, element } = dashboard();
  api.state.rows = signatureRows();
  api.changeScope();
  // Select one API by searching for it and return the detail pane it renders.
  // id: the row id to search for (the first result becomes the selected row).
  const show = (id) => { element('cov-search').value = id; api.filterRows(); return element('cov-detail').innerHTML; };
  const transpose = show('numpy.transpose');
  assert.match(transpose, /Differs · M X/);
  assert.match(transpose, /<strong>M<\/strong> · no overload offers <code>axes \(C#: premute\)<\/code>/);
  assert.match(transpose, /<strong>X<\/strong> · NumPy has no <code>premute<\/code>/);
  assert.match(transpose, /Compared overload: <code>NDArray transpose\(NDArray a, int\[\] premute = null\)<\/code>/);
  const sum = show('numpy.sum');
  assert.match(sum, /<strong>O<\/strong> · 7 C# overloads; NumPy has one signature/);
  assert.match(sum, /Closest overload: <code>at another position: keepdims: NumPy #4, C# #3<\/code>/);
  const inner = show('numpy.inner');
  assert.match(inner, /Identical to NumPy/);
  assert.match(inner, /No mark: one C# overload has exactly NumPy's parameters under NumPy's name/);
  assert.match(inner, /cov-signature-block is-match/);
  const acos = show('numpy.acos');
  assert.match(acos, /<strong>N<\/strong> · credited through another name/);
  assert.match(acos, /not counted: <code>casting<\/code> <code>order<\/code>/);
  const zeros = show('numpy.zeros');
  assert.match(zeros, /<strong>T<\/strong> · dtype taken as <code>System\.Type dtype<\/code> instead of <code>DType<\/code>/);
  const full = show('numpy.full');
  assert.match(full, /Informational, a null default where NumPy has a value: <code>order: &#039;C&#039; vs null<\/code>/);
  const std = show('numpy.std');
  assert.match(std, /Differs \(closest overload\)/);
  assert.match(std, /<code>C# requires ddof<\/code>/);
  const astype = show('numpy.astype');
  assert.match(astype, /Not compared: credited through NumSharp\.NDArray\.astype/);
  const nextafter = show('numpy.nextafter');
  assert.doesNotMatch(nextafter, /NumPy signature parity/, 'an uncredited API gets no signature block');
  assert.match(nextafter, /No signature record/);
});

test('metadata recounts the signature headline and rejects a drift', () => {
  const { api, element } = dashboard();
  api.state.rows = signatureRows();
  const data = {
    numpy_version: '2.4.2', numsharp_assembly_version: 'test', schema_version: 1,
    summary: { default_scope: { total: 9, available: 8, signature_identical: 2, signature_differs: 5 }, catalog_rows: 9 },
  };
  api.initializeMetadata(data);
  assert.equal(api.state.hasSignature, true);
  assert.equal(element('cov-signature-reference').textContent,
    'Headline NumPy-identical signatures: 22.2% (2/9 APIs; 5 differ: 2 M, 1 X, 1 O, 1 T, 0 B, 0 L, 0 Q, 1 N).');
  assert.equal(element('cov-lede-signature').hidden, false);
  assert.equal(element('cov-signature-explainer').hidden, false);
  data.summary.default_scope.signature_identical = 3;
  assert.throws(() => api.initializeMetadata(data), /signature summary does not match/);
  data.summary.default_scope.signature_identical = 2;
  data.summary.default_scope.signature_differs = 4;
  assert.throws(() => api.initializeMetadata(data), /signature summary does not match/);
});

// An artifact published before generator 1.15 has no `signature` record on any row; reading that as
// "no record" for every API would claim 0.0% identical signatures.
test('an artifact without signature records (generator < 1.15) hides every signature element', () => {
  const { api, element } = dashboard();
  api.state.rows = signatureRows().map(({ signature, ...rest }) => rest);
  api.initializeMetadata({
    numpy_version: '2.4.2', numsharp_assembly_version: 'test', schema_version: 1,
    summary: { default_scope: { total: 9, available: 8 }, catalog_rows: 9 },
  });
  assert.equal(api.state.hasSignature, false);
  assert.equal(element('cov-signature-reference').textContent, '');
  assert.equal(element('cov-lede-signature').hidden, true);
  assert.equal(element('cov-signature-explainer').hidden, true);
  api.changeScope();
  assert.doesNotMatch(element('cov-metrics').innerHTML, /NumPy-identical signatures/);
  assert.doesNotMatch(element('cov-surface-grid').innerHTML, /identical signatures/);
  assert.doesNotMatch(api.tooltipContent({ dataset: { tooltipGroup: 'surface:np' } }), /identical signatures/);
  assert.deepEqual(Array.from(element('cov-signature').options, (item) => item.value), ['all', 'none']);
  element('cov-search').value = 'numpy.transpose';
  api.filterRows();
  assert.doesNotMatch(element('cov-detail').innerHTML, /NumPy signature<\/div>|NumPy signature parity/);
  assert.doesNotMatch(element('cov-results').innerHTML, /cov-result-signature/);
});

// ---- Generator 1.16+: records joined from the API diff gap map (marks symbols, probe findings, spellings) ----

// One C# spelling of a NumPy API as the generator writes it (coverage/signature_parity.spelling_from_gap).
function spelling(csharp, marks, extra = {}) {
  return { csharp, group: 'np', name: csharp.split('.').at(-1), numpy_kind: 'function', status: '',
    marks: { M: '', X: '', O: '', T: '', B: '', L: '', Q: '', ...marks }, overloads: 1, ...extra };
}

// One record per mark the gap map adds (B, L ● / ◦ / ◐, Q, T ◇), a row with three C# spellings, an adopted spelling,
// a row only the inventory's reflection compared, and a NumSharp-only member the gap map marks.
const gapRows = () => [
  signed('numpy.sum', { status: 'differs', spelling: 'exact', source: 'gap-map', overloads: 7,
    marks: { M: '●', X: '', O: '7', T: '', B: '', L: '●', Q: '●' }, missing: ['out', 'initial', 'where'],
    null: ['`axis`: argument 2: `<null>` -> `int`'],
    sequence: ['`axis` as a sequence: no overload fits; the closest one wants `int` for argument 2'],
    spellings: [spelling('np.sum', { M: '●', O: '7', L: '●', Q: '●' }, { overloads: 7 })] }),
  signed('numpy.linspace', { status: 'differs', spelling: 'exact', source: 'gap-map', overloads: 1,
    marks: { M: '', X: '', O: '', T: '', B: '●', L: '', Q: '' }, required: ['num'],
    binding: ['required parameters only: no overload takes 2 arguments — `np.linspace(1.0, 1.0)`'],
    spellings: [spelling('np.linspace', { B: '●' })] }),
  signed('numpy.random.normal', { status: 'differs', spelling: 'exact', source: 'gap-map', overloads: 3,
    marks: { M: '', X: '', O: '3', T: '', B: '', L: '◦', Q: '' }, null: ['`size`: null -> `Shape` (`default` binds)'],
    spellings: [spelling('np.random.normal', { O: '3', L: '◦' }, { overloads: 3 })] }),
  signed('numpy.all', { status: 'differs', spelling: 'exact', source: 'gap-map', overloads: 1,
    marks: { M: '', X: '', O: '', T: '', B: '', L: '◐', Q: '' }, null: ['`axis`: ambiguous (C# 12 only)'],
    spellings: [spelling('np.all', { L: '◐' })] }),
  signed('numpy.ndarray', { status: 'differs', spelling: 'exact', source: 'gap-map', overloads: 2,
    marks: { M: '●', X: '●', O: '11', T: '◇', B: '●', L: '', Q: '' }, missing: ['offset'], foreign: ['fillZeros'],
    generic: ['<TDType>(Shape shape)'], binding: ['required parameters only: no overload fits — `new NDArray(new Shape(2))`'],
    spellings: [spelling('np.ndarray', { O: '2' }, { overloads: 2 }),
      spelling('new NDArray(...)', { M: '●', X: '●', O: '11', B: '●' }, { overloads: 11 }),
      spelling('new NDArray<T>(...)', { M: '●', O: '9', T: '◇', B: '●' }, { overloads: 9 })] }, { kind: 'class' }),
  signed('numpy.acos', { status: 'differs', spelling: 'alias', source: 'gap-map', overloads: 1,
    marks: { M: '◦', X: '', O: '', T: '', B: '', L: '', Q: '' }, excluded: ['casting'],
    spellings: [spelling('np.arccos', { M: '◦' }, { via: 'numpy.arccos' })] }, { availability: 'alias' }),
  signed('numpy.matrix.tolist', { status: 'identical', spelling: 'exact', source: 'inventory', overloads: 1,
    marks: { M: '', X: '', O: '', T: '', B: '—', L: '—', Q: '—' } }, { surface: 'matrix', kind: 'method' }),
  row('numsharp.np.evaluate', 'NumSharp-only APIs', { origin: 'numsharp', status: 'extension', availability: 'extension',
    signature: { status: 'not-compared', spelling: 'exact', source: 'gap-map', reason: 'the gap map compares no NumPy signature here (NumSharp only)',
      marks: { M: '—', X: '—', O: '2', T: '', B: '', L: '', Q: '' },
      spellings: [spelling('np.evaluate', { M: '—', X: '—', O: '2' }, { numpy_kind: 'absent', overloads: 2 })] } }),
];

test('gap-map records: probe marks and their symbols mirror the generator, NumSharp-only rows keep O / T', () => {
  const { api } = dashboard();
  const rows = gapRows();
  const shown = Object.fromEntries(rows.map((item) => [item.id, `${api.signatureClass(item)}:${api.signatureMarks(item)}`]));
  assert.deepEqual(shown, {
    'numpy.sum': 'differs:MOLQ', 'numpy.linspace': 'differs:B', 'numpy.random.normal': 'differs:OL',
    'numpy.all': 'differs:L', 'numpy.ndarray': 'differs:MXOTB', 'numpy.acos': 'differs:N',
    'numpy.matrix.tolist': 'identical:', 'numsharp.np.evaluate': 'not-compared:O',
  });
  const counts = api.summarize(rows);
  assert.deepEqual([counts.signatureBinding, counts.signatureNull, counts.signatureSequence, counts.signatureMissing,
    counts.signatureOverloaded, counts.signatureTypecode], [2, 3, 1, 2, 3, 1],
    'the NumSharp-only O is not counted: only compared rows enter the mark counts');
});

test('gap-map records: B / L / Q filters, the findings, every C# spelling and the adopted source', () => {
  const { api, element } = dashboard();
  api.state.rows = gapRows();
  element('cov-scope').value = 'all';
  api.changeScope();
  const options = Array.from(element('cov-signature').options, (item) => item.value);
  for (const mark of ['mark:B', 'mark:L', 'mark:Q']) assert.ok(options.includes(mark), mark);
  element('cov-signature').value = 'mark:L';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.all', 'numpy.random.normal', 'numpy.sum']);
  element('cov-signature').value = 'mark:B';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id).sort(), ['numpy.linspace', 'numpy.ndarray']);
  api.resetFilters();
  const show = (id) => { element('cov-search').value = id; api.filterRows(); return element('cov-detail').innerHTML; };
  const sum = show('numpy.sum');
  assert.match(sum, /<strong>L<\/strong> · <code>null<\/code> refused where NumPy's default is None: <code>`axis`: argument 2: `&lt;null&gt;` -&gt; `int`<\/code>/);
  assert.match(sum, /<strong>Q<\/strong> · an integer sequence refused where NumPy's stubs allow one: <code>`axis` as a sequence: no overload fits; the closest one wants `int` for argument 2<\/code>/);
  assert.match(sum, /<strong>O<\/strong> · 7 C# overloads/);
  const normal = show('numpy.random.normal');
  assert.match(normal, /<strong>L ◦<\/strong> · <code>null<\/code> refused where NumPy's default is None \(only a <code>Shape<\/code>; <code>default<\/code> binds\)/);
  const all = show('numpy.all');
  assert.match(all, /<strong>L ◐<\/strong>.* at C# 12/);
  const linspace = show('numpy.linspace');
  assert.match(linspace, /<strong>B<\/strong> · a NumPy-style call does not compile: <code>required parameters only/);
  const ndarray = show('numpy.ndarray');
  assert.match(ndarray, /C# spellings: <code>np.ndarray<\/code> O2 · <code>new NDArray\(...\)<\/code> M● X● O11 B● · <code>new NDArray&lt;T&gt;\(...\)<\/code> M● O9 T◇ B●/);
  assert.match(ndarray, /<strong>T ◇<\/strong> · a generic type argument picks the dtype: <code>&lt;TDType&gt;\(Shape shape\)<\/code>/);
  const acos = show('numpy.acos');
  assert.match(acos, /\(as <code>np.arccos<\/code>: same C# member, same NumPy object\)/);
  assert.doesNotMatch(acos, /<strong>M<\/strong>/, 'M ◦ (plan-excluded parameters only) is not a missing-parameter line');
  const tolist = show('numpy.matrix.tolist');
  assert.match(tolist, /Compared by the inventory&#039;s own reflection only|Compared by the inventory's own reflection only/);
  assert.doesNotMatch(tolist, /and NumPy-style calls compile/, 'an unprobed identical row does not claim the probe ran');
  const evaluate = show('numsharp.np.evaluate');
  assert.match(evaluate, /Not compared: the gap map compares no NumPy signature here \(NumSharp only\)\. <strong>O<\/strong> · 2 C# overloads\./);
  element('cov-search').value = 'new ndarray<t>';
  api.filterRows();
  assert.deepEqual(api.state.filtered.map((item) => item.id), ['numpy.ndarray'], 'C# spellings are searchable');
});

test('metadata names the gap map when the artifact carries one', () => {
  const { api, element } = dashboard();
  api.state.rows = gapRows();
  api.initializeMetadata({
    numpy_version: '2.4.2', numsharp_assembly_version: 'test', schema_version: 1,
    signature_gap: { reconciliation: { tool: { numpy: 1206 } } },
    summary: { default_scope: { total: 7, available: 7, signature_identical: 1, signature_differs: 6 }, catalog_rows: 8 },
  });
  assert.match(element('cov-meta').innerHTML, /1,206 C# spellings signature-checked/);
  assert.equal(element('cov-signature-reference').textContent,
    'Headline NumPy-identical signatures: 14.3% (1/7 APIs; 6 differ: 2 M, 1 X, 3 O, 1 T, 2 B, 3 L, 1 Q, 1 N).');
});
