// node --test src/chat/workingSheet.test.mjs
// The display view of a working sheet. The first two tests read REAL end
// events of the catalogue path (tests/fixtures/show_working, re-run and
// compared by tests/test_driver_catalogue_path.py::
// test_the_panel_fixtures_are_real_end_events): a three-step chain that
// finished, and a chain that stopped on a missing input; a third has plan
// literals written as {value, unit} objects. The rest build
// their own sheets, two inputs each. Nothing here names a formula or a
// project.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

import { checkedWord, endingWords, entryWords, givenSource, literalQuantity, originWords, quantityText, readSheet, showNumber, unitWords, workingView } from './workingSheet.js'

const FIXTURES = new URL('../../../tests/fixtures/show_working/', import.meta.url)
const recorded = (name) => JSON.parse(readFileSync(new URL(name, FIXTURES), 'utf8'))

// What the screen shows of a view: every label and source word, no keys.
function shownWords(v) {
  return [
    ...v.givens.flatMap((g) => [g.what, g.source]),
    ...v.steps.flatMap((s) => [s.label, s.tool, ...s.needs, ...s.inputs.flatMap((i) => [i.name, i.from])]),
    ...v.missing.flatMap((m) => [m.label, m.for]),
  ].join(' | ')
}

test('real chain end event: steps in plan order, results resolved, every typed given from your words', () => {
  const turn = recorded('three_step_chain.json')
  const v = workingView(turn.sheet)
  assert.deepEqual(v.steps.map((s) => s.label), ['step 1', 'step 2', 'step 3'])
  assert.deepEqual(v.steps.map((s) => s.status), ['done', 'done', 'done'])
  assert.deepEqual(v.steps.map((s) => s.result.value), [7.2, 50.4, 100.8])
  // step 2 reads step 1's result, resolved from the sheet and named by place
  assert.deepEqual(v.steps[1].inputs[1], { name: 'a', from: 'step 1', value: 7.2, unit: 'm²' })
  assert.deepEqual(v.steps[0].inputs[1], { name: 'a', from: 'wall length', value: 12, unit: 'm' })
  // the user typed every figure: code marked each "user", none is unchecked
  assert.deepEqual(v.givens.map((g) => g.source), ['your words', 'your words', 'your words', 'your words'])
  assert.equal(v.unchecked, 0)
  assert.equal(endingWords(turn.ended), 'answered')
})

test('real stopped end event: the waiting step names its needs, the model-written given is not checked', () => {
  const turn = recorded('stopped_on_missing_input.json')
  const v = workingView(turn.sheet)
  assert.deepEqual(v.steps.map((s) => s.status), ['waiting_input', 'not_run'])
  assert.deepEqual(v.steps.map((s) => s.result), [null, null])
  assert.deepEqual(v.steps[0].needs, ['second value'])
  // step 2 reads step 1, which has no result: not available, never a number
  assert.deepEqual(v.steps[1].inputs[1], { name: 'a', from: 'step 1', missing: true })
  assert.deepEqual(v.missing, [{ for: 'step 1', label: 'pit plan area' }])
  // the model labelled the bulking factor "general knowledge"; code did not check it
  assert.deepEqual(v.givens.map((g) => [g.what, g.source]), [['pit depth', 'your words'], ['bulking factor', '']])
  assert.equal(v.unchecked, 1)
  assert.equal(endingWords(turn.ended), 'asked you for an input')
})

test('no internal id is put on screen, on both real end events', () => {
  for (const name of ['three_step_chain.json', 'stopped_on_missing_input.json']) {
    const words = shownWords(workingView(recorded(name).sheet))
    assert.doesNotMatch(words, /\b[gs]\d+\b/, `${name}: ${words}`)
    assert.doesNotMatch(words, /_/, `${name}: ${words}`)
  }
})

test("each check code records is shown as what code recorded, two givens each", () => {
  const cases = [
    ['user', 'your words'],
    ['calculator', 'a calculation'],
    ['passage', 'a retrieved passage'],
    ['tool', 'a platform look-up'],
    ['own_working', 'own working'],
    [true, 'a checked value'],
    ['a_kind_added_later', 'a checked value'],
  ]
  for (const [checked, word] of cases) {
    for (const value of [450000, 1.75]) {
      assert.equal(givenSource({ id: 'g1', value, checked }), word, String(checked))
    }
  }
})

test("a given code did not check is shown as not checked, whatever label the model wrote", () => {
  for (const given of [
    { id: 'g1', value: 12, source: 'user' },
    { id: 'g2', value: 7, source: 'bill p. 14' },
    { id: 'g3', value: 7, source: 'user', checked: '' },
    { id: 'g4', value: 7, source: 'user', checked: false },
    { id: 'g5', value: 7, source: 'user', checked: '  ' },
    { id: 'g6', value: 7, source: 'user', checked: null },
  ]) {
    assert.equal(givenSource(given), '', JSON.stringify(given))
  }
  assert.equal(givenSource(null), '')
  assert.equal(givenSource([{ checked: 'user' }]), '')
  for (const [marks, unchecked] of [[['user', undefined, 'passage'], 1], [[undefined, undefined, 'calculator'], 2]]) {
    const sheet = { givens: marks.map((checked, i) => ({ id: `g${i + 1}`, what: 'x', value: i, unit: 'm', checked })) }
    assert.equal(workingView(sheet).unchecked, unchecked)
  }
})

test('a given whose source was confirmed is shown with that source, by name and page', () => {
  const cases = [
    [{ source: 'project_corpus', kind: 'passage', doc_id: 'd1', doc_name: 'Conditions.pdf', page: 12 }, 'Conditions.pdf, p. 12'],
    [{ source: 'general_knowledge', kind: 'entry', doc_name: 'Curing guide', page: null }, 'Curing guide'],
    [{ source: 'project_corpus', kind: 'passage', doc_id: 'd9' }, 'a retrieved passage'],
    [{ source: 'user_input', kind: 'user' }, 'your words'],
    [{ source: 'user_input', kind: 'user', in_words: true }, 'your words (not written in these digits)'],
    [{ source: 'calculator', kind: 'step', step: 's2' }, 'a calculation'],
    [{ source: 'calculator', kind: 'tool', formula: 'Bill rows' }, 'a platform look-up'],
    [{ source: 'own_working', kind: 'own' }, 'own working'],
    [{ source: 'assumption', kind: 'assumption' }, 'an assumption'],
  ]
  for (const [origin, words] of cases) {
    assert.equal(originWords(origin), words, JSON.stringify(origin))
    assert.equal(givenSource({ id: 'g1', value: 7, source: 'the label', origin, checked: 'passage' }), words)
  }
})

test('a source the turn does not hold is never shown: the mark is, else nothing', () => {
  const origin = { source: null, stated: 'bill p. 14' }
  assert.equal(originWords(origin), '')
  assert.equal(givenSource({ id: 'g1', value: 7, source: 'bill p. 14', origin, checked: 'user' }), 'your words')
  assert.equal(givenSource({ id: 'g1', value: 7, source: 'bill p. 14', origin }), '')
  for (const none of [undefined, null, 'user', [], {}]) assert.equal(originWords(none), '')
})

test('checkedWord on its own, two inputs per word', () => {
  assert.equal(checkedWord('user'), 'your words')
  assert.equal(checkedWord('calculator'), 'a calculation')
  assert.equal(checkedWord('passage'), 'a retrieved passage')
  assert.equal(checkedWord('tool'), 'a platform look-up')
  assert.equal(checkedWord('own_working'), 'own working')
  assert.equal(checkedWord(true), 'a checked value')
  assert.equal(checkedWord('later'), 'a checked value')
  assert.equal(checkedWord(undefined), '')
  assert.equal(checkedWord(0), '')
})

test("a failed step shows no figure and no backend message, even with a result present", () => {
  for (const error of ["'formula:no_such_formula' is not a registered formula", 's1 is not a plan step']) {
    const sheet = {
      givens: [{ id: 'g1', what: 'x', value: 5, unit: 'm' }],
      plan: [{ id: 's1', entry: 'formula:arithmetic_step', inputs: { a: 'g1' } },
        { id: 's2', entry: 'formula:arithmetic_step', inputs: { a: 's1' } }],
      steps: [{ id: 's1', status: 'failed', error, result: { value: 9, unit: 'm3' } }],
    }
    const v = workingView(sheet)
    assert.equal(v.steps[0].status, 'failed')
    assert.equal(v.steps[0].result, null)
    assert.equal(JSON.stringify(v).includes(error), false)
    // step 2 reads the failed step: not available, not its stray result
    assert.deepEqual(v.steps[1].inputs[0], { name: 'a', from: 'step 1', missing: true })
  }
})

test('needs are shown only for a step waiting for an input', () => {
  for (const [status, needs] of [['failed', []], ['done', []], ['waiting_input', ['unit rate']]]) {
    const sheet = {
      plan: [{ id: 's1', entry: 'formula:arithmetic_step', inputs: {} }],
      steps: [{ id: 's1', status, needs: ['unit_rate'], result: { value: 1, unit: '' } }],
    }
    assert.deepEqual(workingView(sheet).steps[0].needs, needs, status)
  }
})

test('a status run_step does not write is shown as unknown, never raw', () => {
  for (const status of ['half_done', '']) {
    const sheet = { plan: [{ id: 's1', entry: 'x', inputs: {} }], steps: [{ id: 's1', status }] }
    assert.equal(workingView(sheet).steps[0].status, 'unknown')
  }
  const notRun = workingView({ plan: [{ id: 's1', entry: 'x', inputs: {} }], steps: [] })
  assert.equal(notRun.steps[0].status, 'not_run')
})

test('a missing input for a step off the plan names no step', () => {
  for (const ref of ['s9', '']) {
    const v = workingView({ plan: [{ id: 's1', entry: 'x' }], missing: [{ for: ref, input: 'unit_rate' }] })
    assert.deepEqual(v.missing, [{ for: '', label: 'unit rate' }])
  }
})

test('a plan input naming a given the sheet does not hold is shown as not available, on two sheets', () => {
  for (const [held, absent] of [['g1', 'g4'], ['g2', 'g9']]) {
    const raw = {
      givens: [{ id: held, what: 'depth', value: 2.5, unit: 'm', source: 'user' }],
      plan: [{ id: 's1', entry: 'formula:arithmetic_step', inputs: { a: held, b: absent, op: 'add' } }],
      steps: [],
      missing: [],
    }
    const [a, b] = workingView(raw).steps[0].inputs
    assert.deepEqual(a, { name: 'a', from: 'depth', value: 2.5, unit: 'm' })
    assert.deepEqual(b, { name: 'b', from: '', missing: true })
  }
})

test('not a sheet, or an empty sheet: nothing to show', () => {
  for (const raw of [null, undefined, 'x', 3, [], {}, { givens: [], plan: [], missing: [] }]) {
    assert.equal(readSheet(raw), null)
    assert.equal(workingView(raw), null)
  }
  assert.notEqual(readSheet({ missing: [{ input: 'x' }] }), null)
})

test('small helpers on two inputs each', () => {
  assert.equal(entryWords('formula:pile_cap_volume'), 'pile cap volume')
  assert.equal(entryWords('arithmetic_step'), 'arithmetic step')
  assert.equal(showNumber(52.92000000000001), '52.92')
  assert.equal(showNumber(0.1 + 0.2), '0.3')
  assert.equal(endingWords('answer'), 'answered')
  assert.equal(endingWords('asked_input'), 'asked you for an input')
  assert.equal(endingWords('ceiling'), 'safety ceiling reached')
  assert.equal(endingWords('withheld'), 'did not complete: the reply was withheld')
  assert.equal(endingWords('stopped'), 'stopped by you')
  assert.equal(endingWords('other'), '')
})

// An input line as the panel prints it (ShowWorking.tsx inputLine).
const inputText = (i) => (i.missing ? 'not available yet' : quantityText(i.value, i.unit))

test('real end event with {value, unit} literals in the plan: each shown as its number and unit', () => {
  const turn = recorded('plan_literals.json')
  const v = workingView(turn.sheet)
  const b = v.steps.map((s) => s.inputs.find((i) => i.name === 'b'))
  assert.deepEqual(b.map(inputText), ['1.05', '2.5 m3'])
  assert.deepEqual(v.steps.map((s) => quantityText(s.result.value, s.result.unit)), ['42 m³', '44.5 m³'])
  const shown = v.steps.flatMap((s) => s.inputs.map(inputText)).join(' | ')
  assert.ok(!shown.includes('[object'), shown)
})

// Every shape the backend accepts for a plan literal (sheet.written_quantities,
// _formula_values), two values each: what the input line shows.
const SHAPES = [
  ['a number', 3, '3'],
  ['a number', 0.1 + 0.2, '0.3'],
  ['text with a unit', '2.5 m3', '2.5 m3'],
  ['text with no number', 'multiply', 'multiply'],
  ['a {value, unit} object', { value: 1.05, unit: '-' }, '1.05'],
  ['a {value, unit} object', { value: 12, unit: 'm' }, '12 m'],
  ['a {value} object with no unit', { value: 7 }, '7'],
  ['a list', [1, 2], '1, 2'],
  ['a list of mixed shapes', [{ value: 2, unit: 'm' }, 'each'], '2 m, each'],
  ['an object of named values', { unit_rate: 5, currency: 'AED' }, 'unit rate 5, currency AED'],
  ['an object of named quantities', { length: { value: 3, unit: 'm' } }, 'length 3 m'],
  ['a {value} object holding an object', { value: { value: 4, unit: 'kg' } }, '4 kg'],
  ['a flag', true, 'yes'],
  ['a flag', false, 'no'],
]

for (const [shape, literal, want] of SHAPES) {
  test(`a plan literal written as ${shape} (${JSON.stringify(literal)}) is shown as "${want}"`, () => {
    const sheet = {
      givens: [{ id: 'g1', what: 'x', value: 1, unit: 'm' }],
      plan: [{ id: 's1', entry: 'formula:arithmetic_step', inputs: { a: 'g1', b: literal } }],
    }
    const b = workingView(sheet).steps[0].inputs[1]
    assert.equal(b.from, '')
    assert.equal(inputText(b), want)
    // the view itself holds a number or text, never the object the model wrote
    assert.ok(['number', 'string'].includes(typeof b.value), typeof b.value)
  })
}

test('literalQuantity keeps a {value, unit} number and its unit apart, on two objects', () => {
  assert.deepEqual(literalQuantity({ value: 1.05, unit: '-' }), { value: 1.05, unit: '-' })
  assert.deepEqual(literalQuantity({ value: 40, unit: 'm3' }), { value: 40, unit: 'm3' })
  assert.deepEqual(literalQuantity(9), { value: 9, unit: '' })
  assert.deepEqual(literalQuantity([{ value: 2, unit: 'm' }]), { value: '2 m', unit: '' })
})

test('an empty or absent literal shows nothing, never a raw value', () => {
  for (const literal of [null, undefined, [], {}]) {
    assert.equal(inputText(literalQuantity(literal)), '')
  }
})

test('unitWords and quantityText: "-" and blank are no unit, two inputs each', () => {
  assert.equal(unitWords('-'), '')
  assert.equal(unitWords(' '), '')
  assert.equal(unitWords('m2'), 'm2')
  assert.equal(unitWords(' kg '), 'kg')
  assert.equal(quantityText(42, 'm3'), '42 m3')
  assert.equal(quantityText(1.05, '-'), '1.05')
  assert.equal(quantityText('', 'm'), 'm')
})

// Grade of b93fac12, test debt: each claim below had a mutant that survived.
test('showNumber keeps every significant digit of a figure, on two figures', () => {
  assert.equal(showNumber(1234567.891), '1234567.891')
  assert.equal(showNumber(98765.4321), '98765.4321')
})

test('a given that is not an object is dropped from the view, on two sheets', () => {
  const valid = (id, what) => ({ id, what, value: 2, unit: 'm', checked: 'user' })
  for (const [junk, g] of [
    [[null, 'x', 3], valid('g1', 'depth')],
    [[[1], false, undefined], valid('g4', 'width')],
  ]) {
    const v = workingView({ givens: [...junk, g] })
    assert.deepEqual(v.givens.map((x) => x.what), [g.what])
    assert.equal(v.unchecked, 0)
  }
})

test('a given with no words of its own is "a given", never its internal id, on two givens', () => {
  for (const [id, what] of [['g7', ''], ['g12', ' _ ']]) {
    const v = workingView({ givens: [{ id, what, value: 1, unit: 'm' }] })
    assert.equal(v.givens[0].what, 'a given')
    assert.ok(!shownWords(v).includes(id), shownWords(v))
  }
})

test('a {value, unit} object whose value is a list is shown as text, never a raw list, on two lists', () => {
  assert.deepEqual(literalQuantity({ value: [1, 2], unit: 'm' }), { value: '1, 2 m', unit: '' })
  assert.deepEqual(literalQuantity({ value: ['3', 4], unit: 'kg' }), { value: '3, 4 kg', unit: '' })
})

test('the sheet is done only when the backend wrote done: true', () => {
  const sheet = (done) => ({ givens: [{ id: 'g1', what: 'x', value: 1, unit: 'm' }], done })
  assert.equal(workingView(sheet(true)).done, true)
  for (const done of ['yes', 1, 'true', {}]) assert.equal(workingView(sheet(done)).done, false)
})

test('a unit is shown as the server wrote it for the panel, else as held', () => {
  const view = workingView({
    givens: [{ id: 'g1', what: 'pipe', value: 300, unit: 'm3', unit_shown: 'm\u00b3' }],
    plan: [{ id: 's1', entry: 'formula:arithmetic_step', inputs: { a: 'g1' } },
      { id: 's2', entry: 'formula:arithmetic_step', inputs: { a: 's1' } }],
    steps: [{ id: 's1', status: 'done', result: { value: 42, unit: 'm3/week', unit_shown: 'm\u00b3/week' } },
      { id: 's2', status: 'done', result: { value: 6, unit: 'day' } }],
  })
  assert.equal(view.givens[0].unit, 'm\u00b3')
  assert.deepEqual(view.steps.map((s) => quantityText(s.result.value, s.result.unit)), ['42 m\u00b3/week', '6 day'])
  assert.deepEqual(view.steps[1].inputs[0].unit, 'm\u00b3/week')
})

// A formula that gives several figures, on a step whose plan named none.
const severalSheet = (figures, read) => ({
  givens: [{ id: 'g1', what: 'a', value: 1, unit: 'm' }],
  plan: [{ id: 's1', entry: 'formula:x', inputs: { a: 'g1' } },
    { id: 's2', entry: 'formula:arithmetic_step', inputs: { a: read } }],
  steps: [{ id: 's1', status: 'done', results: figures }],
})

test('a step that keeps several figures shows each by name, value and unit, on two steps', () => {
  for (const [figures, shown] of [
    [[{ name: 'CPI', value: 0.8, unit: '-', unit_shown: '' }, { name: 'CV', value: -14, unit: 'SAR' }],
      ['CPI 0.8', 'CV -14 SAR']],
    [[{ name: 'bank_volume_m3', value: 6, unit: 'm3', unit_shown: 'm\u00b3' }, { name: 'truck_loads', value: 2, unit: 'nr' }],
      ['bank volume m3 6 m\u00b3', 'truck loads 2 nr']],
  ]) {
    const [step] = workingView(severalSheet(figures, 's1')).steps
    assert.equal(step.status, 'done')
    assert.equal(step.result, null)
    assert.deepEqual(step.results.map((r) => `${r.name} ${quantityText(r.value, r.unit)}`), shown)
  }
})

test('an input reads the figure of a step it names, and none when it names none of several, on two figures', () => {
  const figures = [{ name: 'low', value: 3, unit: 'm' }, { name: 'high', value: 9, unit: 'kg' }]
  for (const [name, value, unit] of [['low', 3, 'm'], ['high', 9, 'kg']]) {
    const [input] = workingView(severalSheet(figures, `s1.${name}`)).steps[1].inputs
    assert.deepEqual(input, { name: 'a', from: 'step 1', value, unit })
  }
  for (const ref of ['s1', 's1.middle']) {
    const [input] = workingView(severalSheet(figures, ref)).steps[1].inputs
    assert.deepEqual(input, { name: 'a', from: 'step 1', missing: true })
  }
})

test('figures on a step that is not done are not shown, on two statuses', () => {
  for (const status of ['failed', 'waiting_input']) {
    const sheet = severalSheet([{ name: 'low', value: 3, unit: 'm' }], 's1.low')
    sheet.steps[0].status = status
    const [first, second] = workingView(sheet).steps
    assert.deepEqual([first.result, first.results], [null, []])
    assert.equal(second.inputs[0].missing, true)
  }
})
