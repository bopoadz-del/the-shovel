// node --test src/project/timedActions.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { isOpen, itemWords, newResults, repeatOf, ruleOf, runWords } from './timedActions.js'

for (const [rule, repeat, days] of [
  ['', 'once', []], [null, 'once', []], ['FREQ=DAILY', 'daily', []], ['FREQ=MONTHLY', 'monthly', []],
  ['FREQ=WEEKLY', 'weekly', []], ['FREQ=WEEKLY;BYDAY=SU', 'weekly', ['SU']], ['FREQ=WEEKLY;BYDAY=MO,TH', 'weekly', ['MO', 'TH']],
]) {
  test(`the form shows ${rule || 'no rule'} and writes it back the same`, () => {
    assert.deepEqual(repeatOf(rule), { repeat, days })
    assert.equal(ruleOf(repeat, days, 'x'), rule ?? '')
  })
}

test('a rule the form cannot show is left as it is', () => {
  for (const rule of ['FREQ=MONTHLY;BYMONTHDAY=-1', 'FREQ=WEEKLY;INTERVAL=2', 'FREQ=DAILY;COUNT=3',
    'FREQ=MONTHLY;BYDAY=MO', 'FREQ=WEEKLY;BYDAY=XX']) {
    assert.deepEqual(repeatOf(rule), { repeat: 'other', days: [] })
    assert.equal(ruleOf('other', [], rule), rule)
  }
})

test('days are written in week order, and only on a weekly repeat', () => {
  assert.equal(ruleOf('weekly', ['SU', 'MO'], ''), 'FREQ=WEEKLY;BYDAY=MO,SU')
  assert.equal(ruleOf('weekly', ['FR', 'WE', 'TU'], ''), 'FREQ=WEEKLY;BYDAY=TU,WE,FR')
  assert.equal(ruleOf('daily', ['SU'], ''), 'FREQ=DAILY')
  assert.equal(ruleOf('once', ['SU'], 'FREQ=DAILY'), '')
})

test('states are said in words, an unknown one as it is, and new results are added up', () => {
  assert.equal(itemWords({ state: 'paused' }), 'Paused')
  assert.equal(itemWords({ state: 'odd' }), 'odd')
  assert.equal(runWords({ state: 'needs_you' }), 'It asks you something')
  assert.equal(runWords({ state: 'odd' }), 'odd')
  assert.deepEqual(['waiting', 'running', 'done', 'missed'].map((state) => isOpen({ state })), [true, true, false, false])
  assert.equal(isOpen(null), false)
  assert.equal(newResults([{ new_results: 2 }, {}, { new_results: 3 }]), 5)
  assert.equal(newResults([]), 0)
})
