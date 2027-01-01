// node --test src/project/timedActions.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { isOpen, itemWords, newResults, placesGone, placesTicked, repeatOf, ruleOf, runWords, startOf, withPlaces } from './timedActions.js'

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

const PHONE = { kind: 'whatsapp', target: 'k1', shown: 'WhatsApp, the phone ending 1234' }
const DESK = { kind: 'desk', target: 'k1', shown: 'The desk' }
for (const [what, had, places, ticked, gone] of [
  ['a new item', undefined, [PHONE, DESK], [], []],
  ['an item with one', [PHONE], [PHONE, DESK], ['whatsapp'], []],
  ['an item with the other', [DESK], [PHONE, DESK], ['desk'], []],
  ['an item whose phone was changed', [{ ...PHONE, target: 'k0', shown: 'WhatsApp, the phone ending 9999' }], [PHONE], [], [0]],
  ['an item whose other phone ends alike', [{ ...PHONE, target: 'k0' }], [PHONE], [], [0]],
  ['an item whose phone is only shown in other words', [{ ...PHONE, shown: 'WhatsApp' }], [PHONE], ['whatsapp'], []],
  ['one for a phone and a place, the phone gone', [PHONE, DESK], [DESK], ['desk'], [0]],
  ['one with nothing connected now', [PHONE, DESK], [], [], [0, 1]],
]) {
  test(`${what} opens with its own places ticked, and no other`, () => {
    assert.deepEqual(placesTicked(had, places), ticked)
    assert.deepEqual(placesGone(had, places), gone.map((i) => had[i]))
  })
}

test('places are saved only when there is one to choose', () => {
  for (const ticked of [[], ['whatsapp']]) {
    assert.deepEqual(withPlaces({ title: 't' }, [PHONE], ticked), { title: 't', deliver_to: ticked })
    assert.deepEqual(withPlaces({ title: 't' }, [], ticked), { title: 't' })
  }
})

for (const promised of [[PHONE], [PHONE, DESK]]) {
  test(`a form saved before the places were read asks for what its card promised (${promised.length})`, () => {
    assert.deepEqual(withPlaces({ title: 't' }, [], [], promised, false), { title: 't', deliver_to: promised.map((p) => p.kind) })
    assert.deepEqual(withPlaces({ title: 't' }, [], [], promised, true), { title: 't' })
    assert.deepEqual(withPlaces({ title: 't' }, [], [], [], false), { title: 't' })
  })
}

test('a card that names no place opens with those its item has now', () => {
  const items = [{ id: 'a', deliver_to: [PHONE] }, { id: 'b' }]
  assert.deepEqual(startOf({ replaces: 'a' }, items).deliver_to, [PHONE])
  assert.deepEqual(startOf({ replaces: 'a', deliver_to: [DESK] }, items).deliver_to, [DESK])
  assert.deepEqual(startOf({ replaces: 'a', deliver_to: [] }, items).deliver_to, [])
  assert.equal(startOf({ replaces: 'b' }, items).deliver_to, undefined)
  assert.equal(startOf({ replaces: 'a' }, null).deliver_to, undefined)
  assert.deepEqual(startOf({ title: 't' }, items), { title: 't' })
})
