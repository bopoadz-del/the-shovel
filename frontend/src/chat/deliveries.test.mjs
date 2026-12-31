// node --test src/chat/deliveries.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { deliveriesOf, deliveryWords, isSame, nextReadIn, withRow } from './deliveries.js'

for (const [row, words] of [
  [{ kind: 'whatsapp', state: 'waiting' }, 'WhatsApp: waiting to be sent'],
  [{ kind: 'whatsapp', state: 'writing' }, 'WhatsApp: being sent'],
  [{ kind: 'whatsapp', state: 'read' }, 'WhatsApp: read'],
  [{ kind: 'whatsapp', state: 'failed', reason: 'The phone is gone.' }, 'WhatsApp: could not be sent in full. The phone is gone.'],
  [{ kind: 'whatsapp', state: 'failed', reason: null }, 'WhatsApp: could not be sent in full'],
  [{ kind: 'whatsapp', state: 'unknown', reason: 'It is not known.' }, 'WhatsApp: not known whether it arrived'],
  [{ kind: 'desk', state: 'odd' }, 'desk: odd'],
]) test(`${row.kind} ${row.state} reads "${words}"`, () => assert.equal(deliveryWords(row), words))

for (const [states, waits] of [
  [['waiting'], [10_000, 10_000, 10_000]], [['read', 'writing'], [10_000, 10_000, 10_000]],
  [['sent'], [30_000, 960_000, null]], [['failed', 'delivered'], [30_000, 960_000, null]], [['unknown'], [30_000, 960_000, null]],
  [['read', 'failed'], [null, null, null]], [[], [null, null, null]],
]) test(`with ${states.join(' and ') || 'nothing'} the next reads are in ${waits.join(', ')}`, () => {
  assert.deepEqual([0, 5, 6].map((quiet) => nextReadIn(states.map((state) => ({ state })), quiet)), waits)
})

test('a read says something new when a row came, went or changed', () => {
  const was = [{ id: 'a', state: 'sent', again: false }]
  assert.ok(isSame(was, [{ id: 'a', state: 'sent', again: false }]) && isSame([], []))
  for (const now of [[], [...was, ...was], [{ ...was[0], id: 'b' }], [{ ...was[0], state: 'read' }], [{ ...was[0], again: true }]]) {
    assert.ok(!isSame(was, now))
  }
})

test('each answer has its own, and one that changed takes the place of its row', () => {
  const rows = [{ id: 'a', message_id: 'm1', state: 'failed' }, { id: 'b', message_id: 'm2', state: 'read' }]
  assert.deepEqual(deliveriesOf(rows, 'm1').map((r) => r.id), ['a'])
  assert.deepEqual(deliveriesOf(rows, 'm2').map((r) => r.id), ['b'])
  assert.deepEqual(deliveriesOf(rows, 'm3'), [])
  assert.deepEqual(withRow(rows, { id: 'a', state: 'sent' }), [{ id: 'a', message_id: 'm1', state: 'sent' }, rows[1]])
  assert.deepEqual(withRow(rows, { id: 'z', state: 'sent' }), rows)
})
