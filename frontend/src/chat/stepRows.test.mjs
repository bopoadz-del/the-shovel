// node --test src/chat/stepRows.test.mjs
// The rows of the steps panel from the stream's own events. Every figure and
// name here is invented.
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { addStep, closeSteps } from './stepRows.js'

const call = (id, what, extra = {}) => ({ type: 'tool_call', call: id, round: Number(id.split('.')[0]), what, ...extra })
const result = (id, extra = {}) => ({ type: 'tool_result', call: id, ok: true, needs: false, found: '', ...extra })
const play = (events) => events.reduce(addStep, [])

test('a call opens a running row in the order the calls came, two rounds', () => {
  assert.deepEqual(play([call('1.1', ' Search for the wall '), call('2.1', 'Volume: length 18 m')]), [
    { call: '1.1', round: 1, what: 'Search for the wall', found: '', state: 'running' },
    { call: '2.1', round: 2, what: 'Volume: length 18 m', found: '', state: 'running' },
  ])
})

test('a result closes the row of its own call and no other', () => {
  const rows = play([call('1.1', 'First search'), call('1.2', 'Second search'), result('1.2', { found: ' 2 passages ' })])
  assert.deepEqual(rows.map((r) => [r.state, r.found]), [['running', ''], ['done', '2 passages']])
  const both = addStep(rows, result('1.1', { found: 'nothing' }))
  assert.deepEqual(both.map((r) => [r.state, r.found]), [['done', 'nothing'], ['done', '2 passages']])
})

test('the state is what the event says: an input asked for comes before ok, either way', () => {
  for (const [extra, state] of [
    [{ ok: true }, 'done'],
    [{ ok: false }, 'failed'],
    [{ ok: true, needs: true }, 'needs'],
    [{ ok: false, needs: true }, 'needs'],
  ]) {
    assert.equal(play([call('3.1', 'Volume'), result('3.1', extra)])[0].state, state, JSON.stringify(extra))
  }
})

test('a call with no words, or no id, has no row, and neither has its result', () => {
  for (const evt of [call('1.1', ''), call('1.1', '  '), call('1.1', undefined), { type: 'tool_call', what: 'Volume' }]) {
    assert.deepEqual(play([evt, result('1.1', { found: 'a stray result' })]), [], JSON.stringify(evt))
  }
})

test('the same call sent twice is one row, as first written', () => {
  for (const id of ['1.1', '4.2']) {
    assert.deepEqual(play([call(id, 'As first written'), call(id, 'again')]).map((r) => r.what), ['As first written'])
  }
})

test('an event that is no tool event, or nothing at all, leaves the rows as they are', () => {
  const rows = play([call('1.1', 'Volume')])
  for (const evt of [{ type: 'sheet', call: '1.1', round: 1 }, { type: 'token', content: 'x' }, null, undefined]) {
    assert.equal(addStep(rows, evt), rows)
  }
})

test('nothing but the declared words is read from an event', () => {
  for (const leak of ['invented_tool_name', 'invented backend failure 7731']) {
    const rows = play([
      call('1.1', 'Volume', { tool: leak, name: leak, args_preview: leak }),
      result('1.1', { ok: false, tool: leak, error: leak, found: { raw: leak } }),
    ])
    assert.equal(JSON.stringify(rows).includes(leak), false)
    assert.equal(rows[0].found, '')
  }
})

test('a round the server did not number is 0', () => {
  for (const round of [undefined, 'x']) assert.equal(play([call('1.1', 'Volume', { round })])[0].round, 0)
})

test('when the turn ends a running row is not finished; the others keep what they are', () => {
  const rows = play([
    call('1.1', 'a'), result('1.1', { found: '2 passages' }),
    call('1.2', 'b'), result('1.2', { ok: false }),
    call('1.3', 'c'), result('1.3', { needs: true }),
    call('2.1', 'd'), call('2.2', 'e'),
  ])
  assert.deepEqual(closeSteps(rows).map((r) => r.state), ['done', 'failed', 'needs', 'unfinished', 'unfinished'])
  assert.equal(closeSteps(rows)[0].found, '2 passages')
  assert.deepEqual(closeSteps([]), [])
})
