// node --test frontend/src/lib/streamOutcome.test.mjs   (Node 20+, no dependencies)
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { INTERRUPTED_MESSAGE, STOPPED_MESSAGE, isInterruptedStream, stoppedBubbleContent } from './streamOutcome.js'

test('a stream that closed with no end event and no text is interrupted', () => {
  assert.equal(isInterruptedStream(false, ''), true)
  assert.equal(isInterruptedStream(false, '   \n'), true)
})

test('a finished stream, or one that delivered text, is not', () => {
  assert.equal(isInterruptedStream(true, ''), false)
  assert.equal(isInterruptedStream(false, 'Part of an answer'), false)
})

test('the message tells the user what to do', () => {
  assert.match(INTERRUPTED_MESSAGE, /send your question again/)
})

import { answerFollowsLastUserRow, waitForStoredAnswer } from './streamOutcome.js'

test('an answer is stored when an assistant row follows the last user row', () => {
  assert.equal(answerFollowsLastUserRow([{ role: 'user' }, { role: 'assistant' }]), true)
  assert.equal(answerFollowsLastUserRow([
    { role: 'user' }, { role: 'assistant' }, { role: 'user' }, { role: 'assistant' },
  ]), true)
})

test('no answer yet: last row is the user row, an earlier answer does not count, nothing stored', () => {
  assert.equal(answerFollowsLastUserRow([{ role: 'user' }]), false)
  assert.equal(answerFollowsLastUserRow([
    { role: 'user' }, { role: 'assistant' }, { role: 'user' },
  ]), false)
  assert.equal(answerFollowsLastUserRow([]), false)
  assert.equal(answerFollowsLastUserRow(null), false)
  assert.equal(answerFollowsLastUserRow([{ role: 'assistant' }]), false)
})

function fakeClock() {
  const slept = []
  return { slept, sleep: async (ms) => { slept.push(ms) } }
}

test('a question the store never got does not take an older answer for its own', () => {
  const stored = [{ role: 'user' }, { role: 'assistant' }]
  assert.equal(answerFollowsLastUserRow(stored, 2), false)
  assert.equal(answerFollowsLastUserRow(stored, 1), true)
  assert.equal(answerFollowsLastUserRow([...stored, { role: 'user' }, { role: 'assistant' }], 2), true)
})

test('the wait returns the rows as soon as the answer is stored', async () => {
  const replies = [[{ role: 'user' }], [{ role: 'user' }], [{ role: 'user' }, { role: 'assistant' }]]
  let calls = 0
  const clock = fakeClock()
  const rows = await waitForStoredAnswer({
    fetchRows: async () => replies[calls++],
    shouldStop: () => false,
    sleep: clock.sleep,
    intervalMs: 10,
    maxWaitMs: 1000,
  })
  assert.equal(calls, 3)
  assert.deepEqual(rows.map((r) => r.role), ['user', 'assistant'])
})

test('the wait is bounded: no answer within maxWaitMs gives null after maxWaitMs/intervalMs reads', async () => {
  let calls = 0
  const clock = fakeClock()
  const rows = await waitForStoredAnswer({
    fetchRows: async () => { calls++; return [{ role: 'user' }] },
    shouldStop: () => false,
    sleep: clock.sleep,
    intervalMs: 15,
    maxWaitMs: 60,
  })
  assert.equal(rows, null)
  assert.equal(calls, 4)
  assert.equal(clock.slept.reduce((a, b) => a + b, 0), 60)
})

test('a failed read is "not yet", and the next read is tried', async () => {
  let calls = 0
  const rows = await waitForStoredAnswer({
    fetchRows: async () => {
      calls++
      if (calls === 1) throw new Error('503')
      return [{ role: 'user' }, { role: 'assistant' }]
    },
    shouldStop: () => false,
    sleep: fakeClock().sleep,
    intervalMs: 10,
    maxWaitMs: 100,
  })
  assert.equal(calls, 2)
  assert.notEqual(rows, null)
})

test('the wait stops when the page moved on, before and after a read', async () => {
  let calls = 0
  const before = await waitForStoredAnswer({
    fetchRows: async () => { calls++; return [{ role: 'user' }, { role: 'assistant' }] },
    shouldStop: () => true,
    sleep: fakeClock().sleep,
    intervalMs: 10,
    maxWaitMs: 100,
  })
  assert.equal(before, null)
  assert.equal(calls, 0)
  let stop = false
  const after = await waitForStoredAnswer({
    fetchRows: async () => { stop = true; return [{ role: 'user' }, { role: 'assistant' }] },
    shouldStop: () => stop,
    sleep: fakeClock().sleep,
    intervalMs: 10,
    maxWaitMs: 100,
  })
  assert.equal(after, null)
})

test('the wait does not take an older stored answer for a question the store never got', async () => {
  const older = [{ role: 'user' }, { role: 'assistant' }]
  let calls = 0
  const none = await waitForStoredAnswer({
    fetchRows: async () => { calls++; return older },
    shouldStop: () => false,
    sleep: fakeClock().sleep,
    minUserRows: 2,
    intervalMs: 10,
    maxWaitMs: 30,
  })
  assert.equal(none, null)
  assert.equal(calls, 3)
  const found = await waitForStoredAnswer({
    fetchRows: async () => [...older, { role: 'user' }, { role: 'assistant' }],
    shouldStop: () => false,
    sleep: fakeClock().sleep,
    minUserRows: 2,
    intervalMs: 10,
    maxWaitMs: 30,
  })
  assert.equal(found.length, 4)
})

test('stoppedBubbleContent: the words that arrived stay, then the plain stop statement', () => {
  assert.equal(stoppedBubbleContent('Part of an answer  \n'), `Part of an answer\n\n_${STOPPED_MESSAGE}_`)
  assert.equal(stoppedBubbleContent('Two lines\nof an answer'), `Two lines\nof an answer\n\n_${STOPPED_MESSAGE}_`)
})

test('stoppedBubbleContent: nothing arrived, the statement alone; it never reads as a lost connection', () => {
  for (const empty of ['', '   \n', null, undefined]) assert.equal(stoppedBubbleContent(empty), STOPPED_MESSAGE)
  assert.notEqual(STOPPED_MESSAGE, INTERRUPTED_MESSAGE)
  assert.doesNotMatch(STOPPED_MESSAGE, /interrupt|connection/i)
})
