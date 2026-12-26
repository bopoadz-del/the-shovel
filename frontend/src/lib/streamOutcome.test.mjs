// node --test frontend/src/lib/streamOutcome.test.mjs   (Node 20+, no dependencies)
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { INTERRUPTED_MESSAGE, STOPPED_MESSAGE, brokenOffBubble, isInterruptedStream, isUnstoredBrokenAnswer, stoppedBubbleContent } from './streamOutcome.js'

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

// ── A reopened conversation and the server's word on a turn in flight ──────

import { STILL_RUNNING_MESSAGE, reopenedSession, waitForStoredAnswer as waitStored } from './streamOutcome.js'

const U = (content) => ({ role: 'user', content })
const A = (content) => ({ role: 'assistant', content })

test('reopened with a turn in flight and no row stored yet: the question is shown and the page waits for it', () => {
  for (const question of ['How many tower cranes?', 'Prepare the Level 2 schedule']) {
    const out = reopenedSession([], { running: true, question })
    assert.deepEqual(out.rows, [U(question)])
    assert.equal(out.waiting, 'running')
    assert.equal(out.userRows, 1)
  }
  // After an earlier answered exchange the in-flight question is added once.
  const out = reopenedSession([U('q1'), A('a1')], { running: true, question: 'q2' })
  assert.deepEqual(out.rows, [U('q1'), A('a1'), U('q2')])
  assert.equal(out.userRows, 2)
})

test('reopened with a turn in flight whose question is already stored: nothing is added twice', () => {
  for (const stored of [[U('q1')], [U('q0'), A('a0'), U('q1')]]) {
    const out = reopenedSession(stored, { running: true, question: 'q1' })
    assert.deepEqual(out.rows, stored)
    assert.equal(out.waiting, 'running')
    assert.equal(out.userRows, stored.filter((r) => r.role === 'user').length)
  }
})

test('reopened with no turn in flight: an unanswered stored question is interrupted, an answered or empty one is not waited for', () => {
  assert.equal(reopenedSession([U('q1')], { running: false, question: null }).waiting, 'stored')
  assert.equal(reopenedSession([U('q1')], undefined).waiting, 'stored')
  assert.equal(reopenedSession([U('q1'), A('a1')], { running: false }).waiting, null)
  assert.equal(reopenedSession([], { running: false }).waiting, null)
  assert.deepEqual(reopenedSession([], null).rows, [])
})

test('the wait outlasts its own limit while the turn is in flight, and ends when the server says it ended with no answer', async () => {
  for (const readsWhileRunning of [3, 7]) {
    let reads = 0
    let running = true
    const rows = await waitStored({
      fetchRows: async () => { reads++; if (reads >= readsWhileRunning) running = false; return [U('q1')] },
      shouldStop: () => false,
      sleep: async () => {},
      intervalMs: 10,
      maxWaitMs: 20,           // two reads' worth: the turn runs longer than that
      inFlight: () => running,
    })
    assert.equal(rows, null)
    assert.equal(reads, readsWhileRunning)
  }
})

test('the wait returns the answer of a turn that ran past the limit', async () => {
  for (const answerAt of [4, 9]) {
    let reads = 0
    const rows = await waitStored({
      fetchRows: async () => { reads++; return reads >= answerAt ? [U('q1'), A('done')] : [U('q1')] },
      shouldStop: () => false,
      sleep: async () => {},
      intervalMs: 10,
      maxWaitMs: 20,
      inFlight: () => reads < answerAt,
    })
    assert.deepEqual(rows, [U('q1'), A('done')])
  }
  assert.equal(typeof STILL_RUNNING_MESSAGE, 'string')
})

test('an answer that breaks off on an error keeps its words, with the error under them', () => {
  for (const [words, error] of [['The first month comes to 120.', 'Timed out.'], ['| A | 1 |\n', 'The service is busy.']]) {
    const bubble = { content: words }
    Object.assign(bubble, brokenOffBubble(bubble, error))
    assert.deepEqual(bubble, { content: words, brokeOff: error }) // the words alone stay the answer
    assert.deepEqual(brokenOffBubble(bubble, 'A second error.'), {}) // said once
  }
  for (const nothing of ['', '  \n', undefined]) {
    const bubble = { content: nothing }
    Object.assign(bubble, brokenOffBubble(bubble, 'Timed out.'))
    assert.deepEqual(bubble, { content: 'Timed out.', error: true })
    assert.deepEqual(brokenOffBubble(bubble, 'A second error.'), {})
  }
})

test('only a broken answer the server never stored has nothing behind it', () => {
  assert.equal(isUnstoredBrokenAnswer({ brokeOff: 'Timed out.' }), true)
  assert.equal(isUnstoredBrokenAnswer({ brokeOff: 'Timed out.', storedId: 'm1' }), false)
  assert.equal(isUnstoredBrokenAnswer({}), false)
  assert.equal(isUnstoredBrokenAnswer({ ended: 'stopped' }), true)
  assert.equal(isUnstoredBrokenAnswer({ ended: 'stopped', storedId: 'm2' }), false)
  assert.equal(isUnstoredBrokenAnswer({ ended: 'answer' }), false)
})
