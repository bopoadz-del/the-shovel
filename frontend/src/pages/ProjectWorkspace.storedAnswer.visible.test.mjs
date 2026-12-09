// node --test src/pages/ProjectWorkspace.storedAnswer.visible.test.mjs
// P7 (C1 + C3), through the real workspace in jsdom with a stubbed server:
//  - a stream that ends by an abort the user did not ask for leaves words in
//    the answer bubble, never an empty one;
//  - the page then asks the store for that conversation's answer, and shows
//    it once an assistant row follows the user row;
//  - a reopened session whose last question has no stored answer says so,
//    and shows the answer when the store has it;
//  - a send never takes an older stored answer for its own;
//  - right after "New chat", a send carries the new session's id.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, test } from 'node:test'
import { fileURLToPath } from 'node:url'

import React from 'react'
import { createServer } from 'vite'

import { INTERRUPTED_MESSAGE, STORED_ANSWER_POLL_MS } from '../lib/streamOutcome.js'

// The page waits STORED_ANSWER_POLL_MS between reads of the store; the test
// runs that wait at once, or holds it until released (so what the page shows
// before its first read is checked before any read). Every other timer keeps
// its own delay.
const realSetTimeout = globalThis.setTimeout
const polls = { hold: false, held: [] }
globalThis.setTimeout = (fn, ms, ...rest) => {
  if (ms !== STORED_ANSWER_POLL_MS) return realSetTimeout(fn, ms, ...rest)
  if (polls.hold) { polls.held.push(() => fn(...rest)); return 0 }
  return realSetTimeout(fn, 1, ...rest)
}
function releasePolls() {
  polls.hold = false
  for (const run of polls.held.splice(0)) realSetTimeout(run, 1)
}

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const server = await createServer({
  root: frontendRoot,
  configFile: path.join(frontendRoot, 'vite.config.ts'),
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
})
after(() => server.close())

const { JSDOM } = await import('jsdom')
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/projects/p9' })
globalThis.window = dom.window
globalThis.document = dom.window.document
globalThis.IS_REACT_ACT_ENVIRONMENT = true
if (globalThis.navigator === undefined) globalThis.navigator = dom.window.navigator
for (const k of ['HTMLElement', 'Element', 'Node', 'Text', 'Event', 'MouseEvent',
  'DocumentFragment', 'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame',
  'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
if (!dom.window.HTMLElement.prototype.scrollIntoView) dom.window.HTMLElement.prototype.scrollIntoView = () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')

const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')

// Invented fixture.
const PROJECT = 'p9'
const OLD = 'ws-p9-1700000000000'

const stub = {
  sent: [],
  sessions: [],
  rows: new Map(), // conversation id -> stored rows
  readsUntilAnswer: new Map(), // conversation id -> reads of its rows before the answer is stored
  answer: 'An invented stored answer.',
  storeUserRowOnSend: true,
  // Reads of the rows, counted from the send, before the answer is stored.
  // Armed inside the send itself: the page starts reading at once and its
  // wait is counted in reads, so arming it later would spend part of that
  // budget by however fast the machine runs.
  readsAfterSend: undefined,
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } })
}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  stub.sent.push({ method, path: p, body: init.body })
  if (method === 'POST' && p === '/v1/chat/stream') {
    const body = JSON.parse(init.body)
    const cid = body.conversation_id
    if (stub.storeUserRowOnSend) {
      stub.rows.set(cid, [...(stub.rows.get(cid) ?? []), { role: 'user', content: body.message }])
    }
    if (stub.readsAfterSend !== undefined) stub.readsUntilAnswer.set(cid, stub.readsAfterSend - 1)
    // The reader goes away without the user asking: the fetch is aborted.
    throw new DOMException('The operation was aborted.', 'AbortError')
  }
  const rows = p.match(/^\/v1\/agents\/conversations\/([^/]+)\/messages$/)
  if (rows) {
    const cid = decodeURIComponent(rows[1])
    const left = stub.readsUntilAnswer.get(cid)
    if (left !== undefined) {
      if (left <= 0) {
        stub.rows.set(cid, [...(stub.rows.get(cid) ?? []), { role: 'assistant', content: stub.answer }])
        stub.readsUntilAnswer.delete(cid)
      } else {
        stub.readsUntilAnswer.set(cid, left - 1)
      }
    }
    return json({ messages: stub.rows.get(cid) ?? [] })
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (p.match(/^\/v1\/projects\/[^/]+\/conversations\/[^/]+\/documents$/)) return json({ documents: [] })
  if (p === `/v1/projects/${PROJECT}/conversations`) return json({ conversations: stub.sessions })
  if (p === `/v1/projects/${PROJECT}`) {
    return json({ id: PROJECT, name: 'Invented depot', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p === '/v1/agents') return json({ agents: [] })
  if (p === '/v1/users/me') return json({ id: 'u1', email: 'tester@example.invalid', name: 'Tester' })
  return json({}, 404)
}

async function settle(rounds = 10) {
  for (let i = 0; i < rounds; i++) await act(async () => { await new Promise((r) => realSetTimeout(r, 2)) })
}

// Waits on what the page shows, not on a count of event-loop rounds: the
// rounds a poll needs depend on the machine (CI runs files side by side).
async function until(cond, ms = 15_000) {
  const end = Date.now() + ms
  while (!cond() && Date.now() < end) await settle(1)
  return cond()
}

function reset() {
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  stub.sent = []
  stub.sessions = []
  stub.rows = new Map()
  stub.readsUntilAnswer = new Map()
  stub.storeUserRowOnSend = true
  stub.readsAfterSend = undefined
  polls.hold = false
  polls.held = []
}

async function openWorkspace() {
  const container = dom.window.document.createElement('div')
  dom.window.document.body.appendChild(container)
  const root = createRoot(container)
  await act(async () => {
    root.render(React.createElement(MemoryRouter, { initialEntries: [`/projects/${PROJECT}`] },
      React.createElement(ThemeProvider, null, React.createElement(AuthProvider, null,
        React.createElement(Routes, null,
          React.createElement(Route, { path: '/projects/:id', element: React.createElement(ProjectWorkspace) }))))))
  })
  await settle()
  const ws = {
    container,
    text: () => container.textContent.replace(/\s+/g, ' ').trim(),
    async click(el) {
      await act(async () => { el.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })) })
      await settle()
    },
    async ask(text) {
      const box = container.querySelector('textarea[aria-label="Chat message"]')
      assert.ok(box, 'the composer rendered')
      const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
      await act(async () => {
        setValue.call(box, text)
        box.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
      })
      await ws.click(container.querySelector('button[aria-label="Send message"]'))
    },
    unmount() { act(() => root.unmount()); container.remove() },
  }
  return ws
}

const chatBodies = () => stub.sent
  .filter((r) => r.method === 'POST' && r.path === '/v1/chat/stream')
  .map((r) => JSON.parse(r.body))
const rowReads = (cid) => stub.sent
  .filter((r) => r.path === `/v1/agents/conversations/${cid}/messages`).length

for (const reads of [1, 3]) {
  test(`an abort the user did not ask for shows words, then the stored answer (${reads} reads)`, async () => {
    reset()
    const ws = await openWorkspace()
    stub.answer = `An invented stored answer after ${reads} reads.`
    stub.readsAfterSend = reads
    polls.hold = true
    await ws.ask('How long is the invented slab cure?')
    const cid = chatBodies()[0].conversation_id
    // At once, before any read: the bubble says it was interrupted; it is not empty.
    assert.equal(rowReads(cid), 0)
    assert.ok(ws.text().includes(INTERRUPTED_MESSAGE), ws.text().slice(-300))
    releasePolls()
    await until(() => ws.text().includes(stub.answer))
    assert.ok(ws.text().includes(stub.answer), `stored answer shown: ${ws.text().slice(-300)}`)
    assert.ok(!ws.text().includes(INTERRUPTED_MESSAGE), 'the interrupted line is replaced')
    assert.ok(rowReads(cid) >= reads)
    ws.unmount()
  })
}

test('a send the store never got does not take an older answer for its own', async () => {
  reset()
  // The open session holds an older question and its answer; the new
  // question never reaches the store.
  stub.sessions = [{ id: OLD, title: 'Invented older thread', updated_at: '2026-01-01T00:00:00Z' }]
  stub.rows.set(OLD, [{ role: 'user', content: 'Older invented question?' }, { role: 'assistant', content: 'Older invented answer.' }])
  stub.storeUserRowOnSend = false
  const ws = await openWorkspace()
  const btn = [...ws.container.querySelectorAll('button')].find((b) => b.textContent.includes('Invented older thread'))
  await ws.click(btn)
  await ws.ask('Newer invented question?')
  assert.equal(chatBodies()[0].conversation_id, OLD)
  await until(() => rowReads(OLD) >= 3)
  await settle()
  assert.ok(rowReads(OLD) >= 3, 'the store was asked again')
  assert.ok(ws.text().includes('Newer invented question?'), 'the new question stays on the page')
  assert.ok(ws.text().includes(INTERRUPTED_MESSAGE), `still says it was interrupted: ${ws.text().slice(-300)}`)
  ws.unmount()
})

test('a reopened session whose last question has no answer says so, then shows the stored answer', async () => {
  reset()
  stub.sessions = [{ id: OLD, title: 'Invented cure question', updated_at: '2026-01-01T00:00:00Z' }]
  stub.rows.set(OLD, [{ role: 'user', content: 'Invented reopened question?' }])
  stub.answer = 'An invented answer stored after the page reopened.'
  stub.readsUntilAnswer.set(OLD, 2)
  const ws = await openWorkspace()
  const btn = [...ws.container.querySelectorAll('button')].find((b) => b.textContent.includes('Invented cure question'))
  assert.ok(btn, 'the session is listed')
  await ws.click(btn)
  assert.ok(ws.text().includes('Invented reopened question?'))
  assert.ok(ws.text().includes(INTERRUPTED_MESSAGE) || ws.text().includes(stub.answer), ws.text().slice(-300))
  await until(() => ws.text().includes(stub.answer))
  assert.ok(ws.text().includes(stub.answer), `stored answer shown: ${ws.text().slice(-300)}`)
  assert.ok(!ws.text().includes(INTERRUPTED_MESSAGE))
  ws.unmount()
})

test('a reopened session whose last question is answered shows no interrupted line', async () => {
  reset()
  stub.sessions = [{ id: OLD, title: 'Invented answered question', updated_at: '2026-01-01T00:00:00Z' }]
  stub.rows.set(OLD, [{ role: 'user', content: 'Invented asked?' }, { role: 'assistant', content: 'Invented answered.' }])
  const ws = await openWorkspace()
  const btn = [...ws.container.querySelectorAll('button')].find((b) => b.textContent.includes('Invented answered question'))
  await ws.click(btn)
  assert.ok(ws.text().includes('Invented answered.'))
  assert.ok(!ws.text().includes(INTERRUPTED_MESSAGE))
  ws.unmount()
})

test('right after "New chat", a send carries the new session id', async () => {
  reset()
  const ws = await openWorkspace()
  await ws.ask('Invented first question?')
  const first = chatBodies()[0].conversation_id
  const newChat = [...ws.container.querySelectorAll('button')].find((b) => b.textContent.trim() === 'New chat')
  assert.ok(newChat, 'New chat button rendered')
  await ws.click(newChat)
  await ws.ask('Invented second question?')
  const second = chatBodies()[1].conversation_id
  assert.notEqual(second, first)
  assert.equal(second, chatBodies()[1].session_id)
  ws.unmount()
})
