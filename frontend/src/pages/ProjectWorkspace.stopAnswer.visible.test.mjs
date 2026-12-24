// node --test src/pages/ProjectWorkspace.stopAnswer.visible.test.mjs
// The user's Stop, through the real workspace. Mounts the routed
// ProjectWorkspace page in jsdom with a stubbed server whose answer stream
// stays open until the page lets go of it, so the order of events is the
// test's, not the machine's:
//  1. while an answer runs the send control is Stop; pressing it ends the turn
//     on the server (POST /v1/chat/stop for that session), keeps the words
//     that arrived and says in plain words that the user stopped it; the send
//     control comes back at once;
//  2. stopped before any word arrived: the bubble says so alone; the next
//     question waits for the stop request, then posts;
//  3. a turn that ends by itself is never stopped and never says it was;
//  4. an answer that breaks off on an error keeps the words that arrived, with
//     the error under them, and the next question does not take them away.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, test } from 'node:test'
import { fileURLToPath } from 'node:url'

import React from 'react'
import { createServer } from 'vite'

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

const PROJECT = 'p9'

function deferred() {
  let resolve
  const promise = new Promise((r) => { resolve = r })
  return { promise, resolve }
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } })
}

const enc = new TextEncoder()
const sse = (evt) => enc.encode(`data: ${JSON.stringify(evt)}\n\n`)

const stub = {
  chatPosts: [],
  stopPosts: [],
  stopHeld: null, // a deferred the stop request waits on, when set
  firstWords: '', // what the open stream sends before it waits
  endAtOnce: false, // the stream answers and ends by itself
  breaksOff: '', // how the stream breaks off after its first words: 'event', 'connection', 'event, end' or 'event, connection'
}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  if (method === 'POST' && p === '/v1/chat/stream') {
    stub.chatPosts.push(JSON.parse(init.body))
    const signal = init.signal
    const words = stub.firstWords
    const endAtOnce = stub.endAtOnce
    const breaksOff = stub.breaksOff
    const body = new ReadableStream({
      start(c) {
        c.enqueue(sse({ type: 'start' }))
        if (words) c.enqueue(sse({ type: 'token', content: words }))
        if (endAtOnce) {
          c.enqueue(sse({ type: 'end' }))
          c.close()
          return
        }
        if (breaksOff.startsWith('event')) c.enqueue(sse({ type: 'error', message: 'invented provider timeout' }))
        if (breaksOff.endsWith('end')) c.enqueue(sse({ type: 'end' }))
        if (breaksOff.startsWith('event') && !breaksOff.endsWith('connection')) {
          c.close()
          return
        }
        if (breaksOff.endsWith('connection')) {
          setTimeout(() => c.error(new TypeError('invented network failure')), 50)
          return
        }
        // Open until the page aborts its request, as a running answer is.
        signal?.addEventListener('abort', () => c.error(new DOMException('aborted', 'AbortError')))
      },
    })
    return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
  }
  if (method === 'POST' && p === '/v1/chat/stop') {
    stub.stopPosts.push(JSON.parse(init.body))
    if (stub.stopHeld) await stub.stopHeld.promise
    return json({ conversation_id: JSON.parse(init.body).conversation_id, stopped: true })
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (p.startsWith('/v1/agents/conversations/')) return json({ messages: [] })
  if (p.match(/^\/v1\/projects\/[^/]+\/conversations\/[^/]+\/documents$/)) return json({ documents: [] })
  if (p === `/v1/projects/${PROJECT}/conversations`) return json({ conversations: [] })
  if (p === `/v1/projects/${PROJECT}`) {
    return json({ id: PROJECT, name: 'Invented yard', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p === '/v1/agents') return json({ agents: [] })
  if (p === '/v1/users/me') return json({ id: 'u1', email: 'tester@example.invalid', name: 'Tester' })
  return json({}, 404)
}

async function settle() {
  for (let i = 0; i < 10; i++) await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

async function until(what, check) {
  const end = Date.now() + 15_000
  while (!check()) {
    assert.ok(Date.now() < end, `timed out waiting for ${what}`)
    await settle()
  }
}

async function mountWorkspace() {
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  stub.chatPosts = []
  stub.stopPosts = []
  stub.stopHeld = null
  stub.firstWords = ''
  stub.endAtOnce = false
  stub.breaksOff = ''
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
  const box = () => container.querySelector('textarea[aria-label="Chat message"]')
  const button = (label) => container.querySelector(`button[aria-label="${label}"]`)
  const click = async (el) => {
    await act(async () => { el.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })) })
    await settle()
  }
  const ws = {
    text: () => container.textContent.replace(/\s+/g, ' ').trim(),
    box,
    alerts: () => [...container.querySelectorAll('.chat-list [role="alert"]')],
    wordButtons: () => container.querySelectorAll('button[aria-label="Download as Word document"]').length,
    stopButton: () => button('Stop answer'),
    sendButton: () => button('Send message'),
    async ask(words) {
      const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
      await act(async () => {
        setValue.call(box(), words)
        box().dispatchEvent(new dom.window.Event('input', { bubbles: true }))
      })
      await click(button('Send message'))
    },
    // Found the way a sighted person finds it: by the word it shows. The
    // live control once had the accessible name only (an icon, no word),
    // and a press aimed at a "Stop" the page did not show pressed nothing.
    stopByWord: () => [...container.querySelectorAll('button')]
      .find((b) => /^\s*Stop\s*$/.test(b.textContent || '')) ?? null,
    async stop() {
      const b = ws.stopByWord()
      assert.ok(b, 'while an answer runs the composer shows a control that says Stop')
      assert.equal(b, button('Stop answer'), 'the word and the accessible name are one control')
      await click(b)
    },
    unmount() { act(() => root.unmount()); container.remove() },
  }
  await until('the composer', () => Boolean(box()))
  return ws
}

test('Stop while words are arriving: the turn is stopped on the server, the words stay, the page says the user stopped it', async () => {
  const ws = await mountWorkspace()
  stub.firstWords = 'The invented slab needs'
  await ws.ask('How much concrete does the invented slab need?')
  await until('the first words on the page', () => ws.text().includes('The invented slab needs'))
  assert.equal(ws.sendButton(), null, 'while an answer runs the send control is Stop, not Send')

  await ws.stop()
  await until('the stop request', () => stub.stopPosts.length === 1)
  assert.equal(stub.stopPosts[0].conversation_id, stub.chatPosts[0].conversation_id,
    'the stop names the session the running turn was posted in')
  assert.match(ws.text(), /The invented slab needs\s*You stopped this answer\./,
    'the words that arrived stay, then the page says the user stopped it')
  assert.doesNotMatch(ws.text(), /interrupted/i, 'a Stop is not reported as a lost connection')
  assert.equal(ws.stopButton(), null, 'after Stop the control is Send again')
  assert.ok(ws.sendButton(), 'the send control is back at once')
  ws.unmount()
})

test('Stop before any word: the bubble says so alone; the next question waits for the stop, then posts', async () => {
  const ws = await mountWorkspace()
  await ws.ask('Which invented activities are on the critical path?')
  await until('the turn to be running', () => Boolean(ws.stopButton()))
  stub.stopHeld = deferred()
  await ws.stop()
  await until('the stop request', () => stub.stopPosts.length === 1)
  assert.match(ws.text(), /You stopped this answer\./, 'an empty bubble says the user stopped it')
  assert.doesNotMatch(ws.text(), /interrupted/i)

  // The next question goes only after the server has had the stop.
  stub.endAtOnce = true
  stub.firstWords = 'Two invented activities.'
  await ws.ask('And the float on each?')
  assert.equal(stub.chatPosts.length, 1, 'the next question waits for the stop request to land')
  await act(async () => { stub.stopHeld.resolve() })
  await until('the next question', () => stub.chatPosts.length === 2)
  assert.equal(stub.chatPosts[1].message, 'And the float on each?')
  await until('the next answer', () => ws.text().includes('Two invented activities.'))
  ws.unmount()
})

test('a turn that ends by itself posts no stop and never says it was stopped', async () => {
  const ws = await mountWorkspace()
  stub.endAtOnce = true
  stub.firstWords = 'Forty invented cubic metres.'
  await ws.ask('How much concrete does the invented slab need?')
  await until('the answer', () => ws.text().includes('Forty invented cubic metres.'))
  await until('the send control', () => Boolean(ws.sendButton()))
  assert.equal(ws.stopButton(), null, 'no Stop once the answer has ended')
  assert.equal(stub.stopPosts.length, 0, 'nothing is stopped')
  assert.doesNotMatch(ws.text(), /stopped/i)
  ws.unmount()
})

const ERROR_LINE = /try again|too long|connection|busy|unavailable|wrong/i

for (const [how, words] of [
  ['event', 'The first invented month comes to 120.'],
  ['connection', 'Forty invented loads a day.'],
  ['event, end', 'Two invented cranes.'],
  ['event, connection', 'Six invented pumps.'],
]) {
  test(`an answer that breaks off (${how}) keeps its words, with the error under them, and the next question leaves them there`, async () => {
    const ws = await mountWorkspace()
    stub.breaksOff = how
    stub.firstWords = words
    await ws.ask('Spread the invented bill by month.')
    await until('the send control', () => Boolean(ws.sendButton()))
    const shown = ws.text()
    assert.ok(shown.includes(words), `the words that arrived stay: ${shown.slice(-300)}`)
    const under = shown.slice(shown.indexOf(words) + words.length)
    assert.match(under, ERROR_LINE, `the error stands under them: ${under}`)
    assert.equal(ws.alerts().length, 1, 'what went wrong is said once')
    assert.equal(ws.wordButtons(), 0, 'the server stored no answer here: nothing to download')

    stub.breaksOff = ''
    stub.endAtOnce = true
    stub.firstWords = 'A second invented answer.'
    await ws.ask('And the next one?')
    await until('the next answer', () => ws.text().includes('A second invented answer.'))
    assert.ok(ws.text().includes(words), 'the words of the broken answer are still there')
    assert.equal(ws.alerts().length, 1, 'and so is what went wrong')
    assert.equal(ws.wordButtons(), 1, 'only the whole answer can be downloaded')
    const sent = stub.chatPosts[1].history.filter((m) => m.role === 'assistant').map((m) => m.content)
    assert.deepEqual(sent, [words], 'the model reads the words, never the page\'s own error line')
    ws.unmount()
  })
}

for (const how of ['event', 'event, end', 'event, connection']) {
  test(`an answer that breaks off (${how}) before any word is the error alone, and the next question clears it`, async () => {
    const ws = await mountWorkspace()
    stub.breaksOff = how
    await ws.ask('Spread the invented bill by month.')
    await until('the send control', () => Boolean(ws.sendButton()))
    assert.equal(ws.alerts().length, 1)
    assert.match(ws.alerts()[0].textContent, ERROR_LINE)
    stub.breaksOff = ''
    stub.endAtOnce = true
    stub.firstWords = 'A second invented answer.'
    await ws.ask('And the next one?')
    await until('the next answer', () => ws.text().includes('A second invented answer.'))
    assert.equal(ws.alerts().length, 0)
    assert.deepEqual(stub.chatPosts[1].history.filter((m) => m.role === 'assistant'), [])
    ws.unmount()
  })
}
