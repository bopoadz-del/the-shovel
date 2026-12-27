// node --test src/pages/ProjectWorkspace.stepsPanel.visible.test.mjs
// The steps of an answer on screen, through the real workspace. Mounts the
// routed ProjectWorkspace page in jsdom with a stubbed server whose answer
// stream is written by the test, one event at a time:
//  1. each call is a row while it runs (round, what it sets out to do) and is
//     closed with what came back; the panel folds when the answer ends;
//  2. no tool name, argument or error text is on screen; no call, no panel;
//  3. however the turn ends, no row is left running;
//  4. a Stop keeps the words, the rows and the working sheet, and the bubble
//     offers downloads and feedback only once the stop's reply names a row;
//  5. a reopened chat shows the stopped answer as it was stored;
//  6. three whole turns as the server really sent and stored them
//     (tests/fixtures/steps_stream_turns.json, re-run and compared by
//     tests/test_steps_from_server_to_page.py), so the page is not tested only
//     on events written here.
// Every figure, file and name here is invented.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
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
// A download is a click on a link jsdom cannot follow; the request before it
// is what the tests read.
dom.window.HTMLAnchorElement.prototype.click = () => {}
if (!dom.window.HTMLElement.prototype.scrollIntoView) dom.window.HTMLElement.prototype.scrollIntoView = () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')

const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')

// The page's long waits (its silence deadline, its wait for a stored answer)
// are held here and run only when a test says so.
const LONG_WAIT_MS = 10_000
const realSetTimeout = globalThis.setTimeout
let longWaits = []
globalThis.setTimeout = (fn, ms, ...args) => {
  if (!(ms >= LONG_WAIT_MS)) return realSetTimeout(fn, ms, ...args)
  const wait = { fn, ms }
  longWaits.push(wait)
  return wait
}
const realClearTimeout = globalThis.clearTimeout
globalThis.clearTimeout = (t) => {
  if (longWaits.includes(t)) longWaits = longWaits.filter((w) => w !== t)
  else realClearTimeout(t)
}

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
const stub = {}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  if (method === 'POST' && p === '/v1/chat/stream') {
    stub.chatPosts.push(JSON.parse(init.body))
    const body = new ReadableStream({
      start(c) {
        stub.stream = c
        init.signal?.addEventListener('abort', () => c.error(new DOMException('aborted', 'AbortError')))
      },
    })
    return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
  }
  if (method === 'POST' && p === '/v1/chat/stop') {
    stub.stopPosts.push(JSON.parse(init.body))
    if (stub.stopHeld) await stub.stopHeld.promise
    return json({ conversation_id: JSON.parse(init.body).conversation_id, stopped: true, ...stub.stopReply })
  }
  if (p.endsWith('/export')) {
    stub.exports.push(`${u.search}`)
    return new Response('x', { status: 200 })
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (p.startsWith('/v1/agents/conversations/')) return json({ messages: stub.storedRows })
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

async function mountWorkspace({ keepStorage = false } = {}) {
  if (!keepStorage) {
    dom.window.localStorage.clear()
    dom.window.sessionStorage.clear()
  }
  longWaits = []
  Object.assign(stub, {
    chatPosts: [], stopPosts: [], exports: [], stopHeld: null, stopReply: {}, stream: null,
    storedRows: keepStorage ? stub.storedRows : [],
  })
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
  const all = (sel) => [...container.querySelectorAll(sel)]
  const words = (el) => el.textContent.replace(/\s+/g, ' ').trim()
  const ws = {
    all,
    text: () => words(container.querySelector('.chat-list')),
    /** Everything a person or a screen reader could be given. */
    html: () => container.innerHTML,
    panel: () => container.querySelector('[data-testid="steps-panel"]'),
    heading: () => words(ws.panel().querySelector('summary')),
    rows: () => all('[data-testid="step-row"]').map(words),
    sheet: () => container.querySelector('[data-testid="show-working"]'),
    button: (label) => container.querySelector(`button[aria-label="${label}"]`),
    wordButtons: () => all('button[aria-label="Download as Word document"]'),
    feedback: () => all('.chat-list button').filter((b) => /Wrong figure/.test(b.textContent)).length,
    async click(el) {
      await act(async () => { el.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })) })
      await settle()
    },
    async ask(question) {
      const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
      await act(async () => {
        setValue.call(box(), question)
        box().dispatchEvent(new dom.window.Event('input', { bubbles: true }))
      })
      stub.stream = null
      await ws.click(ws.button('Send message'))
      await until('the answer stream', () => stub.stream)
    },
    async send(...events) {
      for (const evt of events) stub.stream.enqueue(enc.encode(`data: ${JSON.stringify(evt)}\n\n`))
      await settle()
    },
    unmount() { act(() => root.unmount()); container.remove() },
  }
  await until('the composer', () => Boolean(box()))
  return ws
}

// The two events as the server sends them, with the fields the page must not show.
const call = (id, what, extra = {}) => ({
  type: 'tool_call', tool: 'invented_tool', name: 'invented_tool', args_preview: '{"document_id": "ab12cd34"}',
  stage: 'working', label: 'Working through your request…', call: id, round: Number(id.split('.')[0]), what, ...extra,
})
const result = (id, found, extra = {}) => ({
  type: 'tool_result', tool: 'invented_tool', name: 'invented_tool', ok: true, needs: false,
  call: id, round: Number(id.split('.')[0]), found, ...extra,
})
const sheetOf = (what, value) => ({
  givens: [{ id: 'g1', what, value, unit: 'mm', checked: 'user' }], plan: [], steps: [], missing: [],
})

const TURNS = [
  {
    question: 'How much concrete is in the invented slab?',
    one: ['Search the documents for: slab thickness', '2 passages: Invented specification, Invented bill'],
    two: ['Volume: length 18 m, width 9 m', 'Volume is 48.6 m3'],
    answer: 'The slab needs 48.6 m3.',
  },
  {
    question: 'How many invented loads leave the pit?',
    one: ['Look up: haulage', 'Loads per day'],
    two: ['Loads per day: volume 900 m3, truck 18 m3', 'Loads is 50'],
    answer: 'Fifty loads leave the pit.',
  },
]

for (const turn of TURNS) {
  test(`two rounds give two rows with what and found, while they run (${turn.question})`, async () => {
    const ws = await mountWorkspace()
    await ws.ask(turn.question)
    await ws.send({ type: 'start' })
    assert.equal(ws.panel(), null, 'no call yet, no panel')

    await ws.send(call('1.1', turn.one[0]))
    assert.equal(ws.panel().open, true, 'the panel is open while the answer runs')
    assert.equal(ws.heading(), 'Steps so far. Results here are not final.')
    assert.deepEqual(ws.rows(), [`Round 1 working${turn.one[0]}`])
    assert.match(ws.text(), /Working through your request…/, 'the one-line activity label stays as it was')

    await ws.send(result('1.1', turn.one[1]))
    assert.deepEqual(ws.rows(), [`Round 1 done${turn.one[0]}${turn.one[1]}`])

    await ws.send(call('2.1', turn.two[0]))
    assert.deepEqual(ws.rows(), [`Round 1 done${turn.one[0]}${turn.one[1]}`, `Round 2 working${turn.two[0]}`])

    await ws.send(result('2.1', turn.two[1]), { type: 'token', content: turn.answer })
    assert.equal(ws.panel().open, true, 'still open while the words arrive')
    await ws.send({ type: 'end', content: turn.answer, message_id: 'm-1', ended: 'answer' })
    assert.equal(ws.panel().open, false, 'folded under the finished answer')
    assert.equal(ws.heading(), 'Steps taken: 2')
    assert.deepEqual(ws.rows(), [`Round 1 done${turn.one[0]}${turn.one[1]}`, `Round 2 done${turn.two[0]}${turn.two[1]}`])
    assert.ok(ws.text().indexOf(turn.answer) < ws.text().indexOf('Steps taken'), 'the steps stand under the answer')
    ws.unmount()
  })
}

test('a panel the user folded or opened stays as they left it', async () => {
  const ws = await mountWorkspace()
  await ws.ask(TURNS[0].question)
  await ws.send(call('1.1', 'First'))
  await act(async () => { ws.panel().open = false })
  await ws.send(result('1.1', 'found'), call('2.1', 'Second'))
  assert.equal(ws.rows().length, 2)
  assert.equal(ws.panel().open, false, 'a new row does not open it again')
  await ws.send({ type: 'end', content: 'Done.' })
  await act(async () => { ws.panel().open = true })
  await ws.ask(TURNS[1].question)
  await ws.send({ type: 'token', content: 'More.' })
  assert.equal(ws.panel().open, true, 'the next answer does not fold it')
  ws.unmount()
})

test('a call that did not work and one that needs an input say so in words; no tool name, argument or error is on screen', async () => {
  const ws = await mountWorkspace()
  await ws.ask(TURNS[0].question)
  await ws.send(
    call('1.1', 'Volume: length 18 m'), result('1.1', '', { ok: true, needs: true, error: 'invented failure 7731' }),
    call('1.2', 'Weight: volume 4 m3'), result('1.2', '', { ok: false, error: 'invented failure 8842' }),
    call('1.3', '', {}), result('1.3', 'a stray result'),
  )
  assert.deepEqual(ws.rows(), ['Round 1 needs an inputVolume: length 18 m', 'Round 1 did not workWeight: volume 4 m3'])
  assert.doesNotMatch(ws.html(), /invented_tool|ab12cd34|7731|8842|a stray result/)
  ws.unmount()
})

test('an answer that used no tool has no panel', async () => {
  for (const answer of ['Four invented cranes.', 'Seven invented pumps.']) {
    const ws = await mountWorkspace()
    await ws.ask('And how many?')
    await ws.send({ type: 'start' }, { type: 'token', content: answer }, { type: 'end', content: answer })
    assert.ok(ws.text().includes(answer))
    assert.equal(ws.panel(), null)
    ws.unmount()
  }
})

// Every way a turn ends on the page, before and after its first words.
const ENDINGS = {
  'its end event': (ws) => ws.send({ type: 'end', content: 'Done.' }),
  'an error event': async (ws) => {
    await ws.send({ type: 'error', message: 'invented provider timeout' })
    assert.equal(ws.panel().open, false, 'over at the error, not when the server hangs up')
    stub.stream.close()
    await settle()
  },
  'a closed stream': async () => { stub.stream.close(); await settle() },
  'a failed connection': async () => { stub.stream.error(new TypeError('invented network failure')); await settle() },
  'a lost reader': async () => { stub.stream.error(new DOMException('aborted', 'AbortError')); await settle() },
  'the silence deadline': async () => {
    const deadline = longWaits.at(-1)
    assert.ok(deadline, 'the page waits for a silent server')
    await act(async () => { deadline.fn() })
    await settle()
  },
  "the user's Stop": (ws) => ws.click(ws.button('Stop answer')),
}

for (const [how, end] of Object.entries(ENDINGS)) {
  for (const firstWords of ['', 'The invented slab needs']) {
    test(`ended by ${how}, ${firstWords ? 'after some words' : 'before any word'}: the rows stay and none is left running`, async () => {
      const ws = await mountWorkspace()
      await ws.ask(TURNS[0].question)
      await ws.send(call('1.1', 'First'), result('1.1', 'came back'), { type: 'sheet', round: 1, sheet: sheetOf('slab thickness', 300) }, call('2.1', 'Second'))
      if (firstWords) await ws.send({ type: 'token', content: firstWords })
      await end(ws)
      await until('the send control', () => Boolean(ws.button('Send message')))
      assert.deepEqual(ws.rows(), ['Round 1 doneFirstcame back', 'Round 2 not finishedSecond'])
      assert.equal(ws.panel().open, false)
      assert.match(ws.sheet().textContent, /slab thickness: 300 mm/, 'the sheet as it stood is still there')
      ws.unmount()
    })
  }
}

test("the end event's own sheet replaces the one sent while it ran", async () => {
  for (const [first, last] of [[300, 350], [12, 14]]) {
    const ws = await mountWorkspace()
    await ws.ask(TURNS[0].question)
    await ws.send(call('1.1', 'First'), result('1.1', ''), { type: 'sheet', round: 1, sheet: sheetOf('depth', first) })
    assert.equal(ws.sheet(), null, 'the sheet is shown once the turn is over')
    await ws.send({ type: 'end', content: 'Done.', sheet: sheetOf('depth', last), ended: 'answer' })
    assert.match(ws.sheet().textContent, new RegExp(`depth: ${last} mm`))
    assert.doesNotMatch(ws.sheet().textContent, new RegExp(`depth: ${first} mm`))
    ws.unmount()
  }
})

for (const [firstWords, storedId] of [['The invented slab needs', 'm-77'], ['', 'm-91']]) {
  test(`Stop (${firstWords || 'no words yet'}): sheet and notice stay; downloads and feedback come with the stored row`, async () => {
    const ws = await mountWorkspace()
    await ws.ask(TURNS[0].question)
    await ws.send(call('1.1', 'First'), result('1.1', ''), { type: 'sheet', round: 1, sheet: sheetOf('slab thickness', 300) })
    if (firstWords) await ws.send({ type: 'token', content: firstWords })
    stub.stopHeld = deferred()
    stub.stopReply = { message_id: storedId }
    await ws.click(ws.button('Stop answer'))
    await until('the stop request', () => stub.stopPosts.length === 1)
    assert.match(ws.text(), new RegExp(`${firstWords}\\s*You stopped this answer\\.`))
    assert.match(ws.sheet().textContent, /stopped by you/)
    assert.equal(ws.wordButtons().length, 0, 'nothing is known to be stored yet')
    assert.equal(ws.feedback(), 0)

    await act(async () => { stub.stopHeld.resolve() })
    await until('the downloads', () => ws.wordButtons().length === 1)
    assert.equal(ws.feedback(), 1)
    await ws.click(ws.wordButtons()[0])
    await until('the download', () => stub.exports.length === 1)
    assert.match(stub.exports[0], new RegExp(`message_id=${storedId}&`), 'the download names the stored row')
    ws.unmount()
  })
}

test('a stop that stored no row offers nothing, and does not move the next answer on', async () => {
  for (const words of ['', 'The invented slab needs']) {
    const ws = await mountWorkspace()
    await ws.ask(TURNS[0].question)
    if (words) await ws.send({ type: 'token', content: words })
    await ws.click(ws.button('Stop answer'))
    await until('the stop request', () => stub.stopPosts.length === 1)
    await ws.ask(TURNS[1].question)
    assert.equal(ws.wordButtons().length, 0, 'the server holds no such answer')
    assert.equal(ws.feedback(), 0)
    await ws.send({ type: 'end', content: 'Fifty loads.' })
    assert.equal(ws.wordButtons().length, 1)
    await ws.click(ws.wordButtons()[0])
    await until('the download', () => stub.exports.length === 1)
    assert.match(stub.exports[0], /message_index=0&/, 'the first answer the server holds')
    ws.unmount()
  }
})

test('a reopened chat shows the stopped answer as it was stored, with its downloads', async () => {
  for (const [words, storedId] of [['The invented slab needs', 'm-77'], ['Fifty invented loads', 'm-91']]) {
    const live = await mountWorkspace()
    await live.ask(TURNS[0].question)
    await live.send(call('1.1', 'First'), { type: 'token', content: words })
    await live.click(live.button('Stop answer'))
    const shown = live.all('.chat-bubble--assistant .chat-bubble__content')[0].innerHTML
    live.unmount()

    stub.storedRows = [
      { id: 'q-1', role: 'user', content: TURNS[0].question },
      { id: storedId, role: 'assistant', content: `${words}\n\n_You stopped this answer._` },
    ]
    const again = await mountWorkspace({ keepStorage: true })
    await until('the stored answer', () => again.text().includes('You stopped this answer.'))
    assert.equal(again.all('.chat-bubble--assistant .chat-bubble__content')[0].innerHTML, shown,
      'the same words, shown the same way')
    assert.equal(again.wordButtons().length, 1)
    assert.equal(again.panel(), null, 'the steps are live only')
    again.unmount()
  }
})

// -- the server's own turns --------------------------------------------------

const SERVER_TURNS = JSON.parse(readFileSync(new URL('../../../tests/fixtures/steps_stream_turns.json', import.meta.url), 'utf8'))

const SLAB = 'Working sheet: slab length 18 m, slab width 9 m, slab thickness 0.3 m, wastage factor 1.05; to work out: Concrete volume, Arithmetic step'
const WASTAGE = 'Arithmetic step: first value 48.6 m³, second value 1.05, operator multiply'
const TWO_PASSAGES = '2 passages: Invented specification.pdf, Invented wall drawing.pdf'

// What a person reads of each turn, row by row.
const READ_ON_SCREEN = {
  ended: {
    rows: [
      `Round 1 doneProject document search: slab thickness PRJ-000000${TWO_PASSAGES}`,
      `Round 1 done${SLAB}`,
      'Round 2 doneConcrete volume: length 18 m, width 9 m, thickness 0.3 mVolume is 48.6 m³; Quantity is 1; Net volume is 48.6 m³ and 1 more',
      'Round 2 doneConcrete volume: length 18 m, width 9 mVolume is 48.6 m³',
      'Round 2 needs an inputTolerance check: measured value 1Still needs: specified value, plus tolerance',
      `Round 3 did not work${WASTAGE}`,
      'Round 4 doneWorking sheet: to work out: Arithmetic step',
      `Round 4 done${WASTAGE}Result is 51.03 m³`,
    ],
    answer: /The slab needs 48\.6 m3 of concrete\. With the wastage it is 51\.03 m3\./,
    sheet: /Result: 51\.03 m³.*answered/s,
  },
  'stopped while it wrote': {
    rows: [
      'Round 1 doneWorking sheet: slab length 20 m, slab width 15 m, slab thickness 0.3 m, wastage factor 1.1; to work out: Concrete volume, Arithmetic step',
      'Round 2 doneConcrete volume: length 20 m, width 15 m, thickness 0.3 mVolume is 90 m³; Quantity is 1; Net volume is 90 m³ and 1 more',
    ],
    answer: /The slab takes 90 m3 of concrete, measured on the sheet from your three sizes\.\s*You stopped this answer\./,
    sheet: /Result: 90 m³.*not run.*stopped by you/s,
  },
  'stopped before a word': {
    rows: [
      `Round 1 doneProject document search: wall thickness${TWO_PASSAGES}`,
      'Round 2 not finishedProject document search: wall cover',
    ],
    answer: /You stopped this answer\./,
    sheet: null,
  },
}

for (const [name, expected] of Object.entries(READ_ON_SCREEN)) {
  test(`the server's own turn, ${name}: read on screen, and again when the chat is reopened`, async () => {
    const turn = SERVER_TURNS[name]
    const ws = await mountWorkspace()
    await ws.ask(turn.question)
    // Every event on its own, as they come: nothing raw is on screen at any moment.
    for (const evt of turn.events) {
      await ws.send(evt)
      const html = ws.html()
      for (const raw of [...turn.events.map((e) => e.tool).filter(Boolean), '3f2b8c1e', 'has no output', 'formula:', '_m3', 'length_m']) {
        assert.ok(!html.includes(raw), `${raw} is on screen after ${evt.type} ${evt.call ?? ''}`)
      }
    }
    if (turn.stop) {
      stub.stopReply = turn.stop
      await ws.click(ws.button('Stop answer'))
    }
    await until('the downloads', () => ws.wordButtons().length === 1)
    assert.deepEqual(ws.rows(), expected.rows)
    assert.equal(ws.heading(), `Steps taken: ${expected.rows.length}`)
    assert.match(ws.text(), expected.answer)
    if (expected.sheet) assert.match(ws.sheet().textContent, expected.sheet)
    else assert.equal(ws.sheet(), null)
    // Its download names the row the server stored.
    await ws.click(ws.wordButtons()[0])
    await until('the download', () => stub.exports.length === 1)
    const row = turn.stored.at(-1)
    assert.match(stub.exports[0], new RegExp(`message_id=${row.id}&`))
    const shown = ws.all('.chat-bubble--assistant .chat-bubble__content')[0].innerHTML
    ws.unmount()

    stub.storedRows = turn.stored
    const again = await mountWorkspace({ keepStorage: true })
    await until('the stored answer', () => expected.answer.test(again.text()))
    assert.equal(again.all('.chat-bubble--assistant .chat-bubble__content')[0].innerHTML, shown, 'the same words, shown the same way')
    assert.equal(again.wordButtons().length, 1)
    // The next question tells the model what was said, a stopped answer included.
    await again.ask('And what follows?')
    assert.deepEqual(stub.chatPosts[0].history, turn.stored.map(({ role, content }) => ({ role, content })))
    again.unmount()
  })
}
