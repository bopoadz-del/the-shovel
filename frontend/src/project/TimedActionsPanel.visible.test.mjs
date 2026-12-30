// node --test src/project/TimedActionsPanel.visible.test.mjs
// The Scheduler on the page, against a fake server: the workspace's button and
// count, the panel's list and form, a card under its answer. Off: nothing of
// it is shown or asked for.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, afterEach, beforeEach, test } from 'node:test'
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
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/projects/p7' })
globalThis.window = dom.window
globalThis.document = dom.window.document
globalThis.IS_REACT_ACT_ENVIRONMENT = true
if (globalThis.navigator === undefined) globalThis.navigator = dom.window.navigator
for (const k of ['HTMLElement', 'Element', 'Node', 'Text', 'Event', 'MouseEvent', 'DocumentFragment',
  'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame', 'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
dom.window.HTMLElement.prototype.scrollIntoView ??= () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')
const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')

const item = (id, more = {}) => ({
  id, title: `Late ${id}`, question: `What is late in ${id}?`, first_local: '2030-03-03T08:00',
  repeat_rule: 'FREQ=WEEKLY;BYDAY=SU', time_zone: 'Asia/Dubai', state: 'on', reason: null,
  repeats: 'Every week on Sunday', next_shown: 'Sunday 2030-03-03 08:00', last_run: null, new_results: 0, ...more,
})
const card = (id, more = {}) => ({
  id, kind: 'timed_action', state: 'waiting', version: `v-${id}`, message_id: null, result: null,
  card: { title: `Card ${id}`, rows: [['Question', `Ask ${id}?`], ['Repeats', 'Every day']], button: 'Start', note: '',
    edit: { title: `Card ${id}`, question: `Ask ${id}?`, first_local: '2030-05-01T09:00', repeat_rule: 'FREQ=DAILY',
      time_zone: 'Europe/London', replaces: '' } },
  ...more,
})
let api
beforeEach(() => {
  api = { on: ['scheduler'], items: [], cards: [], runs: {}, asked: [], refuse: null }
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  dom.window.localStorage.setItem('tf_token', 't')
  document.body.replaceChildren()
})

const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  api.asked.push({ what: `${method} ${p}`, body: typeof init.body === 'string' ? JSON.parse(init.body) : null, query: u.search })
  if (api.refuse && method !== 'GET' && p.startsWith(api.refuse.path)) return json({ detail: api.refuse.words }, api.refuse.status)
  if (p === '/livez') return json({ status: 'alive' })
  if (p === '/v1/features') return json({ on: api.on })
  if (p === '/v1/timed-actions/preview') return json({ next: [], shown: ['Wednesday 2030-05-01 09:00', 'Thursday 2030-05-02 09:00'] })
  if (p === '/v1/timed-actions') return json(method === 'GET' ? { items: api.items } : { id: 'new' })
  const runs = /^\/v1\/timed-actions\/([^/]+)\/runs$/.exec(p)
  if (runs) return json({ runs: api.runs[runs[1]] ?? [] })
  if (p.startsWith('/v1/timed-actions/')) return json({})
  if (p === '/v1/confirmations') return json({ confirmations: api.cards })
  if (p.startsWith('/v1/confirmations/')) {
    const id = p.split('/')[3]
    api.cards = method === 'DELETE' ? api.cards.filter((c) => c.id !== id)
      : api.cards.map((c) => (c.id === id ? { ...c, state: 'done', card: null, result: { said: 'Started. Next: tomorrow.' } } : c))
    return json({})
  }
  if (p === '/v1/chat/stream') {
    const end = { type: 'end', content: 'An invented answer.', message_id: 'm1' }
    return new Response(`data: ${JSON.stringify(end)}\n\n`, { status: 200, headers: { 'content-type': 'text/event-stream' } })
  }
  if (p.match(/^\/v1\/projects\/[^/]+\/conversations\/[^/]+\/documents$/)) return json({ documents: [] })
  if (p === '/v1/projects/p7/conversations') return json({ conversations: [] })
  if (p === '/v1/projects/p7') {
    return json({ id: 'p7', name: 'Invented quay', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p.startsWith('/v1/agents/conversations/')) return json({ messages: [] })
  if (p === '/v1/agents') return json({ agents: [] })
  return json({}, 404)
}

const settle = async (ms = 0) => {
  for (let i = 0; i < 10; i++) await act(async () => { await new Promise((r) => setTimeout(r, i ? 0 : ms)) })
}
let root
afterEach(() => act(() => root.unmount()))  // and with it the page's own timers
async function open() {
  const host = document.body.appendChild(document.createElement('div'))
  root = createRoot(host)
  await act(async () => {
    root.render(React.createElement(MemoryRouter, { initialEntries: ['/projects/p7'] },
      React.createElement(ThemeProvider, null, React.createElement(AuthProvider, null,
        React.createElement(Routes, null,
          React.createElement(Route, { path: '/projects/:id', element: React.createElement(ProjectWorkspace) }))))))
  })
  await settle()
  return host
}
const button = (host, words) => [...host.querySelectorAll('button')].find((b) => b.textContent === words)
const press = async (el) => { assert.ok(el, 'the button is there'); await act(async () => el.click()); await settle() }
const fill = async (el, value) => {
  const proto = { TEXTAREA: dom.window.HTMLTextAreaElement, SELECT: dom.window.HTMLSelectElement }[el.tagName] ?? dom.window.HTMLInputElement
  await act(async () => {
    Object.getOwnPropertyDescriptor(proto.prototype, 'value').set.call(el, value)
    el.dispatchEvent(new dom.window.Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }))
  })
}
const field = (host, label) => [...host.querySelectorAll('.timed__form > label')]
  .find((l) => l.textContent.startsWith(label)).querySelector('input,textarea,select')
const asked = (what) => api.asked.filter((a) => a.what === what)
const scheduler = (host) => [...host.querySelectorAll('button')].find((b) => b.textContent.startsWith('Scheduler'))
async function ask(host, text) {
  await fill(host.querySelector('textarea[aria-label="Chat message"]'), text)
  await press(host.querySelector('button[aria-label="Send message"]'))
}

for (const on of [[], ['earlier_chats']]) {
  test(`off (${JSON.stringify(on)}): no button, no card, and nothing of it is asked for`, async () => {
    api.on = on
    api.items = [item('a', { new_results: 3 })]
    api.cards = [card('c1')]
    const host = await open()
    await ask(host, 'An invented question.')
    assert.equal(scheduler(host), undefined)
    assert.equal(host.querySelector('.confirm-card'), null)
    assert.ok(!api.asked.some((a) => /timed-actions|confirmations/.test(a.what)))
  })
}

for (const [counts, words] of [[[2, 1], 'Scheduler3'], [[0, 0], 'Scheduler']]) {
  test(`the button counts the new results (${counts})`, async () => {
    api.items = counts.map((n, i) => item(`i${i}`, { new_results: n }))
    const host = await open()
    assert.equal(scheduler(host).textContent, words)
    assert.deepEqual(asked('GET /v1/timed-actions').map((a) => a.query), ['?project_id=p7'])
  })
}

test('each item says what is set, and its buttons ask the server for that item', async () => {
  api.items = [item('a'), item('b', { state: 'paused', reason: 'Three runs failed.', next_shown: null, repeats: 'Once' })]
  const host = await open()
  await press(scheduler(host))
  const [a, b] = host.querySelectorAll('.timed__items > li')
  assert.match(a.textContent, /On · Every week on Sunday · next Sunday 2030-03-03 08:00 \(Asia\/Dubai\)/)
  assert.match(b.textContent, /Paused: Three runs failed\. · Once/)
  await press(button(a, 'Pause'))
  await press(button(host.querySelectorAll('.timed__items > li')[1], 'Start'))
  await press(button(host.querySelectorAll('.timed__items > li')[1], 'Run now'))
  for (const what of ['a/pause', 'b/start', 'b/run']) assert.equal(asked(`POST /v1/timed-actions/${what}`).length, 1)
  for (const [yes, times] of [[false, 0], [true, 1]]) {
    dom.window.confirm = () => yes
    await press(button(host.querySelector('.timed__items > li'), 'Delete'))
    assert.equal(asked('DELETE /v1/timed-actions/a').length, times)
  }
})

test('results are listed with why, marked as seen, and each opens as its own chat', async () => {
  api.items = [item('a', { new_results: 1 }), item('b')]
  api.runs = { a: [
    { id: 'r2', state: 'done', due_at: '', due_shown: 'Sunday 2030-03-10 08:00', conversation_id: 'ws-p7-1782639600000123456' },
    { id: 'r1', state: 'missed', due_at: '', due_shown: 'Sunday 2030-03-03 08:00', reason: 'The server was down.', conversation_id: null },
  ] }
  const host = await open()
  await press(scheduler(host))
  await press(button(host.querySelectorAll('.timed__items > li')[1], 'Results'))
  assert.match(host.querySelector('.timed').textContent, /It has not run yet/)
  assert.equal(asked('POST /v1/timed-actions/b/seen').length, 0)
  await press(button(host.querySelector('.timed__items > li'), 'Results'))
  const [answered, missed] = host.querySelectorAll('.timed__runs li')
  assert.match(answered.textContent, /Sunday 2030-03-10 08:00Answered/)
  assert.match(missed.textContent, /Missed: The server was down\./)
  assert.equal(button(missed, 'Open'), undefined)
  assert.equal(asked('POST /v1/timed-actions/a/seen').length, 1)
  await press(button(answered, 'Open'))
  assert.equal(host.querySelector('.timed'), null)
  assert.ok(api.asked.some((a) => a.what.includes('/v1/agents/conversations/ws-p7-1782639600000123456')))
})

for (const [title, repeat, days, rule] of [
  ['Weekly list', 'weekly', ['Mon', 'Thu'], 'FREQ=WEEKLY;BYDAY=MO,TH'], ['قائمة', 'daily', [], 'FREQ=DAILY']]) {
  test(`a new question is saved as the form shows it (${title})`, async () => {
    const host = await open()
    await press(scheduler(host))
    assert.match(host.textContent, /Nothing is set/)
    await press(button(host, 'Add a question'))
    await fill(field(host, 'Title'), title)
    await fill(field(host, 'Question'), `Question of ${title}`)
    await fill(field(host, 'First time'), '2030-05-01T09:00')
    await fill(field(host, 'Time zone'), 'Asia/Dubai')
    await fill(field(host, 'Repeats'), repeat)
    for (const day of days) {
      await press([...host.querySelectorAll('.timed__days label')].find((l) => l.textContent === day).querySelector('input'))
    }
    await settle(350)
    assert.match(host.textContent, /Next: Wednesday 2030-05-01 09:00 · Thursday/)
    assert.equal(asked('POST /v1/timed-actions/preview').at(-1).body.repeat_rule, rule)
    await press(button(host, 'Save and start'))
    assert.deepEqual(asked('POST /v1/timed-actions').map((a) => a.body), [{ title, question: `Question of ${title}`,
      first_local: '2030-05-01T09:00', repeat_rule: rule, time_zone: 'Asia/Dubai', project_id: 'p7' }])
    assert.equal(host.querySelector('.timed__form'), null)
  })
}

for (const rule of ['FREQ=WEEKLY;BYDAY=SU', 'FREQ=MONTHLY;BYMONTHDAY=-1']) {
  test(`editing keeps what is not touched (${rule}); a refusal is shown in the server's words`, async () => {
    api.items = [item('a', { repeat_rule: rule })]
    const host = await open()
    await press(scheduler(host))
    await press(button(host, 'Edit'))
    await fill(field(host, 'Title'), 'Another title')
    api.refuse = { path: '/v1/timed-actions/a', status: 422, words: 'That time has passed.' }
    await press(button(host, 'Save and start'))
    assert.match(host.querySelector('.timed__form [role=alert]').textContent, /That time has passed\./)
    api.refuse = null
    await press(button(host, 'Save and start'))
    const sent = asked('PUT /v1/timed-actions/a').at(-1).body
    assert.deepEqual([sent.title, sent.question, sent.repeat_rule], ['Another title', 'What is late in a?', rule])
  })
}

test('a card is read when the turn ends, shown under its answer, and started by its own button', async () => {
  const host = await open()
  const before = asked('GET /v1/confirmations').length
  api.cards = [card('c1', { message_id: 'm1' }), card('c2')]
  await ask(host, 'Ask me every day.')
  assert.ok(asked('GET /v1/confirmations').length > before)
  const [one, two] = host.querySelectorAll('.confirm-card')
  assert.match(one.textContent, /Card c1QuestionAsk c1\?RepeatsEvery day/)
  assert.match(two.textContent, /Card c2/)
  assert.equal(asked('POST /v1/confirmations/c1/confirm').length, 0)
  await press(button(one, 'Start'))
  assert.deepEqual(asked('POST /v1/confirmations/c1/confirm').map((a) => a.body), [{ version: 'v-c1' }])
  assert.match(host.querySelector('.confirm-card[role=status]').textContent, /Started\. Next: tomorrow\./)
  await press(button(host.querySelector('section.confirm-card'), 'Remove'))
  assert.equal(asked('DELETE /v1/confirmations/c2').length, 1)
  assert.equal(host.querySelector('section.confirm-card'), null)
})

for (const [status, words] of [[409, 'This changed. Prepare it again.'], [500, 'It broke.']]) {
  test(`a press the server refuses says so (${status})`, async () => {
    api.cards = [card('c9')]
    const host = await open()
    await ask(host, 'An invented question.')
    api.refuse = { path: '/v1/confirmations/', status, words }
    await press(button(host.querySelector('.confirm-card'), 'Start'))
    assert.ok(host.querySelector('.confirm-cards__problem').textContent.includes(words))
    assert.ok(button(host.querySelector('.confirm-card'), 'Start'))
  })
}

for (const [state, words] of [['working', 'Working…'], ['unknown', 'It is not known whether this finished.']]) {
  test(`a ${state} card has no button`, async () => {
    api.cards = [card('c1', { state, card: null })]
    const host = await open()
    await ask(host, 'An invented question.')
    assert.equal(host.querySelector('.confirm-card').textContent, words)
    assert.equal(host.querySelector('.confirm-card button'), null)
  })
}

for (const save of [true, false]) {
  test(`Edit opens the form filled from the card; the card goes only once it is saved (${save})`, async () => {
    api.cards = [card('c1')]
    const host = await open()
    await ask(host, 'An invented question.')
    await press(button(host.querySelector('.confirm-card'), 'Edit'))
    assert.deepEqual(['Title', 'Question', 'First time', 'Repeats', 'Time zone'].map((l) => field(host, l).value),
      ['Card c1', 'Ask c1?', '2030-05-01T09:00', 'daily', 'Europe/London'])
    await press(button(host, save ? 'Save and start' : 'Cancel'))
    assert.equal(asked('POST /v1/timed-actions').length, save ? 1 : 0)
    assert.equal(asked('DELETE /v1/confirmations/c1').length, save ? 1 : 0)
  })
}
