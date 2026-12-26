// node --test src/pages/ProjectWorkspace.googleSheet.visible.test.mjs
// An answer as a Google Sheet, through the real workspace in jsdom with a
// stubbed server: the button prepares and writes nothing; the card says what
// will be written; one press writes it and the link stands under the answer;
// a card waits while the user goes to Google; a failed one says why and is
// written again only on a press; off, nothing of it is shown or asked for.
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
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/projects/p7' })
globalThis.window = dom.window
globalThis.document = dom.window.document
globalThis.IS_REACT_ACT_ENVIRONMENT = true
if (globalThis.navigator === undefined) globalThis.navigator = dom.window.navigator
for (const k of ['HTMLElement', 'Element', 'Node', 'Text', 'Event', 'MouseEvent',
  'DocumentFragment', 'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame',
  'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
dom.window.HTMLElement.prototype.scrollIntoView = () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')
const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')
const { rememberSession } = await import('../chat/session.js')
const { cardLines, rowsFor, sheetLink } = await import('../chat/confirmations.js')

const PROJECT = 'p7'
const CHAT = 'ws-p7-1700000000000'
// Two invented answers of one chat, each with its own name and size.
const ANSWERS = [
  { id: 'm1', content: 'The first invented table.', name: 'Trench quantities', tabs: ['Message', 'Table 1', 'Sources'], rows: 12, text_cells: 1 },
  { id: 'm2', content: 'جدول ثان.', name: 'كميات الحفر', tabs: ['Message', 'Sources'], rows: 1, text_cells: 0 },
]

const stub = {}
function reset(over = {}) {
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  dom.window.localStorage.setItem('tf_token', 'tok')
  Object.assign(stub, {
    sent: [], on: ['google_sheets'], may: true, cards: [], deliveries: [], outcome: 'sent', ...over })
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } })
}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  stub.sent.push({ method, path: p, query: Object.fromEntries(u.searchParams), body: init.body })
  if (p === '/v1/features') return json({ on: stub.on })
  if (p === '/v1/drive/status') return json({ connected: true, configured: true, can_write_sheets: stub.may })
  if (p === '/v1/confirmations') return json({ confirmations: stub.cards })
  if (p === '/v1/deliveries') return json({ deliveries: stub.deliveries })
  if (p === `/v1/projects/${PROJECT}/conversations/${CHAT}/export` && method === 'POST') {
    const a = ANSWERS.find((x) => x.id === u.searchParams.get('message_id'))
    const card = { id: `c-${a.id}`, kind: 'google_sheet', state: 'waiting', version: `v-${a.id}`, result: null,
      card: { title: 'Write this to Google Sheets', button: 'Write', account: 'someone@example.invalid', message_id: a.id,
        name: u.searchParams.get('title') || a.name, tabs: a.tabs, rows: a.rows, text_cells: a.text_cells,
        note: 'It will sit in your own account.' } }
    stub.cards.push(card)
    return json(card, 202)
  }
  const press = p.match(/^\/v1\/confirmations\/([^/]+)(\/confirm)?$/)
  if (press) {
    const card = stub.cards.find((c) => c.id === press[1])
    if (method === 'DELETE') {
      stub.cards = stub.cards.filter((c) => c !== card)
      return json({ status: 'ok' })
    }
    assert.equal(JSON.parse(init.body).version, card.version)
    card.state = 'done'
    const ok = stub.outcome === 'sent'
    stub.deliveries.push({ id: `d-${card.id}`, kind: 'google_sheet', message_id: card.card.message_id, state: stub.outcome,
      url: ok ? 'https://docs.google.com/spreadsheets/d/x' : null, reason: ok ? null : stub.reason, again: !ok })
    return json(card)
  }
  const again = p.match(/^\/v1\/deliveries\/([^/]+)\/again$/)
  if (again) {
    const row = stub.deliveries.find((d) => d.id === again[1])
    Object.assign(row, { state: 'sent', url: 'https://docs.google.com/spreadsheets/d/y', reason: null, again: false })
    return json(row)
  }
  if (p === '/v1/chat/stream') {
    // The assistant offered a sheet; the answer is stored as ``stub.live``.
    const { conversation_id: chat } = JSON.parse(init.body)
    const a = ANSWERS.find((x) => x.id === stub.live)
    const events = [{ type: 'token', content: a.content }, { type: 'end', content: a.content, complete: true, message_id: a.id,
      exports: [{ label: `Google Sheet: ${stub.title}`, format: 'google_sheet', method: 'POST', payload: { title: stub.title },
        endpoint: `/v1/projects/${PROJECT}/conversations/${chat}/export` }] }]
    return new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(''),
      { status: 200, headers: { 'content-type': 'text/event-stream' } })
  }
  if (p === '/v1/drive/connect') return json({ detail: 'stub: no trip' }, 503)
  if (p === `/v1/agents/conversations/${CHAT}/messages`) {
    return json({ messages: ANSWERS.flatMap((a) => [{ id: `q-${a.id}`, role: 'user', content: 'Ask' },
      { id: a.id, role: 'assistant', content: a.content }]) })
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (/\/documents$/.test(p)) return json({ documents: [] })
  if (p === `/v1/projects/${PROJECT}/conversations`) return json({ conversations: [{ conversation_id: CHAT, title: 'Invented' }] })
  if (p === `/v1/projects/${PROJECT}`) {
    return json({ id: PROJECT, name: 'Invented depot', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p === '/v1/agents') return json({ agents: [] })
  if (p === '/v1/users/me') return json({ id: 'u1', email: 'tester@example.invalid', name: 'Tester' })
  return json({}, 404)
}

async function settle(rounds = 12) {
  for (let i = 0; i < rounds; i++) await act(async () => { await new Promise((r) => setTimeout(r, 2)) })
}

async function open() {
  rememberSession(PROJECT, CHAT, dom.window.sessionStorage)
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
  const all = (sel) => [...container.querySelectorAll(sel)]
  return {
    all,
    cards: () => all('.confirm-card').map((c) => c.textContent.replace(/\s+/g, ' ').trim()),
    async press(el) {
      assert.ok(el, 'the control is on the page')
      await act(async () => { el.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })) })
      await settle()
    },
    button: (words) => all('button').find((b) => b.textContent.trim() === words),
    /** The answer an element stands under. */
    under(el) {
      const list = all('.chat-bubble, .confirm-card')
      return list.slice(0, list.indexOf(el)).filter((e) => e.classList.contains('chat-bubble')).at(-1)?.textContent ?? ''
    },
    unmount() { act(() => root.unmount()); container.remove() },
  }
}

const posts = () => stub.sent.filter((r) => r.method === 'POST').map((r) => r.path)

for (const [n, answer] of ANSWERS.entries()) {
  test(`answer ${n + 1}: prepared, shown whole, written on one press`, async () => {
    reset()
    const ws = await open()
    const buttons = ws.all('button[aria-label="Prepare as Google Sheet"]')
    assert.equal(buttons.length, ANSWERS.length)
    await ws.press(buttons[n])
    assert.equal(stub.sent.find((r) => r.path.endsWith('/export')).query.to, 'google_sheet')
    assert.equal(stub.deliveries.length, 0, 'preparing writes nothing')
    const [card] = ws.all('.confirm-card')
    for (const said of [answer.name, 'someone@example.invalid', answer.tabs.join(', '), String(answer.rows)]) {
      assert.ok(card.textContent.includes(said), `the card says ${said}`)
    }
    assert.equal(/stays? as text/.test(card.textContent), answer.text_cells > 0)
    assert.ok(ws.under(card).includes(answer.content), 'the card stands under its own answer')
    await ws.press(ws.button('Write'))
    assert.deepEqual(posts().filter((p) => p.endsWith('/confirm')), [`/v1/confirmations/c-${answer.id}/confirm`])
    const [link] = ws.all('.confirm-card a')
    assert.equal(link.href, 'https://docs.google.com/spreadsheets/d/x')
    assert.ok(ws.under(link.closest('.confirm-card')).includes(answer.content))
    assert.equal(ws.all('.confirm-card').length, 1, 'the pressed card is gone')
    ws.unmount()
  })
}

test('without the permission the card offers the trip to Google and is still there after a reload', async () => {
  reset({ may: false })
  let ws = await open()
  await ws.press(ws.all('button[aria-label="Prepare as Google Sheet"]')[0])
  assert.equal(ws.button('Write'), undefined)
  await ws.press(ws.button('Allow Google Sheets'))
  const trip = stub.sent.find((r) => r.path === '/v1/drive/connect')
  assert.deepEqual(trip.query, { access: 'sheets', return_to: '/projects/p7' })
  ws.unmount()
  stub.may = true
  ws = await open()
  assert.ok(ws.cards()[0].includes(ANSWERS[0].name))
  await ws.press(ws.button('Write'))
  assert.equal(stub.deliveries.length, 1)
  ws.unmount()
})

for (const [state, reason] of [['failed', 'Your Google Drive is full.'], ['unknown', 'It is not known whether it was written.']]) {
  test(`a sheet that is ${state} says why and is written again only on a press`, async () => {
    reset({ outcome: state, reason })
    const ws = await open()
    await ws.press(ws.all('button[aria-label="Prepare as Google Sheet"]')[1])
    await ws.press(ws.button('Write'))
    assert.ok(ws.cards()[0].includes(reason))
    assert.equal(posts().filter((p) => p.endsWith('/again')).length, 0)
    await ws.press(ws.button('Write it again'))
    assert.equal(ws.all('.confirm-card a').length, 1)
    ws.unmount()
  })
}

for (const [state, says, never] of [
  ['unknown', 'It is not known whether the sheet was written.', 'The sheet was written.'],
  ['failed', 'It is not known whether the sheet was written.', 'The sheet was written.']]) {
  test(`a sheet that is ${state} without a reason is never said to be written`, async () => {
    reset({ deliveries: [{ id: 'd1', kind: 'google_sheet', message_id: 'm1', state, url: null, reason: null, again: true }] })
    const ws = await open()
    assert.ok(ws.cards()[0].includes(says) && !ws.cards()[0].includes(never))
    ws.unmount()
  })
}

for (const state of ['failed', 'unknown']) {
  test(`a card that is ${state} can be taken away`, async () => {
    reset({ cards: [{ id: 'c1', kind: 'google_sheet', state, version: 'v', card: null, message_id: 'm1', result: null }] })
    const ws = await open()
    assert.equal(ws.cards().length, 1)
    await ws.press(ws.button('Remove'))
    assert.deepEqual(ws.cards(), [])
    ws.unmount()
  })
}

for (const [title, live] of [['Costs of the depot', 'm1'], ['كلفة المستودع', 'm2']]) {
  test(`the offer in an answer (${title}) opens the card for that answer, by its name`, async () => {
    reset({ title, live })
    const ws = await open()
    const box = ws.all('textarea[aria-label="Chat message"]')[0]
    const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
    await act(async () => {
      setValue.call(box, 'As a Google Sheet, please')
      box.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
    })
    await ws.press(ws.all('button[aria-label="Send message"]')[0])
    await ws.press(ws.button(`Google Sheet: ${title}`))
    const asked = stub.sent.find((r) => r.path.endsWith('/export'))
    assert.deepEqual([asked.query.message_id, asked.query.title, asked.query.to], [live, title, 'google_sheet'])
    assert.ok(ws.cards()[0].includes(title))
    assert.equal(stub.deliveries.length, 0)
    ws.unmount()
  })
}

test('a card can be taken back', async () => {
  reset()
  const ws = await open()
  await ws.press(ws.all('button[aria-label="Prepare as Google Sheet"]')[0])
  await ws.press(ws.button('Remove'))
  assert.deepEqual(ws.cards(), [])
  assert.equal(stub.deliveries.length, 0)
  ws.unmount()
})

for (const on of [[], ['earlier_chats']]) {
  test(`off (${on.join() || 'nothing on'}): no button, no card, and nothing of it is asked for`, async () => {
    reset({ on })
    const ws = await open()
    assert.equal(ws.all('button[aria-label="Download as Excel workbook"]').length, ANSWERS.length)
    assert.equal(ws.all('button[aria-label="Prepare as Google Sheet"]').length, 0)
    assert.deepEqual(stub.sent.filter((r) => /confirmations|deliveries|drive/.test(r.path)), [])
    ws.unmount()
  })
}

test('a row stands under its answer, and one of no answer on the page stands last', () => {
  const card = (id, message, state = 'waiting') => ({ id, state, card: message ? { message_id: message } : null })
  const cards = [card('a', 'm1'), card('b', null), card('c', 'gone'), card('d', 'm1', 'done')]
  const sent = [{ id: 'x', message_id: 'm2' }, { id: 'y', message_id: null }]
  const ids = (r) => [r.cards.map((c) => c.id), r.deliveries.map((d) => d.id)]
  assert.deepEqual(ids(rowsFor(cards, sent, 'm1', ['m1', 'm2'])), [['a'], []])
  assert.deepEqual(ids(rowsFor(cards, sent, 'm2', ['m1', 'm2'])), [[], ['x']])
  assert.deepEqual(ids(rowsFor(cards, sent, null, ['m1', 'm2'])), [['b', 'c'], ['y']])
})

test('only what the server measured is on the card, and only a Google link is a link', () => {
  assert.deepEqual(cardLines({ rows: 1, text_cells: 2 }), ['1 row', '2 cells with a number stay as text'])
  assert.deepEqual(cardLines({ rows: 2, text_cells: 1 }), ['2 rows', '1 cell with a number stays as text'])
  assert.deepEqual(cardLines({ rows: 1200 }), ['1,200 rows'])
  assert.deepEqual(cardLines(null), [])
  for (const bad of ['http://docs.google.com/a', 'https://docs.google.com.example.com/', 'javascript:alert(1)', null]) {
    assert.equal(sheetLink(bad), null)
  }
  assert.equal(sheetLink('https://docs.google.com/a'), 'https://docs.google.com/a')
})
