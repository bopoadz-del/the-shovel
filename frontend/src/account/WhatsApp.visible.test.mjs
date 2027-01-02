// node --test src/account/WhatsApp.visible.test.mjs
// WhatsApp on the page, through the real workspace against a fake server: the
// phone's panel and the project's allowance. Off: nothing of it is shown or asked for.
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

const CHAT = 'ws-p7-1782639600000123456'
const PHONE = { kind: 'whatsapp', target: 'k1', shown: 'WhatsApp, the phone ending 1234' }
const item = (id, more = {}) => ({
  id, title: `Late ${id}`, question: `What is late in ${id}?`, first_local: '2030-03-03T08:00', repeat_rule: 'FREQ=DAILY',
  time_zone: 'Asia/Dubai', state: 'on', reason: null, repeats: 'Every day', next_shown: null, last_run: null,
  new_results: 0, deliver_to: [], ...more,
})
const link = (more = {}) => ({ state: null, phone_ending: null, code_expires_at: null, project_id: null, projects: [], ...more })

let api
beforeEach(() => {
  api = { on: ['scheduler', 'whatsapp'], link: link(), allow: { allowed: false, may_change: true }, items: [],
    places: undefined, runs: [], cards: [], wait: {}, sent: {}, chats: {}, listed: [], asked: [], refuse: null }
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
  const body = typeof init.body === 'string' ? JSON.parse(init.body) : null
  const what = `${method} ${p}`
  api.asked.push({ what, body, query: u.search })
  await api.wait[what]
  if (api.refuse?.what === what) return json({ detail: api.refuse.words }, api.refuse.status)
  switch (what) {
    case 'GET /livez': return json({ status: 'alive' })
    case 'GET /v1/features': return json({ on: api.on })
    case 'GET /v1/whatsapp': return api.link ? json(api.link) : json({ detail: 'Not found' }, 404)
    case 'PATCH /v1/whatsapp': api.link = { ...api.link, project_id: body.project_id }; return json(api.link)
    case 'GET /v1/projects/p7/whatsapp': return api.allow ? json(api.allow) : json({ detail: 'Not found' }, 404)
    case 'PUT /v1/projects/p7/whatsapp': api.allow = { ...api.allow, allowed: body.allowed }; return json(api.allow)
    case 'POST /v1/whatsapp/link':
      api.link = { ...api.link, state: 'pending', phone_ending: null }
      return json({ code: 'ABCDE-FGH23', minutes: api.minutes ?? 10, url: 'https://wa.me/15550100?text=Connect%20ABCDE-FGH23' })
    case 'POST /v1/whatsapp/link/confirm': api.link = { ...api.link, state: 'active' }; return json(api.link)
    case 'DELETE /v1/whatsapp/link': api.link = link(); return json({ status: 'ok' })
    case 'GET /v1/timed-actions': return json({ items: api.items, ...(api.places ? { places: api.places } : {}) })
    case 'POST /v1/timed-actions/preview': return json({ next: [], shown: [] })
    case 'GET /v1/deliveries': return json({ deliveries: api.sent[u.searchParams.get('conversation_id')] ?? [] })
    case 'GET /v1/confirmations': return json({ confirmations: api.cards })
    case 'GET /v1/projects/p7/conversations': return json({ conversations: api.listed })
    case 'GET /v1/projects/p7':
      return json({ id: 'p7', name: 'Invented quay', documents: [], held_document_count: 0, searchable_document_count: 0 })
    case 'GET /v1/agents': return json({ agents: [] })
    case 'POST /v1/chat/stream': {
      const end = { type: 'end', content: 'An invented answer.', message_id: 'm1' }
      return new Response(`data: ${JSON.stringify(end)}\n\n`, { status: 200, headers: { 'content-type': 'text/event-stream' } })
    }
    default:
  }
  if (/\/runs$/.test(p)) return json({ runs: api.runs })
  if (p.startsWith('/v1/timed-actions')) return json({})
  if (/\/conversations\/[^/]+\/documents$/.test(p)) return json({ documents: [] })
  const again = /^\/v1\/deliveries\/([^/]+)\/again$/.exec(p)
  if (again) return json(sent(again[1], { state: 'writing', message_id: { d2: 'm2' }[again[1]] }))
  const chat = /^\/v1\/agents\/conversations\/([^/]+)\/messages$/.exec(p)
  if (chat) return api.chats[chat[1]] ? json({ messages: api.chats[chat[1]] }) : json({ detail: 'Not found' }, 404)
  return json({}, 404)
}

// Kept from before a test takes the clock.
const realTimeout = globalThis.setTimeout
const settle = async (ms = 0) => {
  for (let i = 0; i < 12; i++) await act(async () => { await new Promise((r) => realTimeout(r, i ? 0 : ms)) })
}
let root
afterEach(() => act(() => root.unmount()))
async function open(at = '/projects/p7') {
  const host = document.body.appendChild(document.createElement('div'))
  root = createRoot(host)
  await act(async () => {
    root.render(React.createElement(MemoryRouter, { initialEntries: [at] },
      React.createElement(ThemeProvider, null, React.createElement(AuthProvider, null,
        React.createElement(Routes, null,
          React.createElement(Route, { path: '/projects/:id', element: React.createElement(ProjectWorkspace) }))))))
  })
  await settle()
  return host
}
const button = (host, words) => [...host.querySelectorAll('button')].find((b) => b.textContent === words)
const press = async (el) => { assert.ok(el, 'the control is there'); await act(async () => el.click()); await settle() }
const fill = async (el, value) => {
  const proto = { TEXTAREA: dom.window.HTMLTextAreaElement, SELECT: dom.window.HTMLSelectElement }[el.tagName] ?? dom.window.HTMLInputElement
  await act(async () => {
    Object.getOwnPropertyDescriptor(proto.prototype, 'value').set.call(el, value)
    el.dispatchEvent(new dom.window.Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }))
  })
  await settle()
}
const newChat = (host) => [...host.querySelectorAll('button')].find((b) => /new chat/i.test(b.textContent + (b.getAttribute('aria-label') ?? '')))
const asked = (what) => api.asked.filter((a) => a.what === what)
const panel = (host) => host.querySelector('[role=dialog] .whatsapp')
const sent = (id, more = {}) => ({ id, kind: 'whatsapp', state: 'delivered', reason: null, again: false, message_id: 'm1', ...more })
const talk = (id, words) => [{ id: `${id}q`, role: 'user', content: 'Asked.' }, { id, role: 'assistant', content: words }]

for (const on of [[], ['scheduler']]) {
  test(`off (${JSON.stringify(on)}): no button, nothing under an answer, and nothing of it asked for`, async () => {
    api.on = on
    api.chats = { [CHAT]: talk('m1', 'An answer.') }
    api.sent = { [CHAT]: [sent('d1')] }
    const host = await open(`/projects/p7?chat=${CHAT}`)
    assert.ok(!button(host, 'WhatsApp'))
    await press(button(host, 'Calendar'))
    assert.ok(!host.querySelector('.whatsapp'))
    assert.ok(!host.querySelector('.deliveries'))
    assert.ok(!api.asked.some((a) => /whatsapp|deliveries/.test(a.what)))
  })
}

for (const ending of ['1234', null]) {
  test(`a phone is connected from the code to the last yes (${ending})`, async (t) => {
    // Before the page sets any timer, so that each one is cleared as it was set.
    t.mock.timers.enable({ apis: ['setInterval'] })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    const beat = async () => { await act(async () => t.mock.timers.tick(4000)); await settle() }
    await press(button(panel(host), 'Connect'))
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone
    assert.deepEqual(asked('POST /v1/whatsapp/link').map((a) => a.body), [{ time_zone: zone }])
    assert.match(panel(host).textContent, /to \+15550100:ABCDE-FGH23The code works once, for 10 minutes/)
    assert.equal(panel(host).querySelector('a').href, 'https://wa.me/15550100?text=Connect%20ABCDE-FGH23')
    api.link = { ...api.link, state: 'claimed', phone_ending: ending }
    await beat()
    assert.match(panel(host).textContent, ending ? /The phone ending 1234 said yes/ : /A phone said yes/)
    assert.equal(asked('POST /v1/whatsapp/link/confirm').length, 0)
    await press(button(panel(host), 'Yes, connect'))
    assert.match(panel(host).textContent, ending ? /The phone ending 1234 is connected\./ : /Your phone is connected\./)
    const reads = asked('GET /v1/whatsapp').length
    await beat()
    assert.equal(asked('GET /v1/whatsapp').length, reads, 'a connected phone is not asked about again and again')
  })
}

for (const ending of [null, '1234']) {
  test(`a phone that did not agree, and a confirm that came too late, say so (${ending})`, async (t) => {
    t.mock.timers.enable({ apis: ['setInterval'] })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    await press(button(panel(host), 'Connect'))
    api.link = link()
    await act(async () => t.mock.timers.tick(4000))
    await settle()
    assert.match(panel(host).textContent, /did not agree/)
    await press(button(panel(host), 'Get a new code'))
    api.link = link({ state: 'claimed', phone_ending: ending })
    await act(async () => t.mock.timers.tick(4000))
    await settle()
    api.refuse = { what: 'POST /v1/whatsapp/link/confirm', status: 409, words: 'The phone has not said yes in time.' }
    await press(button(panel(host), 'Yes, connect'))
    assert.match(panel(host).querySelector('[role=alert]').textContent, /not said yes in time/)
    // The refused yes is not offered again, and nothing is waited for: a new code is.
    assert.ok(!button(panel(host), 'Yes, connect'))
    const reads = asked('GET /v1/whatsapp').length
    await act(async () => t.mock.timers.tick(20_000))
    await settle()
    assert.equal(asked('GET /v1/whatsapp').length, reads)
    api.refuse = null
    await press(button(panel(host), 'Get a new code'))
    assert.match(panel(host).textContent, /ABCDE-FGH23/)
  })
}

for (const [state, ending] of [['pending', null], ['pending', '1234'], ['claimed', '1234']]) {
  test(`a code that runs out while the page waits says so and ends the waiting (${state}, ${ending})`, async (t) => {
    t.mock.timers.enable({ apis: ['setInterval'] })
    const inMs = (ms) => new Date(Date.now() + ms).toISOString()
    api.link = link({ state, phone_ending: ending, code_expires_at: inMs(60_000) })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    assert.doesNotMatch(panel(host).textContent, /has run out/)
    api.link = { ...api.link, code_expires_at: inMs(-1000) }
    await act(async () => t.mock.timers.tick(4000))
    await settle()
    assert.match(panel(host).textContent, /The code has run out\./)
    assert.ok(!button(panel(host), 'Yes, connect'))
    const reads = asked('GET /v1/whatsapp').length
    await act(async () => t.mock.timers.tick(20_000))
    await settle()
    assert.equal(asked('GET /v1/whatsapp').length, reads)
    await press(button(panel(host), 'Get a new code'))
    assert.match(panel(host).textContent, /ABCDE-FGH23/)
  })
}

for (const state of ['pending', 'claimed']) {
  test(`switched off while the page waits: the code goes, and nothing is asked again (${state})`, async (t) => {
    t.mock.timers.enable({ apis: ['setInterval'] })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    await press(button(panel(host), 'Connect'))
    api.link = { ...api.link, state }
    await act(async () => t.mock.timers.tick(4000))
    await settle()
    api.link = null
    await act(async () => t.mock.timers.tick(4000))
    await settle()
    const dialog = host.querySelector('[role=dialog]')
    assert.match(dialog.textContent, /switched off, or nothing is connected/)
    assert.doesNotMatch(dialog.textContent, /ABCDE-FGH23|said yes/)
    const reads = asked('GET /v1/whatsapp').length
    await act(async () => t.mock.timers.tick(20_000))
    await settle()
    assert.equal(asked('GET /v1/whatsapp').length, reads)
  })
}

for (const [minutes, words] of [[10, 'broken'], [2, 'too busy']]) {
  test(`a code runs out by the page's own clock, also when nothing can be read (${minutes})`, async (t) => {
    t.mock.timers.enable({ apis: ['setInterval', 'Date'], now: Date.now() })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    api.minutes = minutes
    await press(button(panel(host), 'Connect'))
    api.refuse = { what: 'GET /v1/whatsapp', status: 503, words }
    const wait = async (ms) => { await act(async () => t.mock.timers.tick(ms)); await settle() }
    await wait(8000)
    assert.match(panel(host).textContent, /ABCDE-FGH23/)
    assert.ok(panel(host).querySelector('[role=alert]').textContent.includes(words))
    // One that never answers does not hold it back either.
    api.wait['GET /v1/whatsapp'] = new Promise(() => {})
    await wait(minutes * 60_000)
    assert.match(panel(host).textContent, /The code has run out\./)
    assert.doesNotMatch(panel(host).textContent, /ABCDE-FGH23/)
  })
}

for (const times of [1, 2]) {
  test(`a panel that could not be read is read again by a press (${times})`, async () => {
    api.refuse = { what: 'GET /v1/whatsapp', status: 503, words: 'Not now.' }
    const host = await open()
    await press(button(host, 'WhatsApp'))
    for (let n = 1; n < times; n++) await press(button(panel(host), 'Try again'))
    assert.match(panel(host).textContent, /Not now\./)
    api.refuse = null
    await press(button(panel(host), 'Try again'))
    assert.equal(asked('GET /v1/whatsapp').length, times + 1)
    assert.ok(button(panel(host), 'Connect') && !button(panel(host), 'Try again'))
  })
}

for (const which of ['WhatsApp', 'Scheduler']) {
  test(`the ${which} window takes the focus, keeps it, closes with Escape, and gives it back`, async () => {
    const host = await open()
    const opener = [...host.querySelectorAll('button')].find((b) => b.textContent.startsWith(which))
    opener.focus()
    await press(opener)
    const dialog = () => host.querySelector(`[role=dialog][aria-label=${which}]`)
    assert.ok(dialog().contains(document.activeElement))
    const next = button(dialog(), which === 'WhatsApp' ? 'Connect' : 'Add a question')
    next.focus()
    await press(next)
    if (which === 'WhatsApp') assert.ok(dialog().contains(document.activeElement))
    const key = async (name) => act(async () => (document.activeElement ?? document.body)
      .dispatchEvent(new dom.window.KeyboardEvent('keydown', { key: name, bubbles: true })))
    await key('a')
    assert.ok(dialog())
    await key('Escape')
    assert.ok(!dialog())
    assert.equal(document.activeElement, opener)
  })
}

test('a connected phone: its project is chosen from the list, and it is taken off after a yes', async () => {
  api.link = link({ state: 'active', phone_ending: '5678', project_id: 'gone', projects: [{ id: 'p7', name: 'Quay' }, { id: 'p8', name: 'Tower' }] })
  const host = await open()
  await press(button(host, 'WhatsApp'))
  const select = () => panel(host).querySelector('select')
  assert.deepEqual([...select().options].map((o) => o.textContent), ['Choose a project', 'Quay', 'Tower'])
  assert.equal(select().value, '')
  for (const id of ['p8', 'p7']) {
    await fill(select(), id)
    assert.deepEqual(asked('PATCH /v1/whatsapp').at(-1).body, { project_id: id })
    assert.equal(select().value, id)
  }
  for (const [yes, times] of [[false, 0], [true, 1]]) {
    dom.window.confirm = () => yes
    await press(button(panel(host), 'Disconnect'))
    assert.equal(asked('DELETE /v1/whatsapp/link').length, times)
  }
  assert.ok(button(panel(host), 'Connect'))
})

for (const [held, words] of [
  [link({ state: 'suspended', phone_ending: '5678' }), /ending 5678 is no longer connected, because its number or your password changed/],
  [link({ state: 'active' }), /None of your projects may be used on WhatsApp yet/], [link({ state: 'pending' }), /A code was made earlier/],
]) {
  test(`the panel says how it stands (${held.state})`, async () => {
    api.link = held
    const host = await open()
    await press(button(host, 'WhatsApp'))
    assert.match(panel(host).textContent, words)
  })
}

for (const [allow, has, words] of [
  [{ allowed: false, may_change: true }, true, /pass through WhatsApp, which Meta runs/],
  [{ allowed: true, may_change: true }, true, /pass through WhatsApp, which Meta runs/],
  [{ allowed: true, may_change: false }, false, /is allowed on WhatsApp\. Only its owner/],
  [{ allowed: false, may_change: false }, false, /is not allowed on WhatsApp\. Only its owner/],
]) {
  test(`the project's switch is there only for who may change it (${JSON.stringify(allow)})`, async () => {
    api.allow = allow
    const host = await open()
    await press(button(host, 'Calendar'))
    const part = host.querySelector('.whatsapp--project')
    assert.match(part.textContent, words)
    const tick = part.querySelector('input')
    assert.equal(Boolean(tick), has)
    if (!has) return
    assert.equal(tick.checked, allow.allowed)
    await press(tick)
    assert.deepEqual(asked('PUT /v1/projects/p7/whatsapp').map((a) => a.body), [{ allowed: !allow.allowed }])
    assert.equal(part.querySelector('input').checked, !allow.allowed)
  })
}

test('the calendar has nothing of WhatsApp when the server does not know it', async () => {
  api.allow = null
  const host = await open()
  await press(button(host, 'Calendar'))
  assert.ok(!host.querySelector('.whatsapp'))
})

test('in the chat, each answer says where it went; it is read once on opening and once after a turn', async () => {
  api.chats = { [CHAT]: [...talk('m0', 'The first.'), ...talk('m2', 'The second.')] }
  api.sent = { [CHAT]: [sent('d0', { message_id: 'm0', state: 'read' }), sent('d2', { message_id: 'm2', state: 'unknown', again: true })] }
  dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
  const host = await open()
  const lines = () => [...host.querySelectorAll('.chat-list .deliveries')].map((l) => l.textContent)
  assert.deepEqual(lines(), ['WhatsApp: read', 'WhatsApp: not known whether it arrivedSend again'])
  assert.deepEqual(asked('GET /v1/deliveries').map((a) => a.query), [`?conversation_id=${CHAT}`])
  api.refuse = { what: 'POST /v1/deliveries/d2/again', status: 409, words: 'This was already pressed.' }
  await press(button(host, 'Send again'))
  assert.match(lines()[1], /This was already pressed\./)
  api.refuse = null
  await press(button(host, 'Send again'))
  assert.deepEqual(lines(), ['WhatsApp: read', 'WhatsApp: being sent'])
  api.sent[CHAT].push(sent('d1', { message_id: 'm1' }))
  await fill(host.querySelector('textarea[aria-label="Chat message"]'), 'And now?')
  await press(host.querySelector('button[aria-label="Send message"]'))
  assert.equal(asked('GET /v1/deliveries').length, 2)
  assert.equal(lines().at(-1), 'WhatsApp: delivered')
})

for (const [first, last, words] of [['waiting', 'read', 'read'], ['writing', 'failed', 'could not be sent in full']]) {
  test(`what is still going out (${first}) is read again until it settles, and then no more`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const beat = async () => { await act(async () => t.mock.timers.tick(10_000)); await settle() }
    const reads = () => asked('GET /v1/deliveries').length
    api.chats = { [CHAT]: talk('m1', 'An answer.') }
    api.sent = { [CHAT]: [sent('d1', { state: first })] }
    dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
    const host = await open()
    assert.equal(reads(), 1)
    await beat()
    assert.equal(reads(), 2)
    // A read that fails is not the end of it.
    api.refuse = { what: 'GET /v1/deliveries', status: 502, words: 'broken' }
    await beat()
    api.refuse = null
    api.sent = { [CHAT]: [sent('d1', { state: last })] }
    await beat()
    assert.equal(reads(), 4)
    assert.equal(host.querySelector('.chat-list .deliveries').textContent, `WhatsApp: ${words}`)
    await beat()
    await beat()
    assert.equal(reads(), 4)
  })
}

for (const [end, state] of [['a 404', 'writing'], ['a 404', 'waiting'], ['another chat', 'writing'], ['leaving the page', 'waiting']]) {
  test(`the reading again ends with ${end} (${state})`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const beat = async () => { await act(async () => t.mock.timers.tick(10_000)); await settle() }
    api.chats = { [CHAT]: talk('m1', 'An answer.') }
    api.sent = { [CHAT]: [sent('d1', { state })] }
    dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
    const host = await open()
    await beat()
    if (end === 'a 404') { api.refuse = { what: 'GET /v1/deliveries', status: 404, words: 'Not found' }; await beat() }
    if (end === 'another chat') await press(newChat(host))
    if (end === 'leaving the page') { await act(async () => root.unmount()); root = { unmount() {} } }
    const before = asked('GET /v1/deliveries').length
    await beat()
    await beat()
    assert.equal(asked('GET /v1/deliveries').length, before)
    assert.equal(asked('GET /v1/deliveries').filter((a) => a.query.includes(CHAT)).length, end === 'a 404' ? 3 : 2)
  })
}

test('with nothing sent, nothing is shown under the answers', async () => {
  api.chats = { [CHAT]: talk('m1', 'An answer.') }
  const host = await open(`/projects/p7?chat=${CHAT}`)
  assert.match(host.querySelector('.chat-list').textContent, /An answer\./)
  assert.ok(!host.querySelector('.deliveries'))
})

const scheduler = (host) => [...host.querySelectorAll('button')].find((b) => b.textContent.startsWith('Scheduler'))
const tick = (host) => host.querySelector('.timed__form .timed__days input')
for (const did of ['connected', 'taken off']) {
  test(`a phone ${did} here changes the Scheduler's places at once`, async () => {
    api.link = link(did === 'connected' ? { state: 'claimed', phone_ending: '1234' } : { state: 'active', phone_ending: '1234' })
    api.places = did === 'connected' ? [] : [PHONE]
    dom.window.confirm = () => true
    const host = await open()
    await press(button(host, 'WhatsApp'))
    api.places = did === 'connected' ? [PHONE] : []
    await press(button(panel(host), did === 'connected' ? 'Yes, connect' : 'Disconnect'))
    await press(host.querySelector('[role=dialog] [aria-label=Close]'))
    await press(scheduler(host))
    await press(button(host, 'Add a question'))
    assert.equal(Boolean(tick(host)), did === 'connected')
  })
}

for (const last of ['read', 'failed']) {
  test(`a run's result that is going out is read again until it settles (${last})`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    api.items = [item('a')]
    const run = (state) => [{ id: 'r1', state: 'done', due_at: '', due_shown: 'Day', conversation_id: CHAT, deliveries: [sent('d1', { state })] }]
    api.runs = run('writing')
    const host = await open()
    await press(scheduler(host))
    await press(button(host, 'Results'))
    const reads = () => asked('GET /v1/timed-actions/a/runs').length
    const beat = async () => { await act(async () => t.mock.timers.tick(10_000)); await settle() }
    assert.match(host.querySelector('.timed__runs').textContent, /being sent/)
    api.runs = run(last)
    await beat()
    assert.equal(reads(), 2)
    assert.doesNotMatch(host.querySelector('.timed__runs').textContent, /being sent/)
    await beat()
    assert.equal(reads(), 2)
  })
}

for (const state of ['on', 'paused']) {
  test(`an item is changed while WhatsApp is off without a word of its phone (${state})`, async () => {
    api.on = ['scheduler']
    const { deliver_to: _, ...held } = item('a', { state })
    api.items = [held]
    const host = await open()
    await press(scheduler(host))
    assert.doesNotMatch(host.querySelector('.timed').textContent, /sent to|connected/)
    await press(button(host, 'Edit'))
    assert.ok(!tick(host) && !host.querySelector('.timed__gone'))
    await press(button(host, 'Save and start'))
    assert.ok(!('deliver_to' in asked('PUT /v1/timed-actions/a').at(-1).body))
  })
}

for (const places of [[PHONE], undefined]) {
  test(`a new question goes nowhere unless the user ticks it (${places ? 'connected' : 'nothing connected'})`, async () => {
    api.places = places
    const host = await open()
    await press(scheduler(host))
    for (const wanted of [false, true]) {
      await press(button(host, 'Add a question'))
      assert.equal(Boolean(tick(host)), Boolean(places))
      if (places) assert.equal(tick(host).checked, false)
      if (places && wanted) await press(tick(host))
      await press(button(host, 'Save and start'))
      const body = asked('POST /v1/timed-actions').at(-1).body
      if (places) assert.deepEqual(body.deliver_to, wanted ? ['whatsapp'] : [])
      else assert.ok(!('deliver_to' in body))
    }
  })
}

for (const [had, ticked] of [[[PHONE], true], [[], false], 
  [[{ ...PHONE, target: 'k0', shown: 'WhatsApp, the phone ending 0000' }], false], [[{ ...PHONE, target: 'k0' }], false]]) {
  test(`an edited item starts with its own places (${had[0]?.shown}, ${had[0]?.target})`, async () => {
    api.places = [PHONE]
    api.items = [item('a', { deliver_to: had })]
    const host = await open()
    await press(scheduler(host))
    const gone = had.length > 0 && !ticked
    const said = host.querySelector('.timed').textContent
    assert.equal(/also sent to/.test(said), ticked)
    assert.equal(said.includes(`not sent to ${had[0]?.shown}: that one is not connected`), gone)
    await press(button(host, 'Edit'))
    assert.equal(tick(host).checked, ticked)
    assert.equal(host.querySelector('.timed__gone')?.textContent,
      gone ? `Results are not sent to ${had[0].shown}: that one is not connected any more.` : undefined)
    await press(button(host, 'Save and start'))
    assert.deepEqual(asked('PUT /v1/timed-actions/a').at(-1).body.deliver_to, ticked ? ['whatsapp'] : [])
  })
}

for (const [places, target, ticked] of [[[PHONE], 'k1', true], [[PHONE], 'k0', false], [undefined, 'k0', undefined]]) {
  test(`a chat card opens with its own phone ticked, or says which it was (${places?.length}, ${target})`, async () => {
    api.places = places
    api.chats = { [CHAT]: talk('m1', 'Shall I?') }
    api.cards = [{ id: 'c1', kind: 'timed_action', state: 'waiting', version: '1', message_id: 'm1', card: {
      title: 'Late', rows: [], button: 'Start', edit: { title: 'Late', question: 'What?', deliver_to: [{ ...PHONE, target }] } } }]
    const host = await open(`/projects/p7?chat=${CHAT}`)
    await press(button(host.querySelector('.confirm-card'), 'Edit'))
    assert.equal(tick(host)?.checked, ticked)
    assert.equal(/not sent to WhatsApp, the phone ending 1234/.test(host.querySelector('.timed__gone')?.textContent), !ticked)
    await press(button(host, 'Save and start'))
    assert.deepEqual(asked('POST /v1/timed-actions')[0].body.deliver_to, places && (ticked ? ['whatsapp'] : []))
  })
}

test('each run says where its result went, and is sent again only by a press', async () => {
  api.items = [item('a')]
  const run = (id, deliveries) => ({ id, state: 'done', due_at: '', due_shown: `Day ${id}`, conversation_id: CHAT, deliveries })
  api.runs = [run('r2', [sent('d2', { state: 'failed', reason: 'The phone is gone.', again: true })]), run('r1', [sent('d1')]), run('r0', [])]
  const host = await open()
  await press(scheduler(host))
  await press(button(host, 'Results'))
  const lines = () => [...host.querySelectorAll('.timed__runs > li')]
  assert.match(lines()[0].textContent, /WhatsApp: could not be sent in full\. The phone is gone\.Send again/)
  assert.match(lines()[1].textContent, /WhatsApp: delivered$/)
  assert.ok(!lines()[2].querySelector('.deliveries'))
  await press(button(lines()[0], 'Send again'))
  assert.equal(asked('POST /v1/deliveries/d2/again').length, 1)
  assert.match(lines()[0].textContent, /WhatsApp: being sent$/)
})

for (const [last, words, more] of [['read', 'WhatsApp: read', {}], ['failed', 'WhatsApp: could not be sent in fullSend again', { again: true }]]) {
  test(`one that went is read again, slower, until the phone says more (${last})`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const beat = async (ms) => { await act(async () => t.mock.timers.tick(ms)); await settle() }
    const reads = () => asked('GET /v1/deliveries').length
    api.chats = { [CHAT]: talk('m1', 'An answer.') }
    api.sent = { [CHAT]: [sent('d1', { state: 'sent' })] }
    dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
    const host = await open()
    await beat(30_000)
    await beat(30_000)
    assert.equal(reads(), 2)
    api.sent = { [CHAT]: [sent('d1', { state: last, ...more })] }
    await beat(30_000)
    assert.equal(reads(), 3)
    assert.equal(host.querySelector('.chat-list .deliveries').textContent, words)
    await beat(3_600_000)
    assert.equal(reads(), 3)
  })
}

test('one the phone never reports on is not read for ever', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  api.chats = { [CHAT]: talk('m1', 'An answer.') }
  api.sent = { [CHAT]: [sent('d1', { state: 'delivered' })] }
  dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
  await open()
  for (let i = 0; i < 12; i++) { await act(async () => t.mock.timers.tick(3_600_000)); await settle() }
  assert.equal(asked('GET /v1/deliveries').length, 7)
})

for (const written of ['with the answer', 'just after it']) {
  test(`an answer asked for on the phone that lands on the open page says where it went (its row ${written})`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const beat = async (ms) => { await act(async () => t.mock.timers.tick(ms)); await settle() }
    const [question, answer] = talk('m1', 'It is 42 days.')
    api.chats = { [CHAT]: [question] }
    dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
    const host = await open()
    assert.ok(!host.querySelector('.deliveries'))
    api.chats = { [CHAT]: [question, answer] }
    if (written === 'with the answer') api.sent = { [CHAT]: [sent('d1', { state: 'read' })] }
    for (let i = 0; i < 20 && !/42 days/.test(host.textContent); i++) await beat(1_000)
    assert.match(host.textContent, /42 days/)
    if (written !== 'with the answer') {
      api.sent = { [CHAT]: [sent('d1', { state: 'read' })] }
      await beat(5_000)
    }
    assert.equal(host.querySelector('.chat-list .deliveries').textContent, 'WhatsApp: read')
  })
}

test('a press does not lose what a read under way was to say', async () => {
  api.chats = { [CHAT]: [...talk('m1', 'The first.'), ...talk('m2', 'The second.')] }
  api.sent = { [CHAT]: [sent('d2', { message_id: 'm2', state: 'failed', again: true })] }
  dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
  const host = await open()
  let free
  api.wait['GET /v1/deliveries'] = new Promise((resolve) => { free = resolve })
  await fill(host.querySelector('textarea[aria-label="Chat message"]'), 'And now?')
  await press(host.querySelector('button[aria-label="Send message"]'))
  await press(button(host, 'Send again'))
  api.sent = { [CHAT]: [sent('d1', { message_id: 'm1' }), sent('d2', { message_id: 'm2', state: 'read' })] }
  free()
  await settle()
  assert.deepEqual([...host.querySelectorAll('.chat-list .deliveries')].map((l) => l.textContent).slice(0, 2),
    ['WhatsApp: delivered', 'WhatsApp: read'])
})

const OTHER = 'ws-p7-1782639600000999999'
for (const read of ['while the other is read', 'after the other was read']) {
  test(`a press that returns in another chat, ${read}, takes nothing from it`, async () => {
    api.chats = { [CHAT]: talk('m2', 'The second.'), [OTHER]: talk('m1', 'The first.') }
    api.sent = { [CHAT]: [sent('d2', { message_id: 'm2', state: 'failed', again: true })], [OTHER]: [sent('d1', { state: 'read' })] }
    api.listed = [{ id: OTHER, conversation_id: OTHER, title: 'Chat B', preview: 'Chat B', message_count: 2, updated_at: '2027-01-01T00:00:00Z' }]
    dom.window.sessionStorage.setItem('shovel.session.p7', CHAT)
    const host = await open()
    let pressed, rows
    api.wait['POST /v1/deliveries/d2/again'] = new Promise((resolve) => { pressed = resolve })
    await press(button(host, 'Send again'))
    if (read.startsWith('while')) api.wait['GET /v1/deliveries'] = new Promise((resolve) => { rows = resolve })
    await press([...host.querySelectorAll('button')].find((b) => /Chat B/.test(b.textContent)))
    pressed()
    await settle()
    rows?.()
    await settle()
    assert.deepEqual([...host.querySelectorAll('.chat-list .deliveries')].map((l) => l.textContent), ['WhatsApp: read'])
  })
}
