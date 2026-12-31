// node --test src/account/WhatsApp.visible.test.mjs
// WhatsApp on the page, through the real workspace against a fake server: the
// phone's panel. Off: nothing of it is shown or asked for.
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
const link = (more = {}) => ({ state: null, phone_ending: null, code_expires_at: null, ...more })

let api
beforeEach(() => {
  api = { on: ['scheduler', 'whatsapp'], link: link(), items: [], wait: {}, chats: {}, asked: [], refuse: null }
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
    case 'POST /v1/whatsapp/link':
      api.link = { ...api.link, state: 'pending', phone_ending: null }
      return json({ code: 'ABCDE-FGH23', minutes: api.minutes ?? 10, url: 'https://wa.me/15550100?text=Connect%20ABCDE-FGH23' })
    case 'POST /v1/whatsapp/link/confirm': api.link = { ...api.link, state: 'active' }; return json(api.link)
    case 'DELETE /v1/whatsapp/link': api.link = link(); return json({ status: 'ok' })
    case 'GET /v1/timed-actions': return json({ items: api.items })
    case 'POST /v1/timed-actions/preview': return json({ next: [], shown: [] })
    case 'GET /v1/confirmations': return json({ confirmations: [] })
    case 'GET /v1/projects/p7/conversations': return json({ conversations: [] })
    case 'GET /v1/projects/p7':
      return json({ id: 'p7', name: 'Invented quay', documents: [], held_document_count: 0, searchable_document_count: 0 })
    case 'GET /v1/agents': return json({ agents: [] })
    case 'POST /v1/chat/stream': {
      const end = { type: 'end', content: 'An invented answer.', message_id: 'm1' }
      return new Response(`data: ${JSON.stringify(end)}\n\n`, { status: 200, headers: { 'content-type': 'text/event-stream' } })
    }
    default:
  }
  if (/\/runs$/.test(p)) return json({ runs: [] })
  if (p.startsWith('/v1/timed-actions')) return json({})
  if (/\/conversations\/[^/]+\/documents$/.test(p)) return json({ documents: [] })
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
const newChat = (host) => [...host.querySelectorAll('button')].find((b) => /new chat/i.test(b.textContent + (b.getAttribute('aria-label') ?? '')))
const asked = (what) => api.asked.filter((a) => a.what === what)
const panel = (host) => host.querySelector('[role=dialog] .whatsapp')
const talk = (id, words) => [{ id: `${id}q`, role: 'user', content: 'Asked.' }, { id, role: 'assistant', content: words }]

for (const on of [[], ['scheduler']]) {
  test(`off (${JSON.stringify(on)}): no button, and nothing of it asked for`, async () => {
    api.on = on
    api.chats = { [CHAT]: talk('m1', 'An answer.') }
    const host = await open(`/projects/p7?chat=${CHAT}`)
    assert.ok(!button(host, 'WhatsApp'))
    assert.ok(!host.querySelector('.whatsapp'))
    assert.ok(!api.asked.some((a) => /whatsapp/.test(a.what)))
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

for (const yes of [false, true]) {
  test(`a connected phone is taken off only after a yes (${yes})`, async () => {
    api.link = link({ state: 'active', phone_ending: '5678' })
    const host = await open()
    await press(button(host, 'WhatsApp'))
    dom.window.confirm = () => yes
    await press(button(panel(host), 'Disconnect'))
    assert.equal(asked('DELETE /v1/whatsapp/link').length, Number(yes))
    assert.equal(Boolean(button(panel(host), 'Connect')), yes)
  })
}

for (const [held, words] of [
  [link({ state: 'suspended', phone_ending: '5678' }), /ending 5678 is no longer connected, because its number or your password changed/],
  [link({ state: 'active' }), /Your phone is connected\./], [link({ state: 'pending' }), /A code was made earlier/],
]) {
  test(`the panel says how it stands (${held.state})`, async () => {
    api.link = held
    const host = await open()
    await press(button(host, 'WhatsApp'))
    assert.match(panel(host).textContent, words)
  })
}
