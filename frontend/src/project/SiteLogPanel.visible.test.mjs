// node --test src/project/SiteLogPanel.visible.test.mjs
// The site log on the project's page, against a fake server: the switch and
// the link for who may change it, the phones that write, and the entries for
// everyone. Off: nothing of it is shown or asked for.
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

const URL_1 = 'https://wa.me/15550100?text=Site%20log%20SITE-ABCD-EFGH'
const URL_2 = 'https://wa.me/15550100?text=Site%20log%20SITE-JKLM-NPQR'
const QR = '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"></svg>'
const sender = (id, more = {}) => ({ id, name: `Person ${id}`, phone_ending: '4321', phone: '971507654321', state: 'active', ...more })
const entry = (id, words, name = 'Ali Hassan') =>
  ({ id, sent_at: '2030-03-03T05:14:00Z', words, from: { name, phone_ending: '4321' } })
const shut = (more = {}) => ({ open: false, may_change: true, url: null, qr: null, senders: [], ...more })
const opened = (more = {}) => shut({ open: true, url: URL_1, qr: QR, ...more })

let api
beforeEach(() => {
  api = { on: ['whatsapp', 'site_log'], log: shut(), entries: { count: 0, entries: [] }, asked: [] }
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  dom.window.localStorage.setItem('tf_token', 't')
  document.body.replaceChildren()
})
const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const what = `${(init.method ?? 'GET').toUpperCase()} ${u.pathname}`
  const body = typeof init.body === 'string' ? JSON.parse(init.body) : null
  api.asked.push({ what, body })
  switch (what) {
    case 'GET /livez': return json({ status: 'alive' })
    case 'GET /v1/features': return json({ on: api.on })
    case 'GET /v1/projects/p7/site-log': return api.log ? json(api.log) : json({ detail: 'Not found' }, 404)
    case 'PUT /v1/projects/p7/site-log': api.log = body.open ? opened() : shut(); return json(api.log)
    case 'POST /v1/projects/p7/site-log/link': api.log = { ...api.log, url: URL_2 }; return json(api.log)
    case 'GET /v1/projects/p7/site-log/entries': return api.log ? json(api.entries) : json({ detail: 'Not found' }, 404)
    case 'GET /v1/projects/p7/whatsapp': return json({ allowed: false, may_change: true })
    case 'GET /v1/projects/p7/conversations': return json({ conversations: [] })
    case 'GET /v1/projects/p7':
      return json({ id: 'p7', name: 'Invented quay', documents: [], held_document_count: 0, searchable_document_count: 0 })
    case 'GET /v1/agents': return json({ agents: [] })
    default:
  }
  const one = /^\/v1\/projects\/p7\/site-log\/senders\/([^/]+)$/.exec(u.pathname)
  if (one && what.startsWith('PUT ')) {
    api.log = { ...api.log, senders: api.log.senders.map((s) => (s.id === one[1] ? { ...s, state: body.blocked ? 'blocked' : 'left' } : s)) }
    return json(api.log)
  }
  if (/\/conversations\/[^/]+\/documents$/.test(u.pathname)) return json({ documents: [] })
  return json({}, 404)
}

const realTimeout = globalThis.setTimeout
const settle = async (ms = 0) => {
  for (let i = 0; i < 12; i++) await act(async () => { await new Promise((r) => realTimeout(r, i ? 0 : ms)) })
}
let root
afterEach(() => act(() => root.unmount()))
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
  const calendar = [...host.querySelectorAll('button')].find((b) => b.textContent === 'Calendar')
  await press(calendar)
  return host
}
const press = async (el) => { assert.ok(el, 'the control is there'); await act(async () => el.click()); await settle() }
const part = (host) => host.querySelector('[aria-label="Site log"]')
const button = (host, words) => [...part(host).querySelectorAll('button')].find((b) => b.textContent.startsWith(words))
const asked = (what) => api.asked.filter((a) => a.what === what)

for (const on of [[], ['whatsapp'], ['scheduler', 'whatsapp']]) {
  test(`off (${JSON.stringify(on)}): nothing of the site log is shown or asked for`, async () => {
    api.on = on
    const host = await open()
    assert.ok(!part(host))
    assert.deepEqual(api.asked.filter((a) => a.what.includes('site-log')), [])
  })
}

for (const [log, words] of [[null, 'the server does not know it'], [undefined, 'the caller cannot open the project']]) {
  test(`nothing is shown when ${words}`, async () => {
    api.log = null
    const host = await open()
    assert.ok(!part(host), String(log))
  })
}

for (const [first, then] of [[shut(), true], [opened(), false]]) {
  test(`who may change it opens and closes it (${first.open}), and the link is there only while it is open`, async () => {
    api.log = first
    const host = await open()
    const tick = part(host).querySelector('input[role=switch]')
    assert.equal(tick.checked, first.open)
    assert.equal(Boolean(part(host).querySelector(`a[href="${URL_1}"]`)), first.open)
    await press(tick)
    assert.deepEqual(asked('PUT /v1/projects/p7/site-log').map((a) => a.body), [{ open: then }])
    assert.equal(Boolean(part(host).querySelector(`a[href="${URL_1}"]`)), then)
    assert.equal(Boolean(part(host).querySelector('img')), then)
    assert.equal(Boolean(button(host, 'New link')), then)
  })
}

for (const [url, presses] of [[URL_1, 0], [URL_2, 1]]) {
  test(`a new link replaces the one shown (${presses} press)`, async () => {
    api.log = opened()
    const host = await open()
    for (let i = 0; i < presses; i++) await press(button(host, 'New link'))
    assert.equal(asked('POST /v1/projects/p7/site-log/link').length, presses)
    assert.ok(part(host).querySelector(`a[href="${url}"]`))
    assert.match(part(host).textContent, /need\s+no account/)
  })
}

for (const [state, words, sent] of [['active', 'Block', { blocked: true }], ['blocked', 'Unblock', { blocked: false }]]) {
  test(`a phone that is ${state} can be ${words.toLowerCase()}ed, with its number shown`, async () => {
    api.log = opened({ senders: [sender('s1', { state }), sender('s2')] })
    const host = await open()
    assert.match(part(host).textContent, /Person s1 \(…4321\), 971507654321/)
    await press([...part(host).querySelectorAll('li')].find((li) => li.textContent.includes('Person s1')).querySelector('button'))
    assert.deepEqual(asked('PUT /v1/projects/p7/site-log/senders/s1').map((a) => a.body), [sent])
    assert.equal(part(host).querySelector('li button').textContent, words === 'Block' ? 'Unblock' : 'Block')
  })
}

for (const [count, shown] of [[2, /Site log: 2 entries\. Reports from site, not verified\./], [70, /Site log: 70 entries, the last 2 shown\./]]) {
  test(`who cannot change it sees the entries and no switch, link or phones (${count})`, async () => {
    api.log = { open: true, may_change: false }
    api.entries = { count, entries: [entry('e1', 'Pour of slab L3 done.'), entry('e2', 'Crane 2 down.', '')] }
    const host = await open()
    assert.ok(!part(host).querySelector('input') && !part(host).querySelector('a') && !part(host).querySelector('button'))
    assert.match(part(host).textContent, shown)
    assert.match(part(host).textContent, /Ali Hassan \(…4321\): Pour of slab L3 done\./)
    assert.match(part(host).textContent, /No name given \(…4321\): Crane 2 down\./)
    assert.match(part(host).textContent, /Only\s+its owner or an admin can change this/)
  })
}
