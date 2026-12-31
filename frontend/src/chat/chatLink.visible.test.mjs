// node --test src/chat/chatLink.visible.test.mjs
// A link to one chat (?chat=), through the real workspace against a fake server.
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
const OLD = 'ws-p7-1782639600000999999'

let api
beforeEach(() => {
  api = { wait: {}, chats: {}, asked: [], refuse: null }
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
    case 'GET /v1/features': return json({ on: [] })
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
const button = (host, words) => [...host.querySelectorAll('button')].find((b) => b.textContent === words)
const asked = (what) => api.asked.filter((a) => a.what === what)
const talk = (id, words) => [{ id: `${id}q`, role: 'user', content: 'Asked.' }, { id, role: 'assistant', content: words }]

for (const [chat, words] of [[CHAT, 'Asked by phone.'], [OLD, 'Another one.']]) {
  test(`a link opens its chat through the server's own check, and a reload stays on it (${words})`, async () => {
    api.chats = { [chat]: talk('m1', words) }
    const host = await open(`/projects/p7?chat=${chat}`)
    assert.ok(host.querySelector('.chat-list').textContent.includes(words))
    assert.ok(!host.querySelector('.workspace-main__notice'))
    assert.equal(dom.window.sessionStorage.getItem('shovel.session.p7'), chat)
  })
}

// The tab's remembered chat is gone, and that is known before or after the link's.
for (const [linked, old, slow] of [[CHAT, OLD, CHAT], [OLD, CHAT, OLD], [CHAT, OLD, OLD]]) {
  test(`a link opens its chat although the remembered one is gone (${linked}, known ${slow === linked ? 'first' : 'last'})`, async () => {
    api.chats = { [linked]: talk('m1', 'Asked by phone.') }
    dom.window.sessionStorage.setItem('shovel.session.p7', old)
    let go
    api.wait[`GET /v1/agents/conversations/${slow}/messages`] = new Promise((r) => { go = r })
    const host = await open(`/projects/p7?chat=${linked}`)
    go()
    await settle()
    assert.match(host.querySelector('.chat-list').textContent, /Asked by phone\./)
    assert.equal(dom.window.sessionStorage.getItem('shovel.session.p7'), linked)
  })
}

for (const move of ['a new chat', 'a question']) {
  test(`a link that answers late does not take the user from ${move}`, async () => {
    api.chats = { [CHAT]: talk('m1', 'Asked by phone.') }
    let go
    api.wait[`GET /v1/agents/conversations/${CHAT}/messages`] = new Promise((r) => { go = r })
    const host = await open(`/projects/p7?chat=${CHAT}`)
    if (move === 'a new chat') await press(newChat(host))
    else {
      await fill(host.querySelector('textarea[aria-label="Chat message"]'), 'And now?')
      await press(host.querySelector('button[aria-label="Send message"]'))
    }
    const mine = dom.window.sessionStorage.getItem('shovel.session.p7')
    go()
    await settle()
    assert.equal(dom.window.sessionStorage.getItem('shovel.session.p7'), mine)
    assert.notEqual(mine, CHAT)
    assert.doesNotMatch(host.textContent, /Asked by phone/)
  })
}

for (const [chat, why] of [[CHAT, 'not theirs'], ['ws-p8-1782639600000123456', 'of another project'], ['../x', 'no chat id'], ['', 'empty']]) {
  test(`a link that cannot be opened leaves the page as it was and says so (${why})`, async () => {
    api.chats = { [OLD]: talk('m1', 'The chat before.') }
    dom.window.sessionStorage.setItem('shovel.session.p7', OLD)
    const host = await open(`/projects/p7?chat=${encodeURIComponent(chat)}`)
    assert.match(host.querySelector('.workspace-main__notice').textContent, /could not be opened/)
    assert.match(host.querySelector('.chat-list').textContent, /The chat before\./)
    assert.equal(dom.window.sessionStorage.getItem('shovel.session.p7'), OLD)
    assert.equal(asked(`GET /v1/agents/conversations/${chat}/messages`).length, why === 'not theirs' ? 1 : 0)
    await press(button(host.querySelector('.workspace-main__notice'), 'Close'))
    assert.ok(!host.querySelector('.workspace-main__notice'))
  })
}

for (const status of [500, 502]) {
  test(`a link the server could not answer for (${status}) says to try it again`, async () => {
    api.refuse = { what: `GET /v1/agents/conversations/${CHAT}/messages`, status, words: 'broken' }
    const host = await open(`/projects/p7?chat=${CHAT}`)
    assert.match(host.querySelector('.workspace-main__notice').textContent, /just now\. Open the link again/)
  })
}
