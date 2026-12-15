// node --test src/pages/ProjectWorkspace.driverHeader.visible.test.mjs
// Owner decisions 5 and 7 Dec: every signed-in UI user answers on the
// model-led path with the working sheet. The backend runs DRIVER_MODE=request,
// so the UI chat request must carry X-Fork-Driver: sheet. This proves the page puts the
// header on the /v1/chat/stream request — and only there, not on the
// page's other API calls.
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
dom.window.HTMLElement.prototype.scrollIntoView ??= () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')

const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')

// Invented fixture: one project, no stored sessions.
const PROJECT = 'p7'
const stub = { sent: [] }

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } })
}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  const headers = new Headers(init.headers ?? {})
  stub.sent.push({ method, path: p, driver: headers.get('X-Fork-Driver') })
  if (method === 'POST' && p === '/v1/chat/stream') {
    const end = { type: 'end', content: 'An invented answer.' }
    return new Response(`data: ${JSON.stringify(end)}\n\n`, {
      status: 200, headers: { 'content-type': 'text/event-stream' },
    })
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (p.match(/^\/v1\/projects\/[^/]+\/conversations\/[^/]+\/documents$/)) return json({ documents: [] })
  if (p === `/v1/projects/${PROJECT}/conversations`) return json({ conversations: [] })
  if (p === `/v1/projects/${PROJECT}`) {
    return json({ id: PROJECT, name: 'Invented quay', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p.startsWith('/v1/agents/conversations/')) return json({ messages: [] })
  if (p === '/v1/agents') return json({ agents: [] })
  return json({}, 404)
}

async function settle() {
  for (let i = 0; i < 10; i++) await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

async function openWorkspace() {
  dom.window.localStorage.clear()
  stub.sent = []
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
  return {
    container,
    unmount() { act(() => root.unmount()); container.remove() },
  }
}

async function ask(ws, text) {
  const box = ws.container.querySelector('textarea[aria-label="Chat message"]')
  assert.ok(box, 'the composer rendered')
  const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
  await act(async () => {
    setValue.call(box, text)
    box.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
  })
  const send = ws.container.querySelector('button[aria-label="Send message"]')
  await act(async () => { send.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })) })
  await settle()
}

const chatRequests = () => stub.sent.filter((r) => r.method === 'POST' && r.path === '/v1/chat/stream')

test('every chat request asks for the working sheet', async () => {
  const ws = await openWorkspace()
  await ask(ws, 'What is the invented pour sequence?')
  await ask(ws, 'List the invented crane lifts.')
  const chats = chatRequests()
  assert.equal(chats.length, 2, 'both questions reached /v1/chat/stream')
  for (const r of chats) {
    assert.equal(r.driver, 'sheet', `chat request missing X-Fork-Driver: sheet (${r.path})`)
  }
  ws.unmount()
})

test('non-chat API calls do not carry the driver header', async () => {
  const ws = await openWorkspace()
  await ask(ws, 'A third invented question.')
  const others = stub.sent.filter((r) => r.path !== '/v1/chat/stream' && r.path !== '/livez')
  assert.ok(others.length > 0, 'the page made other API calls')
  for (const r of others) {
    assert.equal(r.driver, null, `unexpected X-Fork-Driver on ${r.method} ${r.path}`)
  }
  ws.unmount()
})
