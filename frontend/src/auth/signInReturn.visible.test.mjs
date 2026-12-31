// node --test src/auth/signInReturn.visible.test.mjs
// A link opened while signed out is where the visitor lands once they are in,
// through the real routes: front page, sign-in, registration. Fake server.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, afterEach, beforeEach, test } from 'node:test'
import { fileURLToPath } from 'node:url'

import React from 'react'
import { createServer } from 'vite'

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const server = await createServer({
  root: frontendRoot, configFile: path.join(frontendRoot, 'vite.config.ts'), server: { middlewareMode: true },
  appType: 'custom', logLevel: 'error',
})
after(() => server.close())

const { JSDOM } = await import('jsdom')
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' })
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
const { default: App } = await server.ssrLoadModule('/src/App.tsx')

const user = { id: 'u1', email: 'a@example.com', role: 'user' }
let read
globalThis.fetch = async (url, init = {}) => {
  const p = new URL(String(url), 'http://localhost').pathname
  // The address is read off the reply, to tell a sign-in's 401 from another.
  const json = (body, status = 200) => Object.defineProperty(
    new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } }), 'url', { value: String(url) })
  if (p === '/v1/users/registration') return json({ open: true })
  if (p === '/v1/users/login') return json({ token: 't', token_type: 'bearer', user })
  if (p === '/v1/users/register') return json({ ...user, email_verified: true, verification_email_sent: false }, 201)
  if (p === '/v1/users/me') return init.headers.Authorization === 'Bearer t' ? json({ ...user, user_id: 'u1' }) : json({ detail: 'expired' }, 401)
  if (p === '/v1/features') return json({ on: [] })
  if (p === '/v1/agents') return json({ agents: [] })
  if (p === '/v1/projects') return json({ projects: [] })
  const chat = /^\/v1\/agents\/conversations\/([^/]+)\/messages$/.exec(p)
  if (chat) {
    read.push(chat[1])
    return json({ messages: [{ id: 'q', role: 'user', content: `Asked in ${chat[1]}.` }, { id: 'm', role: 'assistant', content: 'So.' }] })
  }
  const project = /^\/v1\/projects\/([^/]+)$/.exec(p)
  if (project) return json({ id: project[1], name: 'Invented', documents: [], held_document_count: 0, searchable_document_count: 0 })
  if (/\/conversations$/.test(p)) return json({ conversations: [] })
  if (/\/documents$/.test(p)) return json({ documents: [] })
  return json({ detail: 'none' }, 404)
}

const settle = async () => { for (let i = 0; i < 12; i++) await act(async () => { await new Promise((r) => setTimeout(r, 0)) }) }
let root
let host
beforeEach(() => {
  read = []
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
})
afterEach(async () => { await act(async () => root.unmount()); host.remove() })
async function open(at) {
  dom.window.history.replaceState({}, '', at)
  host = document.body.appendChild(document.createElement('div'))
  root = createRoot(host)
  await act(async () => root.render(React.createElement(App)))
  await settle()
}
const press = async (words) => {
  const el = [...host.querySelectorAll('button')].find((b) => b.textContent.trim() === words)
  assert.ok(el, `"${words}" is there`)
  await act(async () => el.click())
  await settle()
}
async function fillAndSend() {
  for (const [id, value] of [['email', 'a@example.com'], ['password', 'long-enough']]) {
    const el = host.querySelector(`#${id}`)
    await act(async () => {
      Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, 'value').set.call(el, value)
      el.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
    })
  }
  await act(async () => host.querySelector('form').dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true })))
  await settle()
}
const here = () => dom.window.location.pathname

for (const [project, chat] of [['p7', 'ws-p7-1782639600000123456'], ['p8', 'ws-p8-1782639600000999999']]) {
  for (const way of ['Sign in', 'Create an account', 'an expired session']) {
    test(`a link to a chat of ${project} opens it after "${way}"`, async () => {
      if (way === 'an expired session') dom.window.localStorage.setItem('tf_token', 'old')
      await open(`/projects/${project}?chat=${chat}`)
      assert.equal(here(), '/welcome')
      await press(way === 'Create an account' ? way : 'Sign in')
      assert.equal(here(), '/login')
      await fillAndSend()
      assert.equal(here(), `/projects/${project}`)
      assert.ok(host.querySelector('.chat-list').textContent.includes(`Asked in ${chat}.`))
      assert.equal(read.filter((c) => c === chat).length, 2, 'asked for once, and opened once')
    })
  }
}

for (const next of ['//evil.test/x', 'https://evil.test', '/\\evil.test', null]) {
  test(`signing in goes to the projects when the page asked for is ${next}`, async () => {
    await open(`/login${next ? `?next=${encodeURIComponent(next)}` : ''}`)
    await fillAndSend()
    assert.equal(dom.window.location.href, 'http://localhost/')
  })
}

for (const at of ['/projects/p7', '/admin']) {
  test(`${at} asked for signed out: the projects, as ever`, async () => {
    await open(at)
    assert.equal(here() + dom.window.location.search, '/welcome')
    await press('Sign in')
    await fillAndSend()
    assert.equal(dom.window.location.href, 'http://localhost/')
  })
}

for (const at of ['/', '/projects/p7', '/projects/p8']) {
  test(`signing out of ${at} asks for no page`, async () => {
    dom.window.localStorage.setItem('tf_token', 't')
    await open(at)
    const out = [...host.querySelectorAll('button')].find((b) => /sign out|log ?out/i.test(b.textContent + (b.getAttribute('aria-label') ?? '') + b.title))
    assert.ok(out, 'signing out is offered')
    await act(async () => out.click())
    await settle()
    assert.equal(here() + dom.window.location.search, '/welcome')
  })
}
