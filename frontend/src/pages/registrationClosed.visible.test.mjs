// node --test src/pages/registrationClosed.visible.test.mjs
// The front page and the sign-in page offer "create an account" only while the
// server takes registrations. Real DOM (jsdom + react-dom/client), fake server.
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
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' })
globalThis.window = dom.window
globalThis.document = dom.window.document
globalThis.IS_REACT_ACT_ENVIRONMENT = true
if (globalThis.navigator === undefined) globalThis.navigator = dom.window.navigator
for (const k of ['HTMLElement', 'Element', 'Node', 'Text', 'Event', 'MouseEvent',
  'DocumentFragment', 'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame',
  'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter } = await import('react-router-dom')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { default: Landing } = await server.ssrLoadModule('/src/pages/Landing.tsx')
const { default: Login } = await server.ssrLoadModule('/src/pages/Login.tsx')

let registration = null
globalThis.fetch = async (url) => {
  const p = new URL(String(url), 'http://localhost').pathname
  const { status, body } = p === '/v1/users/registration' ? registration : { status: 404, body: { detail: 'none' } }
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

async function look(Page, address) {
  dom.reconfigure({ url: `http://localhost${address}` })
  const host = document.createElement('div')
  document.body.append(host)
  const root = createRoot(host)
  await act(async () => {
    root.render(React.createElement(MemoryRouter, { initialEntries: [address] },
      React.createElement(AuthProvider, null, React.createElement(Page))))
    await new Promise((done) => setTimeout(done, 30))
  })
  const seen = {
    buttons: [...host.querySelectorAll('button')].map((b) => b.textContent.trim()),
    title: host.querySelector('h1').textContent,
    text: host.textContent,
  }
  await act(async () => root.unmount())
  host.remove()
  return seen
}

const OPEN = { status: 200, body: { open: true } }
const CLOSED = [
  ['closed', { status: 200, body: { open: false } }],
  ['cannot be asked', { status: 503, body: { detail: 'unavailable' } }],
]

test('while registration is open both pages offer an account', async () => {
  registration = OPEN
  assert.ok((await look(Landing, '/welcome')).buttons.includes('Create an account'))
  assert.ok((await look(Login, '/login')).buttons.includes('Create one'))
  assert.equal((await look(Login, '/login?mode=register')).title, 'Create account')
})

for (const [name, reply] of CLOSED) {
  test(`when registration is ${name} no page offers an account, and signing in stays`, async () => {
    registration = reply
    const front = await look(Landing, '/welcome')
    assert.deepEqual(front.buttons, ['Sign in'])
    for (const address of ['/login', '/login?mode=register']) {
      const page = await look(Login, address)
      assert.equal(page.title, 'Sign in')
      assert.ok(!page.buttons.some((b) => /create/i.test(b)), page.buttons.join(', '))
      assert.match(page.text, /An administrator creates accounts/)
    }
  })
}

for (const [name, reply] of [['open', OPEN], ...CLOSED]) {
  test(`a password link opens its own form when registration is ${name}`, async () => {
    registration = reply
    assert.equal((await look(Login, '/login?reset=a.b')).title, 'Choose a new password')
  })
}
