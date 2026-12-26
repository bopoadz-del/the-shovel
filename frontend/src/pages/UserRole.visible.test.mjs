// node --test src/pages/UserRole.visible.test.mjs
// The role button in the Users list and the Admin link in the top bar, in a
// real DOM (jsdom + react-dom/client) against a fake server.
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
const { default: UserRole } = await server.ssrLoadModule('/src/pages/UserRole.tsx')
const { default: AppHeader } = await server.ssrLoadModule('/src/components/AppHeader.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')
const { setToken } = await server.ssrLoadModule('/src/lib/token.ts')

let posts = []
let answer = null
globalThis.fetch = async (url, init = {}) => {
  const path_ = new URL(String(url), 'http://localhost').pathname
  if (init.method === 'POST') posts.push({ path: path_, body: JSON.parse(init.body) })
  const { status, body } = answer(path_)
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

async function show(element) {
  const host = document.createElement('div')
  document.body.append(host)
  const root = createRoot(host)
  await act(async () => {
    root.render(element)
    await new Promise((done) => setTimeout(done, 20))
  })
  return { host, close: async () => { await act(async () => root.unmount()); host.remove() } }
}

async function press({ role, isSelf = false, agree = true }) {
  posts = []
  let reloads = 0
  let asked = ''
  dom.window.confirm = (question) => { asked = question; return agree }
  const { host, close } = await show(React.createElement(UserRole, {
    account: { id: `id/${role}`, email: `${role}@example.test`, role }, isSelf, onChanged: () => { reloads += 1 },
  }))
  const button = host.querySelector('button')
  const label = button?.textContent ?? null
  if (button) {
    await act(async () => {
      button.click()
      await new Promise((done) => setTimeout(done, 20))
    })
  }
  const seen = { label, asked, reloads, alert: host.querySelector('[role="alert"]')?.textContent ?? '' }
  await close()
  return seen
}

for (const [role, label, next] of [['user', 'Make admin', 'admin'], ['admin', 'Remove admin', 'user']]) {
  test(`"${label}" asks first, sends ${next} and reloads the list`, async () => {
    answer = () => ({ status: 200, body: { role: next, changed: true } })
    const seen = await press({ role })
    assert.equal(seen.label, label)
    assert.ok(seen.asked.includes(`${role}@example.test`))
    assert.deepEqual(posts, [{ path: `/v1/admin/users/id%2F${role}/role`, body: { role: next } }])
    assert.equal(seen.reloads, 1)
  })

  test(`"${label}" sends nothing when the question is answered no`, async () => {
    const seen = await press({ role, agree: false })
    assert.deepEqual([posts, seen.reloads], [[], 0])
  })

  test(`a ${role}'s own row has no button`, async () => {
    assert.equal((await press({ role, isSelf: true })).label, null)
  })
}

for (const detail of ['Admin access required', 'No such user']) {
  test(`shows the server's refusal: ${detail}`, async () => {
    answer = () => ({ status: 403, body: { detail } })
    const seen = await press({ role: 'user' })
    assert.deepEqual([seen.alert, seen.reloads], [detail, 0])
  })
}

for (const [role, link] of [['admin', '/admin'], ['user', null]]) {
  test(`the top bar ${link ? 'links' : 'does not link'} to the Admin page for role ${role}`, async () => {
    setToken('a-session')
    answer = () => ({ status: 200, body: { user_id: 'me', email: 'me@example.test', role } })
    const { host, close } = await show(React.createElement(MemoryRouter, null,
      React.createElement(ThemeProvider, null,
        React.createElement(AuthProvider, null, React.createElement(AppHeader)))))
    assert.equal(host.querySelector('.app-header__email')?.textContent, 'me@example.test')
    assert.equal(host.querySelector('a[href="/admin"]')?.getAttribute('href') ?? null, link)
    await close()
  })
}
