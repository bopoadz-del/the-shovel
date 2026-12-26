// node --test src/pages/AddUser.visible.test.mjs
// The admin's "Add user" form in a real DOM (jsdom + react-dom/client) against
// a fake server. Each case runs on two different people.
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
const { default: AddUser } = await server.ssrLoadModule('/src/pages/AddUser.tsx')

const PEOPLE = [
  { email: 'first@example.test', name: 'First Person', role: 'user' },
  { email: 'second@example.test', name: '', role: 'admin' },
]

let posts = []
let answer = null
globalThis.fetch = async (url, init = {}) => {
  posts.push({ path: new URL(String(url), 'http://localhost').pathname, method: init.method, body: JSON.parse(init.body) })
  const { status, body } = answer(posts.at(-1).body)
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

const added = (sent) => (body) => ({
  status: 201,
  body: { user: { id: `id-${body.email}`, ...body }, invitation_sent: sent },
})

function type(el, value) {
  const proto = el.tagName === 'SELECT' ? dom.window.HTMLSelectElement : dom.window.HTMLInputElement
  Object.getOwnPropertyDescriptor(proto.prototype, 'value').set.call(el, value)
  el.dispatchEvent(new dom.window.Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }))
}

async function addPerson(person) {
  posts = []
  let reloads = 0
  const host = document.createElement('div')
  document.body.append(host)
  const root = createRoot(host)
  await act(async () => root.render(React.createElement(AddUser, { onAdded: () => { reloads += 1 } })))
  await act(async () => {
    type(host.querySelector('#add-user-email'), ` ${person.email}`)
    type(host.querySelector('#add-user-name'), person.name)
    type(host.querySelector('#add-user-role'), person.role)
  })
  await act(async () => {
    host.querySelector('form').dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }))
    await new Promise((done) => setTimeout(done, 20))
  })
  const seen = {
    said: host.querySelector('[role="status"]')?.textContent ?? '',
    email: host.querySelector('#add-user-email').value,
    reloads,
  }
  await act(async () => root.unmount())
  host.remove()
  return seen
}

for (const person of PEOPLE) {
  test(`adds ${person.role} ${person.email}, clears the form and reloads the list`, async () => {
    answer = added(true)
    const seen = await addPerson(person)
    assert.deepEqual(posts, [{ path: '/v1/admin/users', method: 'POST',
      body: { email: person.email, display_name: person.name || null, role: person.role } }])
    assert.match(seen.said, new RegExp(`^${person.email} was added\\. An email`))
    assert.equal(seen.email, '')
    assert.equal(seen.reloads, 1)
  })

  test(`says so when the email to ${person.email} did not go out`, async () => {
    answer = added(false)
    const seen = await addPerson(person)
    assert.match(seen.said, new RegExp(`^${person.email} was added, but the email did not go out`))
    assert.equal(seen.reloads, 1)
  })
}

for (const [status, detail] of [[409, 'This email address already has an account.'], [403, 'Admin access required']]) {
  test(`shows the server's ${status} and keeps what was typed`, async () => {
    answer = () => ({ status, body: { detail } })
    const seen = await addPerson(PEOPLE[0])
    assert.equal(seen.said, detail)
    assert.equal(seen.email.trim(), PEOPLE[0].email)
    assert.equal(seen.reloads, 0)
  })
}
