// node --test src/pages/ArchivedProjects.visible.test.mjs
// The archived projects on the Admin page and their permanent delete, in a real
// DOM (jsdom + react-dom/client) against a fake server.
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
const { default: ArchivedProjects } = await server.ssrLoadModule('/src/pages/ArchivedProjects.tsx')

const row = (over = {}) => ({ id: 'p/1', name: 'North quay', documents: 3, protected: false, ...over })
const purged = (over = {}) => ({ documents_removed: 3, files_removed: 5, files_not_removed: [], ...over })
const settle = (work) => act(async () => { work?.(); await new Promise((done) => setTimeout(done, 20)) })

let posts = []
async function open(t, archived, purge = { status: 200, body: purged() }) {
  posts = []
  let stored = archived
  globalThis.fetch = async (url, init = {}) => {
    let answer = { status: 200, body: { archived: stored, count: stored.length } }
    if (init.method === 'POST') {
      posts.push(new URL(String(url), 'http://localhost').pathname)
      if (purge.status === 200) stored = []
      answer = purge
    }
    return new Response(JSON.stringify(answer.body), {
      status: answer.status, headers: { 'content-type': 'application/json' },
    })
  }
  const host = document.createElement('div')
  document.body.append(host)
  const root = createRoot(host)
  t.after(async () => { await act(async () => root.unmount()); host.remove() })
  await settle(() => root.render(React.createElement(ArchivedProjects)))
  const button = (label) => [...host.querySelectorAll('button')].find((b) => b.textContent === label)
  const type = (text) => settle(() => {
    const input = host.querySelector('input')
    Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, 'value').set.call(input, text)
    input.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
  })
  return { host, button, type, click: (label) => settle(() => button(label).click()) }
}

for (const [name, word] of [['North quay', 'North quay'], ['', 'p/1']]) {
  test(`deletes only after "${word}" is typed, then says what went`, async (t) => {
    const page = await open(t, [row({ name })])
    await page.click('Delete permanently')
    assert.equal(page.button('Delete forever').disabled, true)
    await page.type(word.slice(0, -1))
    assert.equal(page.button('Delete forever').disabled, true)
    await page.type(word)
    assert.deepEqual(posts, [])
    await page.click('Delete forever')
    assert.deepEqual(posts, ['/v1/admin/projects/p%2F1/purge'])
    assert.equal(page.host.querySelector('[role="status"]').textContent,
      `"${word}" is permanently deleted: 3 documents, 5 files.`)
    assert.match(page.host.textContent, /No archived projects/)
  })
}

test('cancel sends nothing and forgets what was typed', async (t) => {
  const page = await open(t, [row()])
  await page.click('Delete permanently')
  await page.type('North quay')
  await page.click('Cancel')
  assert.equal(page.host.querySelector('input'), null)
  await page.click('Delete permanently')
  assert.equal(page.host.querySelector('input').value, '')
  assert.deepEqual(posts, [])
})

test('a shared library has no delete button', async (t) => {
  const page = await open(t, [row({ protected: true })])
  assert.equal(page.button('Delete permanently'), undefined)
  assert.match(page.host.textContent, /cannot be deleted/)
})

for (const file of ['uploads/a.pdf', 'exports/b.xlsx']) {
  test(`names a file that stayed on the server: ${file}`, async (t) => {
    const page = await open(t, [row()], { status: 200,
      body: purged({ files_not_removed: [{ file, reason: 'Permission denied' }] }) })
    await page.click('Delete permanently')
    await page.type('North quay')
    await page.click('Delete forever')
    assert.ok(page.host.querySelector('[role="alert"]').textContent.includes(`${file}: Permission denied`))
  })
}

for (const detail of ['storage_unavailable', 'not_archived']) {
  test(`keeps the row and shows the refusal: ${detail}`, async (t) => {
    const page = await open(t, [row()], { status: 503, body: { detail } })
    await page.click('Delete permanently')
    await page.type('North quay')
    await page.click('Delete forever')
    assert.ok(page.host.querySelector('[role="alert"]').textContent.includes(detail))
    assert.ok(page.button('Delete permanently'))
    assert.equal(page.host.querySelector('[role="status"]'), null)
  })
}
