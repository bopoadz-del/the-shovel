// node --test src/pages/ProjectCard.archive.visible.test.mjs
// DELETE /v1/projects/{id} archives: the card asks to archive, says the files
// are kept, and never says the project is deleted for good. Mounted in a real
// DOM (jsdom); each case runs on two projects.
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
const { default: ProjectCard } = await server.ssrLoadModule('/src/pages/ProjectCard.tsx')
const { MemoryRouter } = await import('react-router-dom')

for (const [id, name, agrees] of [['p-tower', 'North tower', true], ['p-road', 'Ring road', false]]) {
  test(`the card archives and says the files are kept (${name}, agrees=${agrees})`, async () => {
    const asked = []
    const calls = []
    const archived = []
    dom.window.confirm = (text) => { asked.push(text); return agrees }
    globalThis.fetch = async (url, init) => {
      calls.push([init?.method, String(url)])
      return new Response(JSON.stringify({ status: 'archived', project_id: id }), {
        status: 200, headers: { 'content-type': 'application/json' },
      })
    }
    const host = dom.window.document.createElement('div')
    dom.window.document.body.append(host)
    const root = createRoot(host)
    const project = { id, name, status: 'active', created_at: '2026-01-01T00:00:00Z' }
    await act(async () => root.render(React.createElement(MemoryRouter, null,
      React.createElement(ProjectCard, { project, onDelete: (gone) => archived.push(gone) }))))
    const button = host.querySelector('button')
    assert.equal(button.textContent.trim(), 'Archive')
    assert.equal(button.getAttribute('aria-label'), `Archive project ${name}`)
    await act(async () => { button.click() })
    assert.equal(asked.length, 1)
    assert.ok(asked[0].includes(name))
    assert.match(asked[0], /files and records are kept/)
    assert.doesNotMatch(asked[0], /delete|cannot be undone/i)
    assert.deepEqual(archived, agrees ? [id] : [])
    assert.equal(calls.length, agrees ? 1 : 0)
    if (agrees) {
      assert.equal(calls[0][0], 'DELETE')
      assert.ok(calls[0][1].endsWith(`/v1/projects/${id}`))
    }
    await act(async () => root.unmount())
  })
}
