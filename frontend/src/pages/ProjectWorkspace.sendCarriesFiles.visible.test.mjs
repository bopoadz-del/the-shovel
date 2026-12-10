// node --test src/pages/ProjectWorkspace.sendCarriesFiles.visible.test.mjs
// A send carries the files attached for it, through the real workspace.
// Mounts the routed ProjectWorkspace page in jsdom with a stubbed server whose
// uploads and chat request answer only when the test releases them, so the
// order of events is the test's, not the machine's:
//  1. files still uploading when Send is clicked: the words are not posted
//     without them; the page says why, keeps the text; with one of two files
//     landed it still waits and names the other; the next Send after both
//     land carries every file's id and marker;
//  2. a file that finishes uploading while a send is still waiting for the
//     server is not wiped with that send: the next question carries it.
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
const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/projects/p9' })
globalThis.window = dom.window
globalThis.document = dom.window.document
globalThis.IS_REACT_ACT_ENVIRONMENT = true
if (globalThis.navigator === undefined) globalThis.navigator = dom.window.navigator
for (const k of ['HTMLElement', 'Element', 'Node', 'Text', 'Event', 'MouseEvent',
  'DocumentFragment', 'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame',
  'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
if (!dom.window.HTMLElement.prototype.scrollIntoView) dom.window.HTMLElement.prototype.scrollIntoView = () => {}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { MemoryRouter, Routes, Route } = await import('react-router-dom')

const { default: ProjectWorkspace } = await server.ssrLoadModule('/src/pages/ProjectWorkspace.tsx')
const { AuthProvider } = await server.ssrLoadModule('/src/auth/AuthContext.tsx')
const { ThemeProvider } = await server.ssrLoadModule('/src/theme/ThemeContext.tsx')

const PROJECT = 'p9'

function deferred() {
  let resolve
  const promise = new Promise((r) => { resolve = r })
  return { promise, resolve }
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } })
}

const stub = {
  chatPosts: [],
  uploadsHeld: [], // { name, release() } in arrival order
  chatHeld: null, // a deferred the next chat request waits on, when set
  nextDoc: 0,
}

globalThis.fetch = async (url, init = {}) => {
  const u = new URL(String(url), 'http://localhost')
  const method = (init.method ?? 'GET').toUpperCase()
  const p = u.pathname
  if (method === 'POST' && p === `/v1/projects/${PROJECT}/documents`) {
    const name = init.body.get('display_name')
    const gate = deferred()
    stub.uploadsHeld.push({ name, release: gate.resolve })
    await gate.promise
    stub.nextDoc += 1
    return json({ document: { id: `doc-${stub.nextDoc}`, original_name: name, status: 'ready' } })
  }
  if (method === 'POST' && p === '/v1/chat/stream') {
    stub.chatPosts.push(JSON.parse(init.body))
    if (stub.chatHeld) await stub.chatHeld.promise
    // The turn ends at once; what is under test is what the request carried.
    return json({ detail: 'invented end of turn' }, 422)
  }
  if (p === '/livez') return json({ status: 'alive' })
  if (p.startsWith('/v1/agents/conversations/')) return json({ messages: [] })
  if (p.match(/^\/v1\/projects\/[^/]+\/conversations\/[^/]+\/documents$/)) return json({ documents: [] })
  if (p === `/v1/projects/${PROJECT}/conversations`) return json({ conversations: [] })
  if (p === `/v1/projects/${PROJECT}`) {
    return json({ id: PROJECT, name: 'Invented yard', documents: [], held_document_count: 0, searchable_document_count: 0 })
  }
  if (p === '/v1/agents') return json({ agents: [] })
  if (p === '/v1/users/me') return json({ id: 'u1', email: 'tester@example.invalid', name: 'Tester' })
  return json({}, 404)
}

async function settle() {
  for (let i = 0; i < 10; i++) await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

async function until(what, check) {
  const end = Date.now() + 15_000
  while (!check()) {
    assert.ok(Date.now() < end, `timed out waiting for ${what}`)
    await settle()
  }
}

async function mountWorkspace() {
  dom.window.localStorage.clear()
  dom.window.sessionStorage.clear()
  stub.chatPosts = []
  stub.uploadsHeld = []
  stub.chatHeld = null
  stub.nextDoc = 0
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
  const box = () => container.querySelector('textarea[aria-label="Chat message"]')
  const ws = {
    text: () => container.textContent.replace(/\s+/g, ' ').trim(),
    box,
    async attach(...names) {
      const input = container.querySelector('.chat-composer input[type="file"][multiple]')
      assert.ok(input, 'the composer has a file input')
      const files = names.map((n) => new File(['%PDF-1.4 invented'], n, { type: 'application/pdf' }))
      Object.defineProperty(input, 'files', { configurable: true, value: files })
      await act(async () => { input.dispatchEvent(new dom.window.Event('change', { bubbles: true })) })
      await settle()
    },
    async type(words) {
      const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
      await act(async () => {
        setValue.call(box(), box().value ? `${box().value}${words}` : words)
        box().dispatchEvent(new dom.window.Event('input', { bubbles: true }))
      })
    },
    async send() {
      await act(async () => {
        container.querySelector('button[aria-label="Send message"]')
          .dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }))
      })
      await settle()
    },
    async releaseUploads(count = stub.uploadsHeld.length) {
      for (const u of stub.uploadsHeld.splice(0, count)) await act(async () => { u.release() })
      await settle()
    },
    unmount() { act(() => root.unmount()); container.remove() },
  }
  await until('the composer', () => Boolean(box()))
  return ws
}

const QUESTION = 'Which activities does the attached scope add?'

test('files still uploading when Send is clicked: nothing posts without them, the page says why, the next Send carries them', async () => {
  const ws = await mountWorkspace()
  await ws.attach('scope-a.pdf', 'scope-b.pdf')
  await until('both uploads to reach the server', () => stub.uploadsHeld.length === 2)
  await ws.type(QUESTION)

  await ws.send()
  assert.equal(stub.chatPosts.length, 0,
    `a send while files upload posts the words without the files: ${JSON.stringify(stub.chatPosts)}`)
  assert.match(ws.text(), /scope-a\.pdf, scope-b\.pdf are still uploading/,
    'the page says why the message was not sent')
  assert.equal(ws.box().value, QUESTION, 'the typed question is kept')

  // One of the two lands: the other is still on its way, so still no send.
  await ws.releaseUploads(1)
  await until('the first marker in the box', () => /scope-a\.pdf\]/.test(ws.box().value))
  await ws.send()
  assert.equal(stub.chatPosts.length, 0, 'one file of two landed; the send still waits')
  assert.match(ws.text(), /scope-b\.pdf is still uploading/, 'the page names the file still uploading')

  await ws.releaseUploads()
  await until('both markers in the box', () => /scope-b\.pdf\]/.test(ws.box().value))
  await ws.send()
  await until('the chat request', () => stub.chatPosts.length === 1)
  const sent = stub.chatPosts[0]
  assert.deepEqual([...(sent.document_ids ?? [])].sort(), ['doc-1', 'doc-2'], 'both files go with the question')
  assert.match(sent.message, /\[attached: scope-a\.pdf\]/)
  assert.match(sent.message, /\[attached: scope-b\.pdf\]/)
  assert.match(sent.message, /Which activities does the attached scope add\?/)
  ws.unmount()
})

test('a file that finishes uploading while a send waits for the server goes with the next question', async () => {
  const ws = await mountWorkspace()
  stub.chatHeld = deferred()
  await ws.type('First question, no file.')
  await ws.send()
  await until('the first chat request', () => stub.chatPosts.length === 1)

  // The file lands while the first request is still waiting.
  await ws.attach('late-scope.pdf')
  await until('the upload to reach the server', () => stub.uploadsHeld.length === 1)
  await ws.releaseUploads()
  await until('the marker in the box', () => /late-scope\.pdf/.test(ws.box().value))

  await act(async () => { stub.chatHeld.resolve() })
  stub.chatHeld = null
  await until('the first turn to end', () => !ws.box().disabled)

  await ws.type('Second question.')
  await ws.send()
  await until('the second chat request', () => stub.chatPosts.length === 2)
  assert.equal(stub.chatPosts[0].document_ids, undefined, 'the first question carried no file')
  assert.deepEqual(stub.chatPosts[1].document_ids, ['doc-1'],
    'the file that landed during the first send goes with the second question')
  ws.unmount()
})

test('files chosen together are each shown as going with the next message, until that message is sent', async () => {
  const ws = await mountWorkspace()
  const shown = () => Array.from(dom.window.document.querySelectorAll('[data-testid="composer-attached-file"]'))
    .map((el) => el.textContent.replace(/\s+/g, ' ').trim())
  await ws.attach('scope-a.pdf', 'scope-b.pdf')
  await until('both uploads at the server', () => stub.uploadsHeld.length === 2)
  // They land in an order the user did not choose; each one is listed.
  await ws.releaseUploads(1)
  await until('the first file listed', () => shown().length === 1)
  await ws.releaseUploads(1)
  await until('both files listed', () => shown().length === 2)
  assert.deepEqual(shown().map((s) => /scope-[ab]\.pdf/.exec(s)?.[0]).sort(), ['scope-a.pdf', 'scope-b.pdf'])
  // The one-line upload status clears itself; the list of what goes with the
  // next message does not.
  await new Promise((r) => setTimeout(r, 6_200))
  await settle()
  assert.equal(shown().length, 2, 'the list outlives the transient upload line')
  await ws.type(QUESTION)
  await ws.send()
  await until('the send', () => stub.chatPosts.length === 1)
  assert.equal(stub.chatPosts[0].document_ids.length, 2)
  assert.deepEqual(shown(), [], 'sent files are no longer listed for the next message')
  ws.unmount()
})

test('the list is per message: a refused send keeps it, a sent message clears it, the next file starts a new one', async () => {
  const ws = await mountWorkspace()
  const shown = () => Array.from(dom.window.document.querySelectorAll('[data-testid="composer-attached-file"]'))
    .map((el) => /[\w-]+\.pdf/.exec(el.textContent)?.[0])
  await ws.attach('first-scope.pdf')
  await ws.releaseUploads()
  await until('one file listed', () => shown().length === 1)
  // Send pressed with the box emptied: nothing goes, the file stays listed.
  const setValue = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set
  await act(async () => {
    setValue.call(ws.box(), '')
    ws.box().dispatchEvent(new dom.window.Event('input', { bubbles: true }))
  })
  await ws.send()
  assert.equal(stub.chatPosts.length, 0)
  assert.deepEqual(shown(), ['first-scope.pdf'])
  await ws.type(QUESTION)
  await ws.send()
  await until('the send', () => stub.chatPosts.length === 1)
  assert.deepEqual(shown(), [])
  await ws.attach('second-scope.pdf')
  await ws.releaseUploads()
  await until('the new file listed', () => shown().length === 1)
  assert.deepEqual(shown(), ['second-scope.pdf'], 'a file already sent is not listed again')
  ws.unmount()
})
