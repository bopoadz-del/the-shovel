// node --test src/project/CalendarPanel.visible.test.mjs
// The calendar panel mounted in a real DOM against a fake server, on two
// projects with different calendars.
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
for (const k of ['HTMLElement', 'Element', 'Node', 'Event', 'MouseEvent',
  'localStorage', 'sessionStorage']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k]
}
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const { default: CalendarPanel } = await server.ssrLoadModule('/src/project/CalendarPanel.tsx')

const PROFILES = {
  'proj-set': {
    working_week: { work_weekdays: [0, 1, 2, 3, 6], holidays: ['2027-03-09'] },
    week_starts_on: 6,
  },
  'proj-unset': null,
}
let puts = []
let refusal = null
globalThis.fetch = async (url, init) => {
  const [, id] = /\/v1\/projects\/([^/]+)/.exec(String(url))
  let status = 200
  let body = { profile: PROFILES[id] }
  if (init.method === 'PUT') {
    puts.push({ url: String(url), body: JSON.parse(init.body) })
    if (refusal) { status = 403; body = { detail: refusal } }
  }
  return { ok: status === 200, status, url: String(url), json: async () => body }
}

async function mount(projectId) {
  const host = document.body.appendChild(document.createElement('div'))
  const root = createRoot(host)
  await act(async () => root.render(React.createElement(CalendarPanel, { projectId })))
  await settle()
  return { host, root }
}
// A request resolves over several ticks; let it land before asserting.
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 0)) })
const click = async (el) => { await act(async () => el.click()); await settle() }
const ticked = (host) => [...host.querySelectorAll('input[type=checkbox]')]
  .filter((box) => box.checked).map((box) => box.parentElement.textContent)
const saveButton = (host) => [...host.querySelectorAll('button')]
  .find((b) => b.textContent === 'Save')

test('a saved calendar is shown in its own day order; an unset one ticks nothing', async () => {
  const set = await mount('proj-set')
  assert.deepEqual(ticked(set.host), ['Sun', 'Mon', 'Tue', 'Wed', 'Thu'])
  assert.equal(set.host.querySelector('select').value, '6')
  assert.equal(set.host.querySelector('th').textContent, 'Sun')
  assert.match(set.host.textContent, /2027-03-09/)

  const unset = await mount('proj-unset')
  assert.deepEqual(ticked(unset.host), [])
  assert.equal(unset.host.querySelector('select').value, '')
  assert.equal(unset.host.querySelector('table'), null)
  assert.match(unset.host.textContent, /not set/)
})

test('save sends the whole calendar; a refusal is shown in the server words', async () => {
  puts = []
  const { host } = await mount('proj-set')
  await click(host.querySelector('[aria-label="Remove 2027-03-09"]'))
  await click(saveButton(host))
  assert.ok(puts[0].url.endsWith('/v1/projects/proj-set/calendar'))
  assert.deepEqual(puts[0].body,
    { work_weekdays: [0, 1, 2, 3, 6], holidays: [], week_starts_on: 6 })

  refusal = 'Only the owner or an admin changes it. Nothing was changed.'
  const other = await mount('proj-unset')
  await click(other.host.querySelector('input[type=checkbox]'))
  await click(saveButton(other.host))
  assert.deepEqual(puts[1].body,
    { work_weekdays: [0], holidays: [], week_starts_on: null })
  assert.equal(other.host.querySelector('[role=status]').textContent, refusal)
  refusal = null
})
