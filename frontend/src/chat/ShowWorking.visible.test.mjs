// node --test src/chat/ShowWorking.visible.test.mjs
// Renders "How this was worked out" and reads the text a person sees.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, test } from 'node:test'
import { fileURLToPath } from 'node:url'

import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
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

const { default: ShowWorking } = await server.ssrLoadModule('/src/chat/ShowWorking.tsx')

function seen(step) {
  const sheet = {
    givens: [{ id: 'g1', what: 'length', value: 4, unit: 'm', checked: 'user' }],
    plan: [{ id: 's1', entry: 'formula:x', inputs: { a: 'g1' } }],
    steps: [{ id: 's1', ...step }],
  }
  const html = renderToStaticMarkup(React.createElement(ShowWorking, { sheet, ended: 'answer' }))
  return html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
}

test('a step with several figures lists each one and is never said not to be calculated, on two steps', () => {
  for (const [results, lines] of [
    [[{ name: 'EAC', value: 1200, unit: 'SAR' }, { name: 'CPI', value: 0.84, unit: '-' }], ['EAC: 1200 SAR', 'CPI: 0.84']],
    [[{ name: 'bank_volume', value: 6.5, unit: 'm3' }, { name: 'loads', value: 3, unit: 'nr' }], ['bank volume: 6.5 m3', 'loads: 3 nr']],
  ]) {
    const text = seen({ status: 'done', results })
    for (const line of lines) assert.ok(text.includes(line), text)
    assert.ok(!text.includes('could not be calculated'), text)
  }
})

test('a formula that refused is still said not to be calculated, on two errors', () => {
  for (const error of ['span must be above 0', 'unknown grade']) {
    const text = seen({ status: 'failed', error })
    assert.ok(text.includes('could not be calculated'), text)
    assert.ok(!text.includes('Results:') && !text.includes(error), text)
  }
})
