// node --test src/lib/apiSignOut.test.mjs
// Signing out tells the server, with the token held at that moment, and never
// fails with it: the page is signed out whether the server answers or not.
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const server = await createServer({
  root, configFile: path.join(root, 'vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error',
})
after(() => server.close())

const stored = new Map()
const storage = { getItem: (k) => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v), removeItem: (k) => stored.delete(k) }
globalThis.localStorage = storage
globalThis.sessionStorage = { getItem: () => null, setItem() {}, removeItem() {} }
const { apiSignOut, signOutSettled } = await server.ssrLoadModule('/src/lib/api.ts')
const { setToken, clearToken } = await server.ssrLoadModule('/src/lib/token.ts')

for (const [token, answer] of [['invented-a', async () => new Response('{}')], ['invented-b', async () => { throw new TypeError('offline') }]]) {
  test(`the server is told with ${token}, and an answer or none ends well`, async () => {
    const sent = []
    globalThis.fetch = (url, init) => { sent.push([new URL(url).pathname, init.method, init.headers.Authorization]); return answer() }
    setToken(token)
    const told = apiSignOut()
    clearToken()
    assert.equal(await told, undefined)
    assert.deepEqual(sent, [['/v1/users/logout', 'POST', `Bearer ${token}`]])
  })
}

test('with no session nothing is sent', async () => {
  globalThis.fetch = () => assert.fail('no request')
  clearToken()
  assert.equal(await apiSignOut(), undefined)
})

test('a sign-in waits for the sign-out under way', async () => {
  let answer
  globalThis.fetch = () => new Promise((resolve) => { answer = resolve })
  setToken('invented-c')
  const order = []
  void apiSignOut().then(() => order.push('signed out'))
  const next = signOutSettled().then(() => order.push('sign in'))
  await new Promise((resolve) => setTimeout(resolve, 20))
  assert.deepEqual(order, [])
  answer(new Response('{}'))
  await next
  assert.deepEqual(order, ['signed out', 'sign in'])
})
