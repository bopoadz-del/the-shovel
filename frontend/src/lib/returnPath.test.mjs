// node --test src/lib/returnPath.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { afterSignIn, carrying, carryOn, inAppPath } from './returnPath.js'

for (const path of ['/projects/p7?chat=ws-p7-1', '/projects/a%20b?x=1&chat=ws-2#end']) {
  test(`${path} is carried whole through both pages`, () => {
    const front = new URL(carrying('/welcome', path), 'http://localhost')
    assert.equal(front.pathname, '/welcome')
    for (const to of ['/login', '/login?mode=register']) {
      const signIn = new URL(carryOn(to, front.search), 'http://localhost')
      assert.equal(afterSignIn(signIn.search), path)
      assert.equal(signIn.searchParams.get('mode'), to.includes('register') ? 'register' : null)
    }
  })
}

for (const bad of ['//evil.test/x', 'https://evil.test', 'javascript:alert(1)', '/\\evil.test', '\\\\evil.test', '/\t/evil.test',
  '/.//evil.test', '/a/..//evil.test', ' //evil.test', '//', 'projects/p7', '', null]) {
  test(`${JSON.stringify(bad)} is not followed`, () => {
    assert.equal(inAppPath(bad), null)
    assert.equal(carrying('/welcome', bad), '/welcome')
    assert.equal(afterSignIn(`?next=${encodeURIComponent(bad ?? '')}`), '/')
  })
}

for (const other of ['/admin', '/projects/p7', '/projects/p7?chat=', '/projects/p7#chat=1']) {
  test(`${other} names no chat: signing in goes to the projects`, () => {
    assert.equal(carrying('/welcome', other), '/welcome')
    assert.equal(afterSignIn(`?next=${encodeURIComponent(other)}`), '/')
  })
}

test('with no page asked for, every address is as it was', () => {
  assert.equal(carrying('/welcome', '/'), '/welcome')
  assert.equal(carryOn('/login', ''), '/login')
  assert.equal(carryOn('/login?mode=register', '?other=1'), '/login?mode=register')
  assert.equal(afterSignIn(''), '/')
})
