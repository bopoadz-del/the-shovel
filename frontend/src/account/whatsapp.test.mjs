// node --test src/account/whatsapp.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { isWaiting, numberIn, phoneWords, stepOf } from './whatsapp.js'

const link = (state, phone_ending = null, ends = null) => ({
  state, phone_ending, code_expires_at: ends === null ? null : new Date(ends).toISOString().replace('.000Z', 'Z'),
})
for (const [what, held, code, step, waits, late] of [
  ['nothing connected', link(null), null, 'none', false],
  ['the phone said no to a code', link(null), { until: 100 }, 'refused', false],
  ['a code on the page', link('pending'), { until: 51 }, 'code', true],
  ['a code that ran out', link('pending'), { until: 50 }, 'expired', false],
  ['a code made before the page was opened', link('pending'), null, 'waiting', true],
  ['a phone that is being asked', link('pending', '1234'), { until: 100 }, 'asked', true],
  ['a phone that said yes', link('claimed', '1234'), { until: 100 }, 'claimed', true],
  ['a phone that said yes, but whose code ran out', link('claimed', '1234'), { until: 10 }, 'expired', false],
  ['the same, on a page opened since', link('claimed', '1234', 0), null, 'expired', false],
  ['a phone still being asked when the code ran out', link('pending', '1234', 0), null, 'expired', false],
  ['a code made earlier that ran out', link('pending', null, 0), null, 'expired', false],
  ['a code made earlier that still holds', link('pending', null, 60_000), null, 'waiting', true],
  ['a yes made earlier that still holds', link('claimed', null, 60_000), null, 'claimed', true],
  ['a fresh code on a page whose clock is ahead', link('pending', null, 0), { until: 100 }, 'code', true],
  ['a last yes the server refused', link('claimed', '1234', 60_000), null, 'expired', false, true],
  ['a connected phone after a refusal', link('active', '1234'), null, 'active', false, true],
  ['a connected phone', link('active', '1234'), null, 'active', false],
  ['a changed number', link('suspended', '1234'), { until: 100 }, 'suspended', false],
]) {
  test(`${what} is "${step}"`, () => {
    assert.equal(stepOf(held, code, 50, late), step)
    assert.equal(isWaiting(step), waits)
  })
}

test('the number is read from the link, and a phone is named by its ending', () => {
  assert.equal(numberIn('https://wa.me/15550100?text=Connect'), '+15550100')
  assert.equal(numberIn('https://wa.me/447700900000'), '+447700900000')
  for (const none of ['https://example.com/15550100', 'https://wa.me/?text=1', null]) assert.equal(numberIn(none), '')
  assert.equal(phoneWords('1234'), 'the phone ending 1234')
  assert.equal(phoneWords(null), 'your phone')
})
