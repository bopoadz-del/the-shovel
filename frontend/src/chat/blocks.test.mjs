// node --test src/chat/blocks.test.mjs
// Which blocks are on, and what the page does only then: the time zone goes in
// the chat body, the delete question says what else ends. With nothing on, the
// body and the question are what they were.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

import {
  DELETE_ALSO, EARLIER_CHATS, SCHEDULER, SITE_LOG, WHATSAPP, chatDay, fetchBlocksOn, hasCards, isOn, saidInAnswerWords,
  saidInChat, saidInInputWords, sendsOut, zoneToSend,
} from './blocks.js'
import { deleteSessionQuestion } from './session.js'

const answers = (status, body) => async () => ({ ok: status === 200, status, json: async () => body })

for (const [on, want] of [[['earlier_chats'], ['earlier_chats']], [['a', 'b'], ['a', 'b']], [[], []]]) {
  test(`the page lists what the server lists as on (${JSON.stringify(on)})`, async () => {
    const seen = []
    const fake = async (url, init) => { seen.push([url, init.headers.Authorization]); return answers(200, { on })() }
    assert.deepEqual(await fetchBlocksOn('http://api', 'tok', fake), want)
    assert.deepEqual(seen, [['http://api/v1/features', 'Bearer tok']])
  })
}

for (const [name, fake] of [
  ['the server refuses', answers(401, { detail: 'no' })],
  ['the server errs', answers(500, {})],
  ['the answer is not a list', answers(200, { on: 'earlier_chats' })],
  ['the request fails', async () => { throw new Error('offline') }],
]) {
  test(`nothing is on when ${name}`, async () => {
    assert.deepEqual(await fetchBlocksOn('http://api', 'tok', fake), [])
  })
}

test('with no token the server is not asked', async () => {
  const fake = async () => { throw new Error('asked') }
  assert.deepEqual(await fetchBlocksOn('http://api', null, fake), [])
  assert.deepEqual(await fetchBlocksOn('http://api', '', fake), [])
})

for (const zone of ['Asia/Riyadh', 'America/Vancouver']) {
  test(`the zone ${zone} is sent only while a block that needs it is on`, () => {
    assert.equal(zoneToSend([EARLIER_CHATS], zone), zone)
    assert.equal(zoneToSend([SITE_LOG], zone), zone)
    assert.equal(zoneToSend(['some_other_block', EARLIER_CHATS], zone), zone)
    assert.equal(zoneToSend([], zone), undefined)
    assert.equal(zoneToSend(['some_other_block'], zone), undefined)
    assert.equal(zoneToSend(undefined, zone), undefined)
    assert.equal(zoneToSend([EARLIER_CHATS], ''), undefined)
    // Off: the body is what it was (an undefined key is not written).
    assert.equal(JSON.stringify({ message: 'm', time_zone: zoneToSend([], zone) }), '{"message":"m"}')
  })
}

for (const title of ['Slab pour review', null]) {
  test(`the delete question says what else ends only while earlier chats is on (${title})`, () => {
    const off = deleteSessionQuestion(title)
    assert.equal(deleteSessionQuestion(title, []), off)
    assert.equal(deleteSessionQuestion(title, ['some_other_block']), off)
    assert.ok(!off.includes(DELETE_ALSO))
    assert.equal(deleteSessionQuestion(title, [EARLIER_CHATS]), `${off} ${DELETE_ALSO}`)
    assert.equal(DELETE_ALSO, 'The Shovel will no longer use it in other chats.')
  })
}

for (const [on, out] of [[[], false], [[SCHEDULER], false], [[WHATSAPP], true], [[SCHEDULER, WHATSAPP], true], [null, false]]) {
  test(`what went out is read only while a block that sends is on (${JSON.stringify(on)})`, () => {
    assert.equal(sendsOut(on), out)
    for (const zone of ['Asia/Dubai', 'Europe/Paris']) {
      assert.equal(zoneToSend(out ? [WHATSAPP] : [], zone), out ? zone : undefined)
    }
  })
}

const TODAY = new Date(2026, 11, 25)
for (const [on, shown] of [
  ['2026-12-03', '3 December'], ['2026-01-09T10:00:00Z', '9 January'],
  ['2025-11-19', '19 November 2025'], ['not a date', 'not a date'], ['2026-13-40', '2026-13-40'], [null, ''],
]) {
  test(`the day ${on} reads "${shown}"`, () => assert.equal(chatDay(on, TODAY), shown))
}

for (const [chat, on, day] of [['ws-a-1', '2026-12-03', '3 December'], ['ws-b-2', '2024-02-29', '29 February 2024']]) {
  test(`a figure said in ${chat} is worded with its day and never its id`, () => {
    const entry = { said_in: { chat, on } }
    assert.equal(saidInAnswerWords(entry, TODAY), `From your chat of ${day}, not checked in this answer`)
    assert.equal(saidInInputWords(entry, TODAY), `from your chat of ${day}, not checked`)
    assert.equal(saidInChat(entry), chat)
    for (const none of [{}, null, { said_in: null }, { said_in: { on } }, { said_in: 'x' }]) {
      assert.equal(saidInAnswerWords(none, TODAY), '')
      assert.equal(saidInInputWords(none, TODAY), '')
      assert.equal(saidInChat(none), null)
    }
  })
}

for (const [on, cards] of [[[SCHEDULER], true], [['x', SCHEDULER], true], [[EARLIER_CHATS], false], [[], false], [null, false]]) {
  test(`cards are read, and the zone is sent, for a block that needs them (${JSON.stringify(on)})`, () => {
    assert.equal(hasCards(on), cards)
    assert.equal(zoneToSend(on, 'Asia/Dubai'), cards || on?.includes(EARLIER_CHATS) ? 'Asia/Dubai' : undefined)
  })
}

test('isOn reads only a list', () => {
  assert.equal(isOn([EARLIER_CHATS], EARLIER_CHATS), true)
  assert.equal(isOn('earlier_chats', EARLIER_CHATS), false)
  assert.equal(isOn(null, EARLIER_CHATS), false)
})

// The functions above do nothing unless the page calls them with what the
// server listed: each use, as the page writes it.
const source = (path) => readFileSync(new URL(path, import.meta.url), 'utf8')
const workspace = source('../pages/ProjectWorkspace.tsx')
const sessions = source('../layout/LeftPanel.tsx')
for (const [what, held, words] of [
  ['the blocks are asked for with the user\'s own token', workspace, 'fetchBlocksOn(API_BASE, getToken())'],
  ['a turn carries the time zone', workspace, 'time_zone: zoneToSend(blocksOnRef.current)'],
  ['the turn reads the blocks the server listed', workspace, 'blocksOnRef.current = on'],
  ['the session list is handed the blocks', workspace, 'blocksOn={blocksOn}'],
  ['the delete question is handed the blocks', sessions, 'deleteSessionQuestion(c.title, blocksOn)'],
  ['an earlier chat opens as a session does', workspace, 'onOpenChat={handleSelectConversation}'],
]) {
  test(`on the page, ${what}`, () => assert.ok(held.includes(words), words))
}
