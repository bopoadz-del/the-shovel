// node --test src/project/calendarGrid.test.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  DAY_NAMES, calendarBody, calendarFromProfile, monthGrid, toggle, weekOrder, weekdayOf,
} from './calendarGrid.js'

const names = (start) => weekOrder(start).map((d) => DAY_NAMES[d])

test('two first days: the same seven days in a different column order', () => {
  assert.deepEqual(names(6), ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'])
  assert.deepEqual(names(5), ['Sat', 'Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri'])
})

test('every date sits under its own weekday, whichever day the week opens on', () => {
  for (const [year, month, start, lead] of [[2027, 0, 6, 5], [2028, 1, 0, 1]]) {
    const weeks = monthGrid(year, month, start)
    assert.equal(weeks[0].indexOf(weeks[0].find(Boolean)), lead)
    for (const week of weeks) {
      assert.equal(week.length, 7)
      week.forEach((date, column) => {
        if (date) assert.equal(weekdayOf(date), weekOrder(start)[column])
      })
    }
  }
  assert.equal(monthGrid(2028, 1, 0).flat().filter(Boolean).length, 29)
})

test('no first day set: no order and no grid', () => {
  assert.equal(weekOrder(null), null)
  assert.equal(monthGrid(2027, 0, null), null)
})

test('toggle adds in order and removes, for weekdays and for dates', () => {
  assert.deepEqual(toggle([0, 3], 1), [0, 1, 3])
  assert.deepEqual(toggle([0, 1, 3], 1), [0, 3])
  assert.deepEqual(toggle(['2027-05-02'], '2027-01-09'), ['2027-01-09', '2027-05-02'])
})

test('a profile fills the fields and goes back whole; an empty one sets nothing', () => {
  const profile = {
    working_week: { work_weekdays: [6, 0, 1], holidays: ['2027-03-09'] },
    week_starts_on: 6,
  }
  assert.deepEqual(calendarBody(calendarFromProfile(profile)),
    { work_weekdays: [6, 0, 1], holidays: ['2027-03-09'], week_starts_on: 6 })
  for (const empty of [null, { location: 'x' }]) {
    assert.deepEqual(calendarBody(calendarFromProfile(empty)),
      { work_weekdays: [], holidays: [], week_starts_on: null })
  }
})
