// The Scheduler's form and words. A repeat is one RFC 5545 rule; the form
// writes the plain ones and leaves any other as it is.

/** Weekday codes, Monday first, with the names on the form. */
export const WEEKDAYS = [['MO', 'Mon'], ['TU', 'Tue'], ['WE', 'Wed'], ['TH', 'Thu'],
  ['FR', 'Fri'], ['SA', 'Sat'], ['SU', 'Sun']]

/** The repeats the form offers; `other` is a rule it did not write. */
export const REPEATS = [['once', 'Once'], ['daily', 'Every day'], ['weekly', 'Every week'], ['monthly', 'Every month']]

/** A saved rule as the form shows it. */
export function repeatOf(rule) {
  const text = String(rule ?? '').trim()
  if (!text) return { repeat: 'once', days: [] }
  const plain = /^FREQ=(DAILY|WEEKLY|MONTHLY)(?:;BYDAY=([A-Z,]+))?$/.exec(text)
  const days = plain?.[2] ? plain[2].split(',') : []
  const known = days.every((d) => WEEKDAYS.some(([code]) => code === d))
  if (!plain || !known || (days.length && plain[1] !== 'WEEKLY')) return { repeat: 'other', days: [] }
  return { repeat: plain[1].toLowerCase(), days }
}

/** The rule for what the form shows; `rule` is the one it opened with. */
export function ruleOf(repeat, days, rule) {
  if (repeat === 'once') return ''
  if (repeat === 'other') return rule
  const on = WEEKDAYS.map(([code]) => code).filter((code) => days.includes(code))
  return `FREQ=${repeat.toUpperCase()}${repeat === 'weekly' && on.length ? `;BYDAY=${on.join(',')}` : ''}`
}

const ITEM = { on: 'On', paused: 'Paused', stopped: 'Stopped', done: 'Finished' }
const RUN = {
  waiting: 'Waiting to run', running: 'Running now', done: 'Answered', needs_you: 'It asks you something',
  failed: 'Did not work', skipped: 'Skipped', missed: 'Missed', stopped: 'Stopped',
}

/** The same phone, not one that only reads the same: two can end alike. */
const samePlace = (a) => (b) => a.kind === b.kind && a.target === b.target

/** The kinds of connected places ticked when the form opens: those the item
 *  or the card already has. A phone connected since is another place. */
export function placesTicked(deliverTo, places) {
  return places.filter((place) => (deliverTo ?? []).some(samePlace(place))).map((place) => place.kind)
}

/** The places an item or a card has that are not connected any more. */
export const placesGone = (deliverTo, places) => (deliverTo ?? []).filter((had) => !places.some(samePlace(had)))

export const goneWords = (place) => `not sent to ${place.shown}: that one is not connected any more`

/** What is saved: the ticks only while there is something to tick, so an
 *  item keeps its own when nothing is connected now. A form saved before the
 *  places were read (`read` false) asks for those its card promised. */
export function withPlaces(fields, places, ticked, promised = [], read = true) {
  if (places.length) return { ...fields, deliver_to: ticked }
  return !read && promised.length ? { ...fields, deliver_to: promised.map((place) => place.kind) } : fields
}

/** A chat card whose user named no place opens with those its item has now. */
export const startOf = (start, items) => (start.deliver_to || !start.replaces ? start
  : { ...start, deliver_to: (items ?? []).find((item) => item.id === start.replaces)?.deliver_to })

export const itemWords = (item) => ITEM[item.state] ?? item.state
export const runWords = (run) => RUN[run.state] ?? run.state
export const isOpen = (run) => run?.state === 'waiting' || run?.state === 'running'
export const newResults = (items) => items.reduce((sum, item) => sum + (item.new_results || 0), 0)
