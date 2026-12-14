// Ordering and layout for the project calendar panel. Pure, so node tests can
// run it. Weekdays are numbered Monday=0 .. Sunday=6, as the server stores
// them. Nothing here supplies a week: what is not set stays empty.

export const DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

/** The seven weekday numbers, starting at the project's first day of the week,
 *  or null when the project has not set one. */
export function weekOrder(weekStartsOn) {
  if (!Number.isInteger(weekStartsOn)) return null
  return DAY_NAMES.map((_, i) => (weekStartsOn + i) % 7)
}

const iso = (date) => date.toISOString().slice(0, 10)

/** Monday=0 number of an ISO date. */
export function weekdayOf(isoDate) {
  return (new Date(`${isoDate}T00:00:00Z`).getUTCDay() + 6) % 7
}

/** The weeks of one month (month 0..11), each seven cells in the project's
 *  order; a cell outside the month is null. Null when no first day is set. */
export function monthGrid(year, month, weekStartsOn) {
  const order = weekOrder(weekStartsOn)
  if (!order) return null
  const first = iso(new Date(Date.UTC(year, month, 1)))
  const length = new Date(Date.UTC(year, month + 1, 0)).getUTCDate()
  const cells = Array(order.indexOf(weekdayOf(first))).fill(null)
  for (let day = 1; day <= length; day += 1) {
    cells.push(iso(new Date(Date.UTC(year, month, day))))
  }
  while (cells.length % 7) cells.push(null)
  const weeks = []
  for (let i = 0; i < cells.length; i += 7) weeks.push(cells.slice(i, i + 7))
  return weeks
}

/** Add the item if it is absent, drop it if present; the result is sorted. */
export function toggle(items, item) {
  const next = items.includes(item) ? items.filter((x) => x !== item) : [...items, item]
  return next.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
}

/** The panel's fields from a project profile; an absent key is not set. */
export function calendarFromProfile(profile) {
  const week = profile?.working_week
  return {
    workWeekdays: week?.work_weekdays ?? [],
    holidays: week?.holidays ?? [],
    weekStartsOn: profile?.week_starts_on ?? null,
  }
}

/** The body of PUT /v1/projects/{id}/calendar: the whole calendar. */
export function calendarBody({ workWeekdays, holidays, weekStartsOn }) {
  return { work_weekdays: workWeekdays, holidays, week_starts_on: weekStartsOn }
}
