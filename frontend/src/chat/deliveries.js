// What went out for an answer (GET /v1/deliveries), in plain words.

const PLACE = { whatsapp: 'WhatsApp' }
const STATE = {
  waiting: 'waiting to be sent', writing: 'being sent', sent: 'sent', delivered: 'delivered', read: 'read',
  failed: 'could not be sent in full', unknown: 'not known whether it arrived',
}

/** Where it went and how that stands. The reason of one that is not known
 *  would only say that again. */
export function deliveryWords(row) {
  const why = row.state === 'failed' && row.reason ? `. ${row.reason}` : ''
  return `${PLACE[row.kind] ?? row.kind}: ${STATE[row.state] ?? row.state}${why}`
}

const WHILE_ONE_GOES_OUT_MS = 10_000
/** After it went the phone still reports, a while later or never: read
 *  slower each time nothing new came, and then no more. */
const FOR_A_REPORT_MS = 30_000
const READS_FOR_A_REPORT = 6

/** When to read again: ms from now, or null for no more. `quiet`: how many
 *  reads in a row said nothing new. */
export function nextReadIn(rows, quiet) {
  if (rows.some((row) => row.state === 'waiting' || row.state === 'writing')) return WHILE_ONE_GOES_OUT_MS
  const mayChange = rows.some((row) => ['sent', 'delivered', 'unknown'].includes(row.state))
  return mayChange && quiet < READS_FOR_A_REPORT ? FOR_A_REPORT_MS * 2 ** quiet : null
}

/** Whether a read says the same as the page shows already. */
export const isSame = (rows, now) => rows.length === now.length
  && rows.every((row, i) => row.id === now[i].id && row.state === now[i].state && row.again === now[i].again)

export const deliveriesOf = (rows, storedId) => rows.filter((row) => row.message_id === storedId)

/** The rows with one of them as the server now has it. */
export const withRow = (rows, now) => rows.map((row) => (row.id === now.id ? { ...row, ...now } : row))
