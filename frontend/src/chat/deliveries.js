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

/** Not over yet: a later read may say more. */
export const isGoingOut = (row) => row.state === 'waiting' || row.state === 'writing'

export const deliveriesOf = (rows, storedId) => rows.filter((row) => row.message_id === storedId)

/** The rows with one of them as the server now has it. */
export const withRow = (rows, now) => rows.map((row) => (row.id === now.id ? { ...row, ...now } : row))
