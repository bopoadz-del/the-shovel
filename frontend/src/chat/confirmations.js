// What waits for the user's press in one chat (GET /v1/confirmations) and
// what was sent from it (GET /v1/deliveries), as the server states them.
// The server words every reason; the page adds none of its own.

/** An export route's destination, and the format of an offer that goes there. */
export const GOOGLE_SHEET = 'google_sheet'

/** Being done now: the page reads it again until it is over. */
export function isMoving(item) {
  return item?.state === 'working' || item?.state === 'writing'
}

/** The rows to show under one answer; `storedId` null: those that belong to
 *  no answer on the page (`shown`), such as a programme's workbook. A card
 *  that is done is not shown: what it sent is. */
export function rowsFor(cards, deliveries, storedId, shown) {
  const here = (id) => (storedId === null ? !id || !shown.includes(id) : id === storedId)
  return {
    cards: cards.filter((c) => c.state !== 'done' && here(c.card?.message_id ?? c.message_id)),
    deliveries: deliveries.filter((d) => here(d.message_id)),
  }
}

/** The lines of a waiting card, from what the server measured. */
export function cardLines(card) {
  if (!card) return []
  const n = (count, one, many) => `${Number(count).toLocaleString('en')} ${count === 1 ? one : many}`
  return [
    card.account ? `Google account: ${card.account}` : '',
    Array.isArray(card.tabs) && card.tabs.length ? `Tabs: ${card.tabs.join(', ')}` : '',
    card.rows ? n(card.rows, 'row', 'rows') : '',
    card.text_cells ? `${n(card.text_cells, 'cell with a number stays', 'cells with a number stay')} as text` : '',
    card.note || '',
  ].filter(Boolean)
}

/** What is said of a delivery the server gave no reason for: written only
 *  when it is known to be. */
export function deliveryWords(row) {
  return row?.state === 'sent' ? 'The sheet was written.' : 'It is not known whether the sheet was written.'
}

/** Only a link to Google's own pages is made clickable. */
export function sheetLink(url) {
  try {
    const u = new URL(String(url))
    return u.protocol === 'https:' && u.hostname.endsWith('.google.com') ? u.href : null
  } catch {
    return null
  }
}
