// What waits for the user's press in one chat (GET /v1/confirmations), as the
// server states it. The server words every line; the page adds none of its own.

/** Being done now: the page reads it again until it is over. */
export function isMoving(card) {
  return card?.state === 'working'
}

/** The cards to show under one answer; `storedId` null: those that belong to
 *  no answer on the page (`shown`). A card that is done is shown only when it
 *  says something about it. */
export function cardsFor(cards, storedId, shown) {
  const here = (id) => (storedId === null ? !id || !shown.includes(id) : id === storedId)
  return cards.filter((c) => here(c.message_id) && (c.state !== 'done' || Boolean(c.result?.said)))
}
