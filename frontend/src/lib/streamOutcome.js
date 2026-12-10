// How a chat answer's stream finished, for the user. Plain JS + .d.ts (like
// reconnect.js) so node --test runs it without a build step.

/** Shown when an answer's stream closed before any of the answer arrived. */
export const INTERRUPTED_MESSAGE =
  'The answer was interrupted before it arrived (the connection closed). Please send your question again.'

/** Shown when the user pressed Stop on an answer that was still running. */
export const STOPPED_MESSAGE = 'You stopped this answer.'

/** The bubble after the user's Stop: the words that had arrived, kept, then
 *  the plain statement that the user stopped it; the statement alone when
 *  nothing had arrived. */
export function stoppedBubbleContent(content) {
  const text = String(content || '').trimEnd()
  return text.trim() ? `${text}\n\n_${STOPPED_MESSAGE}_` : STOPPED_MESSAGE
}

/** True when the stream closed without its end event and with no answer text. */
export function isInterruptedStream(streamEnded, content) {
  return !streamEnded && !String(content || '').trim()
}

/**
 * True when the stored rows of a conversation hold an assistant row after
 * the last user row: the server has stored the answer to the last question.
 * Rows are `{ role }` objects in stored order. `minUserRows` is how many
 * user rows the store must hold before the last one is the question asked
 * (a send the server never stored must not take an older answer for its own).
 */
export function answerFollowsLastUserRow(rows, minUserRows = 1) {
  if (!Array.isArray(rows)) return false
  let lastUser = -1
  let userRows = 0
  rows.forEach((r, i) => { if (r && r.role === 'user') { lastUser = i; userRows++ } })
  if (lastUser < 0 || userRows < minUserRows) return false
  return rows.slice(lastUser + 1).some((r) => r && r.role === 'assistant')
}

/** How often, and for how long, the page asks for an answer the server may still store. */
export const STORED_ANSWER_POLL_MS = 15_000
export const STORED_ANSWER_MAX_WAIT_MS = 300_000

/**
 * Ask for the stored rows until an assistant row follows the last user row,
 * or `maxWaitMs` has passed, or `shouldStop()` says the page moved on.
 * Resolves to the rows that hold the answer, or null. A failed read counts
 * as "not yet" and the next one is tried.
 */
export async function waitForStoredAnswer({
  fetchRows,
  shouldStop,
  sleep,
  minUserRows = 1,
  intervalMs = STORED_ANSWER_POLL_MS,
  maxWaitMs = STORED_ANSWER_MAX_WAIT_MS,
}) {
  for (let waited = 0; waited < maxWaitMs; waited += intervalMs) {
    await sleep(intervalMs)
    if (shouldStop()) return null
    let rows
    try {
      rows = await fetchRows()
    } catch {
      rows = null
    }
    if (shouldStop()) return null
    if (answerFollowsLastUserRow(rows, minUserRows)) return rows
  }
  return null
}
