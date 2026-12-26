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

/** What an error does to the bubble of the answer it broke off. The words
 *  that had arrived stay the bubble's content, and `brokeOff` holds what went
 *  wrong: shown under them, never part of them. With no words the bubble is
 *  the error alone (`error`), which the page drops on the next send. A bubble
 *  that already says what went wrong keeps the first word on it. */
export function brokenOffBubble(bubble, message) {
  if (bubble.error || bubble.brokeOff) return {}
  return String(bubble.content || '').trim() ? { brokeOff: message } : { content: message, error: true }
}

/** True for an answer that broke off, or that the user stopped, and that has
 *  no stored row the page knows of: there is no answer to download, to judge
 *  or to count for it. A stop's reply names the row when one was stored. */
export function isUnstoredBrokenAnswer(bubble) {
  return (Boolean(bubble.brokeOff) || bubble.ended === 'stopped') && !bubble.storedId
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

/** Shown under a question whose answer the server is still producing. */
export const STILL_RUNNING_MESSAGE =
  'Still working on this answer. It will appear here when it is ready.'

/**
 * What a reopened conversation shows, from its stored rows and the server's
 * word on whether a turn is in flight there (`turn`: `{ running, question }`).
 * The stored rows alone cannot say that: a turn that is queued, or on a path
 * that stores its question together with its answer, has no row yet.
 *
 * Returns `{ rows, waiting, userRows }`: the rows to show (the stored ones,
 * plus the in-flight question when the store does not hold it yet), what the
 * page is waiting for (`'running'`: a turn in flight; `'stored'`: a stored
 * question with no answer and no turn in flight; `null`: nothing), and how
 * many user rows the store will hold once the awaited answer is stored.
 */
export function reopenedSession(rows, turn) {
  const stored = Array.isArray(rows) ? rows : []
  const storedUserRows = stored.filter((r) => r && r.role === 'user').length
  const unanswered = storedUserRows > 0 && !answerFollowsLastUserRow(stored, storedUserRows)
  const running = Boolean(turn && turn.running)
  if (!running) {
    return { rows: stored, waiting: unanswered ? 'stored' : null, userRows: storedUserRows }
  }
  if (unanswered) return { rows: stored, waiting: 'running', userRows: storedUserRows }
  const question = typeof turn.question === 'string' ? turn.question : ''
  return {
    rows: question ? [...stored, { role: 'user', content: question }] : stored,
    waiting: 'running',
    userRows: storedUserRows + 1,
  }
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
  inFlight = () => false,
}) {
  // While the server says the turn is still in flight the wait goes on past
  // `maxWaitMs`: the answer is coming, and only the server knows how long.
  let sawInFlight = inFlight()
  for (let waited = 0; waited < maxWaitMs || inFlight(); waited += intervalMs) {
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
    // The turn was in flight and the same read now says it ended with no
    // answer stored (stopped, or failed): none is coming.
    if (rows && sawInFlight && !inFlight()) return null
    sawInFlight = sawInFlight || inFlight()
  }
  return null
}
