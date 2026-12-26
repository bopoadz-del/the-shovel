// The rows of the steps panel: one per call of a running answer, built from
// the stream's `tool_call` and `tool_result` events. Plain JS + .d.ts (like
// workingSheet.js) so node --test runs it without a build step.
//
// The server writes the words of a row (`what`, `found`). Nothing else an
// event carries is read here: no tool name, no argument, no error text.

/** The rows after one stream event. A call the server gave no words for has
 *  no row, and a result only ever closes the row of its own call. */
export function addStep(rows, evt) {
  const call = typeof evt?.call === 'string' ? evt.call : ''
  if (!call) return rows
  if (evt.type === 'tool_call') {
    const what = typeof evt.what === 'string' ? evt.what.trim() : ''
    if (!what || rows.some((r) => r.call === call)) return rows
    return [...rows, { call, round: Number(evt.round) || 0, what, found: '', state: 'running' }]
  }
  if (evt.type !== 'tool_result') return rows
  const state = evt.needs === true ? 'needs' : evt.ok === false ? 'failed' : 'done'
  const found = typeof evt.found === 'string' ? evt.found.trim() : ''
  return rows.map((r) => (r.call === call ? { ...r, state, found } : r))
}

/** The rows once the turn is over, however it ended: a call whose result
 *  never came is not finished, and no longer running. */
export function closeSteps(rows) {
  return rows.map((r) => (r.state === 'running' ? { ...r, state: 'unfinished' } : r))
}
