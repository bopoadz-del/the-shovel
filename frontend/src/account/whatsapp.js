// What the WhatsApp panel shows, from what GET /v1/whatsapp says and the code
// this page was given.

/** Where connecting stands. `code`: the one this page shows, with the moment
 *  it ends (ms), or null when the page was opened again since: then the
 *  server's own time for it counts. `late`: the server refused the last yes. */
export function stepOf(link, code, now, late = false) {
  if (link.state === null) return code ? 'refused' : 'none'
  if (link.state !== 'pending' && link.state !== 'claimed') return link.state
  // This page's own code by this page's clock, which may differ from the server's.
  const ends = code ? code.until : link.code_expires_at ? Date.parse(link.code_expires_at) : Infinity
  if (now >= ends || (late && link.state === 'claimed')) return 'expired'
  if (link.state === 'claimed') return 'claimed'
  if (link.phone_ending) return 'asked'
  return code ? 'code' : 'waiting'
}

/** Something can still come from the phone, so the panel reads again. */
export const isWaiting = (step) => ['waiting', 'code', 'asked', 'claimed'].includes(step)

/** The number in a wa.me link, as a person dials it; '' when there is none. */
export function numberIn(url) {
  const digits = /^https:\/\/wa\.me\/(\d+)/.exec(String(url ?? ''))?.[1]
  return digits ? `+${digits}` : ''
}

export const phoneWords = (ending) => (ending ? `the phone ending ${ending}` : 'your phone')
