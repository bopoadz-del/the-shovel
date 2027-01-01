// Which optional blocks the server has switched on (GET /v1/features), and
// what the page does differently when one is. A block the server does not
// list is off: nothing of it is shown, sent or said.

/** The block that lets the assistant read this user's own earlier chats. */
export const EARLIER_CHATS = 'earlier_chats'

/** The block that asks the user's own questions again at set times. */
export const SCHEDULER = 'scheduler'

/** The block that takes questions and sends results on the user's phone. */
export const WHATSAPP = 'whatsapp'

/** The block that takes what people on site send to a project's site log. */
export const SITE_LOG = 'site_log'

/** Blocks whose cards wait for the user's press (GET /v1/confirmations). */
const HAVE_CARDS = [SCHEDULER]

/** True when a block that puts up cards is on: only then are they read. */
export function hasCards(blocksOn) {
  return HAVE_CARDS.some((name) => isOn(blocksOn, name))
}

/** Blocks that send answers out, each recorded (GET /v1/deliveries). */
const SEND_OUT = [WHATSAPP]

/** True when a block that sends answers out is on: only then is it read. */
export function sendsOut(blocksOn) {
  return SEND_OUT.some((name) => isOn(blocksOn, name))
}

/** Blocks that need the user's time zone on a turn: a date said in the
 *  user's own day, or a time on the user's own clock. */
const NEED_ZONE = [EARLIER_CHATS, SCHEDULER, WHATSAPP, SITE_LOG]

/** The names the server lists as on; [] on any failure, so a block the page
 *  could not confirm stays off. */
export async function fetchBlocksOn(apiBase, token, fetchImpl = fetch) {
  if (!token) return []
  try {
    const res = await fetchImpl(`${apiBase}/v1/features`, {
      headers: { Authorization: `Bearer ${token}` },
    })
    if (!res.ok) return []
    const body = await res.json()
    return Array.isArray(body?.on) ? body.on.filter((name) => typeof name === 'string') : []
  } catch {
    return []
  }
}

export function isOn(blocksOn, name) {
  return Array.isArray(blocksOn) && blocksOn.includes(name)
}

/** The browser's IANA time zone, or '' when it does not say. */
export function browserZone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || ''
  } catch {
    return ''
  }
}

/** The `time_zone` to put in the chat body: the zone, only when a block that
 *  needs it is on; otherwise undefined, so the body is what it was. */
export function zoneToSend(blocksOn, zone = browserZone()) {
  if (!zone || !NEED_ZONE.some((name) => isOn(blocksOn, name))) return undefined
  return zone
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
  'August', 'September', 'October', 'November', 'December']

/** "2026-12-03" as "3 December"; the year is added when it is not this one.
 *  A date that cannot be read is shown as written. */
export function chatDay(on, today = new Date()) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(on ?? ''))
  if (!m) return String(on ?? '').trim()
  const [year, month, day] = [Number(m[1]), Number(m[2]), Number(m[3])]
  if (month < 1 || month > 12 || day < 1 || day > 31) return String(on).trim()
  const words = `${day} ${MONTHS[month - 1]}`
  return year === today.getFullYear() ? words : `${words} ${year}`
}

function saidIn(entry) {
  const said = entry && typeof entry === 'object' ? entry.said_in : null
  return said && typeof said === 'object' && typeof said.chat === 'string' && said.chat ? said : null
}

/** The earlier chat a figure was said in, or null. */
export function saidInChat(entry) {
  return saidIn(entry)?.chat ?? null
}

/** Beside a figure of the answer that was said in an earlier chat. */
export function saidInAnswerWords(entry, today = new Date()) {
  const said = saidIn(entry)
  if (!said) return ''
  const day = chatDay(said.on, today)
  return `From your chat${day ? ` of ${day}` : ''}, not checked in this answer`
}

/** Beside a calculator input that was said in an earlier chat. */
export function saidInInputWords(input, today = new Date()) {
  const said = saidIn(input)
  if (!said) return ''
  const day = chatDay(said.on, today)
  return `from your chat${day ? ` of ${day}` : ''}, not checked`
}

/** Added to the delete question while the assistant can read earlier chats. */
export const DELETE_ALSO = 'The Shovel will no longer use it in other chats.'
