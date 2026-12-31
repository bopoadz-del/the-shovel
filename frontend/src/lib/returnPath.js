// The chat a signed-out visitor's link names (/projects/x?chat=y), carried
// through the front page and the sign-in page as ?next=, and opened once they
// are in. For any other address signing in goes to the projects.

/** `raw` as a path inside this app, or null. An outside address, however it
 *  is written (//host, https:, backslashes), is never one. */
export function inAppPath(raw) {
  const text = String(raw ?? '')
  // A browser reads "\" as "/" and drops control characters.
  if (!text.startsWith('/') || /[\\\u0000-\u001f\u007f]/.test(text)) return null
  const base = 'http://in.app'
  let url
  try {
    url = new URL(text, base)
  } catch {
    return null
  }
  if (url.origin !== base) return null
  // Read again: "/.//host" becomes "//host" once its dots are resolved.
  return url.pathname.startsWith('//') ? null : url.pathname + url.search + url.hash
}

const chatLink = (raw) => {
  const path = inAppPath(raw)
  return path && new URL(path, 'http://in.app').searchParams.get('chat') ? path : null
}
const nextIn = (search) => chatLink(new URLSearchParams(search).get('next'))

/** Where to go once signed in: the chat asked for, else the projects. */
export const afterSignIn = (search) => nextIn(search) ?? '/'

/** `to`, with the chat asked for (`next`) carried on it; as it is for none. */
export function carrying(to, next) {
  const path = chatLink(next)
  if (path === null) return to
  return `${to}${to.includes('?') ? '&' : '?'}next=${encodeURIComponent(path)}`
}

/** `to`, with the page this address already carries. */
export const carryOn = (to, search) => carrying(to, nextIn(search))
