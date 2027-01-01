/* What went out for the answers of the open chat. Read once when the chat
 * opens, once after each turn, when an answer lands that was asked for
 * elsewhere, and again while a row may still change (`nextReadIn`). Not at
 * all while no block that sends anything out is on. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, ApiError } from '../lib/api'
import { isSame, nextReadIn, withRow, type DeliveryRow } from './deliveries.js'

/** The row of an answer is written just after the answer. */
const AFTER_IT_LANDED_MS = 5_000

/** `gone`: the server answered 404, so it is not asked again and again.
 *  `quiet`: how many reads in a row said nothing new. */
interface Held { chat: string | null; rows: DeliveryRow[]; gone: boolean; quiet: number }
const NOTHING: Held = { chat: null, rows: [], gone: false, quiet: 0 }

/** `answering`: a turn is running; they are read when it ends. `landed`
 *  counts the answers put on the page that were not streamed to it. */
export function useDeliveries(conversationId: string | null, on: boolean, answering: boolean, landed: number) {
  const [held, setHeld] = useState<Held>(NOTHING)
  const chat = on ? conversationId : null
  // Only the newest answer counts: one asked before a press, or for a chat
  // the user has left, is dropped.
  const asked = useRef(0)
  const reading = useRef(false)

  const read = useCallback((of: string) => {
    const mine = ++asked.current
    reading.current = true
    const take = (next: (was: Held) => Held) => {
      if (asked.current !== mine) return
      reading.current = false
      setHeld(next)
    }
    apiGet<{ deliveries: DeliveryRow[] }>(`/v1/deliveries?conversation_id=${encodeURIComponent(of)}`)
      .then((got) => take((was) => {
        const rows = got.deliveries ?? []
        return { chat: of, rows, gone: false, quiet: was.chat === of && isSame(was.rows, rows) ? was.quiet + 1 : 0 }
      }))
      .catch((err: unknown) => {
        // What is on the page stays; the next read tries again.
        const gone = err instanceof ApiError && err.status === 404
        take((was) => (was.chat === of ? { ...was, gone, quiet: was.quiet + 1 } : was))
      })
  }, [])

  useEffect(() => {
    if (chat && !answering) read(chat)
  }, [chat, answering, read])
  const shownChat = useRef(chat)
  useEffect(() => {
    shownChat.current = chat
    return () => { asked.current += 1; reading.current = false }
  }, [chat])

  const lastLanded = useRef(landed)
  useEffect(() => {
    if (lastLanded.current === landed) return
    lastLanded.current = landed
    if (chat === null) return
    read(chat)
    const timer = setTimeout(() => read(chat), AFTER_IT_LANDED_MS)
    return () => clearTimeout(timer)
  }, [landed, chat, read])

  // Every answer, a failed one too, makes `held` new and so sets the next
  // read: a slow server is never asked twice at once.
  const next = chat !== null && held.chat === chat && !held.gone ? nextReadIn(held.rows, held.quiet) : null
  useEffect(() => {
    if (next === null || chat === null) return
    const timer = setTimeout(() => read(chat), next)
    return () => clearTimeout(timer)
  }, [next, chat, held, read])

  const changed = useCallback((row: DeliveryRow) => {
    // The press was made in a chat the user has left since: the read of the
    // one that is open now goes on.
    if (shownChat.current !== chat) return
    setHeld((was) => ({ ...was, rows: withRow(was.rows, row), gone: false, quiet: 0 }))
    // A read under way may not know of the press: it is asked anew.
    if (reading.current && chat !== null) read(chat)
    else asked.current += 1
  }, [chat, read])
  return { rows: chat !== null && held.chat === chat ? held.rows : NOTHING.rows, changed }
}
