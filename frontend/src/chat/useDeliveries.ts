/* What went out for the answers of the open chat. Read once when the chat
 * opens, once after each turn, and again while one of them is still going
 * out. Not at all while no block that sends anything out is on. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, ApiError } from '../lib/api'
import { isGoingOut, withRow, type DeliveryRow } from './deliveries.js'

const WHILE_ONE_GOES_OUT_MS = 10_000

/** `gone`: the server answered 404, so it is not asked again and again. */
interface Held { chat: string | null; rows: DeliveryRow[]; gone: boolean }
const NOTHING: Held = { chat: null, rows: [], gone: false }

/** `answering`: a turn is running; they are read when it ends. */
export function useDeliveries(conversationId: string | null, on: boolean, answering: boolean) {
  const [held, setHeld] = useState<Held>(NOTHING)
  const chat = on ? conversationId : null
  // Only the newest answer counts: one asked before a press, or for a chat
  // the user has left, is dropped.
  const asked = useRef(0)

  const read = useCallback((of: string) => {
    const mine = ++asked.current
    apiGet<{ deliveries: DeliveryRow[] }>(`/v1/deliveries?conversation_id=${encodeURIComponent(of)}`)
      .then((got) => { if (asked.current === mine) setHeld({ chat: of, rows: got.deliveries ?? [], gone: false }) })
      .catch((err: unknown) => {
        // What is on the page stays; the next read tries again.
        const gone = err instanceof ApiError && err.status === 404
        if (asked.current === mine) setHeld((was) => (was.chat === of ? { ...was, gone } : was))
      })
  }, [])

  useEffect(() => {
    if (chat && !answering) read(chat)
  }, [chat, answering, read])
  useEffect(() => () => { asked.current += 1 }, [chat])

  // Every answer, a failed one too, makes `held` new and so sets the next
  // read: a slow server is never asked twice at once.
  const goingOut = chat !== null && held.chat === chat && !held.gone && held.rows.some(isGoingOut)
  useEffect(() => {
    if (!goingOut || chat === null) return
    const timer = setTimeout(() => read(chat), WHILE_ONE_GOES_OUT_MS)
    return () => clearTimeout(timer)
  }, [goingOut, chat, held, read])

  const changed = useCallback((row: DeliveryRow) => {
    asked.current += 1
    setHeld((was) => ({ ...was, rows: withRow(was.rows, row), gone: false }))
  }, [])
  return { rows: chat !== null && held.chat === chat ? held.rows : NOTHING.rows, changed }
}
