/* The cards and deliveries of the open chat. Nothing is read while no block
 * that puts up cards is on. The cards live on the server, so one survives a
 * reload and the trip to Google and back. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiDelete, apiGet, apiPost } from '../lib/api'
import { isMoving } from './confirmations.js'
import type { DeliveryRow, WaitingCard } from './confirmations.js'

/** How often a card or a delivery that is being done is read again. */
const READ_AGAIN_MS = 4000

interface Held { chat: string | null; cards: WaitingCard[]; deliveries: DeliveryRow[]; mayWrite: boolean }
const NOTHING: Held = { chat: null, cards: [], deliveries: [], mayWrite: false }

export function useConfirmations(conversationId: string | null, on: boolean) {
  const [held, setHeld] = useState<Held>(NOTHING)
  const [busy, setBusy] = useState<string | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const chatRef = useRef<string | null>(null)
  const chat = on ? conversationId : null

  const read = useCallback(async () => {
    if (!chat) return
    const of = `conversation_id=${encodeURIComponent(chat)}`
    try {
      const [cards, sent, google] = await Promise.all([
        apiGet<{ confirmations: WaitingCard[] }>(`/v1/confirmations?${of}`),
        apiGet<{ deliveries: DeliveryRow[] }>(`/v1/deliveries?${of}`),
        apiGet<{ can_write_sheets?: boolean }>('/v1/drive/status'),
      ])
      if (chatRef.current !== chat) return
      setHeld({ chat, cards: cards.confirmations ?? [], deliveries: sent.deliveries ?? [],
        mayWrite: google.can_write_sheets === true })
    } catch (err) {
      // What is on the page stays; the next read tries again.
      if (chatRef.current === chat) setProblem(err instanceof Error ? err.message : 'The cards could not be read.')
    }
  }, [chat])

  useEffect(() => {
    chatRef.current = chat
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the read answers later, and sets state then
    void read()
  }, [chat, read])

  const mine = chat !== null && held.chat === chat ? held : NOTHING
  const moving = mine.cards.some(isMoving) || mine.deliveries.some(isMoving)
  useEffect(() => {
    if (!moving) return
    const timer = setInterval(() => void read(), READ_AGAIN_MS)
    return () => clearInterval(timer)
  }, [moving, read])

  /** One request of the user's, then the state as the server has it. */
  const act = useCallback(async (key: string, ask: () => Promise<unknown>) => {
    setBusy(key)
    setProblem(null)
    try {
      await ask()
    } catch (err) {
      setProblem(err instanceof Error ? err.message : 'It could not be done.')
    } finally {
      await read()
      setBusy(null)
    }
  }, [read])

  return {
    ...mine,
    busy,
    problem,
    prepare: (path: string) => act('prepare', () => apiPost(path, {})),
    press: (card: WaitingCard) =>
      act(card.id, () => apiPost(`/v1/confirmations/${card.id}/confirm`, { version: card.version })),
    remove: (card: WaitingCard) => act(card.id, () => apiDelete(`/v1/confirmations/${card.id}`)),
    again: (row: DeliveryRow) => act(row.id, () => apiPost(`/v1/deliveries/${row.id}/again`, {})),
    allow: () => act('allow', async () => {
      const back = encodeURIComponent(window.location.pathname)
      const resp = await apiGet<{ auth_url: string }>(`/v1/drive/connect?access=sheets&return_to=${back}`)
      window.location.assign(resp.auth_url)
    }),
  }
}

export type Confirmations = ReturnType<typeof useConfirmations>
