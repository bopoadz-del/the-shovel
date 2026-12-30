/* The cards of the open chat. Nothing is read while no block that puts up
 * cards is on. The cards live on the server, so one survives a reload. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiDelete, apiGet, apiPost } from '../lib/api'
import { isMoving } from './confirmations.js'
import type { WaitingCard } from './confirmations.js'

/** How often a card that is being done is read again. */
const READ_AGAIN_MS = 4000

interface Held { chat: string | null; cards: WaitingCard[] }
const NOTHING: Held = { chat: null, cards: [] }

/** `answering`: a turn is running; the cards are read when it ends. */
export function useConfirmations(conversationId: string | null, on: boolean, answering: boolean) {
  const [held, setHeld] = useState<Held>(NOTHING)
  const [busy, setBusy] = useState<string | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const chatRef = useRef<string | null>(null)
  const chat = on ? conversationId : null

  const read = useCallback(async () => {
    if (!chat) return
    try {
      const got = await apiGet<{ confirmations: WaitingCard[] }>(
        `/v1/confirmations?conversation_id=${encodeURIComponent(chat)}`)
      if (chatRef.current === chat) setHeld({ chat, cards: got.confirmations ?? [] })
    } catch (err) {
      // What is on the page stays; the next read tries again.
      if (chatRef.current === chat) setProblem(err instanceof Error ? err.message : 'The cards could not be read.')
    }
  }, [chat])

  useEffect(() => {
    chatRef.current = chat
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the read answers later, and sets state then
    if (!answering) void read()
  }, [chat, answering, read])

  const cards = chat !== null && held.chat === chat ? held.cards : NOTHING.cards
  const moving = cards.some(isMoving)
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
    cards,
    busy,
    problem,
    press: (card: WaitingCard) =>
      act(card.id, () => apiPost(`/v1/confirmations/${card.id}/confirm`, { version: card.version })),
    remove: (card: WaitingCard) => act(card.id, () => apiDelete(`/v1/confirmations/${card.id}`)),
  }
}

export type Confirmations = ReturnType<typeof useConfirmations>
