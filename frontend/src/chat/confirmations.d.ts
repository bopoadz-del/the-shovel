import type { Place } from '../project/timedActions.js'

export interface WaitingCard {
  id: string
  kind: string
  state: 'waiting' | 'working' | 'unknown' | 'failed' | 'done'
  version: string
  message_id?: string | null
  card: {
    title?: string
    /** Label and value, in the order the server gives them. */
    rows?: [string, string][]
    note?: string
    button?: string
    /** The fields the panel's form opens with, when the card can be edited. */
    edit?: Partial<Record<'title' | 'question' | 'first_local' | 'repeat_rule' | 'time_zone' | 'replaces', string>>
      & { deliver_to?: Place[] }
  } | null
  result?: { reason?: string; said?: string } | null
}
export declare function isMoving(card: { state?: string } | null | undefined): boolean
export declare function cardsFor(
  cards: readonly WaitingCard[],
  storedId: string | null,
  shown: readonly string[],
): WaitingCard[]
