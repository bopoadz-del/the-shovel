export interface WaitingCard {
  id: string
  kind: string
  state: 'waiting' | 'working' | 'unknown' | 'failed' | 'done'
  version: string
  message_id?: string | null
  card: {
    title?: string
    name?: string
    account?: string
    tabs?: string[]
    rows?: number
    text_cells?: number
    note?: string
    button?: string
    message_id?: string | null
  } | null
  result?: { reason?: string } | null
}
export interface DeliveryRow {
  id: string
  kind: string
  state: 'waiting' | 'writing' | 'sent' | 'failed' | 'unknown'
  message_id: string | null
  url: string | null
  reason: string | null
  again: boolean
}
export declare const GOOGLE_SHEET: string
export declare function isMoving(item: { state?: string } | null | undefined): boolean
export declare function rowsFor(
  cards: readonly WaitingCard[],
  deliveries: readonly DeliveryRow[],
  storedId: string | null,
  shown: readonly string[],
): { cards: WaitingCard[]; deliveries: DeliveryRow[] }
export declare function cardLines(card: WaitingCard['card']): string[]
export declare function deliveryWords(row: { state?: string } | null | undefined): string
export declare function sheetLink(url: unknown): string | null
