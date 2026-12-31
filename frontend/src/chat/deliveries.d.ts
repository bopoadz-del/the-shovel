export interface DeliveryRow {
  id: string
  kind: string
  state: string
  reason?: string | null
  /** The user may have it sent once more. */
  again: boolean
  message_id?: string | null
}
export declare function deliveryWords(row: Pick<DeliveryRow, 'kind' | 'state' | 'reason'>): string
export declare function nextReadIn(rows: readonly { state: string }[], quiet: number): number | null
export declare function isSame(
  rows: readonly Pick<DeliveryRow, 'id' | 'state' | 'again'>[], now: readonly Pick<DeliveryRow, 'id' | 'state' | 'again'>[]): boolean
export declare function deliveriesOf<T extends { message_id?: string | null }>(rows: readonly T[], storedId: string): T[]
export declare function withRow<T extends { id: string }>(rows: readonly T[], now: T): T[]
