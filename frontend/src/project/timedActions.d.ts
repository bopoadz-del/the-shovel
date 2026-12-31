import type { DeliveryRow } from '../chat/deliveries.js'

/** Somewhere outside the page the user has connected. */
export interface Place {
  kind: string
  /** Which one it is; it means nothing to a reader. */
  target: string
  shown: string
}
export interface TimedRun {
  id: string
  state: string
  reason?: string | null
  due_at: string
  due_shown?: string
  conversation_id?: string | null
  deliveries?: DeliveryRow[]
}
export interface TimedItem {
  id: string
  title: string
  question: string
  first_local: string
  repeat_rule: string
  time_zone: string
  state: string
  reason?: string | null
  repeats: string
  next_shown: string | null
  last_run: TimedRun | null
  new_results: number
  deliver_to?: Place[]
}
export declare const WEEKDAYS: [string, string][]
export declare const REPEATS: [string, string][]
export declare function repeatOf(rule: string | null | undefined): { repeat: string; days: string[] }
export declare function ruleOf(repeat: string, days: readonly string[], rule: string): string
export declare function placesTicked(
  deliverTo: readonly Place[] | null | undefined, places: readonly Place[]): string[]
export declare function placesGone(
  deliverTo: readonly Place[] | null | undefined, places: readonly Place[]): Place[]
export declare function goneWords(place: Pick<Place, 'shown'>): string
export declare function withPlaces<T extends object>(
  fields: T, places: readonly Place[], ticked: readonly string[], promised?: readonly Place[], read?: boolean,
): T & { deliver_to?: readonly string[] }
export declare function startOf<T extends { replaces?: string; deliver_to?: readonly Place[] }>(
  start: T, items: readonly TimedItem[] | null): T
export declare function itemWords(item: { state: string }): string
export declare function runWords(run: { state: string }): string
export declare function isOpen(run: { state: string } | null | undefined): boolean
export declare function newResults(items: readonly { new_results?: number }[]): number
