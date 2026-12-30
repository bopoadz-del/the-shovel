export interface TimedRun {
  id: string
  state: string
  reason?: string | null
  due_at: string
  due_shown?: string
  conversation_id?: string | null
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
}
export declare const WEEKDAYS: [string, string][]
export declare const REPEATS: [string, string][]
export declare function repeatOf(rule: string | null | undefined): { repeat: string; days: string[] }
export declare function ruleOf(repeat: string, days: readonly string[], rule: string): string
export declare function itemWords(item: { state: string }): string
export declare function runWords(run: { state: string }): string
export declare function isOpen(run: { state: string } | null | undefined): boolean
export declare function newResults(items: readonly { new_results?: number }[]): number
