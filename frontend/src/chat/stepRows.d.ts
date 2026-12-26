export type StepState = 'running' | 'done' | 'needs' | 'failed' | 'unfinished'
export interface StepRow {
  /** The server's id of the call ("2.1"); a key, never shown. */
  call: string
  round: number
  what: string
  found: string
  state: StepState
}
export declare function addStep(rows: StepRow[], evt: Record<string, unknown>): StepRow[]
export declare function closeSteps(rows: StepRow[]): StepRow[]
