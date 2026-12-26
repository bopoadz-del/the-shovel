export declare const INTERRUPTED_MESSAGE: string
export declare const STOPPED_MESSAGE: string
export declare function stoppedBubbleContent(content: string): string
export declare function brokenOffBubble(
  bubble: { content?: string; error?: boolean; brokeOff?: string },
  message: string,
): { content?: string; error?: boolean; brokeOff?: string }
export declare function isUnstoredBrokenAnswer(bubble: { brokeOff?: string; ended?: string; storedId?: string }): boolean
export declare function isInterruptedStream(streamEnded: boolean, content: string): boolean
export declare function answerFollowsLastUserRow(rows: ReadonlyArray<{ role: string }> | null | undefined, minUserRows?: number): boolean
export declare const STORED_ANSWER_POLL_MS: number
export declare const STORED_ANSWER_MAX_WAIT_MS: number
export declare function waitForStoredAnswer<R extends { role: string }>(opts: {
  fetchRows: () => Promise<R[] | null | undefined>
  shouldStop: () => boolean
  sleep: (ms: number) => Promise<void>
  minUserRows?: number
  intervalMs?: number
  maxWaitMs?: number
  inFlight?: () => boolean
}): Promise<R[] | null>
export declare const STILL_RUNNING_MESSAGE: string
export declare function reopenedSession<R extends { role: string }>(
  rows: ReadonlyArray<R> | null | undefined,
  turn: { running?: boolean; question?: string | null } | null | undefined,
): { rows: Array<R | { role: 'user'; content: string }>; waiting: 'running' | 'stored' | null; userRows: number }
