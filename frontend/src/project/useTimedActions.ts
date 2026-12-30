/* The user's timed questions in the open project. Nothing is read while the
 * Scheduler is off. Read again while the page is open: results arrive on
 * their own. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet } from '../lib/api'
import { isOpen, newResults, type TimedItem } from './timedActions.js'

const READ_AGAIN_MS = 60_000
const WHILE_ONE_RUNS_MS = 10_000

export function useTimedActions(projectId: string | undefined, on: boolean) {
  const [held, setHeld] = useState<{ of: string | null; items: TimedItem[] | null; problem: string }>(
    { of: null, items: null, problem: '' })
  const of = on && projectId ? projectId : null
  const ofRef = useRef<string | null>(null)

  const reload = useCallback(async () => {
    if (!of) return
    try {
      const got = await apiGet<{ items: TimedItem[] }>(`/v1/timed-actions?project_id=${encodeURIComponent(of)}`)
      if (ofRef.current === of) setHeld({ of, items: got.items ?? [], problem: '' })
    } catch (err) {
      const problem = err instanceof Error ? err.message : 'The Scheduler could not be read.'
      if (ofRef.current === of) setHeld((was) => ({ of, items: was.of === of ? was.items : null, problem }))
    }
  }, [of])

  useEffect(() => {
    ofRef.current = of
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the read answers later, and sets state then
    void reload()
  }, [of, reload])

  const items = of !== null && held.of === of ? held.items : null
  const running = (items ?? []).some((item) => isOpen(item.last_run))
  useEffect(() => {
    if (!of) return
    const timer = setInterval(() => void reload(), running ? WHILE_ONE_RUNS_MS : READ_AGAIN_MS)
    return () => clearInterval(timer)
  }, [of, running, reload])

  return { items, problem: of !== null && held.of === of ? held.problem : '', reload, newResults: newResults(items ?? []) }
}

export type TimedActions = ReturnType<typeof useTimedActions>
