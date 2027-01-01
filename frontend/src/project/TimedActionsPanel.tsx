/* The Scheduler: the user's own questions, asked again at set times. Each
 * result is its own chat. Save here is the user's press, so nothing else is
 * asked; the next times are worked out by the server before it. */
import { useEffect, useRef, useState } from 'react'
import { apiDelete, apiGet, apiPost, apiPut } from '../lib/api'
import { browserZone } from '../chat/blocks'
import Deliveries from '../chat/Deliveries'
import { isSame, nextReadIn, withRow, type DeliveryRow } from '../chat/deliveries.js'
import {
  REPEATS, WEEKDAYS, goneWords, isOpen, itemWords, placesGone, placesTicked, repeatOf, ruleOf, runWords, startOf, withPlaces,
  type Place, type TimedItem, type TimedRun,
} from './timedActions.js'
import type { TimedActions } from './useTimedActions'
import './timedActions.css'

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))
const PREVIEW_AFTER_MS = 300

interface Fields { title: string; question: string; first_local: string; repeat_rule: string; time_zone: string }
type Start = Partial<Fields> & { replaces?: string; deliver_to?: readonly Place[] }

interface FormProps {
  projectId: string
  start: Start
  places: readonly Place[]
  /** The places were read: before that, none of them says nothing. */
  placesRead: boolean
  onDone: (saved: boolean) => void
}

function Form({ projectId, start, places, placesRead, onDone }: FormProps) {
  const [fields, setFields] = useState<Fields>({
    title: start.title ?? '', question: start.question ?? '', first_local: start.first_local ?? '',
    repeat_rule: start.repeat_rule ?? '', time_zone: start.time_zone || browserZone(),
  })
  const [repeat, setRepeat] = useState(() => repeatOf(start.repeat_rule))
  const [upcoming, setUpcoming] = useState<{ times: string[]; problem: string }>({ times: [], problem: '' })
  const [problem, setProblem] = useState('')
  const [saving, setSaving] = useState(false)
  // Null until the user ticks one: the places may be read after the form opens.
  const [chosen, setChosen] = useState<string[] | null>(null)
  const ticked = chosen ?? placesTicked(start.deliver_to, places)
  const item = start.replaces || null

  const change = (next: Partial<Fields>) => setFields((was) => ({ ...was, ...next }))
  const setRule = (next: { repeat: string; days: string[] }) => {
    setRepeat(next)
    change({ repeat_rule: ruleOf(next.repeat, next.days, start.repeat_rule ?? '') })
  }

  const { first_local, repeat_rule, time_zone } = fields
  useEffect(() => {
    if (!first_local || !time_zone) return
    let live = true
    const timer = setTimeout(() => {
      apiPost<{ shown: string[] }>('/v1/timed-actions/preview', { first_local, repeat_rule, time_zone, id: item })
        .then((got) => { if (live) setUpcoming({ times: got.shown, problem: '' }) })
        .catch((err) => { if (live) setUpcoming({ times: [], problem: message(err) }) })
    }, PREVIEW_AFTER_MS)
    return () => { live = false; clearTimeout(timer) }
  }, [first_local, repeat_rule, time_zone, item])

  const save = async () => {
    setSaving(true)
    setProblem('')
    const saved = withPlaces(fields, places, ticked, start.deliver_to, placesRead)
    try {
      if (item) await apiPut(`/v1/timed-actions/${encodeURIComponent(item)}`, saved)
      else await apiPost('/v1/timed-actions', { ...saved, project_id: projectId })
      onDone(true)
    } catch (err) {
      setProblem(message(err))
      setSaving(false)
    }
  }

  const choices = repeat.repeat === 'other' || repeatOf(start.repeat_rule).repeat === 'other'
    ? [...REPEATS, ['other', start.repeat_rule ?? '']] : REPEATS
  return (
    <form className="timed__form" onSubmit={(ev) => { ev.preventDefault(); void save() }}>
      <label>
        Title
        <input value={fields.title} dir="auto" maxLength={120} onChange={(ev) => change({ title: ev.target.value })} />
      </label>
      <label>
        Question
        <textarea value={fields.question} dir="auto" rows={4} maxLength={4000}
          onChange={(ev) => change({ question: ev.target.value })} />
      </label>
      <p className="timed__note">
        Each time, this is asked on its own in a new chat. It can read the project’s documents, not files
        attached to a chat.
      </p>
      <label>
        First time
        <input type="datetime-local" value={fields.first_local}
          onChange={(ev) => change({ first_local: ev.target.value })} />
      </label>
      <label>
        Repeats
        <select value={repeat.repeat} onChange={(ev) => setRule({ repeat: ev.target.value, days: repeat.days })}>
          {choices.map(([value, words]) => <option key={value} value={value}>{words}</option>)}
        </select>
      </label>
      {repeat.repeat === 'weekly' && (
        <fieldset className="timed__days">
          <legend>On (none ticked: the day of the first time)</legend>
          {WEEKDAYS.map(([code, name]) => (
            <label key={code}>
              <input type="checkbox" checked={repeat.days.includes(code)}
                onChange={() => setRule({
                  repeat: 'weekly',
                  days: repeat.days.includes(code) ? repeat.days.filter((d) => d !== code) : [...repeat.days, code],
                })} />
              {name}
            </label>
          ))}
        </fieldset>
      )}
      <label>
        Time zone
        <input value={fields.time_zone} onChange={(ev) => change({ time_zone: ev.target.value })} />
      </label>
      <p className="timed__note" role="status">
        {!first_local ? 'Choose the first time.'
          : upcoming.problem || (upcoming.times.length ? `Next: ${upcoming.times.join(' · ')}` : '')}
      </p>
      {places.length > 0 && (
        <fieldset className="timed__days">
          <legend>Also send each result to</legend>
          {places.map((place) => (
            <label key={place.kind}>
              <input type="checkbox" checked={ticked.includes(place.kind)}
                onChange={() => setChosen(ticked.includes(place.kind)
                  ? ticked.filter((kind) => kind !== place.kind) : [...ticked, place.kind])} />
              {place.shown}
            </label>
          ))}
        </fieldset>
      )}
      {placesRead && placesGone(start.deliver_to, places).map((place) => (
        <p key={`${place.kind}:${place.target}`} className="timed__note timed__gone">Results are {goneWords(place)}.</p>
      ))}
      <div className="timed__actions">
        <button type="submit" disabled={saving}>Save and start</button>
        <button type="button" disabled={saving} onClick={() => onDone(false)}>Cancel</button>
      </div>
      {problem && <p role="alert">{problem}</p>}
    </form>
  )
}

const sentOf = (runs: readonly TimedRun[]) => runs.flatMap((run) => run.deliveries ?? [])

function Results({ item, onOpenChat }: { item: TimedItem; onOpenChat: (chat: string) => void }) {
  const [runs, setRuns] = useState<TimedRun[] | null>(null)
  const [problem, setProblem] = useState('')
  const [turn, setTurn] = useState(0)
  // How many reads in a row said nothing new of where the results went.
  const [quiet, setQuiet] = useState(0)
  const shown = useRef<DeliveryRow[]>([])
  const latest = `${item.last_run?.id}:${item.last_run?.state}`
  useEffect(() => {
    let live = true
    apiGet<{ runs: TimedRun[] }>(`/v1/timed-actions/${encodeURIComponent(item.id)}/runs`)
      .then((got) => {
        if (!live) return
        const now = sentOf(got.runs)
        setQuiet((n) => (isSame(shown.current, now) ? n + 1 : 0))
        shown.current = now
        setRuns(got.runs)
      })
      .catch((err) => {
        if (!live) return
        setProblem(message(err))
        setQuiet((n) => n + 1)
      })
    return () => { live = false }
  }, [item.id, latest, turn])
  const next = nextReadIn(sentOf(runs ?? []), quiet)
  useEffect(() => {
    if (next === null) return
    const timer = setTimeout(() => setTurn((n) => n + 1), next)
    return () => clearTimeout(timer)
  }, [next, quiet, runs])
  if (!runs) return <p className="timed__note">{problem || 'Loading…'}</p>
  if (!runs.length) return <p className="timed__note">It has not run yet.</p>
  return (
    <ul className="timed__runs">
      {runs.map((run) => (
        <li key={run.id}>
          <span>{run.due_shown}</span>
          <span>{runWords(run)}{run.reason ? `: ${run.reason}` : ''}</span>
          {run.conversation_id && !isOpen(run) ? (
            <button type="button" onClick={() => onOpenChat(run.conversation_id ?? '')}>Open</button>
          ) : null}
          <Deliveries rows={run.deliveries ?? []} onChanged={(row) => setRuns((was) => (was ?? []).map((r) => (
            r.id === run.id ? { ...r, deliveries: withRow(r.deliveries ?? [], row) } : r)))} />
        </li>
      ))}
    </ul>
  )
}

interface Props {
  projectId: string
  held: TimedActions
  /** The fields of a chat's card, when the panel opens to edit it. */
  start?: Start
  onSaved?: () => void
  onOpenChat: (conversationId: string) => void
}

export default function TimedActionsPanel({ projectId, held, start, onSaved, onOpenChat }: Props) {
  const [form, setForm] = useState<{ start: Start; fromCard: boolean } | null>(
    start ? { start, fromCard: true } : null)
  const [results, setResults] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')

  const act = async (ask: () => Promise<unknown>) => {
    setBusy(true)
    setProblem('')
    try {
      await ask()
    } catch (err) {
      setProblem(message(err))
    } finally {
      await held.reload()
      setBusy(false)
    }
  }
  const path = (item: TimedItem, what = '') => `/v1/timed-actions/${encodeURIComponent(item.id)}${what}`

  if (form) {
    return (
      <Form
        projectId={projectId}
        start={startOf(form.start, held.items)}
        places={held.places}
        placesRead={held.items !== null}
        onDone={(saved) => {
          setForm(null)
          if (saved) {
            if (form.fromCard) onSaved?.()
            void held.reload()
          }
        }}
      />
    )
  }
  if (!held.items) return <p className="timed__note">{held.problem || 'Loading…'}</p>
  return (
    <div className="timed">
      {held.items.length ? (
        <ul className="timed__items">
          {held.items.map((item) => {
            const gone = placesGone(item.deliver_to, held.places)
            const going = (item.deliver_to ?? []).filter((p) => !gone.includes(p))
            return (
            <li key={item.id}>
              <p className="timed__title" dir="auto">
                {item.title}{item.new_results ? <span className="timed__new">{item.new_results} new</span> : null}
              </p>
              <p dir="auto" className="timed__question">{item.question}</p>
              <p className="timed__note">
                {itemWords(item)}{item.reason ? `: ${item.reason}` : ''} · {item.repeats}
                {item.next_shown ? ` · next ${item.next_shown} (${item.time_zone})` : ''}
                {going.length ? ` · also sent to ${going.map((p) => p.shown).join(' and ')}` : ''}
                {gone.map((p) => ` · ${goneWords(p)}`)}
                {isOpen(item.last_run) && item.last_run ? ` · ${runWords(item.last_run)}` : ''}
              </p>
              <div className="timed__actions">
                <button type="button" aria-expanded={results === item.id} disabled={busy} onClick={() => {
                  if (results === item.id) { setResults(null); return }
                  setResults(item.id)
                  if (item.new_results) void act(() => apiPost(path(item, '/seen'), {}))
                }}>Results</button>
                <button type="button" disabled={busy}
                  onClick={() => void act(() => apiPost(path(item, '/run'), {}))}>Run now</button>
                <button type="button" disabled={busy}
                  onClick={() => setForm({ start: { ...item, replaces: item.id }, fromCard: false })}>Edit</button>
                {item.state === 'on' ? (
                  <button type="button" disabled={busy}
                    onClick={() => void act(() => apiPost(path(item, '/pause'), {}))}>Pause</button>
                ) : item.state !== 'done' ? (
                  <button type="button" disabled={busy}
                    onClick={() => void act(() => apiPost(path(item, '/start'), {}))}>Start</button>
                ) : null}
                <button type="button" disabled={busy} onClick={() => {
                  if (window.confirm(`Delete "${item.title}"? Its results stay in your chats.`)) {
                    void act(() => apiDelete(path(item)))
                  }
                }}>Delete</button>
              </div>
              {results === item.id && <Results item={item} onOpenChat={onOpenChat} />}
            </li>
            )
          })}
        </ul>
      ) : (
        <p className="timed__note">Nothing is set. Add a question here, or ask for one in the chat.</p>
      )}
      <div className="timed__actions">
        <button type="button" onClick={() => setForm({ start: {}, fromCard: false })}>Add a question</button>
      </div>
      {(problem || held.problem) && <p role="alert">{problem || held.problem}</p>}
    </div>
  )
}
