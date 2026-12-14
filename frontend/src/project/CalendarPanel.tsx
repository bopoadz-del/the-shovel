/* The project's calendar, as the user sets it: worked weekdays, first day of
 * the week and holidays. It reads the saved profile each time it opens (the
 * chat tool writes the same keys) and nothing is ticked until someone sets it. */
import { useEffect, useState } from 'react'
import { apiGet, apiPut } from '../lib/api'
import {
  DAY_NAMES,
  calendarBody,
  calendarFromProfile,
  monthGrid,
  toggle,
  weekOrder,
  type CalendarFields,
} from './calendarGrid.js'
import './calendar.css'

interface ProfileResponse {
  profile?: Record<string, unknown> | null
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

export default function CalendarPanel({ projectId }: { projectId: string }) {
  const [fields, setFields] = useState<CalendarFields | null>(null)
  const [status, setStatus] = useState('')
  const [saving, setSaving] = useState(false)
  const [month, setMonth] = useState(() => {
    const now = new Date()
    return { year: now.getFullYear(), month: now.getMonth() }
  })
  const path = `/v1/projects/${encodeURIComponent(projectId)}`

  useEffect(() => {
    let cancelled = false
    apiGet<ProfileResponse>(path)
      .then((p) => { if (!cancelled) setFields(calendarFromProfile(p.profile)) })
      .catch((err) => { if (!cancelled) setStatus(message(err)) })
    return () => { cancelled = true }
  }, [path])

  if (!fields) return <p className="calendar__note">{status || 'Loading…'}</p>

  const change = (next: Partial<CalendarFields>) => {
    setFields({ ...fields, ...next })
    setStatus('Not saved yet.')
  }

  const save = async () => {
    setSaving(true)
    try {
      const saved = await apiPut<ProfileResponse>(`${path}/calendar`, calendarBody(fields))
      setFields(calendarFromProfile(saved.profile))
      setStatus('Saved.')
    } catch (err) {
      setStatus(message(err))
    } finally {
      setSaving(false)
    }
  }

  const step = (by: number) => {
    const d = new Date(month.year, month.month + by, 1)
    setMonth({ year: d.getFullYear(), month: d.getMonth() })
  }

  const order = weekOrder(fields.weekStartsOn)
  const weeks = monthGrid(month.year, month.month, fields.weekStartsOn)
  const title = new Date(month.year, month.month, 1)
    .toLocaleDateString('en-GB', { month: 'long', year: 'numeric' })

  return (
    <div className="calendar">
      <fieldset className="calendar__days">
        <legend>Working days{fields.workWeekdays.length ? '' : ' (not set)'}</legend>
        {(order ?? DAY_NAMES.map((_, i) => i)).map((day) => (
          <label key={day}>
            <input
              type="checkbox"
              checked={fields.workWeekdays.includes(day)}
              onChange={() => change({ workWeekdays: toggle(fields.workWeekdays, day) })}
            />
            {DAY_NAMES[day]}
          </label>
        ))}
      </fieldset>

      <label className="calendar__first">
        First day of the week
        <select
          value={fields.weekStartsOn ?? ''}
          onChange={(ev) => change({
            weekStartsOn: ev.target.value === '' ? null : Number(ev.target.value),
          })}
        >
          <option value="">not set</option>
          {DAY_NAMES.map((name, i) => <option key={name} value={i}>{name}</option>)}
        </select>
      </label>

      <div className="calendar__holidays">
        <p>Holidays</p>
        {order && weeks ? (
          <>
            <div className="calendar__month">
              <button type="button" onClick={() => step(-1)} aria-label="Previous month">‹</button>
              <span>{title}</span>
              <button type="button" onClick={() => step(1)} aria-label="Next month">›</button>
            </div>
            <table className="calendar__grid">
              <thead>
                <tr>{order.map((day) => <th key={day}>{DAY_NAMES[day]}</th>)}</tr>
              </thead>
              <tbody>
                {weeks.map((week, w) => (
                  <tr key={w}>
                    {week.map((date, i) => (
                      <td key={date ?? i}>
                        {date && (
                          <button
                            type="button"
                            aria-label={date}
                            aria-pressed={fields.holidays.includes(date)}
                            onClick={() => change({ holidays: toggle(fields.holidays, date) })}
                          >
                            {Number(date.slice(8))}
                          </button>
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <p className="calendar__note">Choose the first day of the week to pick dates.</p>
        )}
        {fields.holidays.length ? (
          <ul>
            {fields.holidays.map((date) => (
              <li key={date}>
                {date}
                <button
                  type="button"
                  aria-label={`Remove ${date}`}
                  onClick={() => change({ holidays: toggle(fields.holidays, date) })}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="calendar__note">None listed.</p>
        )}
      </div>

      <div className="calendar__save">
        <button type="button" onClick={() => void save()} disabled={saving}>Save</button>
        <span role="status">{status}</span>
      </div>
    </div>
  )
}
