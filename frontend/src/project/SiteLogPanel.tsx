/* The project's site log: what people on site sent over WhatsApp. Its owner
 * or an admin opens it and shares its link; everyone who can open the project
 * reads it. Nothing is shown while the block is off. */
import { useEffect, useState } from 'react'
import { apiGet, apiPost, apiPut, ApiError } from '../lib/api'
import '../account/whatsapp.css'

interface Sender { id: string; name: string; phone_ending: string | null; phone?: string; state: string }
interface Held { open: boolean; may_change: boolean; url?: string | null; qr?: string | null; senders?: Sender[] }
interface Entry { id: string; sent_at: string; words: string; from: { name: string; phone_ending: string | null } }
interface Entries { count: number; entries: Entry[] }
const message = (err: unknown) => (err instanceof Error ? err.message : String(err))
const who = (s: { name: string; phone_ending: string | null }) =>
  `${s.name || 'No name given'}${s.phone_ending ? ` (…${s.phone_ending})` : ''}`
const when = (utc: string) => new Date(utc).toLocaleString()

export default function SiteLogPanel({ projectId }: { projectId: string }) {
  const [held, setHeld] = useState<Held | null>(null)
  const [log, setLog] = useState<Entries | null>(null)
  const [saving, setSaving] = useState(false)
  const [problem, setProblem] = useState('')
  const path = `/v1/projects/${encodeURIComponent(projectId)}/site-log`

  useEffect(() => {
    let live = true
    Promise.all([apiGet<Held>(path), apiGet<Entries>(`${path}/entries`)])
      .then(([state, entries]) => { if (live) { setHeld(state); setLog(entries) } })
      .catch((err) => { if (live && !(err instanceof ApiError && err.status === 404)) setProblem(message(err)) })
    return () => { live = false }
  }, [path])

  const change = async (ask: () => Promise<Held>) => {
    setSaving(true)
    setProblem('')
    try {
      setHeld(await ask())
    } catch (err) {
      setProblem(message(err))
    } finally {
      setSaving(false)
    }
  }

  if (!held && !problem) return null
  const drawn = held?.qr ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(held.qr)}` : ''
  return (
    <section className="whatsapp whatsapp--project" aria-label="Site log">
      {held?.may_change && (
        <label className="whatsapp__allow">
          <input type="checkbox" role="switch" checked={held.open} disabled={saving}
            onChange={(ev) => void change(() => apiPut<Held>(path, { open: ev.target.checked }))} />
          Take messages from site into this project’s site log
        </label>
      )}
      {held?.may_change && held.open && held.url && (
        <>
          <p className="whatsapp__note">
            Anyone who opens this link in WhatsApp and sends the message it writes can add to the site log. They need
            no account. Each message is kept with the sender’s WhatsApp name and number, and is not verified.
          </p>
          <p><a className="whatsapp__open" href={held.url} target="_blank" rel="noopener noreferrer">{held.url}</a></p>
          {drawn && <img src={drawn} alt="The link as a code to scan" width={164} height={164} />}
          <div className="whatsapp__actions">
            {drawn && <a className="whatsapp__open" href={drawn} download="site-log-link.svg">Download the code</a>}
            <button type="button" disabled={saving}
              onClick={() => void change(() => apiPost<Held>(`${path}/link`, {}))}>
              New link (the old one stops)
            </button>
          </div>
        </>
      )}
      {held?.may_change && (held.senders ?? []).length > 0 && (
        <ul aria-label="Phones that write to it">
          {(held.senders ?? []).map((s) => (
            <li key={s.id}>
              {who(s)}{s.phone ? `, ${s.phone}` : ''}: {s.state}{' '}
              <button type="button" disabled={saving}
                onClick={() => void change(() => apiPut<Held>(
                  `${path}/senders/${encodeURIComponent(s.id)}`, { blocked: s.state !== 'blocked' }))}>
                {s.state === 'blocked' ? 'Unblock' : 'Block'}
              </button>
            </li>
          ))}
        </ul>
      )}
      {held && !held.may_change && (
        <p>{held.open ? 'This project takes messages from site.' : 'This project takes no messages from site.'} Only
          its owner or an admin can change this.</p>
      )}
      {log && log.count > 0 && (
        <>
          <p>Site log: {log.count} {log.count === 1 ? 'entry' : 'entries'}{log.count > log.entries.length
            ? `, the last ${log.entries.length} shown` : ''}. Reports from site, not verified.</p>
          <ol aria-label="Site log entries">
            {log.entries.map((e) => (
              <li key={e.id}><span className="whatsapp__note">{when(e.sent_at)}, {who(e.from)}:</span> {e.words}</li>
            ))}
          </ol>
        </>
      )}
      {problem && <p role="alert">{problem}</p>}
    </section>
  )
}
