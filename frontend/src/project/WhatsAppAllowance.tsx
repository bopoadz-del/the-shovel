/* Whether this project's answers may go over WhatsApp. Its owner or an admin
 * sets it; the server says who may. Nothing is shown while the block is off. */
import { useEffect, useState } from 'react'
import { apiGet, apiPut, ApiError } from '../lib/api'
import '../account/whatsapp.css'

interface Allowance { allowed: boolean; may_change: boolean }
const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

export default function WhatsAppAllowance({ projectId }: { projectId: string }) {
  const [held, setHeld] = useState<Allowance | null>(null)
  const [saving, setSaving] = useState(false)
  const [problem, setProblem] = useState('')
  const path = `/v1/projects/${encodeURIComponent(projectId)}/whatsapp`

  useEffect(() => {
    let live = true
    apiGet<Allowance>(path)
      .then((got) => { if (live) setHeld(got) })
      .catch((err) => { if (live && !(err instanceof ApiError && err.status === 404)) setProblem(message(err)) })
    return () => { live = false }
  }, [path])

  const change = async (allowed: boolean) => {
    setSaving(true)
    setProblem('')
    try {
      setHeld(await apiPut<Allowance>(path, { allowed }))
    } catch (err) {
      setProblem(message(err))
    } finally {
      setSaving(false)
    }
  }

  if (!held && !problem) return null
  return (
    <section className="whatsapp whatsapp--project" aria-label="WhatsApp">
      {held?.may_change && (
        <label className="whatsapp__allow">
          <input type="checkbox" role="switch" checked={held.allowed} disabled={saving}
            onChange={(ev) => void change(ev.target.checked)} />
          Allow this project on WhatsApp
        </label>
      )}
      {held && !held.may_change && (
        <p>
          {held.allowed ? 'This project is allowed on WhatsApp.' : 'This project is not allowed on WhatsApp.'} Only
          its owner or an admin can change this.
        </p>
      )}
      {held && (held.may_change || held.allowed) && (
        <p className="whatsapp__note">
          When this is on, the project’s answers pass through WhatsApp, which Meta runs.
        </p>
      )}
      {problem && <p role="alert">{problem}</p>}
    </section>
  )
}
