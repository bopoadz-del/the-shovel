/* Archived projects on the Admin page, each with a permanent delete.
 *   GET  /v1/admin/projects/archived      → the list, with document counts
 *   POST /v1/admin/projects/{id}/purge    → files, index, chats and rows go
 * There is no undo, so the button first opens a field in the page and the
 * delete runs only once the project's exact name is typed in it. */
import { useCallback, useEffect, useState } from 'react'
import { Archive } from 'lucide-react'
import { apiGet, apiPost } from '../lib/api'

interface ArchivedProject {
  id: string
  name: string
  documents: number
  protected: boolean
}

interface PurgeAnswer {
  documents_removed: number
  files_removed: number
  files_not_removed: { file: string; reason: string }[]
}

function count(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? '' : 's'}`
}

/** What has to be typed: the name, or the id of a project without one. */
function confirmWord(p: ArchivedProject): string {
  return p.name.trim() || p.id
}

export default function ArchivedProjects() {
  const [projects, setProjects] = useState<ArchivedProject[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState<string | null>(null)
  const [left, setLeft] = useState<PurgeAnswer['files_not_removed']>([])
  const [armedId, setArmedId] = useState<string | null>(null)
  const [typed, setTyped] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      const answer = await apiGet<{ archived: ArchivedProject[] }>('/v1/admin/projects/archived')
      setProjects(answer.archived)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the archived projects.')
    }
  }, [])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load()
  }, [load])

  const arm = (id: string | null) => { setArmedId(id); setTyped('') }

  const purge = async (p: ArchivedProject) => {
    arm(null)
    setBusyId(p.id)
    setError(null)
    setDone(null)
    setLeft([])
    try {
      const answer = await apiPost<PurgeAnswer>(`/v1/admin/projects/${encodeURIComponent(p.id)}/purge`, {})
      setDone(`"${confirmWord(p)}" is permanently deleted: ` +
        `${count(answer.documents_removed, 'document')}, ${count(answer.files_removed, 'file')}.`)
      setLeft(answer.files_not_removed)
    } catch (err) {
      setError(`"${confirmWord(p)}" was not fully deleted: ` +
        `${err instanceof Error ? err.message : 'no answer'}. If it is still listed, delete it again to finish.`)
    }
    await load()
    setBusyId(null)
  }

  return (
    <section className="admin-section" aria-labelledby="archived-projects-title">
      <header className="admin-section__head">
        <Archive size={16} />
        <h2 className="admin-section__title" id="archived-projects-title">Archived projects</h2>
        <button
          type="button"
          className="admin-btn admin-btn--ghost admin-btn--small"
          style={{ marginLeft: 'auto' }}
          disabled={busyId !== null}
          onClick={() => { setError(null); void load() }}
        >
          Refresh
        </button>
      </header>
      <p className="admin-section__hint">
        Projects somebody archived. Their files are still stored. A permanent delete removes
        the files, chats and records of the project, and cannot be undone.
      </p>

      {error && <p className="admin-alert" role="alert">{error}</p>}
      {done && <p className="admin-flash" role="status">{done}</p>}
      {left.length > 0 && (
        <div className="admin-alert" role="alert">
          <p>{count(left.length, 'file')} could not be removed from the server:</p>
          <ul>{left.map((f) => <li key={f.file}>{f.file}: {f.reason}</li>)}</ul>
        </div>
      )}
      {!projects && !error && <p className="admin-loading">Loading…</p>}
      {projects?.length === 0 && <p className="admin-empty">No archived projects.</p>}

      {projects && projects.length > 0 && (
        <table className="admin-corpus">
          <thead>
            <tr>
              <th>Project</th>
              <th className="num">Documents</th>
              <th className="num">Actions</th>
            </tr>
          </thead>
          <tbody>
            {projects.map((p) => (
              <tr key={p.id}>
                <td>
                  {p.name}
                  <span className="admin-corpus__pid mono">{p.id}</span>
                </td>
                <td className="num">{p.documents}</td>
                <td className="num">
                  <div className="admin-corpus__actions">
                    {p.protected ? (
                      <span>Shared library, cannot be deleted</span>
                    ) : armedId === p.id ? (
                      <>
                        <input
                          type="text"
                          className="admin-corpus__confirm-input"
                          placeholder={p.name.trim() ? 'Type the project name' : 'Type the project id'}
                          aria-label={`Type ${confirmWord(p)} to confirm the permanent delete`}
                          value={typed}
                          autoFocus
                          onChange={(e) => setTyped(e.target.value)}
                        />
                        <button
                          type="button"
                          className="admin-btn admin-btn--danger admin-btn--small"
                          disabled={typed.trim() !== confirmWord(p)}
                          onClick={() => void purge(p)}
                        >
                          Delete forever
                        </button>
                        <button
                          type="button"
                          className="admin-btn admin-btn--ghost admin-btn--small"
                          onClick={() => arm(null)}
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="admin-btn admin-btn--danger admin-btn--small"
                        disabled={busyId !== null}
                        onClick={() => arm(p.id)}
                      >
                        {busyId === p.id ? 'Deleting…' : 'Delete permanently'}
                      </button>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
