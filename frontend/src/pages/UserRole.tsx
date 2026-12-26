/* One account's role in the Admin page's Users list, and the button that
 * changes it: POST /v1/admin/users/{id}/role. An admin's own row has no
 * button, so the people who can open this page never lock themselves out. */
import { useState } from 'react'
import { apiPost, ApiError } from '../lib/api'

interface UserRoleProps {
  account: { id: string; email: string; role: string }
  isSelf: boolean
  onChanged: () => void
}

export default function UserRole({ account, isSelf, onChanged }: UserRoleProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const next = account.role === 'admin' ? 'user' : 'admin'

  const change = async () => {
    const question = next === 'admin'
      ? `Make ${account.email} an admin? They will be able to add people and change every project.`
      : `Take admin rights away from ${account.email}?`
    if (!window.confirm(question)) return
    setBusy(true)
    setError(null)
    try {
      await apiPost(`/v1/admin/users/${encodeURIComponent(account.id)}/role`, { role: next })
      onChanged()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not change the role.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <span>{account.role}</span>{' '}
      {!isSelf && (
        <button type="button" className="admin-btn" disabled={busy} onClick={() => void change()}>
          {next === 'admin' ? 'Make admin' : 'Remove admin'}
        </button>
      )}
      {error && <p className="admin-alert" role="alert">{error}</p>}
    </>
  )
}
