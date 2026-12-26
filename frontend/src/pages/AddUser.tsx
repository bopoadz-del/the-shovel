/* Add a user from the Admin page: POST /v1/admin/users.
 *
 * The person gets an email with a link to choose their own password, so no
 * password is typed or shown here. When the account exists but the email did
 * not go out, the message says what the person can do instead.
 */
import { useState, type FormEvent } from 'react'
import { apiPost, ApiError } from '../lib/api'

type Role = 'user' | 'admin'

interface AddedUser {
  user: { id: string; email: string; display_name: string | null; role: string }
  invitation_sent: boolean
}

export default function AddUser({ onAdded }: { onAdded: () => void }) {
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [role, setRole] = useState<Role>('user')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setMessage(null)
    try {
      const added = await apiPost<AddedUser>('/v1/admin/users', {
        email: email.trim(),
        display_name: name.trim() || null,
        role,
      })
      setMessage(added.invitation_sent
        ? `${added.user.email} was added. An email with a link to choose a password is on its way.`
        : `${added.user.email} was added, but the email did not go out. ` +
          'Ask them to use "Forgot password" on the sign-in page.')
      setEmail('')
      setName('')
      setRole('user')
      onAdded()
    } catch (err) {
      setMessage(err instanceof ApiError ? err.message : 'Could not add the user.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <form className="admin-cta" aria-label="Add a user" onSubmit={(event) => void onSubmit(event)}>
      <label className="admin-drive-importer__label" htmlFor="add-user-email">Email of the person to add</label>
      <input
        id="add-user-email"
        className="admin-drive-search__input"
        type="email"
        required
        maxLength={320}
        value={email}
        onChange={(event) => setEmail(event.target.value)}
      />
      <label className="admin-drive-importer__label" htmlFor="add-user-name">Name (optional)</label>
      <input
        id="add-user-name"
        className="admin-drive-search__input"
        maxLength={200}
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      <label className="admin-drive-importer__label" htmlFor="add-user-role">Role</label>
      <select
        id="add-user-role"
        className="admin-drive-search__input"
        value={role}
        onChange={(event) => setRole(event.target.value as Role)}
      >
        <option value="user">User</option>
        <option value="admin">Admin</option>
      </select>
      <div>
        <button type="submit" className="admin-btn admin-btn--primary" disabled={busy}>
          {busy ? 'Adding…' : 'Add user'}
        </button>
      </div>
      {message && <p role="status">{message}</p>}
    </form>
  )
}
