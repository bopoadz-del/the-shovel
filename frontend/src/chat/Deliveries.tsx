/* Where an answer went and how that stands, each with the user's press to
 * send it again when the server says it may be. */
import { useState } from 'react'
import { apiPost } from '../lib/api'
import { deliveryWords, type DeliveryRow } from './deliveries.js'
import './Deliveries.css'

interface Props {
  rows: readonly DeliveryRow[]
  onChanged: (row: DeliveryRow) => void
}

function Line({ row, onChanged }: { row: DeliveryRow; onChanged: Props['onChanged'] }) {
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const again = async () => {
    setBusy(true)
    setProblem('')
    try {
      onChanged(await apiPost<DeliveryRow>(`/v1/deliveries/${encodeURIComponent(row.id)}/again`, {}))
    } catch (err) {
      setProblem(err instanceof Error ? err.message : 'It could not be sent.')
    } finally {
      setBusy(false)
    }
  }
  return (
    <li>
      <span>{deliveryWords(row)}</span>
      {row.again && (
        <button type="button" disabled={busy} onClick={() => void again()}>{busy ? 'Sending…' : 'Send again'}</button>
      )}
      {problem && <span role="alert">{problem}</span>}
    </li>
  )
}

export default function Deliveries({ rows, onChanged }: Props) {
  if (!rows.length) return null
  return (
    <ul className="deliveries" aria-label="Where this answer went">
      {rows.map((row) => <Line key={row.id} row={row} onChanged={onChanged} />)}
    </ul>
  )
}
