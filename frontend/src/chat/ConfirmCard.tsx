/* ConfirmCard — what will be done for the user, whole, with the one button
 * that does it. Every word on it is the server's. */
import { cardsFor, isMoving } from './confirmations.js'
import type { WaitingCard } from './confirmations.js'
import type { Confirmations } from './useConfirmations'
import './ConfirmCard.css'

interface CardProps {
  row: WaitingCard
  held: Confirmations
  onEdit?: (row: WaitingCard) => void
}

function Card({ row, held, onEdit }: CardProps) {
  const busy = held.busy !== null
  if (row.state !== 'waiting') {
    return (
      <div className="confirm-card" role="status">
        {isMoving(row) ? 'Working…'
          : row.result?.said ?? row.result?.reason ?? 'It is not known whether this finished.'}
      </div>
    )
  }
  return (
    <section className="confirm-card" aria-label={row.card?.title ?? 'Confirm'}>
      <p className="confirm-card__title" dir="auto">{row.card?.title}</p>
      <dl className="confirm-card__rows">
        {(row.card?.rows ?? []).map(([label, value]) => (
          <div key={`${label}: ${value}`}>
            <dt>{label}</dt>
            <dd dir="auto">{value}</dd>
          </div>
        ))}
      </dl>
      {row.card?.note ? <p className="confirm-card__note">{row.card.note}</p> : null}
      <div className="confirm-card__actions">
        <button type="button" className="confirm-card__go" disabled={busy} onClick={() => void held.press(row)}>
          {held.busy === row.id ? 'Working…' : row.card?.button ?? 'Confirm'}
        </button>
        {row.card?.edit && onEdit ? (
          <button type="button" disabled={busy} onClick={() => onEdit(row)}>Edit</button>
        ) : null}
        <button type="button" disabled={busy} onClick={() => void held.remove(row)}>Remove</button>
      </div>
    </section>
  )
}

interface Props {
  held: Confirmations
  storedId: string | null
  /** The stored ids of the answers on the page. */
  shown: readonly string[]
  onEdit?: (row: WaitingCard) => void
}

export default function ConfirmCards({ held, storedId, shown, onEdit }: Props) {
  const cards = cardsFor(held.cards, storedId, shown)
  const said = storedId === null ? held.problem : null
  if (!cards.length && !said) return null
  return (
    <div className="confirm-cards">
      {cards.map((row) => <Card key={row.id} row={row} held={held} onEdit={onEdit} />)}
      {said && <p className="confirm-cards__problem" role="alert">{said}</p>}
    </div>
  )
}
