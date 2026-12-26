/* ConfirmCard — what will be written for the user, whole, with the one button
 * that does it, and under it what was sent and whether it arrived. */
import { ExternalLink } from 'lucide-react'
import { cardLines, deliveryWords, isMoving, rowsFor, sheetLink } from './confirmations.js'
import type { DeliveryRow, WaitingCard } from './confirmations.js'
import type { Confirmations } from './useConfirmations'
import './ConfirmCard.css'

function Waiting({ row, held }: { row: WaitingCard; held: Confirmations }) {
  const busy = held.busy !== null
  if (row.state !== 'waiting') {
    return (
      <div className="confirm-card confirm-card--sent" role="status">
        <span>{isMoving(row) ? 'Writing the sheet…' : row.result?.reason ?? 'It is not known whether this finished.'}</span>
        {!isMoving(row) && (
          <button type="button" className="confirm-card__no" disabled={busy} onClick={() => void held.remove(row)}>
            Remove
          </button>
        )}
      </div>
    )
  }
  return (
    <section className="confirm-card" aria-label={row.card?.title ?? 'Confirm'}>
      <p className="confirm-card__title">{row.card?.title}</p>
      <p className="confirm-card__name" dir="auto">{row.card?.name}</p>
      <ul className="confirm-card__lines">
        {cardLines(row.card).map((line) => <li key={line} dir="auto">{line}</li>)}
      </ul>
      <div className="confirm-card__actions">
        {held.mayWrite ? (
          <button type="button" className="confirm-card__go" disabled={busy} onClick={() => void held.press(row)}>
            {held.busy === row.id ? 'Writing…' : row.card?.button ?? 'Confirm'}
          </button>
        ) : (
          <button type="button" className="confirm-card__go" disabled={busy} onClick={() => void held.allow()}>
            Allow Google Sheets
          </button>
        )}
        <button type="button" className="confirm-card__no" disabled={busy} onClick={() => void held.remove(row)}>
          Remove
        </button>
      </div>
    </section>
  )
}

function Sent({ row, held }: { row: DeliveryRow; held: Confirmations }) {
  const link = row.state === 'sent' ? sheetLink(row.url) : null
  return (
    <div className="confirm-card confirm-card--sent" role="status">
      {link ? (
        <a href={link} target="_blank" rel="noopener noreferrer">
          Open the Google Sheet <ExternalLink size={13} aria-hidden="true" />
        </a>
      ) : (
        <span>{isMoving(row) ? 'Writing the sheet…' : row.reason ?? deliveryWords(row)}</span>
      )}
      {row.again && (
        <button type="button" className="confirm-card__no" disabled={held.busy !== null}
          onClick={() => void held.again(row)}>
          {held.busy === row.id ? 'Writing…' : 'Write it again'}
        </button>
      )}
    </div>
  )
}

interface Props {
  held: Confirmations
  storedId: string | null
  /** The stored ids of the answers on the page. */
  shown: readonly string[]
  /** Why the trip to Google did not end in the permission, once. */
  notAllowed?: string | null
}

export default function ConfirmCards({ held, storedId, shown, notAllowed }: Props) {
  const { cards, deliveries } = rowsFor(held.cards, held.deliveries, storedId, shown)
  const waits = held.cards.some((c) => c.state === 'waiting')
  const said = storedId === null ? held.problem ?? (waits && !held.mayWrite ? notAllowed : null) : null
  if (!cards.length && !deliveries.length && !said) return null
  return (
    <div className="confirm-cards">
      {cards.map((row) => <Waiting key={row.id} row={row} held={held} />)}
      {deliveries.map((row) => <Sent key={row.id} row={row} held={held} />)}
      {said && <p className="confirm-cards__problem" role="alert">{said}</p>}
    </div>
  )
}
