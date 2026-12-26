/* The steps of an answer, one row per call, shown under it: open while the
 * answer is being worked out, folded once it has ended. Display only -- the
 * words of a row are the server's (stepRows.js), as sent.
 *
 * The panel sits inside the conversation's live region, so a new row is read
 * out as it arrives. The count is therefore told only at the end: a heading
 * that changed with every row would be read out again each time. */
import type { StepRow, StepState } from './stepRows'
import './StepsPanel.css'

interface Props {
  steps: StepRow[]
  streaming: boolean
}

const STATE_WORDS: Record<StepState, string> = {
  running: 'working',
  done: 'done',
  needs: 'needs an input',
  failed: 'did not work',
  unfinished: 'not finished',
}

export default function StepsPanel({ steps, streaming }: Props) {
  if (steps.length === 0) return null
  return (
    <details className="steps-panel" data-testid="steps-panel" open={streaming}>
      <summary className="steps-panel__summary">
        {streaming ? 'Steps so far. Results here are not final.' : `Steps taken: ${steps.length}`}
      </summary>
      <ol className="steps-panel__list">
        {steps.map((s) => (
          <li key={s.call} className={`steps-panel__row steps-panel__row--${s.state}`} data-testid="step-row" data-state={s.state}>
            <div className="steps-panel__head">
              {s.round > 0 && <span className="steps-panel__round">Round {s.round}</span>}{' '}
              <span className="steps-panel__mark">{STATE_WORDS[s.state]}</span>
            </div>
            <div className="steps-panel__what">{s.what}</div>
            {s.found && <div className="steps-panel__found">{s.found}</div>}
          </li>
        ))}
      </ol>
    </details>
  )
}
