/* WhyThisAnswer — per-figure provenance for the latest assistant answer.
 *
 * Lives in the RightPanel's Sources tab, beneath SourcesList. Data shape comes
 * verbatim from the SSE `end` event's `provenance` list (S-12a), which the
 * backend builds in app.agents.citation_provenance.figure_provenance. Each
 * entry says WHERE a number in the answer came from:
 *   • a calculator run — with its envelope badge (certified kernel / reference
 *     data / estimated), the standard it states, and the inputs it used, each
 *     input carrying WHERE its value came from (S-12b);
 *   • the operator's own words;
 *   • a retrieved document chunk.
 * A figure with none of these is listed too, with the backend's own words that
 * no source was found, or which source the working names that does not hold it.
 * The marks are for the reader: the answer itself is never changed by them.
 *
 * No fetching here, and no internal identifiers reach the screen: the badge
 * renders a fixed vocabulary, the formula name is humanised + guarded, and an
 * input's source is a plain word ("your words" / "project data" / "document" /
 * "unresolved"). A chunk id is never shown.
 */
import { useState } from 'react'
import { Calculator, FileText, MessageSquare } from 'lucide-react'
import type { CitedSource } from './SourcesList'
import { textLeaksInternalCode } from './userFacingText'
import { saidInAnswerWords, saidInChat, saidInInputWords } from './blocks'
import { originWords } from './workingSheet'
import './WhyThisAnswer.css'

/** One calculator input and where its value came from (S-12a/S-12b). */
export interface ProvenanceInput {
  name: string
  value: unknown
  unit?: string
  /** user_text | project_data | document:<chunk_id> | unresolved | absent. */
  source?: string
  /** The value was said in one of the user's earlier chats, on that date. */
  said_in?: SaidIn
}

/** An earlier chat of the user's and the day something was said in it. */
export interface SaidIn {
  chat: string
  on: string
}

export interface ProvenanceEntry {
  figure: string
  source: string | null
  /** The step (or run) whose result the figure is, and the words shown for it:
   *  "traces to s3" / "no source found". */
  traces_to?: string | null
  flag?: string
  /** calculator entries */
  formula?: string
  step?: string
  inputs?: ProvenanceInput[]
  provenance?: 'kernel' | 'reference_table' | 'improvised' | string
  standard?: string
  certified?: boolean
  defaults?: string[]
  /** retrieval entries */
  doc_name?: string
  page?: number | null
  page_or_section?: string
  layer_label?: string
  /** The passage's own sentence, when one sentence alone states the figure. */
  sentence?: string
  /** The other givens or steps that hold the same figure, each with its source. */
  also?: Array<{ source?: string; step?: string; doc_name?: string; page?: number | null }>
  /** No source of this turn holds the figure; it was said in an earlier chat. */
  said_in?: SaidIn
}

interface Props {
  /** Latest assistant message's provenance, or undefined while streaming. */
  entries?: ProvenanceEntry[]
  /** The same cited sources SourcesList shows, so a document-sourced input can
   *  link to its row in the preview pane. */
  sources?: CitedSource[]
  /** True while the assistant message is still streaming. */
  streaming?: boolean
  /** Open a cited document in the preview pane (shared with SourcesList). */
  onOpenSource?: (source: CitedSource) => void
  /** Open one of the user's earlier chats (the session list's own handler). */
  onOpenChat?: (chatId: string) => void
}

/** Where a figure or an input was said before: the words, as a link that
 *  opens that chat when the page can open it. Nothing when it was not. */
export function SaidBefore({
  words,
  chat,
  onOpenChat,
}: {
  words: string
  chat: string | null
  onOpenChat?: (chatId: string) => void
}) {
  if (!words) return null
  return chat && onOpenChat ? (
    <button type="button" className="why-row__srclink" onClick={() => onOpenChat(chat)}>
      {words}
    </button>
  ) : (
    <span className="why-row__src">{words}</span>
  )
}

/** Match a ``document:<chunk_id>`` input source to the cited source it came
 *  from. The backend stamps ``document:<doc_id>`` or ``document:<doc_id>#<n>``
 *  (citation_provenance), so the doc id is the part before any ``#``. Returns
 *  null when nothing matches — the word then renders plainly. */
export function resolveDocumentSource(
  source: string | undefined,
  sources: CitedSource[] | undefined,
): CitedSource | null {
  if (!source || !source.startsWith('document:') || !sources) return null
  const docId = source.slice('document:'.length).split('#')[0]
  if (!docId) return null
  return sources.find((s) => s.doc_id === docId) ?? null
}

const BADGE: Record<string, { label: string; tone: string }> = {
  kernel: { label: 'Platform calculation', tone: 'info' },
  reference_table: { label: 'Reference data', tone: 'info' },
  improvised: { label: 'Estimated', tone: 'warn' },
}

/** A figure whose weakest source is the model's own working, or a general
 *  figure it assumed: said on the figure, whatever calculation it went
 *  through after. */
const WEAKER: Record<string, { label: string; tone: string }> = {
  own_working: { label: 'Own working', tone: 'warn' },
  assumption: { label: 'Assumption', tone: 'warn' },
}

/** "Certified" means verified (KS-1): only a kernel run the backend marks
 *  certified (declared standard AND hand values reproduced) says so; a kernel
 *  that is not verified is a plain platform calculation. */
const CERTIFIED_BADGE = { label: 'Certified calculation', tone: 'ok' }

function badgeFor(e: { source?: string | null; provenance?: string; certified?: boolean }) {
  if (e.source && WEAKER[e.source]) return WEAKER[e.source]
  if (!e.provenance) return null
  if (e.provenance === 'kernel' && e.certified === true) return CERTIFIED_BADGE
  return BADGE[e.provenance] || null
}

/** A plain word for where one input's value came from. An unknown value is
 *  shown raw so a backend regression is visible, not hidden; an absent source
 *  shows nothing. "derived" is never emitted by the backend (ruling A). */
function sourceWord(source?: string): string {
  if (!source) return ''
  if (source === 'user_text') return 'your words'
  if (source === 'project_data') return 'project data'
  if (source.startsWith('document:')) return 'document' // chunk id never shown
  if (source === 'unresolved') return 'unresolved'
  if (WEAKER[source]) return WEAKER[source].label.toLowerCase()
  return source
}

function humanName(name: string): string {
  return (name || '').replace(/_/g, ' ').trim()
}

/** A registry name ("dewatering_uplift_check") shown as words, never if it
 *  still looks like an internal code after humanising. */
function humaniseFormula(name?: string): string | null {
  if (!name) return null
  const words = name.replace(/_/g, ' ').trim()
  if (!words || textLeaksInternalCode(words)) return null
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/** The inputs list behind its toggle. State is lifted to props so this stays a
 *  pure, side-effect-free view: given open=true it renders the ul visible and
 *  the toggle aria-expanded=true, given open=false it renders them collapsed,
 *  and the two buttons call the handlers passed in. (A pure view is what lets
 *  the node test drive the toggle and the document link without a browser.) */
export function CalcInputs({
  inputs,
  open,
  onToggle,
  sources,
  onOpenSource,
  onOpenChat,
}: {
  inputs: ProvenanceInput[]
  open: boolean
  onToggle: () => void
  sources?: CitedSource[]
  onOpenSource?: (source: CitedSource) => void
  onOpenChat?: (chatId: string) => void
}) {
  if (inputs.length === 0) return null
  return (
    <>
      <button
        type="button"
        className="why-row__toggle"
        aria-expanded={open}
        onClick={onToggle}
      >
        {open ? 'Hide inputs' : `Inputs (${inputs.length})`}
      </button>
      <ul className="why-row__inputs" hidden={!open}>
        {inputs.map((inp, i) => {
          const word = sourceWord(inp.source)
          const cited = onOpenSource ? resolveDocumentSource(inp.source, sources) : null
          return (
            <li key={i}>
              <span className="why-row__k">{humanName(inp.name)}</span>:{' '}
              {String(inp.value)}
              {inp.unit ? ` ${inp.unit}` : ''}
              {word &&
                (cited ? (
                  <>
                    {' · '}
                    <button
                      type="button"
                      className="why-row__srclink"
                      onClick={() => onOpenSource?.(cited)}
                    >
                      {word}
                    </button>
                  </>
                ) : (
                  <span className="why-row__src"> · {word}</span>
                ))}
              {inp.said_in && (
                <>
                  {' · '}
                  <SaidBefore
                    words={saidInInputWords(inp)}
                    chat={saidInChat(inp)}
                    onOpenChat={onOpenChat}
                  />
                </>
              )}
            </li>
          )
        })}
      </ul>
    </>
  )
}

function CalcRow({
  e,
  sources,
  onOpenSource,
  onOpenChat,
}: {
  e: ProvenanceEntry
  sources?: CitedSource[]
  onOpenSource?: (source: CitedSource) => void
  onOpenChat?: (chatId: string) => void
}) {
  const [open, setOpen] = useState(false)
  const badge = badgeFor(e)
  const formula = humaniseFormula(e.formula)
  const standard = e.standard && e.standard !== 'none declared' ? e.standard : null
  const inputs = Array.isArray(e.inputs) ? e.inputs : []
  return (
    <li className="why-row" data-source={e.source ?? 'calculator'}>
      <Calculator className="why-row__icon" aria-hidden />
      <div className="why-row__body">
        <div className="why-row__head">
          <span className="why-row__figure">{e.figure}</span>
          {badge && <span className={`why-badge why-badge--${badge.tone}`}>{badge.label}</span>}
        </div>
        {formula && <div className="why-row__formula">{formula}</div>}
        {e.step && e.flag && <div className="why-row__where">{e.flag}</div>}
        <AlsoHeld e={e} />
        <CalcInputs
          inputs={inputs}
          open={open}
          onToggle={() => setOpen((o) => !o)}
          sources={sources}
          onOpenSource={onOpenSource}
          onOpenChat={onOpenChat}
        />
        {standard && <div className="why-row__standard">per {standard}</div>}
        {e.defaults && e.defaults.length > 0 && (
          <ul className="why-row__defaults">
            {e.defaults.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        )}
      </div>
    </li>
  )
}

/** The credited tier of a document figure, in plain words. Only document
 *  entries carry a project/general tier; the machine source values never
 *  reach the screen. */
const TIER: Record<string, { label: string; tone: string }> = {
  project_document: { label: 'Project', tone: 'ok' },
  general_knowledge: { label: 'General', tone: 'warn' },
}

/** The other sources that hold the same figure, each named once. */
function AlsoHeld({ e }: { e: ProvenanceEntry }) {
  const also = [...new Set((Array.isArray(e.also) ? e.also : []).map(originWords).filter(Boolean))]
  return also.length > 0 ? <div className="why-row__also">Also: {also.join('; ')}</div> : null
}

/** A figure no user word, document or finished calculation accounts for: the
 *  figure as the answer wrote it, with the backend's mark. */
function MarkedRow({ e, onOpenChat }: { e: ProvenanceEntry; onOpenChat?: (chatId: string) => void }) {
  return (
    <li className="why-row" data-source="marked">
      <Calculator className="why-row__icon" aria-hidden />
      <div className="why-row__body">
        <div className="why-row__head">
          <span className="why-row__figure">{e.figure}</span>
        </div>
        <div className="why-row__where">{e.flag}</div>
        {e.said_in && (
          <div className="why-row__where">
            <SaidBefore words={saidInAnswerWords(e)} chat={saidInChat(e)} onOpenChat={onOpenChat} />
          </div>
        )}
      </div>
    </li>
  )
}

function SimpleRow({ e, onOpenChat }: { e: ProvenanceEntry; onOpenChat?: (chatId: string) => void }) {
  const isUser = e.source === 'user_input'
  const Icon = isUser ? MessageSquare : FileText
  const page = e.page_or_section || (typeof e.page === 'number' ? `p. ${e.page}` : '')
  const where = isUser
    ? 'From your message'
    : [e.doc_name, e.layer_label, page].filter(Boolean).join(' · ') || 'From a retrieved document'
  const tier = e.source ? TIER[e.source] : undefined
  return (
    <li className="why-row" data-source={isUser ? 'user' : 'document'}>
      <Icon className="why-row__icon" aria-hidden />
      <div className="why-row__body">
        <div className="why-row__head">
          <span className="why-row__figure">{e.figure}</span>
          {tier && <span className={`why-badge why-badge--${tier.tone}`}>{tier.label}</span>}
        </div>
        {/* Said in an earlier chat, not in this message: the line below says where. */}
        {!(isUser && e.said_in) && <div className="why-row__where">{(isUser && e.flag) || where}</div>}
        {e.said_in && (
          <div className="why-row__where">
            <SaidBefore words={saidInAnswerWords(e)} chat={saidInChat(e)} onOpenChat={onOpenChat} />
          </div>
        )}
        {e.sentence && <div className="why-row__sentence">{e.sentence}</div>}
        <AlsoHeld e={e} />
      </div>
    </li>
  )
}

export default function WhyThisAnswer({ entries, sources, streaming, onOpenSource, onOpenChat }: Props) {
  // Every figure the turn attributed, and every one it marked as held by no
  // step result; an older stored entry with neither is left out.
  const rows = (entries ?? []).filter((e) => e && (e.source || e.flag))
  if (streaming && rows.length === 0) {
    return (
      <section className="why-panel" aria-label="Why this answer">
        <h3 className="why-panel__title">Why this answer</h3>
        <p className="why-panel__empty">The breakdown appears once the answer completes.</p>
      </section>
    )
  }
  if (rows.length === 0) return null
  return (
    <section className="why-panel" aria-label="Why this answer">
      <h3 className="why-panel__title">Why this answer</h3>
      <ul className="why-panel__list">
        {rows.map((e, i) =>
          e.source === 'calculator' || (e.source && WEAKER[e.source]) ? (
            <CalcRow key={i} e={e} sources={sources} onOpenSource={onOpenSource} onOpenChat={onOpenChat} />
          ) : e.source ? (
            <SimpleRow key={i} e={e} onOpenChat={onOpenChat} />
          ) : (
            <MarkedRow key={i} e={e} onOpenChat={onOpenChat} />
          ),
        )}
      </ul>
    </section>
  )
}
