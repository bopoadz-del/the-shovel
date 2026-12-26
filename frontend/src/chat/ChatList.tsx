/* ChatList — scrollable message thread.
 *
 * Owns the auto-scroll-to-bottom behaviour and the empty state with
 * suggestion chips. Bubbles render via ChatBubble. The download handler
 * walks assistant messages in order so the server-side per-index lookup
 * works the same as before the redesign.
 */
import { Fragment, useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { isUnstoredBrokenAnswer } from '../lib/streamOutcome'
import AnswerFeedback from './AnswerFeedback'
import ChatBubble from './ChatBubble'
import type { FeedbackBody, FeedbackEcho } from './feedbackPayload'
import type { ChatMessage, ExportDescriptor } from './types'
import './ChatList.css'

interface Props {
  messages: ChatMessage[]
  /** Documents the project holds (server total, not one page). */
  heldDocumentCount: number | null
  /** How many of them project search reaches (server total). */
  searchableDocumentCount: number | null
  onSuggestion: (text: string) => void
  suggestionsDisabled: boolean
  onDownloadMessage?: (assistantIndex: number, format: 'docx' | 'xlsx', storedId?: string) => void
  onExport?: (descriptor: ExportDescriptor, assistantIndex: number, storedId?: string) => void
  /** Prepare an answer as a Google Sheet; absent while that block is off. */
  onSheet?: (assistantIndex: number, storedId?: string) => void
  /** What waits for the user's press and what was sent, under the answer it
   *  belongs to; what belongs to no answer on the page is asked for last. */
  cardsOf?: (storedId: string | null, shown: readonly string[]) => ReactNode
  /** Open a marker's entry in the Sources panel. */
  onCitation?: (marker: number) => void
  /** When set with both ids, each settled answer gets a feedback control. */
  feedback?: {
    projectId: string
    conversationId: string
    post: (body: FeedbackBody) => Promise<FeedbackEcho>
  }
}

const EMPTY_SUGGESTIONS = [
  'What is the IT load specification?',
  'Summarise the key BOQ items',
  'What are the main project risks?',
]

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

/** The chat pane's document line, from the server's two totals. */
function documentTotalsLine(held: number | null, searchable: number | null): string {
  if (held === null) return 'Documents in this project are listed on the left'
  if (held === 0) return 'This project holds no documents yet'
  const holds = `This project holds ${plural(held, 'document', 'documents')}`
  if (searchable === null) return holds
  return `${holds}; ${searchable} ${searchable === 1 ? 'is' : 'are'} searchable`
}

export default function ChatList({
  messages,
  heldDocumentCount,
  searchableDocumentCount,
  onSuggestion,
  suggestionsDisabled,
  onDownloadMessage,
  onExport,
  onSheet,
  cardsOf,
  onCitation,
  feedback,
}: Props) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  if (messages.length === 0) {
    const docLabel = documentTotalsLine(heldDocumentCount, searchableDocumentCount)
    return (
      <div className="chat-list__empty">
        <p className="chat-list__empty-title">Ask anything about your project</p>
        <p className="chat-list__empty-hint">{docLabel}</p>
        <div className="chat-list__empty-chips" role="group" aria-label="Suggested questions">
          {EMPTY_SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              className="chat-list__chip"
              disabled={suggestionsDisabled}
              onClick={() => onSuggestion(s)}
            >
              {s}
            </button>
          ))}
        </div>
      </div>
    )
  }

  // Assistant-turn index per message, computed BEFORE render rather than by
  // mutating a counter inside .map(). The counter version worked, but mutating
  // a variable while rendering is the pattern React's compiler lint rejects
  // ("Cannot reassign variable after render completes") — and it silently
  // breaks the moment this list is memoised or rendered out of order.
  //
  // Numbering is unchanged: EVERY assistant turn advances the index, including
  // streaming/error/empty ones, except an answer that broke off and was never
  // stored: it stays on the page, so it must not push the later ones on. The store counts only stored answers, so this
  // index is a fallback: an answer whose stored id is known is named by it.
  // (10 Dec: a stalled turn before the pressed answer shifted the index and
  // the Word and Excel downloads gave no file.)
  const assistantIndexById = new Map<string, number>()
  let assistantSeen = 0
  for (const msg of messages) {
    if (msg.role === 'assistant' && !isUnstoredBrokenAnswer(msg)) {
      assistantIndexById.set(msg.id, assistantSeen)
      assistantSeen += 1
    }
  }

  const storedIds = messages.flatMap((m) => (m.storedId ? [m.storedId] : []))

  return (
    <div className="chat-list" role="log" aria-live="polite" aria-label="Conversation">
      {messages.map((msg) => {
        let downloadHandler: ((format: 'docx' | 'xlsx') => void) | undefined
        const isDownloadable =
          msg.role === 'assistant' && !msg.streaming && !msg.error && !isUnstoredBrokenAnswer(msg) && msg.content
        if (isDownloadable && onDownloadMessage) {
          const idx = assistantIndexById.get(msg.id) ?? 0
          downloadHandler = (format) => onDownloadMessage(idx, format, msg.storedId)
        }
        const index = assistantIndexById.get(msg.id) ?? 0
        const bubble = (
          <ChatBubble
            key={msg.id}
            message={msg}
            onDownload={downloadHandler}
            onExport={onExport && ((descriptor) => onExport(descriptor, index, msg.storedId))}
            onSheet={isDownloadable && onSheet ? () => onSheet(index, msg.storedId) : undefined}
            onCitation={onCitation}
          />
        )
        const cards = msg.storedId ? cardsOf?.(msg.storedId, storedIds) : null
        if (!isDownloadable || !feedback?.projectId || !feedback.conversationId) {
          return cards ? <Fragment key={msg.id}>{bubble}{cards}</Fragment> : bubble
        }
        return (
          <Fragment key={msg.id}>
            {bubble}
            {cards}
            <AnswerFeedback
              key={`${feedback.conversationId}:${msg.id}`}
              content={msg.content}
              projectId={feedback.projectId}
              conversationId={feedback.conversationId}
              assistantIndex={assistantIndexById.get(msg.id) ?? 0}
              storedId={msg.storedId}
              post={feedback.post}
            />
          </Fragment>
        )
      })}
      {cardsOf?.(null, storedIds)}
      <div ref={bottomRef} />
    </div>
  )
}
