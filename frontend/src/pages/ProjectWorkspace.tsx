/* ProjectWorkspace — project detail + streaming chat + documents/Drive.
 *
 * Post-redesign coordinator: state, SSE wiring, and inline DocumentsPanel +
 * DrivePanel definitions live here. The visual shell (3-column layout, panels,
 * chat bubbles/composer/sources) come from layout/, chat/, and documents/.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import AppHeader from '../components/AppHeader'
import { type Project } from './ProjectCard'
import { apiDelete, apiGet, apiPatch, apiPost, apiPostForm, ApiError } from '../lib/api'
import { getToken } from '../lib/token'
import { fetchBlocksOn, hasCards, isOn, SCHEDULER, sendsOut, SITE_LOG, WHATSAPP, zoneToSend } from '../chat/blocks'
import ConfirmCards from '../chat/ConfirmCard'
import type { WaitingCard } from '../chat/confirmations.js'
import { useConfirmations } from '../chat/useConfirmations'
import Deliveries from '../chat/Deliveries'
import { deliveriesOf } from '../chat/deliveries.js'
import { useDeliveries } from '../chat/useDeliveries'
import { exportEndpointForWorkspace } from '../lib/exportEndpoint'
import { ReconnectGaveUp, sendWithReconnect } from '../lib/reconnect'
import WorkspaceShell from '../layout/WorkspaceShell'
import LeftPanel from '../layout/LeftPanel'
import CalendarPanel from '../project/CalendarPanel'
import Modal from '../components/Modal'
import WhatsAppAllowance from '../project/WhatsAppAllowance'
import SiteLogPanel from '../project/SiteLogPanel'
import WhatsAppPanel from '../account/WhatsAppPanel'
import TimedActionsPanel from '../project/TimedActionsPanel'
import { useTimedActions } from '../project/useTimedActions'
import RightPanel from '../layout/RightPanel'
import ChatList from '../chat/ChatList'
import ChatComposer, { type AgentOption } from '../chat/ChatComposer'
import SourcesList, { type CitedSource } from '../chat/SourcesList'
import WhyThisAnswer, { type ProvenanceEntry } from '../chat/WhyThisAnswer'
import { sanitizeAssistantContent } from '../chat/toolJsonGuard'
import type { FeedbackEcho } from '../chat/feedbackPayload'
import {
  afterSessionDeleted,
  freshSessionEntropy,
  historyBelongsToSession,
  mintConversationId,
  orderSessionsNewestFirst,
  readRememberedSession,
  rememberSession,
  restorableSessionId,
  renameTitleError,
} from '../chat/session'
import { addStep, closeSteps } from '../chat/stepRows'
import { activityLine } from '../chat/userFacingText'
import {
  belongsToProjectList,
  readSessionDocuments,
  sessionDocumentsView,
  uploadNotice,
  uploadSessionFor,
  withSessionId,
  type SessionDocumentsState,
} from '../chat/sessionDocuments'
import {
  INTERRUPTED_MESSAGE,
  brokenOffBubble,
  STILL_RUNNING_MESSAGE,
  isInterruptedStream,
  reopenedSession,
  stoppedBubbleContent,
  waitForStoredAnswer,
} from '../lib/streamOutcome'
import DocumentGraph from '../documents/DocumentGraph'
import { readCitations, readCoverage, readDetails } from '../chat/citationMarkers'
import type { AnswerCitation, AnswerCoverage, TurnExtras } from '../chat/types'
import './pages.css'
import './workspace.css'

// ── Types ──────────────────────────────────────────────────────────────────

interface ProjectDetail extends Project {
  documents?: DocumentRecord[]
  readiness?: ProjectReadiness
  /** Documents the project holds (hidden copies left out); the server's total. */
  held_document_count?: number | null
  /** Documents project search reaches; null when the index is unavailable. */
  searchable_document_count?: number | null
  /** False when this user cannot add to or replace the project's documents. */
  may_add_documents?: boolean
}

/** A document pinned to the next question ("Ask about this document"). */
interface PinnedDocument {
  id: string
  name: string
}

/** True for a stored document record as the upload routes return it. */
function isDocumentRecord(value: unknown): value is DocumentRecord {
  if (!value || typeof value !== 'object') return false
  const row = value as { id?: unknown; original_name?: unknown }
  return typeof row.id === 'string' && typeof row.original_name === 'string'
}

interface DocumentRecord {
  id: string
  project_id?: string
  original_name: string
  doc_type?: string
  doc_role?: string
  size?: number
  /** True when bytes exist locally or R2/Drive can supply them. */
  has_file?: boolean
  has_remote_source?: boolean
  uploaded_at?: string
  /** Chunks the indexer stored. Zero means the file is not in project search. */
  chunk_count?: number
  /**
   * Why a stored file is absent from project search, taken from the row.
   * Absent when the file is searchable. The panel shows this and does not
   * invent an extraction failure. ``bytes_missing`` is a lost file, which
   * is separate from an extraction failure and is shown even when older
   * chunks are still stored.
   */
  panel_status?: { label: string; detail: string; status?: string } | null
  /**
   * The card's plain status line, set by the server from the same status:
   * searchable / stored, not searchable (with the reason) / waiting to be
   * read / failed (with the reason).
   */
  document_state?: { state: string; line: string } | null
  /** The row's stored metadata. ``session_id`` names the chat session a
   *  file was attached to; such a file is that session's, not the project's. */
  metadata?: { session_id?: string | null; [key: string]: unknown } | null
}

interface DriveFile {
  id: string
  name: string
  /** Backend returns `mime_type` (snake_case). Used to render folder
   * rows differently. */
  mime_type?: string
  /** Convenience boolean populated by the backend listing endpoint —
   * true when mime_type === application/vnd.google-apps.folder. */
  is_folder?: boolean
  modified?: string
}

interface FolderCrumb {
  /** '' represents the top of the user's Drive (My Drive root). */
  id: string
  name: string
}

interface DriveStatus {
  connected: boolean
  email?: string | null
  configured: boolean
}

interface ProjectReadiness {
  ready: boolean
  missing?: string[]
  label?: string
  status?: string
  score?: number
  percent?: number
}

type MessageRole = 'user' | 'assistant'

export interface ConversationSummary {
  id: string
  title: string | null
  created_at: string | null
  updated_at: string | null
}

interface ChatMessage extends TurnExtras {
  id: string
  role: MessageRole
  content: string
  streaming?: boolean
  error?: boolean
  /** What broke the answer off after some of its words had arrived; shown under them. */
  brokeOff?: string
  /** Transient tool-activity label shown while the agent is calling tools. Cleared on first token. */
  toolStatus?: string
  /** Top retrieved sources, populated from the SSE 'end' event when RAG injection fired. */
  sources?: Array<{
    doc_id: string
    doc_name: string
    page_or_section: string
    score: number
    confidence: 'High' | 'Medium' | 'Low'
    project_id?: string
    layer?: string
    layer_label?: string
    source_class?: string
    source_class_label?: string
  }>
  /** Data-backed download offers from the SSE 'end' event (e.g. cost BOQ). */
  exports?: Array<{
    label: string
    format: string
    method: string
    endpoint: string
    payload: Record<string, unknown>
  }>
  /** Per-figure provenance from the SSE 'end' event: where each number in the
   *  answer came from (a calculator run with its envelope badge, the operator's
   *  own words, or a retrieved chunk). Drives the "Why this answer" panel. */
  provenance?: ProvenanceEntry[]
  /** Marker entries from the SSE 'end' event (W3: shown in the Sources panel only). */
  citations?: AnswerCitation[]
  /** Coverage from the SSE 'end' event (a Sources panel line, never answer text). */
  coverage?: AnswerCoverage
  /** Supporting text the answer contract moved out of the lead (rule 5). */
  details?: string
  /** Working sheet of a catalogue-path turn, as last sent (SSE 'sheet', then 'end'). */
  sheet?: unknown
  /** trace/1 ending of a catalogue-path turn, or 'stopped' when the user stopped it. */
  ended?: string
  /** Id the answer was stored under (message_id of the SSE 'end' or of the
   *  stop's reply, or a reopened row's id); the answer's download and feedback
   *  name it by this. */
  storedId?: string
}

// ── Constants ──────────────────────────────────────────────────────────────

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? 'http://localhost:8000'

// ── Helpers ────────────────────────────────────────────────────────────────

/** What every ending of a turn does to its bubble: nothing on it runs on. */
function turnOver(m: ChatMessage): Pick<ChatMessage, 'streaming' | 'toolStatus' | 'steps'> {
  return { streaming: false, toolStatus: undefined, steps: m.steps && closeSteps(m.steps) }
}

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
    })
  } catch {
    return iso
  }
}

function formatRelativeDate(iso: string): string {
  try {
    const ts = new Date(iso).getTime()
    if (Number.isNaN(ts)) return iso
    const diffSec = Math.round((Date.now() - ts) / 1000)
    if (diffSec < 60) return 'just now'
    const diffMin = Math.round(diffSec / 60)
    if (diffMin < 60) return `${diffMin} min ago`
    const diffHr = Math.round(diffMin / 60)
    if (diffHr < 24) return `${diffHr} hour${diffHr === 1 ? '' : 's'} ago`
    const diffDay = Math.round(diffHr / 24)
    if (diffDay < 7) return `${diffDay} day${diffDay === 1 ? '' : 's'} ago`
    if (diffDay < 30) {
      const w = Math.round(diffDay / 7)
      return `${w} week${w === 1 ? '' : 's'} ago`
    }
    return formatDate(iso)
  } catch {
    return iso
  }
}

/**
 * Classify a filename into a coarse type for the document badge.
 * Returns null for unknown — caller should fall back to ``doc_type`` from the
 * server or render no badge.
 */
function fileTypeBadge(filename: string): { label: string; kind: 'pdf' | 'docx' | 'xlsx' | 'image' | 'text' } | null {
  const ext = filename.toLowerCase().split('.').pop() || ''
  if (ext === 'pdf') return { label: 'PDF', kind: 'pdf' }
  if (ext === 'docx' || ext === 'doc') return { label: 'DOCX', kind: 'docx' }
  if (ext === 'xlsx' || ext === 'xls' || ext === 'csv') return { label: ext.toUpperCase(), kind: 'xlsx' }
  if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'tif', 'tiff', 'bmp'].includes(ext)) return { label: ext.toUpperCase(), kind: 'image' }
  if (['txt', 'md', 'json', 'xml'].includes(ext)) return { label: ext.toUpperCase(), kind: 'text' }
  return null
}

function formatSize(bytes: number, hasFile?: boolean): string {
  if (!bytes || bytes <= 0) return hasFile ? 'stored remotely' : 'no file'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/**
 * Combined readiness + LLM-availability state for the rail badge and the
 * composer send-button. Three mutually-exclusive modes:
 *   setting-up     — backend reports project-execution gates unsatisfied
 *                    (baseline schedule, daily reports, Aconex). Badge only;
 *                    does NOT block chat — the chat surface is functional as
 *                    soon as the project exists.
 *   ai-unavailable — last LLM call errored. Blocks send.
 *   ready          — green light, send enabled.
 */
type ReadinessMode = 'setting-up' | 'ai-unavailable' | 'ready'

function readinessMode(
  readiness: ProjectReadiness | null | undefined,
  llmAvailable: boolean,
): ReadinessMode {
  if (!llmAvailable) return 'ai-unavailable'
  if (!readiness || !readiness.ready) return 'setting-up'
  return 'ready'
}

// readinessModeLabel removed during redesign — the rail badge no longer
// surfaces this label. Tooltip still in use for the composer disabled state.

function readinessModeTooltip(mode: ReadinessMode): string {
  switch (mode) {
    case 'setting-up': return 'Project execution gates (baseline schedule, daily reports, connectors) are not yet satisfied. Chat is available.'
    case 'ai-unavailable': return 'The assistant is temporarily unreachable. Sending will retry once it recovers.'
    case 'ready': return ''
  }
}

/** Send button is gated only on streaming + actual LLM failure, not on
 *  project-execution readiness — chat must work even when the broader
 *  project setup is incomplete. */
function composerBlocked(mode: ReadinessMode): boolean {
  return mode === 'ai-unavailable'
}

function msgId(): string {
  return Math.random().toString(36).slice(2)
}

/**
 * Map raw exception text (Python tracebacks, fetch errors, HTTP status strings)
 * to a single user-safe sentence. We never want to show "Errno -2", stack
 * traces, or "HTTP 502" verbatim — the operator sees that in logs; users see
 * the friendly version.
 */

function friendlyErrorMessage(raw: string): string {
  const r = raw.toLowerCase()
  // OpenRouter in-flight 402 is transient — not a dead account.
  if (r.includes('in-flight') || r.includes('in_flight_budget')) {
    return 'The language model is busy with other requests. Please wait a moment and try again.'
  }
  // Billing 429s include both "429" and "insufficient_quota" / "balance".
  // OpenRouter 402 says "can only afford" / "requires more credits" / "prompt
  // tokens limit" — none of those contain "insufficient", so the old matcher
  // fell through to the generic Wave1 banner.
  // Match credit failures FIRST so they are not mislabeled as rate-limit.
  if (
    r.includes('http 402') ||
    r.includes('payment required') ||
    r.includes('can only afford') ||
    r.includes('fewer max_tokens') ||
    r.includes('prompt tokens limit') ||
    (r.includes('requires more') && r.includes('credit')) ||
    (r.includes('insufficient') &&
      (r.includes('balance') || r.includes('quota') || r.includes('credit') || r.includes('billing'))) ||
    (r.includes('org') && (r.includes('suspend') || r.includes('disabled')))
  ) {
    return 'The language-model account cannot reserve enough tokens for this request. Wait a moment and try again, or top up the provider (OpenRouter / Kimi / Groq).'
  }
  if (r.includes('offline mode') || r.includes('no cloud or local language model')) {
    return 'Chat is running in offline mode. No language model is reachable right now.'
  }
  if (r.includes('invalid temperature') || (r.includes('temperature') && r.includes('only 1'))) {
    return 'The assistant is misconfigured for this model. Please try again in a moment.'
  }
  if (
    r.includes('temporarily unavailable') ||
    r.includes('problem on our side') ||
    r.includes('errno -2') ||
    r.includes('errno -3') ||
    r.includes('name or service not known') ||
    r.includes('getaddrinfo') ||
    r.includes('connection refused') ||
    r.includes('connection error') ||
    r.includes('502') ||
    r.includes('503') ||
    r.includes('504') ||
    r.includes('failed to fetch') ||
    r.includes('llm call failed')
  ) {
    return 'The assistant is temporarily unavailable. Please try again in a moment.'
  }
  if (r.includes('timeout') || r.includes('timed out') || r.includes('etimedout')) {
    return 'The assistant took too long to respond. Please try again.'
  }
  if (r.includes('429') || r.includes('rate limit')) {
    return 'Too many requests right now. Please wait a moment and try again.'
  }
  if (r.includes('401') || r.includes('unauthorized') || r.includes('403')) {
    return 'Your session has expired. Please refresh the page and sign in again.'
  }
  if (r.includes('conversation not found') || r.includes('http 404')) {
    return 'This chat session could not be found. Start a new chat and try again.'
  }
  if (r.includes('aborterror') || r.includes('aborted')) {
    return 'Request was cancelled.'
  }
  return 'Something went wrong. Please try again.'
}

// ── DocumentsPanel ─────────────────────────────────────────────────────────

interface DocumentsPanelProps {
  projectId: string
  /** The open chat session (W2): "+ Upload file" records an upload on it,
   *  listed under "This session" only, never in the project's documents;
   *  "+ Add to project" files the upload as a project document. */
  sessionId?: string | null
  documents: DocumentRecord[]
  onDocumentAdded: (doc: DocumentRecord) => void
  onDocumentRemoved: (docId: string) => void
  onDocumentReplaced: (doc: DocumentRecord) => void
  /** Pin this document to the next question. */
  onAsk: (doc: DocumentRecord) => void
  /** Ids of the documents pinned to the next question. */
  pinnedIds: string[]
  /** False hides "+ Add to project" and Re-upload: the server refuses both. */
  mayAdd: boolean
}

// Cap how many document rows we render at once. The master-corpus alias backs
// thousands of documents; rendering them all in one synchronous commit froze
// the workspace on open (a ~2,700-node render blocks the main thread). 200 is
// ample for the pilot; the remainder are summarised in a footer.
const MAX_VISIBLE_DOCS = 200

export function DocumentsPanel({
  projectId,
  sessionId,
  documents,
  onDocumentAdded,
  onDocumentRemoved,
  onDocumentReplaced,
  onAsk,
  pinnedIds,
  mayAdd,
}: DocumentsPanelProps) {
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [deleteError, setDeleteError] = useState<string | null>(null)
  const [replacingId, setReplacingId] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const replaceInputRef = useRef<HTMLInputElement>(null)
  const replaceTarget = useRef<string | null>(null)

  async function handleFileChange(
    e: React.ChangeEvent<HTMLInputElement>,
    target: 'project' | 'session',
  ) {
    const file = e.target.files?.[0]
    if (!file) return
    setUploadError(null)
    setUploading(true)
    try {
      const form = new FormData()
      form.append('file', file)
      withSessionId(form, uploadSessionFor(target, sessionId))
      const resp = await apiPostForm<{ document: DocumentRecord }>(
        `/v1/projects/${projectId}/documents`,
        form,
      )
      onDocumentAdded(resp.document)
      // Say AT upload time what the server says about a file it stored but
      // search does not hold, instead of leaving it to the sidebar label only.
      const notice = uploadNotice(resp.document)
      if (notice) {
        setUploadError(notice)
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setUploading(false)
      // Reset the input so the same file can be re-uploaded if needed
      e.target.value = ''
    }
  }

  function beginReplace(docId: string) {
    replaceTarget.current = docId
    replaceInputRef.current?.click()
  }

  async function handleReplaceChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    const docId = replaceTarget.current
    e.target.value = ''
    if (!file || !docId) return
    setReplacingId(docId)
    setUploadError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const resp = await apiPostForm<{ document: DocumentRecord }>(
        `/v1/projects/${projectId}/documents/${docId}/bytes`,
        form,
      )
      onDocumentReplaced(resp.document)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Re-upload failed.')
    } finally {
      setReplacingId(null)
      replaceTarget.current = null
    }
  }

  async function handleDeleteDirect(doc: DocumentRecord) {
    if (!window.confirm(`Delete "${doc.original_name}"? This cannot be undone.`)) return
    setDeletingId(doc.id)
    setDeleteError(null)
    try {
      const left = await deleteDocument(projectId, doc.id)
      onDocumentRemoved(doc.id)
      if (left > 0) {
        setDeleteError(`"${doc.original_name}" is out of the project, but its file could not be removed from storage. Tell your administrator.`)
      }
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : 'Delete failed.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="docs-panel">
      {documents.length === 0 ? (
        <div className="docs-empty">
          <span className="docs-empty__icon" aria-hidden="true">◫</span>
          <span className="docs-empty__label">No documents yet</span>
        </div>
      ) : (
        <ul className="doc-list" aria-label="Project documents">
          {documents.slice(0, MAX_VISIBLE_DOCS).map((doc) => {
            const typeBadge = fileTypeBadge(doc.original_name)
            const indexNote = doc.panel_status
            const pinned = pinnedIds.includes(doc.id)
            const state = doc.document_state
            return (
              <li
                key={doc.id}
                className={`doc-row${pinned ? ' doc-row--pinned' : ''}`}
                data-doc-id={doc.id}
              >
                <div className="doc-row__main">
                  <button
                    type="button"
                    className="doc-row__name"
                    title={`Ask about ${doc.original_name}`}
                    onClick={() => onAsk(doc)}
                  >
                    {doc.original_name}
                  </button>
                  <span className="doc-row__meta">
                    {indexNote ? (
                      <span
                        className="doc-tag doc-tag--not-indexed"
                        title={indexNote.detail || undefined}
                      >
                        {indexNote.label || 'Not indexed'}
                      </span>
                    ) : typeBadge ? (
                      <span className={`doc-tag doc-tag--type doc-tag--type-${typeBadge.kind}`}>
                        {typeBadge.label}
                      </span>
                    ) : doc.doc_type ? (
                      <span className="doc-tag">{doc.doc_type}</span>
                    ) : null}
                    {doc.doc_role && doc.doc_role !== 'other' && (
                      <span className="doc-tag doc-tag--role">{doc.doc_role.replace('_', ' ')}</span>
                    )}
                  </span>
                </div>
                {state?.line && (
                  <span className={`doc-row__state doc-row__state--${state.state}`}>
                    {state.line}
                  </span>
                )}
                <div className="doc-row__data">
                  {doc.size != null && (
                    <span className="mono doc-row__size">
                      {formatSize(doc.size ?? 0, doc.has_file || doc.has_remote_source)}
                    </span>
                  )}
                  {doc.uploaded_at && (
                    <span
                      className="doc-row__date"
                      title={formatDate(doc.uploaded_at)}
                    >
                      {formatRelativeDate(doc.uploaded_at)}
                    </span>
                  )}
                  {mayAdd && indexNote?.status === 'bytes_missing' && (
                    <button
                      type="button"
                      className="btn btn--ghost"
                      onClick={() => beginReplace(doc.id)}
                      disabled={replacingId === doc.id}
                    >
                      {replacingId === doc.id ? 'Re-uploading…' : 'Re-upload'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn--ghost doc-row__ask"
                    aria-label={`Ask about ${doc.original_name}`}
                    aria-pressed={pinned}
                    disabled={pinned}
                    onClick={() => onAsk(doc)}
                  >
                    {pinned ? 'Pinned' : 'Ask'}
                  </button>
                  <button
                    type="button"
                    className="doc-row__delete"
                    aria-label={`Delete ${doc.original_name}`}
                    title="Delete this document"
                    disabled={deletingId === doc.id}
                    onClick={() => void handleDeleteDirect(doc)}
                  >
                    {deletingId === doc.id ? '…' : '× Delete'}
                  </button>
                </div>
              </li>
            )
          })}
          {documents.length > MAX_VISIBLE_DOCS && (
            <li className="doc-row doc-row--overflow">
              Showing {MAX_VISIBLE_DOCS} of {documents.length} documents.
            </li>
          )}
        </ul>
      )}

      <div className="docs-upload">
        <input
          ref={replaceInputRef}
          type="file"
          className="docs-upload__input"
          onChange={(e) => void handleReplaceChange(e)}
          aria-label="Choose file to restore"
        />
        <input
          ref={fileInputRef}
          type="file"
          id="doc-file-input"
          className="docs-upload__input"
          onChange={(e) => void handleFileChange(e, 'session')}
          disabled={uploading}
          aria-label="Choose file to upload"
        />
        {mayAdd && (
          <input
            type="file"
            id="doc-project-file-input"
            className="docs-upload__input"
            onChange={(e) => void handleFileChange(e, 'project')}
            disabled={uploading}
            aria-label="Choose file to add to the project"
          />
        )}
        <label
          htmlFor="doc-file-input"
          className={`docs-upload__btn btn btn--ghost${uploading ? ' btn--disabled' : ''}`}
          aria-busy={uploading}
        >
          {uploading ? 'Uploading…' : '+ Upload file'}
        </label>
        {mayAdd && (
          <label
            htmlFor="doc-project-file-input"
            className={`docs-upload__btn btn btn--ghost${uploading ? ' btn--disabled' : ''}`}
            aria-busy={uploading}
            title="Add a document to the project's files (not only this chat)"
          >
            + Add to project
          </label>
        )}
        {uploadError && (
          <p className="docs-upload__error" role="alert">{uploadError}</p>
        )}
        {deleteError && (
          <p className="docs-upload__error" role="alert">{deleteError}</p>
        )}
      </div>
    </div>
  )
}

// ── deleteDocument helper (DELETE verb not in api.ts) ──────────────────────

/** Deletes the document; resolves to how many of its files the server could not remove. */
async function deleteDocument(projectId: string, documentId: string): Promise<number> {
  const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? 'http://localhost:8000'
  const token = getToken()
  const res = await fetch(`${API_BASE}/v1/projects/${projectId}/documents/${documentId}`, {
    method: 'DELETE',
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const body = await res.json() as { detail?: string }
      if (typeof body.detail === 'string') msg = body.detail
    } catch { /* not JSON */ }
    throw new Error(msg)
  }
  const body = await res.json() as { files_not_removed?: unknown[] }
  return body.files_not_removed?.length ?? 0
}

// ── DrivePanel ─────────────────────────────────────────────────────────────

interface DrivePanelProps {
  projectId: string
  onDocumentAdded: (doc: DocumentRecord) => void
}

const DRIVE_OAUTH_ERRORS: Record<string, string> = {
  denied: 'Google consent was declined. Try connecting again.',
  expired_state: 'The connection attempt expired. Try connecting again.',
  invalid_state: 'The connection attempt could not be verified. Try connecting again.',
  missing_code: 'Google returned no authorization code. Try connecting again.',
  exchange_failed: 'Google rejected the connection. Try again or check the Drive configuration.',
}

function driveOauthErrorFromWindow(): string | null {
  if (typeof window === 'undefined') return null
  const params = new URLSearchParams(window.location.search)
  if (params.get('drive') !== 'error') return null
  return DRIVE_OAUTH_ERRORS[params.get('reason') ?? '']
    ?? 'Google Drive connection failed. Try again.'
}

function stripDriveOauthParams(): void {
  if (typeof window === 'undefined') return
  const params = new URLSearchParams(window.location.search)
  if (!params.has('drive') && !params.has('reason')) return
  params.delete('drive')
  params.delete('reason')
  const rest = params.toString()
  window.history.replaceState(null, '', window.location.pathname + (rest ? `?${rest}` : ''))
}

function DrivePanel({ projectId, onDocumentAdded }: DrivePanelProps) {
  const [status, setStatus] = useState<DriveStatus | null>(null)
  const [statusError, setStatusError] = useState<string | null>(driveOauthErrorFromWindow)
  const [connecting, setConnecting] = useState(false)
  const [query, setQuery] = useState('')
  const [driveFiles, setDriveFiles] = useState<DriveFile[]>([])
  const [searching, setSearching] = useState(false)
  const [hasSearched, setHasSearched] = useState(false)
  const [searchError, setSearchError] = useState<string | null>(null)
  const [importingId, setImportingId] = useState<string | null>(null)
  const [importErrors, setImportErrors] = useState<Record<string, string>>({})
  /** Breadcrumb stack — last entry is the currently-open folder. Empty
   * means the picker isn't in browse mode (search-results view or
   * idle). */
  const [folderStack, setFolderStack] = useState<FolderCrumb[]>([])

  /** Open a Drive folder (or My Drive root when id=''), refresh the
   * file list, and update the breadcrumb stack. `push=true` means we're
   * descending; `push=false` means we're clicking a crumb to go back. */
  async function openFolder(folder: FolderCrumb, push: boolean) {
    setSearchError(null)
    setDriveFiles([])
    setSearching(true)
    try {
      const url = folder.id
        ? `/v1/drive/files?folder_id=${encodeURIComponent(folder.id)}`
        : '/v1/drive/files'
      const resp = await apiGet<{ files: DriveFile[] }>(url)
      setDriveFiles(resp.files)
      setHasSearched(true)
      setFolderStack((prev) =>
        push
          ? [...prev, folder]
          : prev.slice(0, prev.findIndex((c) => c.id === folder.id) + 1),
      )
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Drive browse failed.')
    } finally {
      setSearching(false)
    }
  }

  // Load Drive status on mount
  useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const s = await apiGet<DriveStatus>('/v1/drive/status')
        if (!cancelled) setStatus(s)
      } catch (err) {
        if (!cancelled) setStatusError(err instanceof Error ? err.message : 'Failed to load Drive status.')
      }
    })()
    return () => { cancelled = true }
  }, [])

  // Surface the OAuth round-trip outcome (?drive=connected / ?drive=error)
  // the callback redirect appends, then strip it from the URL. The error
  // string is read during initial state so this effect only touches history.
  useEffect(() => {
    stripDriveOauthParams()
  }, [])

  async function handleConnect() {
    setConnecting(true)
    try {
      // return_to: the OAuth callback 302s the browser back to THIS page
      // (not the app root), so the user never loses their place.
      const resp = await apiGet<{ auth_url: string }>(
        `/v1/drive/connect?return_to=${encodeURIComponent(window.location.pathname)}`,
      )
      window.location.href = resp.auth_url
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Failed to start Drive connection.')
      setConnecting(false)
    }
  }

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault()
    setSearchError(null)
    setDriveFiles([])
    setHasSearched(false)
    setSearching(true)
    try {
      const resp = await apiGet<{ files: DriveFile[] }>(`/v1/drive/files?q=${encodeURIComponent(query)}`)
      setDriveFiles(resp.files)
      setHasSearched(true)
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Drive search failed.')
    } finally {
      setSearching(false)
    }
  }

  async function handleImport(file: DriveFile) {
    setImportingId(file.id)
    setImportErrors((prev) => { const next = { ...prev }; delete next[file.id]; return next })
    try {
      const resp = await apiPost<{ document: DocumentRecord }>(
        `/v1/projects/${projectId}/drive/import`,
        { file_id: file.id, name: file.name },
      )
      onDocumentAdded(resp.document)
      // Remove from search results to avoid double-import
      setDriveFiles((prev) => prev.filter((f) => f.id !== file.id))
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Import failed.'
      setImportErrors((prev) => ({ ...prev, [file.id]: msg }))
    } finally {
      setImportingId(null)
    }
  }

  if (statusError && !status) {
    return (
      <p className="drive-status-error" role="alert">{statusError}</p>
    )
  }

  if (!status) {
    return <p className="drive-loading">Checking Drive…</p>
  }

  if (!status.configured) {
    return (
      <p className="drive-not-configured">
        Google Drive not configured on this server.
      </p>
    )
  }

  if (!status.connected) {
    return (
      <div className="drive-connect">
        {statusError && <p className="drive-status-error" role="alert">{statusError}</p>}
        <button
          type="button"
          className="btn btn--ghost drive-connect__btn"
          onClick={() => void handleConnect()}
          disabled={connecting}
        >
          {connecting ? 'Redirecting…' : 'Connect Google Drive'}
        </button>
      </div>
    )
  }

  return (
    <div className="drive-connected">
      {status.email && (
        <p className="drive-email">
          Connected as <span className="mono">{status.email}</span>
        </p>
      )}
      <form className="drive-search" onSubmit={(e) => void handleSearch(e)}>
        <input
          type="search"
          className="drive-search__input"
          placeholder="Search Drive files…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search Google Drive"
          disabled={searching}
        />
        <button
          type="submit"
          className="btn btn--ghost drive-search__btn"
          disabled={searching}
          aria-label="Search"
        >
          {searching ? '…' : 'Search'}
        </button>
        <button
          type="button"
          className="btn btn--ghost drive-search__browse"
          disabled={searching}
          onClick={() => void openFolder({ id: '', name: 'My Drive' }, true)}
          aria-label="Browse my Drive"
        >
          Browse
        </button>
      </form>
      {searchError && <p className="drive-search__error" role="alert">{searchError}</p>}
      {folderStack.length > 0 && (
        <nav className="drive-breadcrumbs" aria-label="Drive folder navigation">
          <button
            type="button"
            className="drive-breadcrumb"
            onClick={() => { setFolderStack([]); setDriveFiles([]); setHasSearched(false) }}
          >
            ↑ Back to search
          </button>
          {folderStack.map((crumb, i) => (
            <span key={crumb.id || `crumb-${i}`}>
              <span className="drive-breadcrumb-sep"> / </span>
              <button
                type="button"
                className="drive-breadcrumb"
                onClick={() => void openFolder(crumb, false)}
                disabled={i === folderStack.length - 1 || searching}
              >
                {crumb.name}
              </button>
            </span>
          ))}
        </nav>
      )}
      {driveFiles.length > 0 && (
        <ul className="drive-file-list" aria-label="Google Drive files">
          {driveFiles.slice(0, 300).map((file) => (
            <li
              key={file.id}
              className={`drive-file-row${file.is_folder ? ' drive-file-row--folder' : ''}`}
            >
              <span className="drive-file-row__name" title={file.name}>
                {file.is_folder && (
                  <span className="drive-file-row__folder-marker">[folder]</span>
                )}
                {file.is_folder ? ' ' : ''}{file.name}
              </span>
              <div className="drive-file-row__actions">
                {importErrors[file.id] && (
                  <span className="drive-file-row__error" role="alert">
                    {importErrors[file.id]}
                  </span>
                )}
                {file.is_folder ? (
                  <button
                    type="button"
                    className="btn btn--ghost drive-file-row__open"
                    disabled={searching}
                    onClick={() => void openFolder({ id: file.id, name: file.name }, true)}
                  >
                    Open
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn--ghost drive-file-row__add"
                    disabled={importingId === file.id}
                    onClick={() => void handleImport(file)}
                  >
                    {importingId === file.id ? '…' : 'Add'}
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
      {!searching && hasSearched && driveFiles.length === 0 && !searchError && (
        <p className="drive-no-results">No files found.</p>
      )}
    </div>
  )
}

// ── ProjectWorkspace ────────────────────────────────────────────────────────

type WorkspaceState =
  | { tag: 'loading' }
  | { tag: 'not-found' }
  | { tag: 'error'; message: string }
  | { tag: 'ready'; project: ProjectDetail }

export default function ProjectWorkspace() {
  const { id } = useParams<{ id: string }>()
  return <ProjectWorkspaceInner key={id ?? 'none'} id={id} />
}

/** How long the workspace waits for the project read before it says so. */
const PROJECT_READ_DEADLINE_MS = 60_000

/**
 * This tab's session storage, or null where it is unavailable. The open
 * thread is remembered per tab: a reload or a return to the workspace in
 * the same tab reopens it, and a tab opened fresh starts its own thread
 * instead of the one another tab left open.
 */
function browserStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage : null
  } catch {
    return null
  }
}

function ProjectWorkspaceInner({ id }: { id: string | undefined }) {

  const [wsState, setWsState] = useState<WorkspaceState>(
    () => (id ? { tag: 'loading' } : { tag: 'not-found' }),
  )
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [streaming, setStreaming] = useState(false)
  // LLM availability — flipped false when a stream errors, true again once a
  // stream completes cleanly. Drives the rail badge's "AI unavailable" state.
  const [llmAvailable, setLlmAvailable] = useState(true)

  // PR #101 / Quarry redesign:
  //   rightExpanded — right panel covers main + left as a full-width overlay
  //   driveModalOpen — DrivePanel rendered as a modal (opened from + popover)
  const [rightExpanded, setRightExpanded] = useState(false)
  const [driveModalOpen, setDriveModalOpen] = useState(false)
  const [calendarOpen, setCalendarOpen] = useState(false)
  const [whatsappOpen, setWhatsappOpen] = useState(false)
  // The Scheduler, open on the list or on a card of the chat being edited.
  const [scheduler, setScheduler] = useState<{ card: WaitingCard | null } | null>(null)
  const [previewRequest, setPreviewRequest] = useState<{ docId: string; nonce: number } | null>(null)
  // W3: a marker clicked in an answer opens the Sources tab on its entry.
  const [sourcesRequest, setSourcesRequest] = useState<{ marker: number; nonce: number } | null>(null)
  // One counter numbers every side-panel request (a document preview, a
  // marker's entry); the panel shows the higher number. A clock is no order:
  // two clicks in one millisecond tie, and a clock set back runs backwards.
  const panelRequestSeq = useRef(0)
  const nextPanelRequest = useCallback(() => {
    panelRequestSeq.current += 1
    return panelRequestSeq.current
  }, [])
  const openCitation = useCallback((marker: number) => {
    setSourcesRequest({ marker, nonce: nextPanelRequest() })
  }, [nextPanelRequest])
  useEffect(() => {
    if (!sourcesRequest) return
    document
      .getElementById(`citation-entry-${sourcesRequest.marker}`)
      ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [sourcesRequest])

  // ── / agent-picker: available agents + the user's pinned choice ───────────
  // A pinned agent is sent as `agent` on /v1/chat/stream and runs directly
  // (bypassing the auto-router). null = automatic routing (today's behavior).
  const [agents, setAgents] = useState<AgentOption[]>([])
  const [pinnedAgent, setPinnedAgent] = useState<string | null>(null)
  useEffect(() => {
    let cancelled = false
    apiGet<{ agents: AgentOption[] }>('/v1/agents')
      .then((r) => { if (!cancelled) setAgents(r.agents ?? []) })
      .catch(() => { /* picker is optional — silent on failure */ })
    return () => { cancelled = true }
  }, [])

  // The open session is remembered per project in this tab: a reload,
  // or leaving the workspace and coming back, reopens the same thread with
  // its stored history. With nothing remembered, opening a project and
  // "New chat" each mint a new id; the legacy stable id is never the
  // composer thread. The list is GET /v1/projects/{id}/conversations.
  const [restoredConversationId] = useState<string | null>(() =>
    readRememberedSession(id, browserStorage()),
  )
  const [activeConversationId, setActiveConversationId] = useState<string | null>(() =>
    restoredConversationId ?? (id ? mintConversationId(id, freshSessionEntropy()) : null),
  )
  const [conversationList, setConversationList] = useState<ConversationSummary[]>([])
  const conversationId = activeConversationId
  const activeIdRef = useRef<string | null>(activeConversationId)
  activeIdRef.current = activeConversationId
  useEffect(() => {
    rememberSession(id, activeConversationId, browserStorage())
  }, [id, activeConversationId])

  // W2: the open session's own files (uploaded in it or produced by it),
  // shown under "This session" above the project's documents. Re-read when
  // the session changes, after an upload and after each answer; a reply for
  // a session the user has since left is dropped.
  // Rows are stored with the session they belong to, so another session's
  // rows are never shown while the new session's reply is in flight. A
  // failed read is kept as an error state (G-1), never shown as "no files".
  const [sessionDocsState, setSessionDocsState] = useState<SessionDocumentsState | null>(null)
  const sessionDocsStateRef = useRef<SessionDocumentsState | null>(null)
  const sessionDocs = sessionDocumentsView(sessionDocsState, activeConversationId)
  const refreshSessionDocuments = useCallback(() => {
    const cid = activeIdRef.current
    if (!id || !cid) return
    void readSessionDocuments(
      apiGet,
      `/v1/projects/${id}/conversations/${encodeURIComponent(cid)}/documents`,
      cid,
      () => activeIdRef.current,
      sessionDocsStateRef.current,
    ).then((next) => {
      if (!next) return
      sessionDocsStateRef.current = next
      setSessionDocsState(next)
    })
  }, [id])
  useEffect(() => {
    refreshSessionDocuments()
  }, [refreshSessionDocuments, activeConversationId])

  const refreshConversations = useCallback(() => {
    if (!id) return
    apiGet<{ conversations: ConversationSummary[] }>(`/v1/projects/${id}/conversations`)
      .then((r) => setConversationList(orderSessionsNewestFirst(r.conversations ?? [])))
      .catch(() => { /* history list is progressive enhancement */ })
  }, [id])

  // Mirror messages into a ref so handleSend can read current history without
  // being a stale closure or needing messages in its dependency array.
  const messagesRef = useRef<ChatMessage[]>([])
  useEffect(() => { messagesRef.current = messages }, [messages])

  // Abort controller — cancel in-flight stream on unmount or re-send
  const abortRef = useRef<AbortController | null>(null)

  // Synchronous in-flight guard. The `streaming` STATE lags a render behind the
  // send, so a second message fired in that window slipped past `if (streaming)`
  // and ran handleSend again — whose abortRef.abort() KILLED the first turn,
  // which then vanished with no answer (the "rapid-send drop"). A ref flips
  // synchronously, so a racing second send is rejected before it can touch the
  // in-flight stream.
  const streamingRef = useRef(false)

  // S4: document_ids attached via the composer since the last send. The
  // upload response's real doc id is kept here and shipped alongside the
  // inline [attached: name] marker (which the backend also parses as a
  // fallback), then cleared once the send goes out.
  const pendingAttachedDocIdsRef = useRef<string[]>([])

  // Documents pinned from the sidebar ("Ask about this document"). The
  // next send carries their ids as document_ids, the same path a composer
  // upload uses; the server resolves each id to the document after its
  // access check. The ref mirrors the state for the send callback.
  const [pinnedDocs, setPinnedDocs] = useState<PinnedDocument[]>([])
  const pinnedDocsRef = useRef<PinnedDocument[]>([])
  const updatePinnedDocs = useCallback((next: (prev: PinnedDocument[]) => PinnedDocument[]) => {
    setPinnedDocs((prev) => {
      const value = next(prev)
      pinnedDocsRef.current = value
      return value
    })
  }, [])

  // The list as last rendered, for handlers that must not double-count.
  const documentsRef = useRef<DocumentRecord[]>([])
  useEffect(() => { documentsRef.current = documents }, [documents])

  // The chat pane's totals come from the server, never from one page.
  const [docTotals, setDocTotals] = useState<{ held: number | null; searchable: number | null }>(
    { held: null, searchable: null },
  )

  // ── Load project ──────────────────────────────────────────────────────────

  // A project read that never answers would hold the page on "Loading
  // project…" with no composer; past this deadline it ends in the error
  // state, whose retry reads the project again.
  const [projectReadAttempt, setProjectReadAttempt] = useState(0)
  const retryProjectRead = useCallback(() => {
    setWsState({ tag: 'loading' })
    setProjectReadAttempt((n) => n + 1)
  }, [])

  useEffect(() => {
    if (!id) return
    refreshConversations()
    let cancelled = false
    void (async () => {
      try {
        const project = await apiGet<ProjectDetail>(`/v1/projects/${id}`, { timeoutMs: PROJECT_READ_DEADLINE_MS })
        if (cancelled) return
        setWsState({ tag: 'ready', project })
        setDocuments((project.documents ?? []).filter(belongsToProjectList))
        setDocTotals({
          held: project.held_document_count ?? null,
          searchable: project.searchable_document_count ?? null,
        })
      } catch (err) {
        if (cancelled) return
        if (err instanceof ApiError && err.status === 404) {
          setWsState({ tag: 'not-found' })
        } else {
          setWsState({
            tag: 'error',
            message: err instanceof Error ? err.message : 'Failed to load project.',
          })
        }
      }
    })()
    return () => { cancelled = true }
  }, [id, refreshConversations, projectReadAttempt])

  // ── Chat session switching (Quarry CHAT HISTORY) ──────────────────────────

  // A page that lost an answer's stream (the reader went away, the stream
  // closed without its end event) asks the store for it: the server runs the
  // turn on and stores the answer. Bumping the generation stops a running
  // wait (a new send, another session, a new chat); so does unmounting.
  const storedAnswerWaitRef = useRef(0)
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  // What the server last said about a turn in flight, per session: the
  // stored rows alone cannot say a question is still being answered.
  const turnInFlightRef = useRef<{ convId: string; running: boolean; question: string | null } | null>(null)

  const fetchSessionRows = useCallback((convId: string): Promise<ChatMessage[]> =>
    apiGet<{
      messages: Array<{ id?: string; role: string; content: string; citations?: unknown; coverage?: unknown; provenance?: unknown }>
      turn?: { running?: boolean; question?: string | null }
    }>(
      `/v1/agents/conversations/${convId}/messages`,
    ).then((hist) => {
      turnInFlightRef.current = {
        convId,
        running: Boolean(hist.turn?.running),
        question: typeof hist.turn?.question === 'string' ? hist.turn.question : null,
      }
      return (hist.messages ?? []).map((m): ChatMessage => {
          const role = (m.role === 'user' ? 'user' : 'assistant') as MessageRole
          if (role === 'user') return { id: msgId(), role, content: m.content }
          // A reopened answer keeps what rode beside it live (W3): its
          // citation entries and coverage for the Sources panel, and its
          // provenance for "Why this answer". The server numbers the stored
          // text and its entries together, so the markers link as they did.
          return {
            id: msgId(),
            role,
            content: sanitizeAssistantContent(m.content),
            citations: readCitations(m.citations),
            coverage: readCoverage(m.coverage),
            provenance: Array.isArray(m.provenance) ? (m.provenance as ProvenanceEntry[]) : undefined,
            storedId: typeof m.id === 'string' && m.id ? m.id : undefined,
          }
      })
    }), [])

  const turnInFlight = useCallback((convId: string) => {
    const turn = turnInFlightRef.current
    return turn && turn.convId === convId ? turn : null
  }, [])

  // How many answers came to the page from the server's store, not streamed.
  const [landed, setLanded] = useState(0)
  const waitForStoredAnswerOf = useCallback((convId: string, minUserRows: number) => {
    const generation = ++storedAnswerWaitRef.current
    void waitForStoredAnswer({
      fetchRows: () => fetchSessionRows(convId),
      shouldStop: () => !mountedRef.current
        || storedAnswerWaitRef.current !== generation
        || activeIdRef.current !== convId,
      sleep: (ms) => new Promise<void>((resolve) => { setTimeout(resolve, ms) }),
      minUserRows,
      inFlight: () => Boolean(turnInFlight(convId)?.running),
    }).then((rows) => {
      if (!rows) {
        // No answer is coming for a turn the page was showing as running
        // (it was stopped, or failed): say so in place of "still working".
        if (!mountedRef.current || storedAnswerWaitRef.current !== generation
          || activeIdRef.current !== convId) return
        setMessages((prev) => prev.map((m) => (
          m.role === 'assistant' && m.content === STILL_RUNNING_MESSAGE
            ? { ...m, content: INTERRUPTED_MESSAGE, error: true }
            : m
        )))
        return
      }
      const kept = historyBelongsToSession(convId, activeIdRef.current, rows)
      if (kept) {
        setMessages(kept)
        setLanded((n) => n + 1)
      }
    })
  }, [fetchSessionRows, turnInFlight])

  const loadSessionHistory = useCallback((convId: string) => {
    fetchSessionRows(convId)
      .then((loaded) => {
        const kept = historyBelongsToSession(convId, activeIdRef.current, loaded)
        if (!kept) return
        const reopened = reopenedSession(kept, turnInFlight(convId))
        const shown = reopened.rows.map((m): ChatMessage => (
          'id' in m ? m : { id: msgId(), role: 'user', content: m.content }
        ))
        if (!reopened.waiting) {
          setMessages(shown)
          return
        }
        // A turn in flight is shown as running; a stored question with no
        // answer and no turn in flight as interrupted. Either line is
        // replaced by the answer when the server stores one.
        setMessages([
          ...shown,
          reopened.waiting === 'running'
            ? { id: msgId(), role: 'assistant', content: STILL_RUNNING_MESSAGE }
            : { id: msgId(), role: 'assistant', content: INTERRUPTED_MESSAGE, error: true },
        ])
        waitForStoredAnswerOf(convId, reopened.userRows)
      })
      .catch((err: unknown) => {
        // A remembered session this caller can no longer open (deleted on
        // another device, another user signed in on this browser) is not
        // shown as an error: a fresh session takes its place.
        if (err instanceof ApiError && err.status === 404 && id
          && activeIdRef.current === convId) {
          const next = mintConversationId(id, freshSessionEntropy())
          activeIdRef.current = next
          setActiveConversationId(next)
        }
      })
  }, [id, fetchSessionRows, waitForStoredAnswerOf])

  // The controller the user cancelled (another session, a new chat). Any
  // other abort -- unmount, a re-send -- is not the user's own.
  const userAbortedRef = useRef<AbortController | null>(null)

  // The user's Stop. The controller they stopped (so its abort reads as a
  // stop, not a lost connection), the session its turn runs in, the bubble
  // its answer is written in, and the POST /v1/chat/stop still on its way:
  // the next send waits for it, so the server has freed the session before
  // the next question reaches it.
  const userStoppedRef = useRef<AbortController | null>(null)
  const runningConversationIdRef = useRef<string | null>(null)
  const runningAnswerIdRef = useRef<string | null>(null)
  const stopRequestRef = useRef<Promise<void> | null>(null)

  const handleStop = useCallback(() => {
    const controller = abortRef.current
    if (!streamingRef.current || !controller || controller.signal.aborted) return
    userStoppedRef.current = controller
    storedAnswerWaitRef.current++
    controller.abort()
    const convId = runningConversationIdRef.current
    if (!convId) return
    const answerId = runningAnswerIdRef.current
    const request = apiPost<{ stopped: boolean; message_id?: string }>('/v1/chat/stop', { conversation_id: convId })
      .then((reply) => {
        // The row the stopped answer was stored in, when there is one: its
        // download and feedback name the answer by it.
        const storedId = reply.message_id
        if (storedId) setMessages((prev) => prev.map((m) => (m.id === answerId ? { ...m, storedId } : m)))
      })
      .catch(() => undefined)
      .finally(() => {
        if (stopRequestRef.current === request) stopRequestRef.current = null
      })
    stopRequestRef.current = request
  }, [])

  // The optional blocks the server lists as on; none until it answers.
  const [blocksOn, setBlocksOn] = useState<string[]>([])
  const blocksOnRef = useRef<string[]>([])
  useEffect(() => {
    let live = true
    void fetchBlocksOn(API_BASE, getToken()).then((on) => {
      if (!live) return
      blocksOnRef.current = on
      setBlocksOn(on)
    })
    return () => {
      live = false
    }
  }, [])
  const confirmations = useConfirmations(conversationId, hasCards(blocksOn), streaming)
  const deliveries = useDeliveries(conversationId, sendsOut(blocksOn), streaming, landed)
  const timed = useTimedActions(id, isOn(blocksOn, SCHEDULER))

  const openConversation = useCallback((convId: string) => {
    userAbortedRef.current = abortRef.current
    storedAnswerWaitRef.current++
    abortRef.current?.abort()
    activeIdRef.current = convId
    setActiveConversationId(convId)
    setMessages([])
    loadSessionHistory(convId)
  }, [loadSessionHistory])

  // How often the user has gone on to something themselves: picked a chat,
  // begun one, asked. The page opens chats too (a link's, a fresh one for a
  // remembered chat that is gone), and those are not counted.
  const userMovesRef = useRef(0)
  const handleSelectConversation = useCallback((convId: string) => {
    userMovesRef.current += 1
    openConversation(convId)
  }, [openConversation])

  // Reopen the remembered session once, when the workspace mounts.
  useEffect(() => {
    if (restoredConversationId) loadSessionHistory(restoredConversationId)
  }, [restoredConversationId, loadSessionHistory])

  // A link to one chat (?chat=, as the phone gets it). The chat is asked for
  // first, under the server's own access check, and then opened as from the
  // list; one that cannot be opened leaves the page as it was. The link is
  // read once, so a reload stays on the chat the user is in by then.
  const [params, setParams] = useSearchParams()
  const askedChat = params.get('chat')
  const [linkProblem, setLinkProblem] = useState('')
  useEffect(() => {
    if (askedChat === null) return
    setParams((was) => {
      const rest = new URLSearchParams(was)
      rest.delete('chat')
      return rest
    }, { replace: true })
    const chat = restorableSessionId(id, askedChat)
    const before = userMovesRef.current
    void (chat ? fetchSessionRows(chat) : Promise.resolve([]))
      .then((rows) => (rows.length > 0 || (chat && turnInFlight(chat)?.running)
        ? '' : 'The chat in this link could not be opened. It may have been deleted, or it is not yours.'))
      .catch((err: unknown) => (err instanceof ApiError && (err.status === 403 || err.status === 404)
        ? 'The chat in this link could not be opened. It may have been deleted, or it is not yours.'
        : 'The chat in this link could not be opened just now. Open the link again in a moment.'))
      .then((problem) => {
        if (!mountedRef.current) return
        setLinkProblem(problem)
        // Not when the user has gone on to something else meanwhile.
        if (!problem && chat && userMovesRef.current === before && !streamingRef.current) openConversation(chat)
      })
  }, [id, askedChat, setParams, fetchSessionRows, turnInFlight, openConversation])

  const handleNewConversation = useCallback(() => {
    if (!id) return
    userMovesRef.current += 1
    userAbortedRef.current = abortRef.current
    storedAnswerWaitRef.current++
    abortRef.current?.abort()
    const next = mintConversationId(id, freshSessionEntropy())
    activeIdRef.current = next
    setActiveConversationId(next)
    setMessages([])
  }, [id])

  const handleRenameConversation = useCallback(async (convId: string, title: string) => {
    const problem = renameTitleError(title)
    if (problem) throw new Error(problem)
    if (!id) return
    const updated = await apiPatch<{ title: string }>(
      `/v1/projects/${id}/conversations/${encodeURIComponent(convId)}`,
      { title },
    )
    setConversationList((prev) =>
      prev.map((row) => (row.id === convId ? { ...row, title: updated.title } : row)),
    )
  }, [id])

  const handleDeleteConversation = useCallback(async (convId: string) => {
    if (!id) return
    await apiDelete<{ status: string }>(
      `/v1/projects/${id}/conversations/${encodeURIComponent(convId)}`,
    )
    // Read the open id before the list update: deleting the open session
    // replaces it with a fresh one, deleting another leaves it alone.
    const { replaceActive } = afterSessionDeleted([], convId, activeIdRef.current)
    setConversationList((prev) => afterSessionDeleted(prev, convId, activeIdRef.current).rows)
    if (replaceActive) handleNewConversation()
  }, [id, handleNewConversation])

  // ── Document mutation callbacks ───────────────────────────────────────────

  // The list is newest first, so a new document goes on top. The totals
  // move with the list; a new upload is not searchable yet. A file attached
  // to a chat session is that session's: it is listed under "This session"
  // (refreshSessionDocuments), never in the project's list, which outlives
  // the chat it was attached in.
  const handleDocumentAdded = useCallback((doc: DocumentRecord) => {
    if (!belongsToProjectList(doc)) return
    if (documentsRef.current.some((d) => d.id === doc.id)) return
    documentsRef.current = [doc, ...documentsRef.current]
    setDocuments((prev) => (prev.some((d) => d.id === doc.id) ? prev : [doc, ...prev]))
    setDocTotals((t) => ({ ...t, held: t.held === null ? null : t.held + 1 }))
  }, [])

  // PR #104: DocumentsPanel is back in the LeftPanel — handler used again.
  const handleDocumentRemoved = useCallback((docId: string) => {
    const gone = documentsRef.current.find((d) => d.id === docId)
    documentsRef.current = documentsRef.current.filter((d) => d.id !== docId)
    setDocuments((prev) => prev.filter((d) => d.id !== docId))
    if (gone) {
      const wasSearchable = (gone.chunk_count ?? 0) > 0
      setDocTotals((t) => ({
        held: t.held === null ? null : Math.max(0, t.held - 1),
        searchable: t.searchable === null || !wasSearchable ? t.searchable : Math.max(0, t.searchable - 1),
      }))
    }
    updatePinnedDocs((prev) => prev.filter((d) => d.id !== docId))
  }, [updatePinnedDocs])

  const handleAskAboutDocument = useCallback((doc: DocumentRecord) => {
    updatePinnedDocs((prev) => (
      prev.some((d) => d.id === doc.id) ? prev : [...prev, { id: doc.id, name: doc.original_name }]
    ))
  }, [updatePinnedDocs])

  const handleUnpinDocument = useCallback((docId: string) => {
    updatePinnedDocs((prev) => prev.filter((d) => d.id !== docId))
  }, [updatePinnedDocs])

  const handleDocumentReplaced = useCallback((doc: DocumentRecord) => {
    setDocuments((prev) => prev.map((row) => (row.id === doc.id ? doc : row)))
  }, [])

  const handlePreviewHydrated = useCallback((docId: string, size: number) => {
    if (!docId || size <= 0) return
    setDocuments((prev) =>
      prev.map((d) =>
        d.id === docId ? { ...d, size, has_file: true } : d,
      ),
    )
  }, [])

  // Cleanup on unmount
  useEffect(() => () => { abortRef.current?.abort() }, [])

  // ── Send + stream ─────────────────────────────────────────────────────────

  const handleSend = useCallback(async (userText: string) => {
    if (streamingRef.current || streaming) return
    streamingRef.current = true
    userMovesRef.current += 1
    storedAnswerWaitRef.current++
    // The session this question belongs to: the ref is set at once by
    // "New chat" and by picking a session, the state only after a render.
    const sendConversationId = activeIdRef.current

    // Snapshot complete prior turns for history (before this user turn)
    const priorMessages = messagesRef.current.filter((m) => !m.streaming && !m.error)
    const userRowsAfterSend = priorMessages.filter((m) => m.role === 'user').length + 1
    const historyForRequest = priorMessages.map((m) => ({
      role: m.role,
      content: m.content,
    }))
    // Files attached in the composer and documents pinned from the sidebar,
    // each id once.
    const requestDocumentIds = Array.from(new Set([
      ...pendingAttachedDocIdsRef.current,
      ...pinnedDocsRef.current.map((d) => d.id),
    ]))

    // Append user message + empty streaming assistant bubble.
    // Drop any stale error bubbles from a prior turn so they don't linger.
    const userMsgId = msgId()
    const assistantMsgId = msgId()

    setMessages((prev) => [
      ...prev.filter((m) => !m.error),
      { id: userMsgId, role: 'user', content: userText },
      { id: assistantMsgId, role: 'assistant', content: '', streaming: true },
    ])
    setStreaming(true)

    // Cancel any previous in-flight stream
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    runningConversationIdRef.current = sendConversationId
    runningAnswerIdRef.current = assistantMsgId

    // Reader-side silence deadline (FOLLOW-UP #92). Resets on every
    // chunk read — token, heartbeat, or tool event all count as proof of
    // life. If 95s pass with no bytes from the server, abort the fetch and
    // surface a friendly timeout banner instead of an indefinite spinner.
    // This is NOT the server wall-clock (CHAT_STREAM_TIMEOUT_SECONDS, 240s
    // default). Heartbeats every CHAT_STREAM_HEARTBEAT_SECONDS keep this
    // timer reset for the whole Kimi reasoning burst.
    const READER_TIMEOUT_MS = 95_000
    let didTimeout = false
    let readerTimer: ReturnType<typeof setTimeout> | null = null
    const resetReaderDeadline = () => {
      if (readerTimer !== null) clearTimeout(readerTimer)
      readerTimer = setTimeout(() => {
        didTimeout = true
        controller.abort()
      }, READER_TIMEOUT_MS)
    }
    const clearReaderDeadline = () => {
      if (readerTimer !== null) {
        clearTimeout(readerTimer)
        readerTimer = null
      }
    }

    try {
      // A Stop just pressed: its request reaches the server first.
      if (stopRequestRef.current) await stopRequestRef.current
      // Repointed to the ORCHESTRATOR front door (not the agent directly). The
      // orchestrator decides: predefined reasoning for a known workflow, else it
      // dispatches to the project-assistant agent (which self-routes generative
      // turns to heavy-reasoning). Everything flows through one entry point.
      // A deploy swaps the single instance and the site answers 502 for a
      // while. Ride through it: see lib/reconnect.js for what is safe to retry.
      const res = await sendWithReconnect(() => fetch(`${API_BASE}/v1/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          // Owner decisions 5 and 7 Dec: every signed-in UI user, in every
          // project, answers on the model-led path with the working sheet.
          // DRIVER_MODE=request honours this header.
          'X-Fork-Driver': 'sheet',
          ...(getToken() ? { Authorization: `Bearer ${getToken()}` } : {}),
        },
        body: JSON.stringify({
          message: userText,
          project_id: id ?? null,
          conversation_id: sendConversationId,
          session_id: sendConversationId ?? undefined,
          history: historyForRequest,
          // / agent-picker: omit (or "auto") = today's automatic routing.
          agent: pinnedAgent ?? undefined,
          // S4: real ids for files attached this turn (marker is the fallback).
          document_ids: requestDocumentIds.length ? requestDocumentIds : undefined,
          // Sent only while a block that says dates in the user's own day is on.
          time_zone: zoneToSend(blocksOnRef.current),
        }),
        signal: controller.signal,
      }),
      async () => (await fetch(`${API_BASE}/livez`, { signal: controller.signal })).ok,
      {
        signal: controller.signal,
        onReconnecting: () =>
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, toolStatus: 'Reconnecting… your message will be sent as soon as the assistant is back.' }
                : m
            )
          ),
      })
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantMsgId ? { ...m, toolStatus: undefined } : m))
      )
      // Sent (ok or not) — the server-side marker parser covers any retry.
      // A pin is for one question: it is cleared with the send.
      // Only what this request carried is cleared: a file that finished
      // uploading while the request was waiting (a slow or reconnecting send)
      // was not in it and stays for the next question.
      pendingAttachedDocIdsRef.current = pendingAttachedDocIdsRef.current
        .filter((docId) => !requestDocumentIds.includes(docId))
      updatePinnedDocs(() => [])

      if (!res.ok || !res.body) {
        let errMsg = `HTTP ${res.status}`
        try {
          const body = await res.json() as { detail?: string }
          if (typeof body.detail === 'string') errMsg = body.detail
        } catch { /* not JSON */ }
        throw new Error(errMsg)
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let sseBuffer = ''
      let accumulatedContent = ''
      let firstTokenReceived = false
      // 'end' is terminal — set on receipt so we stop reading immediately
      // instead of waiting for the server to close the connection (which left
      // the global "typing" spinner + a placeholder bubble hanging after the
      // answer had already rendered).
      let streamEnded = false

      // Arm the wall-clock deadline now that the response has started.
      resetReaderDeadline()

      // Read the stream chunk by chunk
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break

        // Do not reset on raw bytes (partial SSE). Reset per parsed event
        // below, including heartbeats — those fire every ~15s while Kimi is
        // still reasoning. Ignoring them made the UI abort at 95s with
        // "took too long" on multi-tool RFP turns that the server (240s)
        // was still producing.
        sseBuffer += decoder.decode(value, { stream: true })

        // SSE events are separated by \n\n
        const events = sseBuffer.split('\n\n')
        // Last element may be a partial event — keep it in the buffer
        sseBuffer = events.pop() ?? ''

        for (const eventBlock of events) {
          for (const line of eventBlock.split('\n')) {
            if (!line.startsWith('data:')) continue
            const jsonStr = line.slice('data:'.length).trim()
            if (!jsonStr) continue

            let evt: Record<string, unknown>
            try {
              evt = JSON.parse(jsonStr) as Record<string, unknown>
            } catch {
              continue // malformed line — skip
            }

            const evtType = evt['type'] as string | undefined

            // Any parsed event is proof of life, including heartbeat.
            // A truly stalled TCP stream (no events for READER_TIMEOUT_MS)
            // still aborts. A heartbeat-only reasoning burst must not.
            if (evtType) resetReaderDeadline()

            if (evtType === 'start') {
              // Agent stream start — {type, agent}. No session_id to echo back.
            } else if (evtType === 'heartbeat') {
              // Server is alive but the LLM hasn't produced a token yet.
              // Deadline already reset above; render nothing.
            } else if (evtType === 'status') {
              // Turn progress (accepted, searching, writing): shown in the
              // bubble until the first token, so it is never blank.
              const label = typeof evt['label'] === 'string' ? evt['label'] : ''
              if (label) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId && !m.content
                      ? { ...m, toolStatus: label }
                      : m
                  )
                )
              }
            } else if (evtType === 'tool_call') {
              // One short, true line while a tool runs: the server's label
              // for the kind of work (W4). The tool's name, its arguments and
              // the model's query are never in that line. What the call sets
              // out to do, in the server's words, is a row under the answer.
              const status = activityLine(evt)
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, toolStatus: status, steps: addStep(m.steps ?? [], evt) }
                    : m
                )
              )
            } else if (evtType === 'tool_result') {
              // Tool finished — clear the status and close its row with
              // what came back; real tokens follow.
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, toolStatus: undefined, steps: addStep(m.steps ?? [], evt) }
                    : m
                )
              )
            } else if (evtType === 'sheet') {
              // The working sheet as it stands after a round: kept on the
              // bubble, so an answer that ends early still shows it.
              const sheet = evt['sheet']
              if (sheet && typeof sheet === 'object') {
                setMessages((prev) =>
                  prev.map((m) => (m.id === assistantMsgId ? { ...m, sheet } : m))
                )
              }
            } else if (evtType === 'token') {
              const token = typeof evt['content'] === 'string' ? evt['content'] : ''
              // Clear toolStatus on the first real token so no ghost label appears.
              if (!firstTokenReceived) {
                firstTokenReceived = true
                accumulatedContent += token
                const snap = sanitizeAssistantContent(accumulatedContent)
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, content: snap, streaming: true, toolStatus: undefined }
                      : m
                  )
                )
              } else {
                accumulatedContent += token
                const snap = sanitizeAssistantContent(accumulatedContent)
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, content: snap, streaming: true }
                      : m
                  )
                )
              }
            } else if (evtType === 'end') {
              streamEnded = true
              // Prefer the server's authoritative sanitized content when present
              // (covers SYNTHESIS_STREAMING races where raw tool JSON was flushed
              // into accumulated tokens before sanitize).
              const serverContent =
                typeof evt['content'] === 'string' ? evt['content'] : ''
              const finalContent = sanitizeAssistantContent(
                serverContent || accumulatedContent,
              )
              const rawSources = Array.isArray(evt['sources']) ? (evt['sources'] as ChatMessage['sources']) : []
              const rawExports = Array.isArray(evt['exports']) ? (evt['exports'] as ChatMessage['exports']) : []
              const rawProvenance = Array.isArray(evt['provenance']) ? (evt['provenance'] as ProvenanceEntry[]) : []
              const rawCitations = readCitations(evt['citations']) ?? []
              const rawCoverage = readCoverage(evt['coverage'])
              const rawDetails = readDetails(evt['details'])
              const rawSheet = evt['sheet'] && typeof evt['sheet'] === 'object' ? evt['sheet'] : undefined
              const rawEnded = typeof evt['ended'] === 'string' ? evt['ended'] : undefined
              const rawStoredId =
                typeof evt['message_id'] === 'string' && evt['message_id'] ? evt['message_id'] : undefined
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, content: m.error && !finalContent.trim() ? m.content : finalContent, ...turnOver(m), sources: rawSources, exports: rawExports, provenance: rawProvenance, citations: rawCitations, coverage: rawCoverage, details: rawDetails, sheet: rawSheet ?? m.sheet, ended: rawEnded, storedId: rawStoredId }
                    : m
                )
              )
              setLlmAvailable(true)
            } else if (evtType === 'error') {
              const rawMsg =
                typeof evt['message'] === 'string'
                  ? evt['message']
                  : 'stream error'
              const friendly = friendlyErrorMessage(rawMsg)
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, ...brokenOffBubble(m, friendly), ...turnOver(m) }
                    : m
                )
              )
              // Error bubble persists until the user sends a new message or
              // clears the conversation — no 8s self-delete, which made a
              // failure look like a silent hang. Unlock the composer so the
              // user can retry immediately.
              setLlmAvailable(true)
            }
          }
        }
        // Terminal 'end' event seen — stop reading now (don't wait for the
        // server to close the socket, which left the spinner hanging).
        if (streamEnded) {
          try { await reader.cancel() } catch { /* already closing */ }
          clearReaderDeadline()
          break
        }
      }

      // If no explicit 'end' event arrived, finalise anyway. A stream that
      // closed with nothing in it (the server restarted mid-turn, the
      // connection dropped) would otherwise leave an empty answer with no
      // word to the user -- say what happened so they can send it again.
      const interrupted = isInterruptedStream(streamEnded, accumulatedContent)
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId && m.streaming
            ? interrupted
              ? { ...m, content: INTERRUPTED_MESSAGE, ...turnOver(m), error: true }
              : { ...m, ...turnOver(m) }
            : m
        )
      )
      if (interrupted) {
        setLlmAvailable(true)
        if (sendConversationId) waitForStoredAnswerOf(sendConversationId, userRowsAfterSend)
      }
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        if (didTimeout) {
          // OUR timeout fired (95s of reader silence) — surface a friendly
          // error rather than the silent-cancel UX, otherwise the user is
          // left with an indefinite spinner that just vanished.
          const friendly = friendlyErrorMessage('timeout')
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, ...brokenOffBubble(m, friendly), ...turnOver(m) }
                : m
            )
          )
          // Error bubble persists (no 8s self-delete). Unlock composer to retry.
          setLlmAvailable(true)
          if (sendConversationId) waitForStoredAnswerOf(sendConversationId, userRowsAfterSend)
          return
        }
        if (userStoppedRef.current === controller) {
          // The user pressed Stop: the words that arrived stay, and the
          // bubble says in plain words that the user stopped it. Nothing is
          // fetched afterwards: the server stores the same words, and the
          // stop's reply names their row (handleStop).
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, content: stoppedBubbleContent(m.content), ...turnOver(m), error: false, ended: 'stopped' }
                : m
            )
          )
          return
        }
        if (userAbortedRef.current === controller) {
          // The user's own cancel (another session, a new chat): mark the
          // assistant message done, keep content, clear tool status.
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId && m.streaming
                ? { ...m, ...turnOver(m) }
                : m
            )
          )
          return
        }
        // Not the user's cancel: the reader went away while the server may
        // still be answering. Never an empty bubble: say it was interrupted,
        // then fetch the stored answer for this conversation.
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId && m.streaming
              ? m.content.trim()
                ? { ...m, ...turnOver(m) }
                : { ...m, content: INTERRUPTED_MESSAGE, ...turnOver(m), error: true }
              : m
          )
        )
        if (sendConversationId) waitForStoredAnswerOf(sendConversationId, userRowsAfterSend)
        return
      }
      const rawMsg = err instanceof Error ? err.message : 'stream failed'
      const friendly = err instanceof ReconnectGaveUp ? err.message : friendlyErrorMessage(rawMsg)
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? { ...m, ...brokenOffBubble(m, friendly), ...turnOver(m) }
            : m
        )
      )
      // Error bubble persists (no 8s self-delete). Unlock composer to retry.
      setLlmAvailable(true)
    } finally {
      clearReaderDeadline()
      streamingRef.current = false
      setStreaming(false)
      // First message stamps the session title server-side — refresh the
      // sidebar CHAT HISTORY list so the new session appears named.
      refreshConversations()
      refreshSessionDocuments()
    }
  }, [id, streaming, refreshConversations, refreshSessionDocuments, pinnedAgent, updatePinnedDocs, waitForStoredAnswerOf])

  // ── Render ────────────────────────────────────────────────────────────────

  const projectName = wsState.tag === 'ready' ? wsState.project.name : (id ?? '—')

  const breadcrumb = (
    <>
      <Link to="/" className="nav-item">Projects</Link>
      <span className="nav-sep">/</span>
      <span className="nav-item nav-item--active mono">{projectName}</span>
    </>
  )

  if (wsState.tag === 'loading') {
    return (
      <div className="workspace-shell page-shell">
        <AppHeader breadcrumb={breadcrumb} />
        <div className="workspace-loading">
          <span className="workspace-loading__label">Loading project…</span>
        </div>
      </div>
    )
  }

  if (wsState.tag === 'not-found') {
    return (
      <div className="workspace-shell page-shell">
        <AppHeader breadcrumb={breadcrumb} />
        <div className="workspace-notfound">
          <span className="workspace-notfound__code">404</span>
          <h2>Project not found</h2>
          <p className="workspace-notfound__message">
            This project doesn&apos;t exist or you don&apos;t have access to it.
          </p>
          <Link to="/" className="btn btn--primary" style={{ textDecoration: 'none' }}>
            ← Back to projects
          </Link>
        </div>
      </div>
    )
  }

  if (wsState.tag === 'error') {
    return (
      <div className="workspace-shell page-shell">
        <AppHeader breadcrumb={breadcrumb} />
        <div className="workspace-notfound">
          <span className="workspace-notfound__code">Error</span>
          <h2>Could not load project</h2>
          <p className="workspace-notfound__message">{wsState.message}</p>
          <button type="button" className="btn btn--primary" onClick={retryProjectRead}>
            Try again
          </button>
          <Link to="/" className="btn btn--ghost" style={{ textDecoration: 'none' }}>
            ← Back to projects
          </Link>
        </div>
      </div>
    )
  }

  const { project } = wsState
  const mode = readinessMode(project.readiness, llmAvailable)
  const composerIsBlocked = composerBlocked(mode)
  const composerBlockedReason = composerIsBlocked ? readinessModeTooltip(mode) : undefined

  // Latest assistant message's sources drive the right-panel SourcesList and
  // the DocumentGraph "cited" highlight. Falls back to undefined when the
  // last message is the user, an error bubble, or has no sources yet.
  const latestAssistant = [...messages].reverse().find(
    (m) => m.role === 'assistant' && !m.error,
  )
  const latestSources = latestAssistant?.sources ?? []
  const latestProvenance = latestAssistant?.provenance ?? []
  const citedDocIds = latestSources.map((s) => s.doc_id)
  // One handler opens a cited document in the preview pane — shared by the
  // Sources list and the per-input "document" links in Why this answer.
  const openSource = (s: CitedSource) => {
    if (!s.doc_id) return
    setPreviewRequest({ docId: s.doc_id, nonce: nextPanelRequest() })
  }

  // Sources the answer cited that this project does not own — Master-Corpus
  // fallback hits. Deduplicated by doc_id (one document usually contributes
  // several chunks, and the panel lists documents, not chunks). Feeds the
  // DocumentGraph so a project with zero own-documents still shows what the
  // answer was actually grounded in, instead of a bare "No documents yet"
  // beside an answer citing three files.
  // NOT a hook. This sits BELOW the wsState early returns (loading /
  // not-found / error), so a useMemo here is skipped on the loading render
  // and called on the next one — React error #310, "Rendered more hooks than
  // during the previous render", which crashed the whole workspace into the
  // error boundary on load. Shipped that way in #304; caught live.
  //
  // The work is a single pass over at most a handful of sources, so it does
  // not need memoising. Keeping it as a plain computation makes it immune to
  // its position in the component.
  const citedExternalDocs = (() => {
    const owned = new Set(documents.map((d) => d.id))
    const seen = new Set<string>()
    const out: { id: string; original_name: string }[] = []
    for (const s of latestSources) {
      if (!s.doc_id || owned.has(s.doc_id) || seen.has(s.doc_id)) continue
      seen.add(s.doc_id)
      out.push({ id: s.doc_id, original_name: s.doc_name || s.doc_id })
    }
    return out
  })()
  const citedPreviewDocs = (() => {
    const seen = new Set<string>()
    const out: { id: string; original_name: string }[] = []
    for (const s of latestSources) {
      if (!s.doc_id || seen.has(s.doc_id)) continue
      seen.add(s.doc_id)
      out.push({ id: s.doc_id, original_name: s.doc_name || s.doc_id })
    }
    return out
  })()
  void mode  // mode used inside left panel via DocumentsPanel/onClear hooks below

  // PR #104: DocumentsPanel is back, rendered as a slot inside LeftPanel
  // (between Projects and Conversation). Conversation Clear + Export
  // handlers are also lifted out so the LeftPanel can drive them directly
  // without duplicating fetch wiring. Drive still opens as a modal from
  // the ChatComposer's + popover.

  // Every export the page offers goes through here. The server keeps what
  // it serves in a session as that session's Produced document (W2), so
  // after ANY successful export the session's list is re-read at once; a
  // control that skipped this left "No files in this session yet" showing.
  async function downloadExport(
    url: string,
    init: RequestInit,
    fallbackName: string,
    failLabel: string,
  ) {
    const token = getToken() || ''
    try {
      const res = await fetch(url, {
        ...init,
        headers: { ...(init.headers as Record<string, string> | undefined), Authorization: `Bearer ${token}` },
      })
      if (!res.ok) {
        const detail = await res.text().catch(() => '')
        alert(`${failLabel} failed (${res.status}): ${detail.slice(0, 200)}`)
        return
      }
      const blob = await res.blob()
      const a = document.createElement('a')
      const objUrl = URL.createObjectURL(blob)
      a.href = objUrl
      const cd = res.headers.get('Content-Disposition') || ''
      const m = /filename="?([^";]+)"?/.exec(cd)
      a.download = m?.[1] || fallbackName
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(objUrl)
      refreshSessionDocuments()
    } catch (err) {
      alert(`${failLabel} error: ${(err as Error).message}`)
    }
  }

  async function exportConversation() {
    if (!id || !conversationId) return
    await downloadExport(
      `${API_BASE}/v1/projects/${id}/conversations/${conversationId}/export?format=docx`,
      { method: 'POST' },
      `the-fork-${conversationId.slice(0, 8)}.docx`,
      'Export',
    )
  }

  async function clearConversation() {
    if (!id || !conversationId) return
    if (!window.confirm(
      'Clear this conversation? The chat history on the server will be wiped. This cannot be undone.',
    )) return
    try {
      const token = getToken() || ''
      const res = await fetch(
        `${API_BASE}/v1/projects/${id}/conversations/${conversationId}/clear`,
        {
          method: 'POST',
          headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
          body: '{}',
        },
      )
      if (!res.ok) {
        alert(`Clear failed (${res.status})`)
        return
      }
      setMessages([])
    } catch (err) {
      alert(`Clear failed: ${(err as Error).message}`)
    }
  }

  return (
    <>
    <WorkspaceShell
      header={<AppHeader breadcrumb={breadcrumb} />}
      rightExpanded={rightExpanded}
      onRightOpen={() => setRightExpanded(true)}
      left={
        <LeftPanel
          activeProjectId={id}
          activeProjectName={projectName}
          onOpenCalendar={() => setCalendarOpen(true)}
          onOpenScheduler={isOn(blocksOn, SCHEDULER) ? () => setScheduler({ card: null }) : undefined}
          onOpenWhatsApp={isOn(blocksOn, WHATSAPP) ? () => setWhatsappOpen(true) : undefined}
          newResults={timed.newResults}
          messageCount={messages.length}
          onExportConversation={exportConversation}
          conversations={conversationList}
          activeConversationId={conversationId}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onRenameConversation={handleRenameConversation}
          onDeleteConversation={handleDeleteConversation}
          blocksOn={blocksOn}
          onClearConversation={clearConversation}
          sessionDocuments={sessionDocs}
          onRetrySessionDocuments={refreshSessionDocuments}
          documents={
            <DocumentsPanel
              projectId={id ?? ''}
              sessionId={conversationId}
              documents={documents}
              onDocumentAdded={(doc) => {
                handleDocumentAdded(doc)
                refreshSessionDocuments()
              }}
              onDocumentRemoved={handleDocumentRemoved}
              onDocumentReplaced={handleDocumentReplaced}
              onAsk={handleAskAboutDocument}
              pinnedIds={pinnedDocs.map((d) => d.id)}
              mayAdd={project?.may_add_documents !== false}
            />
          }
        />
      }
      main={
        <div className="workspace-main">
          {linkProblem && (
            <p className="workspace-main__notice" role="alert">
              {linkProblem}
              <button type="button" onClick={() => setLinkProblem('')}>Close</button>
            </p>
          )}
          <ChatList
            messages={messages}
            heldDocumentCount={docTotals.held}
            searchableDocumentCount={docTotals.searchable}
            onSuggestion={(text) => void handleSend(text)}
            suggestionsDisabled={streaming || composerIsBlocked}
            onDownloadMessage={(assistantIndex, format, storedId) => {
              if (!id || !conversationId) return
              // The download control under an answer produces that answer as
              // a document (W2-a): scope=document. The sidebar's conversation
              // export stays the plain excerpt. The answer is named by the id
              // it was stored under when known; the index is the fallback.
              const which = storedId
                ? `message_id=${encodeURIComponent(storedId)}`
                : `message_index=${assistantIndex}`
              void downloadExport(
                `${API_BASE}/v1/projects/${id}/conversations/${conversationId}/export?format=${format}&${which}&scope=document`,
                { method: 'POST' },
                `the-fork-${conversationId.slice(0, 8)}.${format}`,
                'Download',
              )
            }}
            feedback={
              id && conversationId
                ? {
                    projectId: id,
                    conversationId,
                    post: (body) => apiPost<FeedbackEcho>('/v1/feedback/answer', body),
                  }
                : undefined
            }
            onCitation={openCitation}
            cardsOf={hasCards(blocksOn) ? (storedId, shown) => (
              <ConfirmCards
                key={`cards-${storedId ?? 'chat'}`}
                held={confirmations}
                storedId={storedId}
                shown={shown}
                onEdit={(card) => setScheduler({ card })}
              />
            ) : undefined}
            deliveriesOf={(storedId) => {
              const rows = deliveriesOf(deliveries.rows, storedId)
              return rows.length ? <Deliveries rows={rows} onChanged={deliveries.changed} /> : null
            }}
            onExport={(descriptor) => {
              // Data-backed download offer (e.g. cost BOQ / A1–A9 Word). The
              // descriptor's endpoint is server-relative; generation happens
              // server-side on click (bounded), not in the chat hot path.
              // Rewrite a remapped RAG corpus id (drive_archive) to the
              // workspace the user is actually in.
              const endpoint = exportEndpointForWorkspace(descriptor.endpoint, id)
              void downloadExport(
                `${API_BASE}${endpoint}`,
                {
                  method: descriptor.method || 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify(descriptor.payload ?? {}),
                },
                `the-fork-export.${descriptor.format || 'xlsx'}`,
                'Export',
              )
            }}
          />
          <ChatComposer
            onSend={(text) => {
              // Reject synchronously while a stream is in flight: the composer
              // then KEEPS the typed text (it clears only on accept) and the
              // in-flight turn is never aborted by a racing second send.
              if (streamingRef.current) return false
              void handleSend(text)
              return true
            }}
            disabled={streaming || composerIsBlocked}
            disabledReason={composerBlockedReason}
            answerRunning={streaming}
            onStop={handleStop}
            projectId={id ?? ''}
            sessionId={conversationId}
            hasHistory={messages.length > 0}
            onOpenDrive={() => setDriveModalOpen(true)}
            onClear={clearConversation}
            agents={agents}
            pinnedAgent={pinnedAgent}
            onPinAgent={setPinnedAgent}
            pinnedDocuments={pinnedDocs}
            onUnpinDocument={handleUnpinDocument}
            onAttached={(_name, docId, stored) => {
              // S4: keep the real document_id so the next send carries it as
              // document_ids — the [attached: name] marker alone is lossy.
              if (docId) pendingAttachedDocIdsRef.current.push(docId)
              // A project file shows in the documents list at once; a
              // session file shows under "This session" (handleDocumentAdded).
              if (isDocumentRecord(stored)) handleDocumentAdded(stored)
              refreshSessionDocuments()
            }}
          />
        </div>
      }
      right={
        <RightPanel
          title="Sources"
          expanded={rightExpanded}
          onToggleExpand={() => setRightExpanded((v) => !v)}
          projectId={id ?? ''}
          sessionId={conversationId}
          documents={documents.map((d) => ({
            id: d.id,
            original_name: d.original_name,
            doc_type: d.doc_type,
          }))}
          citedDocuments={citedPreviewDocs}
          previewRequest={previewRequest}
          sourcesRequest={sourcesRequest}
          onPreviewHydrated={handlePreviewHydrated}
          sources={
            <>
              <SourcesList
                sources={latestSources}
                citations={latestAssistant?.citations}
                coverage={latestAssistant?.coverage}
                activeMarker={sourcesRequest?.marker ?? null}
                streaming={latestAssistant?.streaming}
                activeDocId={previewRequest?.docId}
                onOpenSource={openSource}
              />
              <WhyThisAnswer
                entries={latestProvenance}
                sources={latestSources}
                streaming={latestAssistant?.streaming}
                onOpenSource={openSource}
                onOpenChat={handleSelectConversation}
              />
            </>
          }
          graph={
            <DocumentGraph
              documents={documents.map((d) => ({
                id: d.id,
                original_name: d.original_name,
                doc_type: d.doc_type,
              }))}
              citedDocIds={citedDocIds}
              citedExternal={citedExternalDocs}
            />
          }
        />
      }
    />
    {calendarOpen && (
      <div
        className="ws-modal-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="Project calendar"
        onClick={(ev) => {
          if (ev.target === ev.currentTarget) setCalendarOpen(false)
        }}
        onKeyDown={(ev) => {
          if (ev.key === 'Escape') setCalendarOpen(false)
        }}
      >
        <div className="ws-modal">
          <div className="ws-modal__head">
            <span className="ws-modal__title">Project calendar</span>
            <button
              type="button"
              className="ws-modal__close"
              onClick={() => setCalendarOpen(false)}
              aria-label="Close"
            >
              ×
            </button>
          </div>
          <div className="ws-modal__body">
            <CalendarPanel projectId={id ?? ''} />
            {isOn(blocksOn, WHATSAPP) && <WhatsAppAllowance projectId={id ?? ''} />}
            {isOn(blocksOn, SITE_LOG) && <SiteLogPanel projectId={id ?? ''} />}
          </div>
        </div>
      </div>
    )}
    {scheduler && (
      <Modal title="Scheduler" onClose={() => setScheduler(null)}>
        <TimedActionsPanel
          projectId={id ?? ''}
          held={timed}
          start={scheduler.card?.card?.edit}
          onSaved={() => {
            // Saved here, so the card it came from has nothing left to start.
            if (scheduler.card) void confirmations.remove(scheduler.card)
          }}
          onOpenChat={(chat) => {
            setScheduler(null)
            handleSelectConversation(chat)
          }}
        />
      </Modal>
    )}
    {whatsappOpen && (
      <Modal title="WhatsApp" onClose={() => setWhatsappOpen(false)}>
        <WhatsAppPanel onChanged={() => void timed.reload()} />
      </Modal>
    )}
    {driveModalOpen && (
      <div
        className="ws-modal-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="Google Drive picker"
        onClick={(ev) => {
          if (ev.target === ev.currentTarget) setDriveModalOpen(false)
        }}
        onKeyDown={(ev) => {
          if (ev.key === 'Escape') setDriveModalOpen(false)
        }}
      >
        <div className="ws-modal">
          <div className="ws-modal__head">
            <span className="ws-modal__title">Google Drive</span>
            <button
              type="button"
              className="ws-modal__close"
              onClick={() => setDriveModalOpen(false)}
              aria-label="Close"
            >
              ×
            </button>
          </div>
          <div className="ws-modal__body">
            <DrivePanel
              projectId={id ?? ''}
              onDocumentAdded={(doc) => {
                handleDocumentAdded(doc)
                setDriveModalOpen(false)
              }}
            />
          </div>
        </div>
      </div>
    )}
    </>
  )
}
