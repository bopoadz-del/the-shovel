/* The user's phone on WhatsApp: connect it, choose the project it asks in,
 * take it off. The phone says yes first; the last yes is pressed here. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiDelete, apiGet, apiPatch, apiPost, ApiError } from '../lib/api'
import { browserZone } from '../chat/blocks'
import { isWaiting, numberIn, phoneWords, stepOf, type LinkCode, type WhatsAppLink } from './whatsapp.js'
import './whatsapp.css'

const READ_AGAIN_MS = 4000

const answered = (err: unknown, status: number) => err instanceof ApiError && err.status === status
const message = (err: unknown) => (answered(err, 404)
  ? 'WhatsApp is switched off, or nothing is connected any more.'
  : err instanceof Error ? err.message : String(err))

interface Props {
  /** A phone was connected or taken off: other places on the page show it. */
  onChanged?: () => void
}

export default function WhatsAppPanel({ onChanged }: Props) {
  const [held, setHeld] = useState<WhatsAppLink | null>(null)
  // This page's clock at the last look, also one that failed: a code runs out by it.
  const [now, setNow] = useState(0)
  const [code, setCode] = useState<LinkCode | null>(null)
  // The server refused the last yes: the code this phone answered is over.
  const [late, setLate] = useState(false)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const [unread, setUnread] = useState('')
  // Only the newest answer counts: one asked before a press is dropped.
  const asked = useRef(0)
  const box = useRef<HTMLDivElement>(null)

  /** `next`: the code to show from this read on, or null to show none. */
  const read = useCallback(async (next?: LinkCode | null) => {
    const mine = ++asked.current
    let link: WhatsAppLink | null = null
    let failed = ''
    let gone = false
    try {
      link = await apiGet<WhatsAppLink>('/v1/whatsapp')
    } catch (err) {
      failed = message(err)
      gone = answered(err, 404)
    }
    if (asked.current !== mine) return
    setNow(Date.now())
    if (link) setHeld(link)
    // Nothing to connect to any more: no state, no code, and no reading on.
    if (gone) setHeld(null)
    if (gone || next !== undefined) setCode(gone ? null : next ?? null)
    setUnread(failed)
  }, [])
  useEffect(() => {
    void read()
    return () => { asked.current += 1 }
  }, [read])

  const step = held ? stepOf(held, code, now, late) : null
  const waiting = isWaiting(step) && !busy
  useEffect(() => {
    if (!waiting) return
    const timer = setInterval(() => {
      setNow(Date.now())
      void read()
    }, READ_AGAIN_MS)
    return () => clearInterval(timer)
  }, [waiting, read])
  // What was pressed goes with its step: the focus stays in the window.
  useEffect(() => {
    if (!busy && (document.activeElement ?? document.body) === document.body) box.current?.focus()
  }, [step, busy, unread])

  /** One request of the user's, then the state as the server has it. The
   *  request answers with the code to show, or null for none. */
  const act = async (ask: () => Promise<LinkCode | null>) => {
    let next: LinkCode | null | undefined
    setBusy(true)
    setProblem('')
    try {
      next = await ask()
      onChanged?.()
    } catch (err) {
      setProblem(message(err))
    } finally {
      await read(next)
      setBusy(false)
    }
  }
  const begin = () => act(async () => {
    const got = await apiPost<Omit<LinkCode, 'until'>>('/v1/whatsapp/link', { time_zone: browserZone() })
    setLate(false)
    return { ...got, until: Date.now() + got.minutes * 60_000 }
  })
  const end = () => act(async () => {
    await apiDelete('/v1/whatsapp/link')
    return null
  })
  const button = (words: string, press: () => void) => (
    <button type="button" disabled={busy} onClick={press}>{words}</button>
  )

  if (!held) {
    return (
      <div className="whatsapp" ref={box} tabIndex={-1}>
        <p className="whatsapp__note" role="status">{unread || 'Loading…'}</p>
        {unread && (
          <div className="whatsapp__actions">
            {button('Try again', () => {
              setUnread('')
              void read()
            })}
          </div>
        )}
      </div>
    )
  }
  const link = held
  const phone = phoneWords(link.phone_ending)
  return (
    <div className="whatsapp" ref={box} tabIndex={-1}>
      {step === 'none' && (
        <>
          <p>
            Connect your phone to ask your projects from WhatsApp, and to have results sent there. No phone is
            connected.
          </p>
          <div className="whatsapp__actions">{button('Connect', () => void begin())}</div>
        </>
      )}
      {step === 'refused' && (
        <>
          <p role="status">The phone did not agree. Start again with a new code.</p>
          <div className="whatsapp__actions">{button('Get a new code', () => void begin())}</div>
        </>
      )}
      {step === 'code' && code && (
        <>
          <p>
            Open WhatsApp with the message already written, and send it.
            {numberIn(code.url) && ` Or, from your phone, send this code to ${numberIn(code.url)}:`}
          </p>
          <p className="whatsapp__code">{code.code}</p>
          <p className="whatsapp__note" role="status">
            The code works once, for {code.minutes} minutes. Waiting for your phone…
          </p>
          <div className="whatsapp__actions">
            <a className="whatsapp__open" href={code.url} target="_blank" rel="noopener noreferrer">Open WhatsApp</a>
            {button('Cancel', () => void end())}
          </div>
        </>
      )}
      {(step === 'waiting' || step === 'expired') && (
        <>
          <p role="status">
            {step === 'expired' ? 'The code has run out.' : 'A code was made earlier and is not shown again.'}
          </p>
          <div className="whatsapp__actions">
            {button('Get a new code', () => void begin())}
            {button('Cancel', () => void end())}
          </div>
        </>
      )}
      {step === 'asked' && (
        <>
          <p role="status">
            We asked {phone} whether to connect. Press Connect there, then come back to this page.
          </p>
          <div className="whatsapp__actions">
            {button('Get a new code', () => void begin())}
            {button('Cancel', () => void end())}
          </div>
        </>
      )}
      {step === 'claimed' && (
        <>
          <p role="status">
            {link.phone_ending ? `The phone ending ${link.phone_ending}` : 'A phone'} said yes. Is it yours? It will
            be able to ask your projects.
          </p>
          <div className="whatsapp__actions">
            {button('Yes, connect', () => void act(async () => {
              try {
                await apiPost('/v1/whatsapp/link/confirm', {})
              } catch (err) {
                setLate(answered(err, 409))
                throw err
              }
              return null
            }))}
            {button('No, cancel', () => void end())}
          </div>
        </>
      )}
      {step === 'active' && (
        <>
          <p role="status">
            {link.phone_ending ? `The phone ending ${link.phone_ending} is connected.` : 'Your phone is connected.'}
          </p>
          {link.projects.length ? (
            <label>
              Project it asks in
              <select
                value={link.projects.some((p) => p.id === link.project_id) ? link.project_id ?? '' : ''}
                disabled={busy}
                onChange={(ev) => {
                  const project_id = ev.target.value
                  void act(async () => {
                    await apiPatch('/v1/whatsapp', { project_id })
                    return null
                  })
                }}
              >
                <option value="" disabled>Choose a project</option>
                {link.projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              </select>
            </label>
          ) : (
            <p className="whatsapp__note">
              None of your projects may be used on WhatsApp yet. A project’s owner allows it under Calendar, on the
              project’s page.
            </p>
          )}
          <div className="whatsapp__actions">
            {button('Disconnect', () => {
              if (window.confirm(`Disconnect ${phone}? Nothing more is sent to it.`)) void end()
            })}
          </div>
        </>
      )}
      {step === 'suspended' && (
        <>
          <p role="status">
            {link.phone_ending ? `The phone ending ${link.phone_ending}` : 'Your phone'} is no longer connected,
            because its number or your password changed. Connect it again.
          </p>
          <div className="whatsapp__actions">
            {button('Connect again', () => void begin())}
            {button('Remove it', () => void end())}
          </div>
        </>
      )}
      {link.trouble && (
        <p className="whatsapp__note">
          For admins: the last message that did not go out, {new Date(link.trouble.at).toLocaleString()}.
          {link.trouble.reason ? ` ${link.trouble.reason}` : ''}
        </p>
      )}
      {(problem || unread) && <p role="alert">{problem || unread}</p>}
    </div>
  )
}
