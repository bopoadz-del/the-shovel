/* A window over the page. It takes the focus when it opens and gives it back
 * when it closes, and Escape closes it wherever the focus is by then: a button
 * that was pressed may be gone. */
import { useEffect, useRef, type ReactNode } from 'react'

interface Props {
  title: string
  onClose: () => void
  children: ReactNode
}

export default function Modal({ title, onClose, children }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  useEffect(() => { close.current = onClose })
  useEffect(() => {
    const before = document.activeElement
    box.current?.focus()
    const onKey = (ev: KeyboardEvent) => { if (ev.key === 'Escape') close.current() }
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('keydown', onKey)
      if (before instanceof HTMLElement) before.focus()
    }
  }, [])
  return (
    <div
      className="ws-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(ev) => { if (ev.target === ev.currentTarget) onClose() }}
    >
      <div className="ws-modal" ref={box} tabIndex={-1} style={{ outline: 'none' }}>
        <div className="ws-modal__head">
          <span className="ws-modal__title">{title}</span>
          <button type="button" className="ws-modal__close" onClick={onClose} aria-label="Close">×</button>
        </div>
        <div className="ws-modal__body">{children}</div>
      </div>
    </div>
  )
}
