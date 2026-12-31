import { useState } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { carrying } from '../lib/returnPath.js'
import { useAuth } from './AuthContext'

interface ProtectedRouteProps {
  children: React.ReactNode
}

export default function ProtectedRoute({ children }: ProtectedRouteProps) {
  const { user, loading } = useAuth()
  const { pathname, search, hash } = useLocation()
  // Signing out here is not asking for this page: whoever signs in next on
  // this browser starts at the front, not in the last user's project.
  const [wasIn, setWasIn] = useState(false)
  if (user && !wasIn) setWasIn(true)

  if (loading) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: 'var(--bg)',
        }}
      >
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '12px',
            color: 'var(--text-muted)',
            letterSpacing: '0.05em',
          }}
        >
          …
        </span>
      </div>
    )
  }

  if (!user) {
    // A link from an email (/?verified=..., /?reset=...) goes to the sign-in
    // page with its query string: bouncing to a bare page would swallow the
    // one piece of feedback that confirms the click worked. Any other
    // signed-out visitor sees the public front page, and the page they asked
    // for goes with them until they are in.
    const params = new URLSearchParams(window.location.search)
    if (params.has('verified') || params.has('reset')) {
      return (
        <Navigate
          to={{ pathname: '/login', search: window.location.search }}
          replace
        />
      )
    }
    if (wasIn) return <Navigate to="/welcome" replace />
    return <Navigate to={carrying('/welcome', pathname + search + hash)} replace />
  }

  return <>{children}</>
}
