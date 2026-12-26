import { useEffect, useState } from 'react'
import { apiGet } from './api'

/** Whether a visitor can create an account on this server. False until the
 *  server says so, and false when it cannot be asked: a page never offers an
 *  account the server would refuse. */
export function useRegistrationOpen(): boolean {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    let current = true
    apiGet<{ open: boolean }>('/v1/users/registration').then(
      (told) => { if (current) setOpen(told.open === true) },
      () => { if (current) setOpen(false) },
    )
    return () => { current = false }
  }, [])
  return open
}
