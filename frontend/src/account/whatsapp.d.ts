export interface WhatsAppLink {
  state: 'pending' | 'claimed' | 'active' | 'suspended' | null
  phone_ending: string | null
  /** When the code of a phone not connected yet ends, in UTC. */
  code_expires_at: string | null
  project_id: string | null
  /** The user's projects whose answers may go over WhatsApp. */
  projects: { id: string; name: string }[]
  /** For an admin: what WhatsApp last refused, and when. */
  trouble?: { reason: string | null; at: string } | null
}
export interface LinkCode { code: string; url: string; minutes: number; until: number }
export type LinkStep = 'none' | 'refused' | 'waiting' | 'code' | 'expired' | 'asked' | 'claimed' | 'active' | 'suspended'
export declare function stepOf(
  link: Pick<WhatsAppLink, 'state' | 'phone_ending' | 'code_expires_at'>, code: Pick<LinkCode, 'until'> | null,
  now: number, late?: boolean): LinkStep
export declare function isWaiting(step: LinkStep | null): boolean
export declare function numberIn(url: string | null | undefined): string
export declare function phoneWords(ending: string | null | undefined): string
