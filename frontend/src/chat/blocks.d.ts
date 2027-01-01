export declare const EARLIER_CHATS: string
export declare const SCHEDULER: string
export declare const WHATSAPP: string
export declare const SITE_LOG: string
export declare function sendsOut(blocksOn: readonly string[] | null | undefined): boolean
export declare function hasCards(blocksOn: readonly string[] | null | undefined): boolean
export declare const DELETE_ALSO: string
export declare function fetchBlocksOn(
  apiBase: string,
  token: string | null | undefined,
  fetchImpl?: typeof fetch,
): Promise<string[]>
export declare function isOn(blocksOn: readonly string[] | null | undefined, name: string): boolean
export declare function browserZone(): string
export declare function zoneToSend(
  blocksOn: readonly string[] | null | undefined,
  zone?: string,
): string | undefined
export declare function chatDay(on: unknown, today?: Date): string
export declare function saidInChat(entry: unknown): string | null
export declare function saidInAnswerWords(entry: unknown, today?: Date): string
export declare function saidInInputWords(input: unknown, today?: Date): string
