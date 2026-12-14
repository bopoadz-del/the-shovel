export interface CalendarFields {
  workWeekdays: number[]
  holidays: string[]
  weekStartsOn: number | null
}

export declare const DAY_NAMES: string[]
export declare function weekOrder(weekStartsOn: number | null): number[] | null
export declare function weekdayOf(isoDate: string): number
export declare function monthGrid(
  year: number,
  month: number,
  weekStartsOn: number | null,
): (string | null)[][] | null
export declare function toggle<T extends number | string>(items: T[], item: T): T[]
export declare function calendarFromProfile(
  profile: Record<string, unknown> | null | undefined,
): CalendarFields
export declare function calendarBody(fields: CalendarFields): {
  work_weekdays: number[]
  holidays: string[]
  week_starts_on: number | null
}
