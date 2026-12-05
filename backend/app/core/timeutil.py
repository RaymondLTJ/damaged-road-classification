"""Timezone helpers: storage is UTC, the UI speaks local calendar dates.

History and report filters receive a plain date from a date picker. The user
reads that as *their* day, but ``uploads.created_at`` is stored in UTC, so the
two must be reconciled explicitly. See docs/DATA_MODEL.md section 1.
"""
from __future__ import annotations

from datetime import date, datetime, time, timezone


def local_day_start_utc(day: date) -> datetime:
    """Midnight at the start of *day* in the server's local timezone, as UTC.

    The MVP runs on the user's own computer, so the server timezone is the
    user's timezone. A run made at 00:30 local (UTC+7) is stamped 17:30 the
    previous day in UTC; filtering on UTC midnights would hide it from "today".
    """
    local_midnight = datetime.combine(day, time.min).astimezone()
    return local_midnight.astimezone(timezone.utc)
