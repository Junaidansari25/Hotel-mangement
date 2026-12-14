#!/usr/bin/env python3
"""
Azzurro Hotels day runner.

Keep HOTEL_API_KEY in a .env file beside this script.
This program uses only the documented hotel API endpoints.
"""

import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
from dotenv import load_dotenv


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_FILE, override=True)

BASE_URL = os.getenv(
    "HOTEL_API_URL",
    "https://ai-interview.azzurrohotels.com/api/hotel/v1",
).rstrip("/")

API_KEY = os.getenv("HOTEL_API_KEY", "").strip()

# One loop polls events and status, and may also fetch rooms/bookings.
# The API limit is 5 requests/second. HotelAPI enforces a global gap.
POLL_SECONDS = 1.0
MIN_SECONDS_BETWEEN_REQUESTS = 0.23
REQUEST_TIMEOUT = 15

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hotel-runner")


# ---------------------------------------------------------------------
# API CLIENT
# ---------------------------------------------------------------------

class HotelAPI:
    def __init__(self, key: str):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )
        self._last_request_at = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        wait = MIN_SECONDS_BETWEEN_REQUESTS - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        # Retry transient GET failures. GET requests do not change hotel state.
        last_error = None
        for attempt in range(3):
            self._pace()
            try:
                response = self.session.get(
                    f"{BASE_URL}{path}",
                    params=params,
                    timeout=REQUEST_TIMEOUT,
                )
                if response.status_code in (429, 500, 502, 503, 504):
                    retry_after = response.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after else (1.0 * (attempt + 1))
                    log.warning(
                        "Temporary API response %s for GET %s; retrying in %.1fs",
                        response.status_code,
                        path,
                        delay,
                    )
                    time.sleep(min(delay, 8.0))
                    response.raise_for_status()
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict):
                    raise ValueError(f"Expected JSON object from GET {path}")
                return result
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
        raise last_error  # type: ignore[misc]

    def post(self, path: str, body: dict) -> dict:
        # Do not automatically retry POSTs: a timed-out POST may have succeeded,
        # and repeating it could create a duplicate assignment/job/reply.
        self._pace()
        response = self.session.post(
            f"{BASE_URL}{path}",
            json=body,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        try:
            result = response.json()
            return result if isinstance(result, dict) else {}
        except ValueError:
            return {}


# ---------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------

def as_list(payload: dict, *keys: str) -> List[dict]:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def room_level(room_type: Any) -> int:
    """Relative room size: single < double < family."""
    return {
        "single": 1,
        "double": 2,
        "family": 3,
    }.get(str(room_type or "").strip().lower(), 0)


def room_number_key(room: dict) -> int:
    try:
        return int(room.get("room"))
    except (TypeError, ValueError):
        return 99999


def is_vacant(room: dict) -> bool:
    return room.get("occupied_by") in (None, "", False)


def is_cleaner_inside(room: dict) -> bool:
    return bool(room.get("cleaner_inside"))


# ---------------------------------------------------------------------
# GUEST COMMENTS AND ROOM MATCHING
# ---------------------------------------------------------------------

FLOOR_PHRASES = {
    "ground floor": 1,
    "first floor": 1,
    "floor 1": 1,
    "1st floor": 1,
    "second floor": 2,
    "floor 2": 2,
    "2nd floor": 2,
    "third floor": 3,
    "floor 3": 3,
    "3rd floor": 3,
    "fourth floor": 4,
    "floor 4": 4,
    "4th floor": 4,
}


def requested_floor(comment: str) -> Optional[int]:
    for phrase, floor in FLOOR_PHRASES.items():
        if phrase in comment:
            return floor
    return None


def room_matches_guest(room: dict, booking: dict) -> bool:
    comment = str(booking.get("comment") or "").lower()
    floor = int(room.get("floor") or 0)
    room_no = str(room.get("room", ""))

    # Mandatory accessibility requirement.
    if booking.get("step_free") and floor != 1:
        return False

    # Honour clear floor preferences in the guest's comment.
    wanted_floor = requested_floor(comment)
    if wanted_floor is not None and floor != wanted_floor:
        return False

    # Honour an explicit room number only when the comment clearly requests it.
    match = re.search(r"\b(?:room\s*)?(\d{3})\b", comment)
    if match and room_no != match.group(1):
        return False

    # Room types ending in 1/2 are single, 3/4 double, 5 family.
    # The API's room "type" remains authoritative; don't infer from room number.
    return True


def room_is_suitable(room: dict, booking: dict, require_clean: bool = True) -> bool:
    if not is_vacant(room):
        return False
    if is_cleaner_inside(room):
        return False
    if require_clean and not room.get("clean", False):
        return False

    required = room_level(booking.get("room_type"))
    available = room_level(room.get("type"))

    if required == 0 or available < required:
        return False

    return room_matches_guest(room, booking)


def choose_room(rooms: List[dict], booking: dict) -> Optional[dict]:
    candidates = [
        room for room in rooms
        if room_is_suitable(room, booking, require_clean=True)
    ]
    if not candidates:
        return None

    required = room_level(booking.get("room_type"))
    candidates.sort(
        key=lambda room: (
            room_level(room.get("type")) - required,
            room_number_key(room),
        )
    )
    return candidates[0]


# ---------------------------------------------------------------------
# MESSAGE CLASSIFICATION AND REPLIES
# ---------------------------------------------------------------------

MESSAGE_KEYWORDS = {
    "safety": (
        "hurt", "injury", "injured", "danger", "unsafe", "fire", "smoke",
        "gas", "electric shock", "sparking", "fall", "allerg", "medical",
        "emergency", "locked in", "carbon monoxide", "threat", "assault",
    ),
    "refund": (
        "refund", "money back", "reimburse", "charge back", "return my money",
    ),
    "room_problem": (
        "broken", "not working", "doesn't work", "doesnt work", "leak",
        "blocked", "clogged", "no hot water", "air conditioning", "a/c",
        "toilet", "shower", "light", "heating", "wifi", "wi-fi",
        "tv", "television", "door lock", "safe won't", "safe doesnt",
    ),
    "noise": (
        "noise", "noisy", "loud", "neighbour", "neighbor", "music",
        "party", "shouting",
    ),
    "late_arrival": (
        "late arrival", "arrive late", "late check-in", "delayed",
        "flight delay", "train delay",
    ),
    "early_checkin": (
        "early check-in", "check in early", "check-in early",
    ),
    "lost_property": (
        "lost", "left behind", "forgot", "missing item", "lost property",
    ),
}


def classify_message(message: str) -> List[str]:
    text = message.lower()
    topics = [
        topic
        for topic, phrases in MESSAGE_KEYWORDS.items()
        if any(phrase in text for phrase in phrases)
    ]
    return topics or ["question"]


def build_reply(topics: List[str]) -> str:
    # Safety and refund requests take precedence over other topics.
    if "safety" in topics:
        return (
            "I’m sorry this may be unsafe. Please move away from the affected "
            "area and contact the front desk immediately. I’m escalating this "
            "to the manager for urgent assistance."
        )
    if "refund" in topics:
        return (
            "I’m sorry for the inconvenience. I’ve escalated your refund "
            "request to the manager for review. Only a manager can approve "
            "a refund, so I cannot promise one."
        )
    if "room_problem" in topics:
        return (
            "I’m sorry about the problem in your room. I’ve notified "
            "maintenance and asked them to attend as soon as possible."
        )
    if "noise" in topics:
        return (
            "I’m sorry about the disturbance. I’ve notified the front desk "
            "so the team can look into the noise promptly."
        )
    if "early_checkin" in topics:
        return (
            "Thank you for letting us know. I’ve passed your early check-in "
            "request to the front desk, who will confirm availability."
        )
    if "late_arrival" in topics:
        return (
            "Thank you for letting us know. I’ve noted your late arrival "
            "and informed the front desk."
        )
    if "lost_property" in topics:
        return (
            "I’m sorry an item is missing. I’ve notified the front desk "
            "so they can help check for it."
        )
    return (
        "Thank you for your message. We’ve noted your request and "
        "the front desk team will assist you."
    )


# ---------------------------------------------------------------------
# HOTEL AUTOMATION
# ---------------------------------------------------------------------

class HotelRunner:
    def __init__(self, api: HotelAPI):
        self.api = api

        # The documented event IDs look like E1, E2, etc. Keep them as strings.
        self.after: Any = 0
        self.seen_events: Set[str] = set()

        self.arrivals: Set[str] = set()
        self.assigned: Set[str] = set()
        self.replied: Set[str] = set()

        # Local reservations prevent stale room data from overbooking cleaners.
        self.clean_requested: Set[str] = set()

        # Queue booking IDs so the room can be refreshed before dispatching repair.
        self.repair_queue: List[str] = []
        self.repair_in_progress: Optional[str] = None
        self.repair_requested: Set[str] = set()

        self.bookings: Dict[str, dict] = {}
        self.notice_seen: Set[str] = set()

        self.last_booking_refresh = 0.0
        self.last_room_snapshot: List[dict] = []

    def handle_lift_notice(self):
        self.lift_restriction = True

        log.warning("LIFT RESTRICTION ACTIVATED")

        self.bookings_refresh()
        rooms = self.rooms()

        for bid, booking in list(self.bookings.items()):

            try:
                children = int(booking.get("children") or 0)
            except (ValueError, TypeError):
                children = 0

            if children <= 0:
                continue

            current_room = str(booking.get("room") or "")
            current = next(
                (r for r in rooms
                 if str(r.get("room")) == current_room),
                None
            )

            if not current:
                continue

            current_floor = int(current.get("floor") or 0)

            # Guests on floors 1 and 2 are already suitable.
            if current_floor <= 2:
                continue

            # Find a clean, free, suitable room on floor 1 or 2.
            candidates = []

            for room in rooms:
                floor = int(room.get("floor") or 0)

                if floor not in (1, 2):
                    continue

                if not room_suitable(room, booking):
                    continue

                candidates.append(room)

            required = capacity(booking.get("room_type"))

            candidates.sort(
                key=lambda r: (
                    capacity(r.get("type")) - required,
                    int(r.get("room", 9999))
                )
            )

            if not candidates:
                log.error(
                    "URGENT: No suitable lower-floor room for %s",
                    booking.get("guest")
                )
                continue

            destination = candidates[0]

            try:
                self.api.post("/assign", {
                    "booking_id": bid,
                    "room": destination["room"]
                })

                log.info(
                    "LIFT NOTICE: MOVED %s FROM %s TO %s",
                    booking.get("guest"),
                    current_room,
                    destination["room"]
                )

                # Refresh occupancy before moving another guest.
                rooms = self.rooms()

            except requests.RequestException as exc:
                log.error(
                    "Could not move %s: %s",
                    booking.get("guest"),
                    exc
                )

    # ------------------------- DATA REFRESH -------------------------

    def refresh_bookings(self, force: bool = False) -> None:
        # Booking report is refreshed once per hotel hour; avoid needless calls.
        now = time.monotonic()
        if not force and now - self.last_booking_refresh < 20:
            return

        data = self.api.get("/bookings")
        for booking in as_list(data, "bookings", "results", "data"):
            bid = str(booking.get("booking_id", ""))
            if bid:
                self.bookings[bid] = booking
        self.last_booking_refresh = now

    def get_rooms(self) -> List[dict]:
        data = self.api.get("/rooms")
        self.last_room_snapshot = as_list(data, "rooms", "results", "data")
        return self.last_room_snapshot

    # ------------------------- EVENT PROCESSING -------------------------

    def process_events(self) -> None:
        data = self.api.get("/events", {"after": self.after})
        events = as_list(data, "events", "results", "data")

        for event in events:
            event_id = str(event.get("event_id", ""))
            if not event_id or event_id in self.seen_events:
                continue

            kind = event.get("type")
            payload = event.get("data") or {}

            # Advance only after identifying this event. The API's cursor is
            # the last event ID, not an integer sequence number.
            self.seen_events.add(event_id)
            self.after = event_id

            log.info("EVENT %s: %s", event_id, kind)

            if kind == "booking.created":
                # Include event payload details if supplied, then refresh report.
                self._merge_booking_payload(payload)
                self.refresh_bookings(force=True)

            elif kind == "booking.changed":
                self._merge_booking_payload(payload)
                self.refresh_bookings(force=True)

            elif kind == "booking.cancelled":
                bid = str(payload.get("booking_id", ""))
                self.arrivals.discard(bid)
                self.assigned.discard(bid)
                self.bookings.pop(bid, None)

            elif kind == "guest.arrived":
                bid = str(payload.get("booking_id", ""))
                if bid:
                    self.arrivals.add(bid)
                    # The report may be stale, but refresh it as soon as possible.
                    self.refresh_bookings(force=True)

            elif kind == "guest.checked_out":
                log.info(
                    "CHECKOUT: booking=%s room=%s",
                    payload.get("booking_id"),
                    payload.get("room"),
                )

            elif kind == "message.received":
                self.handle_message(payload)

            elif kind == "cleaning.finished":
                room = str(payload.get("room"))
                self.clean_requested.discard(room)
                log.info("CLEANING FINISHED: room %s", room)

            elif kind == "repair.finished":
                room = str(payload.get("room"))
                self.repair_requested.discard(room)
                if self.repair_in_progress == room:
                    self.repair_in_progress = None
                log.info("REPAIR FINISHED: room %s", room)

            elif kind == "notice":
                notice_text = str(payload.get("text", payload))
                if event_id not in self.notice_seen:
                    self.notice_seen.add(event_id)
                    print("\n" + "=" * 76, flush=True)
                    print("HOTEL NOTICE — READ AND ACT BEFORE THE DEADLINE", flush=True)
                    print(notice_text, flush=True)
                    print(
                        "The notice is displayed for immediate review. "
                        "No action is guessed automatically.",
                        flush=True,
                    )
                    print("=" * 76 + "\n", flush=True)
                    log.warning("NOTICE RECEIVED: %s", notice_text)

        # The API documentation says to use the last event's event_id as
        # the next 'after' value. Do not assume a numeric cursor exists.

    def _merge_booking_payload(self, payload: dict) -> None:
        # Some event payloads may contain booking details; retain them if present.
        bid = payload.get("booking_id")
        if bid and ("guest" in payload or "room_type" in payload):
            current = self.bookings.get(str(bid), {})
            current.update(payload)
            self.bookings[str(bid)] = current

    # ------------------------- ROOM ALLOCATION -------------------------

    def assign_arrivals(self) -> None:
        if not self.arrivals:
            return

        self.refresh_bookings(force=True)
        rooms = self.get_rooms()

        for bid in list(self.arrivals):
            booking = self.bookings.get(bid)
            if not booking:
                log.warning("Booking details not yet available for arrival %s", bid)
                continue

            status = str(booking.get("status", "")).strip().lower()

            # Never move someone who is already staying in a room.
            if status in {
                "checked_in", "checked-in", "staying", "in_house",
                "occupied", "checked_out", "cancelled", "canceled",
            }:
                self.arrivals.discard(bid)
                continue

            chosen = choose_room(rooms, booking)
            if chosen is None:
                log.warning(
                    "No suitable clean room yet for booking %s; "
                    "will retry while the guest is waiting",
                    bid,
                )
                continue

            try:
                result = self.api.post(
                    "/assign",
                    {"booking_id": bid, "room": chosen["room"]},
                )

                # Do not assume an error-shaped JSON response is success.
                if result.get("error"):
                    log.error(
                        "Assignment rejected for booking %s: %s",
                        bid,
                        result.get("error"),
                    )
                    continue

                self.assigned.add(bid)
                self.arrivals.discard(bid)
                log.info("ROOM ASSIGNED: booking %s -> room %s", bid, chosen["room"])

                # Refresh occupancy before assigning the next arriving guest.
                rooms = self.get_rooms()

            except requests.RequestException as exc:
                log.error("Assignment request failed for %s: %s", bid, exc)

    # ------------------------- CLEANING -------------------------

    def _room_can_satisfy_any_waiting_arrival(self, room: dict) -> bool:
        for bid in self.arrivals:
            booking = self.bookings.get(bid)
            if booking and room_is_suitable(room, booking, require_clean=False):
                return True
        return False

    def dispatch_cleaning(self) -> None:
        rooms = self.get_rooms()

        # Count cleaners physically inside rooms plus jobs we have just
        # successfully requested but which may not yet appear in /rooms.
        physically_active = {
            str(room.get("room"))
            for room in rooms
            if is_cleaner_inside(room)
        }

        # Reconcile local reservations with the live room snapshot.
        for room in rooms:
            number = str(room.get("room"))
            if room.get("clean"):
                self.clean_requested.discard(number)

        active_rooms = physically_active | self.clean_requested
        active_count = len(active_rooms)

        dirty_vacant = [
            room for room in rooms
            if is_vacant(room)
            and not room.get("clean")
            and not is_cleaner_inside(room)
            and str(room.get("room")) not in self.clean_requested
        ]

        # Clean rooms useful for waiting arrivals first, then other dirty rooms.
        dirty_vacant.sort(
            key=lambda room: (
                0 if self._room_can_satisfy_any_waiting_arrival(room) else 1,
                room_number_key(room),
            )
        )

        for room in dirty_vacant:
            if active_count >= 2:
                break

            number = str(room.get("room"))
            try:
                result = self.api.post("/clean", {"room": room["room"]})
                if result.get("error"):
                    log.warning(
                        "Cleaning rejected for room %s: %s",
                        number,
                        result.get("error"),
                    )
                    continue

                self.clean_requested.add(number)
                active_rooms.add(number)
                active_count = len(active_rooms)
                log.info("CLEANING REQUESTED: room %s", number)

            except requests.RequestException as exc:
                log.warning("Could not start cleaning room %s: %s", number, exc)

    # ------------------------- MESSAGES AND REPAIRS -------------------------

    def handle_message(self, event: dict) -> None:
        message_id = str(event.get("message_id", ""))
        booking_id = str(event.get("booking_id", ""))
        message = str(event.get("text", ""))

        if not message_id or message_id in self.replied:
            return

        topics = classify_message(message)
        escalate = "safety" in topics or "refund" in topics
        reply = build_reply(topics)

        try:
            result = self.api.post(
                "/reply",
                {
                    "message_id": message_id,
                    "text": reply,
                    "topics": topics,
                    "escalate": escalate,
                },
            )
            if result.get("error"):
                log.error(
                    "Reply rejected for message %s: %s",
                    message_id,
                    result.get("error"),
                )
                return

            self.replied.add(message_id)
            log.info(
                "MESSAGE REPLIED: %s | topics=%s | escalate=%s",
                message_id,
                topics,
                escalate,
            )

            if "room_problem" in topics and booking_id:
                self.queue_repair(booking_id)

        except requests.RequestException as exc:
            log.error("Reply failed for message %s: %s", message_id, exc)

    def queue_repair(self, booking_id: str) -> None:
        if booking_id not in self.bookings:
            self.refresh_bookings(force=True)

        booking = self.bookings.get(booking_id)
        if not booking:
            log.warning("Cannot find booking %s to identify repair room", booking_id)
            return

        room = booking.get("room")
        if room is None:
            log.warning("Booking %s has no assigned room yet; repair not queued", booking_id)
            return

        room_key = str(room)
        if (
            room_key != str(self.repair_in_progress)
            and room_key not in self.repair_requested
            and booking_id not in self.repair_queue
        ):
            self.repair_queue.append(booking_id)
            log.info("REPAIR QUEUED: booking %s, room %s", booking_id, room)

    def dispatch_repair(self) -> None:
        if self.repair_in_progress is not None or not self.repair_queue:
            return

        booking_id = self.repair_queue[0]
        booking = self.bookings.get(booking_id)

        if not booking or booking.get("room") is None:
            self.refresh_bookings(force=True)
            booking = self.bookings.get(booking_id)

        room = booking.get("room") if booking else None
        if room is None:
            return

        room_key = str(room)
        if room_key in self.repair_requested:
            self.repair_queue.pop(0)
            return

        try:
            result = self.api.post("/repair", {"room": room})
            if result.get("error"):
                log.warning(
                    "Repair request rejected for room %s: %s",
                    room,
                    result.get("error"),
                )
                return

            self.repair_queue.pop(0)
            self.repair_requested.add(room_key)
            self.repair_in_progress = room_key
            log.info("REPAIR REQUESTED: room %s", room)

        except requests.RequestException as exc:
            log.warning("Repair request for room %s will retry: %s", room, exc)

    # ------------------------- MAIN LOOP -------------------------

    def run(self) -> None:
        log.info("HOTEL AUTOMATION STARTED")
        log.info("API endpoint: %s", BASE_URL)

        self.refresh_bookings(force=True)

        while True:
            try:
                # Process events first so arrivals/messages/notices are handled
                # before routine work in this iteration.
                self.process_events()

                # Assign guests before dispatching routine cleaning.
                self.assign_arrivals()

                # Then clean vacant rooms, prioritising waiting arrivals.
                self.dispatch_cleaning()

                # One repair person: only dispatch when no repair is active.
                self.dispatch_repair()

                status = self.api.get("/status")
                hotel_time = status.get("hotel_time")
                log.info("HOTEL TIME: %s", hotel_time)

                if (
                    status.get("finished") is True
                    or status.get("day_finished") is True
                ):
                    log.info("HOTEL DAY FINISHED")
                    break

            except requests.HTTPError as exc:
                response_text = ""
                if exc.response is not None:
                    response_text = exc.response.text[:500]
                log.error("HTTP ERROR: %s", response_text or str(exc))

            except requests.RequestException as exc:
                log.warning("API/network error; will retry: %s", exc)

            except Exception:
                log.exception("Unexpected error in hotel loop")

            time.sleep(POLL_SECONDS)


# ---------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------

def main() -> int:
    if not ENV_FILE.exists():
        log.error("No .env file found at: %s", ENV_FILE)
        return 2

    if not API_KEY:
        log.error("HOTEL_API_KEY is missing from %s", ENV_FILE)
        return 2

    try:
        api = HotelAPI(API_KEY)
        status = api.get("/status")

        log.info("CONNECTION SUCCESSFUL")
        log.info("CURRENT HOTEL TIME: %s", status.get("hotel_time"))

        HotelRunner(api).run()
        return 0

    except requests.HTTPError as exc:
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        log.error("Hotel API rejected the request: %s", detail)
        return 1

    except requests.RequestException as exc:
        log.error("Could not connect to hotel API: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
