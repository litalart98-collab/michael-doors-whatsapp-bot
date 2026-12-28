"""
FastAPI server — webhook mode (Green API sends POST on each incoming message).
Polling loop runs as fallback if webhook is not configured.
"""
import asyncio
import json
import logging
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import config
from .engine.simple_router import (
    DIAG_STATE as _ROUTER_DIAG,
    ERROR_REPLIES,
    _conversations as _conv_history,
    _conv_state as _router_conv_state,   # per-sender conversation state dict
    clear_conversation,
    generate_conversation_summary,
    get_closing_message,
    get_followup_message,
    get_reply,
    is_closing_intent,
    _is_deferral_intent,
    _is_already_handled_intent,
    _normalize_callback_time,
    _refresh_system_prompt,
    _refresh_faq,
    _save_conv_state,
)
from .engine.messages import (
    PITCH,
    FINAL_HANDOFF,
    FINAL_HANDOFF_FEMALE,
    FINAL_HANDOFF_MALE,
    FINAL_HANDOFF_SERVICE,
    FINAL_HANDOFF_SERVICE_FEMALE,
    FINAL_HANDOFF_SERVICE_MALE,
    FINAL_HANDOFF_SHOWROOM,
    FINAL_HANDOFF_SHOWROOM_FEMALE,
    FINAL_HANDOFF_SHOWROOM_MALE,
)
from .providers.greenapi import GreenAPIClient
from .providers.google_sheets import append_lead
from .providers.supabase_store import upsert_lead, save_followup, load_all_conversations
from .providers import airtable_store
from .engine import key_message
from .engine import flow_machine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── Israel timezone helper ────────────────────────────────────────────────────
# Israel is UTC+2 (winter) / UTC+3 (summer, DST).
# We use the simple approach: try zoneinfo (Python 3.9+), fall back to a
# fixed UTC+3 offset so Render never crashes even without tzdata installed.
try:
    from zoneinfo import ZoneInfo as _ZoneInfo
    _TZ_IL = _ZoneInfo("Asia/Jerusalem")
except Exception:
    _TZ_IL = None  # type: ignore[assignment]

def _utc_iso_to_il(utc_iso: str) -> str:
    """Convert a UTC ISO timestamp string to Israel local time.
    Returns ISO-8601 with offset (e.g. '2026-04-30T08:20:00+03:00') so that
    the Google Apps Script can reliably parse it with new Date() and Google
    Sheets displays it in whatever date format the column is set to."""
    if not utc_iso:
        return utc_iso
    try:
        dt_utc = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        if _TZ_IL:
            dt_il = dt_utc.astimezone(_TZ_IL)
        else:
            dt_il = dt_utc.astimezone(timezone(timedelta(hours=3)))  # fallback UTC+3
        # Use isoformat() for "+03:00" (colon) — standard ISO 8601 with timezone offset.
        # JavaScript's new Date("2026-04-30T08:20:14+03:00") parses reliably.
        return dt_il.replace(microsecond=0).isoformat()
    except Exception:
        return utc_iso


def _il_date_display(utc_iso: str = "") -> str:
    """Human-readable Israel date/time (DD/MM/YYYY HH:MM) for text columns like
    "תאריך פניה". Falls back to the ISO string on any parse issue."""
    il = _utc_iso_to_il(utc_iso or datetime.utcnow().isoformat())
    try:
        return datetime.fromisoformat(il).strftime("%d/%m/%Y %H:%M")
    except Exception:
        return il


_ROOT     = Path(__file__).parent.parent.parent
# DATA_DIR can be set to a Render Persistent Disk mount (e.g. /data) so runtime
# data files survive service restarts.  Falls back to project root.
_DATA_DIR        = Path(config.DATA_DIR) if config.DATA_DIR else _ROOT
_LEADS_FILE           = _DATA_DIR / "leads.json"
_TEST_LEADS_FILE      = _DATA_DIR / "leads_test.json"
_SESSIONS_FILE        = _DATA_DIR / "sessions.json"
_DEDUP_FILE           = _DATA_DIR / "dedup_ids.json"         # persisted dedup cache
_FOLLOWUP_FILE        = _DATA_DIR / "followup_state.json"    # persisted follow-up timers
_PRE_EXISTING_FILE    = _DATA_DIR / "pre_existing_contacts.json"  # human chats before bot
_TAKEOVER_FILE        = _DATA_DIR / "human_takeover.json"    # persisted human-takeover set

SESSION_TIMEOUT       = 30 * 60  # seconds
FOLLOWUP_DELAY        = 30 * 60  # 30 min silence → send follow-up
CLOSE_AFTER_FOLLOWUP  = 90 * 60  # 90 min after follow-up → close inquiry (2 h total)

_BOT_ERROR_MSG    = "רגע, בודקת 😊 תכתבו לי שוב בעוד רגע ואענה לכם"
_CONTACT_FALLBACK = "תודה, קיבלנו את ההודעה שלכם. ניצור איתכם קשר בהקדם להמשך טיפול."

# Matches strings that contain ONLY emoji characters (and whitespace).
# Covers: basic emoji, flags, skin-tone/gender modifiers, ZWJ sequences.
_EMOJI_ONLY_RE = re.compile(
    r'^[\s'
    r'\U0001F300-\U0001F9FF'   # Misc symbols, emoticons, transport, etc.
    r'\U00002600-\U000027BF'   # Misc symbols, dingbats
    r'\U0001FA00-\U0001FAFF'   # Extended pictographic
    r'\U00002702-\U000027B0'
    r'\U0000200D'              # ZWJ
    r'\U0000FE0F'              # variation selector
    r'\U00002194-\U00002199'
    r'\U00002B05-\U00002B07'
    r'\U0001F1E0-\U0001F1FF'   # flags
    r'\U0000231A-\U0000231B'
    r'\U000023E9-\U000023F3'
    r'\U000025AA-\U000025AB'
    r'\U000025B6\U000025C0'
    r'\U000025FB-\U000025FE'
    r'\U00002614-\U00002615'
    r'\U00002648-\U00002653'
    r'\U0000267F\U00002693'
    r'\U000026A1\U000026AA-\U000026AB'
    r'\U000026BD-\U000026BE'
    r'\U000026C4-\U000026C5'
    r'\U000026CE\U000026D4'
    r'\U000026EA\U000026F2-\U000026F3'
    r'\U000026F5\U000026FA\U000026FD'
    r'\U00002702\U00002705'
    r'\U00002708-\U0000270D'
    r'\U0000270F\U00002712\U00002714'
    r'\U00002716\U0000271D\U00002721'
    r'\U00002728\U00002733-\U00002734'
    r'\U00002744\U00002747\U0000274C'
    r'\U0000274E\U00002753-\U00002755'
    r'\U00002757\U00002763-\U00002764'
    r'\U00002795-\U00002797\U000027A1'
    r'\U000027B0\U000027BF'
    r'\U00002934-\U00002935'
    r'\U00003030\U0000303D'
    r'\U00003297\U00003299'
    r'\U0001F004\U0001F0CF'
    r']+$'
)

_SHABBAT_MSG = (
    "שבת שלום 🕯️\n"
    "המשרד סגור לכבוד שבת — נחזור לפעילות מוצאי שבת לאחר השעה 20:00.\n"
    "השאירו פרטים ונטפל בפנייתכם בהקדם 😊"
)
# Track senders who already received the Shabbat notice this session
_shabbat_notified: set[str] = set()


def _is_shabbat_il() -> bool:
    """Return True if current Israel time is within Shabbat:
    Friday 16:00 – Saturday 20:00 (Israel local time)."""
    try:
        if _TZ_IL:
            now_il = datetime.now(_TZ_IL)
        else:
            now_il = datetime.now(timezone(timedelta(hours=3)))
        weekday = now_il.weekday()   # 0=Mon … 4=Fri, 5=Sat, 6=Sun
        hour    = now_il.hour
        minute  = now_il.minute
        # Friday from 16:00
        if weekday == 4 and (hour > 16 or (hour == 16 and minute >= 0)):
            return True
        # Saturday until 20:00
        if weekday == 5 and hour < 20:
            return True
        return False
    except Exception:
        return False


def _is_emoji_only(text: str):
    """Return True if the message contains nothing but emoji (and whitespace)."""
    return bool(_EMOJI_ONLY_RE.match(text)) and len(text.strip()) > 0


# ── Per-turn outbound message guard ──────────────────────────────────────────
# Hard limit: the bot must never send more than MAX_OUTBOUND_PER_TURN messages
# in response to a single customer message.  Any attempt beyond the limit is
# blocked and logged as CRITICAL so it shows up immediately in Render logs.
#
# Normal maximums:
#   - Regular turn:  1 message  (Claude's reply)
#   - Opening turn:  2 messages (PITCH  +  Claude's question)
#   - On Shabbat:    2 messages (PITCH  +  Shabbat notice, product question suppressed)
#
# The limit is set to 2.  A 3rd send in one turn is almost certainly a bug.
MAX_OUTBOUND_PER_TURN: int = 2

class _TurnGuard:
    """Counts outgoing messages within one customer-message processing turn.

    Usage (inside _process_message):
        guard = _TurnGuard(sender)
        ...
        await guard.send(green, msg)   # replaces direct green.send_message(sender, msg)

    Raises nothing — silently blocks the offending send so the customer gets a
    clean experience, but writes a CRITICAL log entry for investigation.
    """
    __slots__ = ("sender", "_count")

    def __init__(self, sender: str) -> None:
        self.sender = sender
        self._count = 0

    async def send(self, client, msg: str) -> bool:
        """Send msg via client.send_message.  Returns True on success, False if blocked."""
        self._count += 1
        if self._count > MAX_OUTBOUND_PER_TURN:
            logger.critical(
                "[GUARD:OVERFLOW] Outbound message #%d blocked (limit=%d) | "
                "sender=%s | msg_preview=%r",
                self._count, MAX_OUTBOUND_PER_TURN, self.sender, msg[:80],
            )
            _record_error("send_fail", self.sender,
                          f"turn_overflow: attempted message #{self._count} blocked")
            return False
        await client.send_message(self.sender, msg)
        return True


def _enforce_single_question(text: str) -> str:
    """Hard guard: ensure the bot never sends more than one question in a message.

    If the reply contains multiple '?' characters, truncate after the FIRST
    sentence that ends with '?' — keeping only that question and discarding
    everything that follows (including courtesy questions like
    'אפשר לסייע בעוד משהו?').

    This guard runs on every outgoing bot message, regardless of what the LLM
    produced, so it cannot be bypassed by prompt drift or model behaviour.
    """
    q_positions = [i for i, ch in enumerate(text) if ch == "?"]
    if len(q_positions) <= 1:
        return text  # nothing to do

    # Find the first '?' and cut there (strip trailing whitespace/newlines)
    first_q = q_positions[0]
    truncated = text[: first_q + 1].rstrip()
    logger.warning(
        "[GUARD:MULTI_Q] Truncated reply with %d question marks to single question | "
        "original=%r | truncated=%r",
        len(q_positions), text[:120], truncated,
    )
    return truncated


# Message types that are audio / voice recordings — ignored silently.
_AUDIO_MSG_TYPES: frozenset[str] = frozenset({
    "audioMessage",   # audio file
    "pttMessage",     # push-to-talk voice note
})

# Message types treated as images/files (customer is showing us a door model or document).
_IMAGE_MSG_TYPES: frozenset[str] = frozenset({
    "imageMessage",
    "videoMessage",
    "documentMessage",
    "stickerMessage",
})


async def _handle_non_text(sender: str, msg_type: str = "") -> None:
    """
    Handle image / voice / sticker from a customer.

    Audio / voice recordings (audioMessage, pttMessage):
      Ignored silently — reset the follow-up timer but send no reply.

    Images / videos (imageMessage, videoMessage):
      First: send catalog link and ask for model name.
      Second (no text reply in between): escalate to contact collection.

    Other types (sticker, document, location …): ignored silently.
    """
    # Key-message engine: route media through the same minimal flow.
    if config.BOT_ENGINE == "keymessage":
        if sender in _human_takeover or not _is_individual_chat(sender):
            return
        await _key_message_turn(sender, "", is_media=True)
        return

    _followup_reset(sender)

    # Audio / voice note → silently ignore (reset timer, no reply)
    if msg_type in _AUDIO_MSG_TYPES:
        logger.info("[BOT:AUDIO_SKIP] Voice recording ignored | type=%s | sender=%s", msg_type, sender)
        return

    # Only respond to image / video types
    if msg_type not in _IMAGE_MSG_TYPES:
        logger.info("[BOT:NON_TEXT_SKIP] Non-image type ignored | type=%s | sender=%s", msg_type, sender)
        return

    # Fix: any image / file / drawing → acknowledge receipt, ask for contact info.
    # The bot is NOT able to interpret images or documents — forward to a human.
    _image_catalog_sent.discard(sender)   # clear any previous escalation state
    msg = (
        "קיבלתי 📎 אעביר לצוות שלנו לטיפול.\n"
        "כדי שנוכל לחזור אליך — מה השם ומספר הטלפון שלך?"
    )
    logger.info("[BOT:IMAGE→CONTACT] File/image received — asking for contact | sender=%s | type=%s", sender, msg_type)
    try:
        await green.send_message(sender, msg)
        _followup_mark_bot_replied(sender)
    except Exception as exc:
        _record_error("send_fail", sender, str(exc))
        logger.error("[BOT:SEND_FAIL] Non-text reply | sender=%s | %s", sender, exc)


def _build_image_reply(sender: str) -> str:
    """Return the non-text reply for a given sender.
    Sends the relevant catalog link(s) based on active topics in the conversation.
    """
    topics = set(_router_conv_state.get(sender, {}).get("active_topics") or [])
    has_entrance = "entrance_doors" in topics
    has_interior = "interior_doors" in topics

    entrance = "https://www.michaeldoors.co.il/catalog/entry-designed"
    interior = "https://www.michaeldoors.co.il/catalog/interior-smooth"

    if has_entrance and not has_interior:
        links = entrance
    elif has_interior and not has_entrance:
        links = interior
    else:
        links = f"{entrance} / {interior}"

    return (
        f"קיבלתי את התמונה 😊 כדי שנוכל להעביר לנציג את הפרטים המדויקים — "
        f"תסתכלו בקטלוג שלנו וציינו את שם הדגם:\n{links}"
    )

# All possible farewell texts — if the last bot message matches any of these,
# the conversation is closed and no follow-up reminder should be sent.
_FAREWELL_TEXTS: frozenset[str] = frozenset({
    FINAL_HANDOFF,
    FINAL_HANDOFF_FEMALE,
    FINAL_HANDOFF_MALE,
    FINAL_HANDOFF_SERVICE,
    FINAL_HANDOFF_SERVICE_FEMALE,
    FINAL_HANDOFF_SERVICE_MALE,
    FINAL_HANDOFF_SHOWROOM,
    FINAL_HANDOFF_SHOWROOM_FEMALE,
    FINAL_HANDOFF_SHOWROOM_MALE,
})

# Max text length passed into _process_message — truncated if exceeded
_MAX_MSG_CHARS = 2000

# ── Message debounce / batching ───────────────────────────────────────────────
# Owner-intercept window: after receiving a customer message the bot waits this
# many seconds before responding.  During this window the business owner can send
# a manual reply from the business WhatsApp — Green API fires outgoingMessageReceived,
# the bot cancels the pending task and activates human-takeover for that customer.
# Multiple messages from the same customer within the window are accumulated and
# processed together (the timer resets on each new message so the full context
# is always available when the bot finally responds).
DEBOUNCE_WINDOW: float = 120.0   # 2-minute owner-intercept window

_pending_messages:    dict[str, list[str]]    = {}   # sender → buffered texts
_debounce_tasks:      dict[str, asyncio.Task] = {}   # sender → active sleep task
_message_batch_start: dict[str, float]        = {}   # sender → unix time of first msg in current batch

# ── Diagnostics — error tracking ──────────────────────────────────────────────
_recent_errors: deque = deque(maxlen=50)  # last 50 error events
_error_counts: dict[str, int] = {
    "claude_api":  0,
    "parse":       0,
    "send_fail":   0,
    "webhook":     0,
    "followup":    0,
    "unhandled":   0,
}


def _record_error(kind: str, sender: str, detail: str) -> None:
    _error_counts[kind] = _error_counts.get(kind, 0) + 1
    _recent_errors.append({
        "ts":     datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "type":   kind,
        "sender": sender[-8:] if sender else "",  # last 8 chars only (privacy)
        "detail": str(detail)[:200],
    })


# ── Image catalog escalation tracker ─────────────────────────────────────────
# Tracks senders who already received the catalog link after sending an image.
# If they send ANOTHER image without giving a model name, we skip to contact
# collection. Cleared when the sender moves to contact collection or closes.
_image_catalog_sent: set[str] = set()

# ── Pre-boot sender block ─────────────────────────────────────────────────────
# Senders whose messages pre-date this bot session (history from before the bot
# was connected to the number).  Once a sender is identified as pre-boot — via
# timestamp comparison — ALL their messages are silently ignored for the
# lifetime of this session.
_pre_boot_senders: set[str] = set()

# ── Pre-existing contacts (persistent) ───────────────────────────────────────
# WhatsApp chats that existed BEFORE the bot was ever connected to this number.
# Populated once (first boot) via Green API getChats, then persisted to disk.
# Senders in this set had human conversations the bot never participated in —
# the bot will silently skip their messages so it never interrupts a pre-bot
# human relationship.  Only contacts with no bot-conversation history are added;
# customers who already talked to the bot are never blocked.
_pre_existing_contacts: set[str] = set()
try:
    _pre_existing_contacts = set(
        json.loads(_PRE_EXISTING_FILE.read_text(encoding="utf-8"))
    )
    logger.info("[BOOT] Pre-existing contacts loaded: %d", len(_pre_existing_contacts))
except FileNotFoundError:
    pass  # first boot — will be populated in _lifespan
except Exception as e:
    logger.warning("[BOOT] Could not load pre-existing contacts: %s", e)


# ── Human takeover (persistent) ──────────────────────────────────────────────
# Customer numbers currently under human (owner) control.
# While a sender is in this set the bot stays completely silent — no reply,
# no follow-up, no Sheets write.  The owner communicates directly via the
# business WhatsApp (WhatsApp Web / another connected device).
#
# Populated automatically when Green API fires outgoingMessageReceived
# (owner sent a manual message to that customer).
# Cleared when owner sends  "#בוט <phone>"  from their personal number.
# Persisted to _TAKEOVER_FILE so it survives server restarts.
_human_takeover: set[str] = set()
try:
    _human_takeover = set(
        json.loads(_TAKEOVER_FILE.read_text(encoding="utf-8"))
    )
    logger.info("[BOOT] Human-takeover list loaded: %d sender(s)", len(_human_takeover))
except FileNotFoundError:
    pass
except Exception as e:
    logger.warning("[BOOT] Could not load human_takeover file: %s", e)


def _takeover_save() -> None:
    """Persist the human_takeover set to disk."""
    try:
        _TAKEOVER_FILE.write_text(
            json.dumps(sorted(_human_takeover), ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("[TAKEOVER] Could not save human_takeover file: %s", e)


def _takeover_activate(customer: str) -> None:
    """Put a customer under human control — bot goes silent.

    Also cancels any pending debounce task so the bot never sends a buffered
    reply AFTER the owner has already taken over the conversation.
    """
    # Cancel any buffered response that hasn't fired yet
    pending_task = _debounce_tasks.get(customer)
    if pending_task and not pending_task.done():
        pending_task.cancel()
        _debounce_tasks.pop(customer, None)
        _pending_messages.pop(customer, None)
        logger.info("[TAKEOVER:CANCEL_PENDING] Cancelled buffered bot reply for %s", customer)

    if customer not in _human_takeover:
        _human_takeover.add(customer)
        _takeover_save()
        logger.info("[TAKEOVER:ON] Bot silenced for %s — owner took over", customer)


def _takeover_release(customer: str) -> None:
    """Release a customer back to bot control."""
    if customer in _human_takeover:
        _human_takeover.discard(customer)
        _takeover_save()
        logger.info("[TAKEOVER:OFF] Bot resumed for %s", customer)


def _normalize_to_chat_id(raw: str) -> str:
    """Normalize a phone number string to WhatsApp chatId format (972XXXXXXXXX@c.us)."""
    p = raw.strip().replace("-", "").replace("+", "").replace("@c.us", "").replace(" ", "")
    if p.startswith("0"):
        p = "972" + p[1:]
    if p and not p.startswith("972"):
        p = "972" + p
    return p + "@c.us" if p else ""


# ── Manual blocklist ─────────────────────────────────────────────────────────
# Numbers that must never receive a bot reply (silently ignored).
# Format: "972XXXXXXXXX" (no @c.us suffix — normalized below).
_BLOCKED_SENDERS: frozenset[str] = frozenset({
    "972546222482",
})


def _is_blocked(sender: str) -> bool:
    """Return True if this sender is on the manual blocklist."""
    bare = sender.replace("@c.us", "")
    return bare in _BLOCKED_SENDERS


# ── Message deduplication ─────────────────────────────────────────────────────
# Ordered deque so we evict the OLDEST IDs (not a random half) when full.
_MAX_PROCESSED_IDS  = 500
_processed_ids_set: set[str]   = set()
_processed_ids_order: deque    = deque()


def _load_dedup_cache() -> None:
    """Load persisted dedup IDs from disk on startup (Fix 3)."""
    try:
        ids = json.loads(_DEDUP_FILE.read_text(encoding="utf-8"))
        for msg_id in ids[-_MAX_PROCESSED_IDS:]:
            _processed_ids_set.add(msg_id)
            _processed_ids_order.append(msg_id)
        logger.info("[BOOT] Dedup cache loaded: %d IDs from disk", len(_processed_ids_set))
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("[BOOT] Dedup cache load failed (starting empty): %s", exc)


def _save_dedup_cache() -> None:
    try:
        _DEDUP_FILE.write_text(
            json.dumps(list(_processed_ids_order)),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("[DEDUP] Cache save failed: %s", exc)


_dedup_dirty_count = 0  # batch writes every 10 new IDs


def _is_duplicate(msg_id: str) -> bool:
    return msg_id in _processed_ids_set


def _track_msg_id(msg_id: str) -> None:
    global _dedup_dirty_count
    if not msg_id or msg_id in _processed_ids_set:
        return
    _processed_ids_set.add(msg_id)
    _processed_ids_order.append(msg_id)
    while len(_processed_ids_order) > _MAX_PROCESSED_IDS:
        old = _processed_ids_order.popleft()
        _processed_ids_set.discard(old)
    _dedup_dirty_count += 1
    if _dedup_dirty_count >= 10:
        _save_dedup_cache()
        _dedup_dirty_count = 0


# ── Per-sender rate limiting ──────────────────────────────────────────────────
# Prevents a single sender from flooding the bot and burning Claude API budget.
_RATE_WINDOW  = 60    # seconds
_RATE_MAX_MSG = 10    # max messages per sender per window
_sender_msg_times: dict[str, deque] = {}


def _is_rate_limited(sender: str) -> bool:
    now = time.time()
    times = _sender_msg_times.setdefault(sender, deque())
    while times and now - times[0] > _RATE_WINDOW:
        times.popleft()
    if len(times) >= _RATE_MAX_MSG:
        return True
    times.append(now)
    return False


green = GreenAPIClient(config.GREEN_API_INSTANCE_ID, config.GREEN_API_TOKEN, config.GREEN_API_URL)

# ── Outbound send retry queue (Fix 4) ─────────────────────────────────────────
# When green.send_message exhausts its 3 internal attempts, the message is queued
# here for 2 additional retries (30s apart) before being permanently abandoned.
_SEND_RETRY_DELAY   = 30   # seconds between retries
_SEND_MAX_RETRIES   = 2    # attempts in this queue (on top of greenapi's own 3)
_failed_sends: list[dict] = []   # {"chat_id", "message", "attempts", "next_retry"}


def _queue_send_retry(chat_id: str, message: str) -> None:
    _failed_sends.append({
        "chat_id": chat_id, "message": message,
        "attempts": 1, "next_retry": time.time() + _SEND_RETRY_DELAY,
    })
    # Push the follow-up timer forward so it doesn't fire before the retry resolves.
    # Without this, the follow-up loop could fire 15 min after the customer messaged,
    # racing with the pending retry and confusing the customer.
    if chat_id in _followup and not _followup[chat_id].get("closed"):
        _followup[chat_id]["last_bot_time"] = time.time()
    logger.warning("[BOT:SEND_QUEUED] Message queued for retry in %ds | chat_id=%s", _SEND_RETRY_DELAY, chat_id)


# ── Proactive (form-lead) send rate limiter ──────────────────────────────────
# Protects the WhatsApp number from bans. Sends over the hourly cap or inside the
# min-spacing window are queued and drained at a safe pace by _proactive_drain_loop.
_PROACTIVE_WINDOW         = 3600   # seconds (1 hour) for the hourly cap
_PROACTIVE_DRAIN_INTERVAL = 10     # seconds between drain checks
_PROACTIVE_MAX_ATTEMPTS   = 5
_proactive_send_times: list[float] = []   # timestamps of recent proactive sends
_proactive_queue: list[dict] = []         # {chat_id, message, attempts} waiting to send


def _proactive_can_send_now() -> bool:
    """True if a proactive send is allowed right now (under the hourly cap AND
    past the min spacing since the last proactive send)."""
    now = time.time()
    _proactive_send_times[:] = [t for t in _proactive_send_times if now - t < _PROACTIVE_WINDOW]
    if len(_proactive_send_times) >= config.FORM_MAX_PER_HOUR:
        return False
    if _proactive_send_times and (now - max(_proactive_send_times)) < config.FORM_MIN_SPACING_SEC:
        return False
    return True


def _proactive_record_send() -> None:
    _proactive_send_times.append(time.time())


async def _proactive_drain_loop() -> None:
    """Send queued (rate-limited) proactive messages at a safe pace."""
    while True:
        await asyncio.sleep(_PROACTIVE_DRAIN_INTERVAL)
        try:
            if not _proactive_queue or not _proactive_can_send_now():
                continue
            entry = _proactive_queue.pop(0)
            try:
                await green.send_message(entry["chat_id"], entry["message"])
                _proactive_record_send()
                logger.info("[FORM_LEAD:QUEUED_SENT] paced send | chat_id=%s | remaining=%d",
                            entry["chat_id"], len(_proactive_queue))
            except Exception as exc:
                entry["attempts"] = entry.get("attempts", 0) + 1
                if entry["attempts"] <= _PROACTIVE_MAX_ATTEMPTS:
                    _proactive_queue.append(entry)   # requeue for a later pass
                else:
                    logger.critical("[FORM_LEAD:QUEUED_DROPPED] send kept failing — giving up | chat_id=%s",
                                    entry["chat_id"])
                logger.warning("[FORM_LEAD:QUEUED_SEND_FAIL] attempt=%d | chat_id=%s | %s",
                               entry["attempts"], entry["chat_id"], exc)
        except Exception as exc:
            logger.warning("[FORM_LEAD:DRAIN_ERR] %s", exc)


# ── Google Sheets retry queue (Fix 3) ─────────────────────────────────────────
# append_lead now raises on failure. Failed sends are queued here and retried
# up to 3 times with 5-minute delays before being permanently abandoned.
_SHEETS_RETRY_DELAY  = 300  # 5 minutes between retries
_SHEETS_MAX_ATTEMPTS = 3
_sheets_retry_queue: list[dict] = []  # {"row", "is_test", "sender", "attempts", "next_retry"}


def _queue_sheets_retry(row: dict, is_test: bool, sender: str, exc: Exception) -> None:
    _sheets_retry_queue.append({
        "row": row, "is_test": is_test, "sender": sender,
        "attempts": 1, "next_retry": time.time() + _SHEETS_RETRY_DELAY,
    })
    logger.warning("[SHEETS:QUEUED] Sheets send failed — queued for retry | phone=%s | %s", row.get("phone"), exc)


# ── Leads helpers ─────────────────────────────────────────────────────────────
def _leads_path(is_test: bool) -> Path:
    return _TEST_LEADS_FILE if is_test else _LEADS_FILE


def _load_leads(is_test: bool) -> dict:
    f = _leads_path(is_test)
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except Exception:
        return {}


def _save_leads(leads: dict, is_test: bool) -> None:
    try:
        _leads_path(is_test).write_text(json.dumps(leads, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        logger.error("Failed to save leads: %s", e)


def _lead_in_active_flow(sender: str) -> bool:
    """True if the bot is mid key-message flow with this sender — it already sent
    an opener and is awaiting the one reply. Such a reply MUST be processed even
    if the sender is a pre-existing / pre-boot contact, because the BOT started
    this exchange (e.g. a proactive website-form lead who has prior history with
    the owner)."""
    try:
        lead = _load_leads(config.TEST_MODE).get(sender) or {}
    except Exception:
        return False
    return bool(lead.get("km_bot_enabled")) and lead.get("km_step") == key_message.AWAITING_REPLY


def _bypass_blocks(sender: str) -> bool:
    """Always process this sender's inbound, ignoring the pre-existing / pre-boot /
    human-takeover guards: a configured TEST number, or a lead mid proactive flow
    (the bot opened the exchange and awaits the one reply)."""
    return sender in config.BOT_TEST_PHONES or _lead_in_active_flow(sender)


async def _attach_summary(sender: str, close_reason: str, is_test: bool) -> None:
    """Generate a summary and attach it to the lead record. Runs at most once per conversation."""
    if sender in _summary_attached:
        logger.info("Summary already attached, skipping | sender=%s", sender)
        return
    _summary_attached.add(sender)
    try:
        summary = await generate_conversation_summary(sender, config.ANTHROPIC_API_KEY)
        leads = _load_leads(is_test)
        if sender not in leads:
            # Customer closed before lead was created (e.g. said goodbye on first message)
            leads[sender] = {
                "phone": sender,
                "firstContact": datetime.utcnow().isoformat(),
                "messages": [],
            }
            logger.info("Created minimal lead entry for summary | sender=%s", sender)
        leads[sender]["conv_summary"] = summary
        leads[sender]["close_reason"] = close_reason
        leads[sender]["close_time"] = datetime.utcnow().isoformat()
        _save_leads(leads, is_test)
        logger.info("Summary saved | sender=%s | reason=%s", sender, close_reason)
        # Clear history so a future re-contact starts fresh
        clear_conversation(sender)
    except Exception as exc:
        logger.error("_attach_summary error | sender=%s | %s", sender, exc)
        _summary_attached.discard(sender)  # allow retry on error


def _record_lead(sender: str, user_msg: str, result: dict, is_test: bool) -> dict:
    leads = _load_leads(is_test)
    if sender not in leads:
        leads[sender] = {
            "phone": sender,
            "firstContact": datetime.utcnow().isoformat(),
            "isTest": is_test or None,
            "messages": [],
        }
        logger.info("%sNew lead: %s", "TEST " if is_test else "", sender)

    lead = leads[sender]
    lead["lastMessage"] = datetime.utcnow().isoformat()

    if result.get("preferred_contact_hours"):
        lead["preferred_contact_hours"] = result["preferred_contact_hours"]
    if result.get("needs_frame_removal") is not None:
        lead["needs_frame_removal"] = result["needs_frame_removal"]
    if result.get("needs_installation") is not None:
        lead["needs_installation"] = result["needs_installation"]
    if result.get("full_name"):
        lead["full_name"] = result["full_name"]
    if result.get("phone"):
        lead["callback_phone"] = result["phone"]
    if result.get("service_type"):
        lead["service_type"] = result["service_type"]
    if result.get("city"):
        lead["city"] = result["city"]

    # Record the exact moment all 3 core contact fields are first complete.
    # Used as the Sheets datetime so the timestamp reflects when details were given.
    if (not lead.get("contact_collected_at")
            and lead.get("full_name")
            and lead.get("callback_phone")
            and lead.get("city")):
        lead["contact_collected_at"] = datetime.utcnow().isoformat()
    if result.get("design_preference"):
        lead["design_preference"] = result["design_preference"]
    if result.get("doors_count"):
        lead["doors_count"] = result["doors_count"]
    if result.get("project_status"):
        lead["project_status"] = result["project_status"]
    if result.get("referral_source"):
        lead["referral_source"] = result["referral_source"]
    if result.get("is_returning_customer") is not None:
        lead["is_returning_customer"] = result["is_returning_customer"]
    if result.get("handoff_to_human"):
        lead["handoff_to_human"] = True
        lead["handoff_time"] = datetime.utcnow().isoformat()
    if result.get("summary"):
        lead["summary"] = result["summary"]
    # v2 door detail fields (richer Sheets payload)
    if result.get("active_topics"):
        lead["active_topics"] = result["active_topics"]
    if result.get("entrance_scope"):
        lead["entrance_scope"] = result["entrance_scope"]
    if result.get("entrance_style"):
        lead["entrance_style"] = result["entrance_style"]
    if result.get("entrance_model"):
        lead["entrance_model"] = result["entrance_model"]
    if result.get("interior_project_type"):
        lead["interior_project_type"] = result["interior_project_type"]
    if result.get("interior_quantity"):
        lead["interior_quantity"] = result["interior_quantity"]
    if result.get("interior_style"):
        lead["interior_style"] = result["interior_style"]
    if result.get("interior_model"):
        lead["interior_model"] = result["interior_model"]
    if result.get("interior_design_described"):
        lead["interior_design_described"] = True
    if result.get("mamad_type"):
        lead["mamad_type"] = result["mamad_type"]

    lead["messages"].append({"from": "customer", "text": user_msg, "time": datetime.utcnow().isoformat()})
    if result.get("reply_text"):
        lead["messages"].append({"from": "bot", "text": result["reply_text"], "time": datetime.utcnow().isoformat()})

    _save_leads(leads, is_test)
    return lead


# ── Airtable integration ──────────────────────────────────────────────────────
# Direct Airtable Web API sync. Runs on every processed message but is careful to
# CREATE at most one record per inquiry and UPDATE it thereafter (see _airtable_sync).
# All HTTP lives in providers/airtable_store.py — this section only builds the
# semantic field values from the existing lead/result data.

def _format_il_phone(raw: str) -> str:
    """Normalise a raw phone / WhatsApp id to Israeli display format (0XX-XXXXXXX)."""
    phone_clean = (raw or "").replace("@c.us", "").strip()
    if phone_clean.startswith("972") and len(phone_clean) >= 11:
        phone_clean = "0" + phone_clean[3:]
    digits = phone_clean.replace("-", "").replace(" ", "")
    if len(digits) == 10 and digits.isdigit():
        phone_clean = digits[:3] + "-" + digits[3:]
    return phone_clean


# Short category labels for the Airtable "סוג שירות" column.
_AIRTABLE_CATEGORY_LABELS = {
    "entrance_doors":   "דלתות כניסה",
    "interior_doors":   "דלתות פנים",
    "mamad":            'דלת ממ"ד',
    "repair":           "תיקון / שירות",
    "showroom_meeting": "אולם תצוגה",
}


def _airtable_category_label(lead: dict) -> str:
    """Short service category → the 'סוג שירות' column."""
    topics = lead.get("active_topics") or []
    labels = [_AIRTABLE_CATEGORY_LABELS.get(t) for t in topics if _AIRTABLE_CATEGORY_LABELS.get(t)]
    if labels:
        return " | ".join(labels)
    return lead.get("service_type") or ""


def _airtable_service_detail(lead: dict) -> str:
    """Detailed one-line description of the inquiry → the 'נושא פנייה' column.

    Since the customer's table has no dedicated columns for frame / quantity /
    project-type / notes, we fold all of that detail into this single field so no
    collected information is lost.
    """
    topics = lead.get("active_topics") or []
    parts: list[str] = []

    if "entrance_doors" in topics:
        lbl = "דלת כניסה"
        style = lead.get("entrance_style")
        if style == "flat":        lbl += " חלקה"
        elif style == "designed":  lbl += " מעוצבת"
        elif style == "zero_line": lbl += " קו אפס"
        scope = lead.get("entrance_scope")
        if scope == "with_frame":  lbl += " כולל משקוף"
        elif scope == "door_only": lbl += " דלת בלבד"
        model = lead.get("entrance_model")
        if model and model not in ("undecided", "לא סוכם"):
            lbl += f" — {model}"
        parts.append(lbl)

    if "interior_doors" in topics:
        lbl = "דלתות פנים"
        qty = lead.get("interior_quantity") or lead.get("doors_count")
        if qty:
            lbl += f" {qty} יח'"
        style = lead.get("interior_style")
        if style == "flat":       lbl += " חלקות"
        elif style == "designed": lbl += " מעוצבות"
        project = lead.get("interior_project_type") or lead.get("project_status")
        if project == "new":           lbl += " — בית חדש"
        elif project == "renovation":  lbl += " — שיפוץ"
        elif project == "replacement": lbl += " — החלפה"
        model = lead.get("interior_model")
        if model and model not in ("undecided", "לא סוכם"):
            lbl += f" — {model}"
        parts.append(lbl)

    if "mamad" in topics:
        lbl = 'דלת ממ"ד'
        mt = lead.get("mamad_type")
        if mt == "new":           lbl += " חדשה"
        elif mt == "replacement": lbl += " — החלפה"
        parts.append(lbl)

    if "repair" in topics:
        parts.append("תיקון / שירות")
    if "showroom_meeting" in topics:
        parts.append("אולם תצוגה")

    if lead.get("referral_source"):
        parts.append(f'הופנה ע"י: {lead["referral_source"]}')
    if lead.get("is_returning_customer"):
        parts.append("לקוח חוזר")

    if not parts and lead.get("service_type"):
        parts.append(lead["service_type"])

    return " | ".join(parts)


def _build_airtable_values(sender: str, lead: dict, result: dict) -> dict:
    """Build the internal-keyed value dict for Airtable from the current lead.

    Uses internal field names (see airtable_store.FIELD_MAP). Empty values are
    dropped by airtable_store before sending, so partially-known leads are fine.
    Only the customer's 7 real columns are produced here; status is added by the
    caller (create) / forced by complete_lead.
    """
    raw_phone = lead.get("callback_phone") or lead.get("phone") or sender
    return {
        "full_name":  lead.get("full_name") or "",
        "city":       lead.get("city") or "",
        "phone":      _format_il_phone(raw_phone),
        "service":    _airtable_category_label(lead),
        "topic":      _airtable_service_detail(lead),
        "created_at": _utc_iso_to_il(lead.get("firstContact") or datetime.utcnow().isoformat()),
    }


def _persist_airtable_meta(sender: str, is_test: bool, record_id: Optional[str],
                           completed: Optional[bool]) -> None:
    """Persist the Airtable record id / completion flag onto the lead on disk so
    the mapping survives restarts (dedup) — mirrors how sheets_sent is stored."""
    try:
        leads = _load_leads(is_test)
        if sender not in leads:
            leads[sender] = {"phone": sender, "firstContact": datetime.utcnow().isoformat()}
        if record_id is not None:
            leads[sender]["airtable_record_id"] = record_id
        if completed is not None:
            leads[sender]["airtable_completed"] = completed
        _save_leads(leads, is_test)
    except Exception as exc:
        logger.warning("[AIRTABLE] persist meta failed | sender=%s | %s", sender, exc)


def _airtable_preview(sender: str, lead: dict, result: dict, is_test: bool) -> dict:
    """Dry-run: return exactly what WOULD be written to Airtable this turn, without
    sending anything. Used by the /test-ui simulator so the full data pipeline can
    be validated with no Airtable account, no extra table, and no writes.

    Tracks a lightweight 'seen' flag on the test lead so the action sequence is
    realistic: first turn = create, later turns = update, handoff = complete.
    """
    values = _build_airtable_values(sender, lead, result)
    is_handoff = bool(result.get("handoff_to_human"))
    seen = bool(lead.get("airtable_preview_seen"))

    if is_handoff:
        action = "complete — סטטוס → ממתין לנציג"
        values["status"] = airtable_store.STATUS_WAITING
    elif seen:
        action = "update — עדכון הרשומה הקיימת"
    else:
        action = "create — יצירת רשומה חדשה, סטטוס → בתהליך איסוף פרטים"
        values["status"] = airtable_store.STATUS_COLLECTING

    # Persist the seen flag so subsequent turns preview as updates.
    if not seen and not is_handoff:
        try:
            leads = _load_leads(is_test)
            if sender in leads:
                leads[sender]["airtable_preview_seen"] = True
                _save_leads(leads, is_test)
        except Exception:
            pass

    return {"action": action, "fields": airtable_store.preview_fields(values)}


async def _airtable_sync(sender: str, lead: dict, result: dict, is_test: bool,
                         table_id: Optional[str] = None) -> None:
    """Create-or-update the Airtable inquiry record for this sender.

    Never raises — an Airtable outage must not interrupt the WhatsApp flow.

    `table_id` targets a specific Airtable table; None uses the production table.
    The browser test simulator passes the separate test table id.

    Dedup / lifecycle rules:
      • First message of an inquiry  → CREATE (status = collecting).
      • Following messages           → UPDATE the same record.
      • Handoff (details confirmed)  → COMPLETE (status = waiting).
      • Returning customer whose previous inquiry was completed → CREATE a fresh
        record so the old one is preserved as history.
      • After a restart lost the mapping → recover the open record via
        find_active_lead_by_phone so we never duplicate an active inquiry.
    """
    if not airtable_store.enabled():
        return
    try:
        # Re-load the on-disk lead so we pick up the persisted airtable_record_id
        # / airtable_completed flags.
        disk = _load_leads(is_test).get(sender, {})

        record_id = lead.get("airtable_record_id") or disk.get("airtable_record_id")
        completed = lead.get("airtable_completed") or disk.get("airtable_completed") or False
        is_handoff = bool(result.get("handoff_to_human"))

        # Returning customer: previous inquiry already completed → open a new one.
        if record_id and completed:
            record_id = None
            completed = False

        values = _build_airtable_values(sender, lead, result)

        # Recover an active record after a restart wiped the local mapping
        # (matched on phone — the table has no WhatsApp-id column).
        if not record_id:
            record_id = await airtable_store.find_active_lead_by_phone(values.get("phone"), table_id)

        just_created = False
        if not record_id:
            values["status"] = airtable_store.STATUS_COLLECTING
            record_id = await airtable_store.create_lead(values, table_id)
            if not record_id:
                return  # create failed — try again on the next message
            just_created = True
            lead["airtable_record_id"] = record_id
            lead["airtable_completed"] = False
            _persist_airtable_meta(sender, is_test, record_id, False)
            logger.info("[AIRTABLE] Lead created | sender=%s | record=%s", sender, record_id)

        if is_handoff:
            # Completion always PATCHes (even right after a create) so status flips
            # to "waiting" (recorded in the סטטוס column).
            ok = await airtable_store.complete_lead(record_id, values, table_id)
            if ok:
                lead["airtable_record_id"] = record_id
                lead["airtable_completed"] = True
                _persist_airtable_meta(sender, is_test, record_id, True)
                logger.info("[AIRTABLE] Lead completed | sender=%s | record=%s", sender, record_id)
        elif not just_created:
            # Only UPDATE when we didn't just create — the create already wrote the
            # current values, so an immediate second PATCH would be redundant.
            await airtable_store.update_lead(record_id, values, table_id)
            lead["airtable_record_id"] = record_id
            _persist_airtable_meta(sender, is_test, record_id, None)
            logger.info("[AIRTABLE] Lead updated | sender=%s | record=%s", sender, record_id)
    except Exception as exc:
        # Belt-and-suspenders: airtable_store already swallows errors, but any
        # bug here must never break the WhatsApp reply path.
        logger.warning("[AIRTABLE] sync failed (non-fatal) | sender=%s | %s", sender, exc)


async def _maybe_send_to_sheets(lead: dict, result: dict, is_test: bool) -> None:
    """Send lead to Google Sheets exactly ONCE per conversation, at Stage 7 handoff.

    Rules:
    • Do NOT send partial leads (all 5 required fields must be present).
    • Do NOT send before Stage 7 handoff (handoff_to_human must be True).
    • Once sheets_sent = True → never call append_lead again for this conversation.
      No update rows, no correction rows — one completed conversation = one row.
    """
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return

    # ── One-row guard: already sent → hard stop ───────────────────────────────
    if lead.get("sheets_sent"):
        logger.debug(
            "[SHEETS:SKIP] already sent — one row per conversation | sender=%s",
            lead.get("phone", ""),
        )
        return

    # ── Required fields: core contact AND farewell must be complete ───────────
    # Send to Sheets only at the farewell turn (handoff_to_human=True) so that
    # ALL available data — including preferred_contact_hours the customer may
    # have mentioned at any point — is included in the row.
    # Previously the send fired as soon as name+phone+city were collected, which
    # meant preferred_contact_hours arrived too late (after sheets_sent=True).
    has_core_contact = all(lead.get(f) for f in ("full_name", "callback_phone", "city"))
    is_handoff       = bool(result.get("handoff_to_human"))

    if not has_core_contact:
        logger.debug(
            "[SHEETS:SKIP] missing core contact fields | sender=%s | "
            "full_name=%r city=%r callback_phone=%r",
            lead.get("phone", ""), lead.get("full_name"), lead.get("city"),
            lead.get("callback_phone"),
        )
        return

    if not is_handoff:
        # Contact is complete but farewell not yet sent — wait for the handoff
        # turn so preferred_contact_hours (if the customer mentions it) is captured.
        # Abandoned leads with contact info are sent via /backfill-incomplete-leads.
        logger.debug(
            "[SHEETS:SKIP] waiting for handoff turn | sender=%s",
            lead.get("phone", ""),
        )
        return

    # Prefer callback phone given by customer; fall back to WhatsApp sender number
    raw_phone = lead.get("callback_phone") or lead.get("phone", "")
    # Normalize to Israeli format: "972529330102@c.us" → "052-9330102"
    phone_clean = raw_phone.replace("@c.us", "").strip()
    if phone_clean.startswith("972") and len(phone_clean) >= 11:
        phone_clean = "0" + phone_clean[3:]
    # Strip dashes/spaces before digit check (Claude may return "052-1234567")
    phone_digits = phone_clean.replace("-", "").replace(" ", "")
    if len(phone_digits) == 10 and phone_digits.isdigit():
        phone_clean = phone_digits[:3] + "-" + phone_digits[3:]

    # ── Build service_field from v2 door details ───────────────────────────────
    active_topics = lead.get("active_topics") or []
    parts_svc: list[str] = []

    if "entrance_doors" in active_topics:
        scope  = lead.get("entrance_scope")
        style  = lead.get("entrance_style")
        model  = lead.get("entrance_model")
        lbl    = "דלת כניסה"
        if style == "flat":
            lbl += " חלקה"
        elif style == "designed":
            lbl += " מעוצבת"
        if scope == "with_frame":
            lbl += " כולל משקוף"
        elif scope == "door_only":
            lbl += " דלת בלבד"
        if model and model not in ("undecided", "לא סוכם"):
            lbl += f" — {model}"
        parts_svc.append(lbl)

    if "interior_doors" in active_topics:
        qty     = lead.get("interior_quantity") or lead.get("doors_count")
        style   = lead.get("interior_style")
        project = lead.get("interior_project_type") or lead.get("project_status")
        model   = lead.get("interior_model")
        lbl     = "דלתות פנים"
        if qty:
            lbl += f" {qty} יח'"
        if style == "flat":
            lbl += " חלקות"
        elif style == "designed":
            lbl += " מעוצבות"
        if project == "new":
            lbl += " — בית חדש"
        elif project == "renovation":
            lbl += " — שיפוץ"
        elif project == "replacement":
            lbl += " — החלפה"
        if model and model not in ("undecided", "לא סוכם"):
            lbl += f" — {model}"
        parts_svc.append(lbl)

    if "mamad" in active_topics:
        mamad_type = lead.get("mamad_type")
        lbl = 'דלת ממ"ד'
        if mamad_type == "new":
            lbl += " חדשה"
        elif mamad_type == "replacement":
            lbl += " — החלפה"
        parts_svc.append(lbl)

    if "repair" in active_topics:
        parts_svc.append("תיקון")

    if "showroom_meeting" in active_topics:
        parts_svc.append("ביקור אולם תצוגה")

    # Fallback to legacy fields for backward-compatibility
    if not parts_svc:
        svc     = lead.get("service_type", "")
        dp      = lead.get("design_preference", "")
        cnt     = lead.get("doors_count")
        frame   = lead.get("needs_frame_removal")
        pstatus = lead.get("project_status", "")
        if svc:
            parts_svc.append(svc)
        if dp and dp != "לא סוכם":
            parts_svc.append(dp)
        if pstatus:
            parts_svc.append(pstatus)
        if frame is True:
            parts_svc.append("כולל החלפת משקוף")
        elif frame is False:
            parts_svc.append("ללא החלפת משקוף")
        if cnt:
            parts_svc.append(f"{cnt} יחידות")

    service_field = " | ".join(parts_svc) if parts_svc else lead.get("service_type", "")

    referral  = lead.get("referral_source", "")
    returning = lead.get("is_returning_customer")
    notes_parts = []
    if referral:
        notes_parts.append(f"הופנה ע\"י: {referral}")
    if returning:
        notes_parts.append("לקוח חוזר")

    # conversation_summary: prefer the full summary from _attach_summary (conv_summary),
    # fall back to the per-turn "summary" field Claude writes.
    conversation_summary = lead.get("conv_summary") or lead.get("summary", "")

    # Normalise callback time to HH:MM before writing to Sheets.
    callback_hours_raw = lead.get("preferred_contact_hours", "")
    callback_hours = _normalize_callback_time(callback_hours_raw)
    if callback_hours != callback_hours_raw:
        logger.debug(
            "[SHEETS:TIME_NORM] %r → %r | sender=%s",
            callback_hours_raw, callback_hours, lead.get("phone", ""),
        )

    row = {
        "full_name":               lead.get("full_name", ""),
        "city":                    lead.get("city", ""),
        "service_type":            service_field,
        "datetime":                _utc_iso_to_il(
            lead.get("contact_collected_at")   # exact moment contact details were given
            or lead.get("firstContact")        # fallback: start of conversation
            or datetime.utcnow().isoformat()   # last-resort fallback
        ),
        "preferred_contact_hours": callback_hours,
        "phone":                   phone_clean,
        "notes":                   " | ".join(notes_parts),
        "conversation_summary":    conversation_summary,
    }

    # Pre-send audit log.
    logger.info(
        "[SHEETS:PRE-SEND] sender=%s | full_name=%r | phone=%s | "
        "service=%r | callback=%r | datetime=%r | handoff=%s",
        lead.get("phone", ""), row["full_name"], row["phone"],
        row["service_type"], row["preferred_contact_hours"],
        row["datetime"], result.get("handoff_to_human"),
    )

    sender_id = lead.get("phone", "")
    try:
        await append_lead(config.GOOGLE_SHEETS_WEBHOOK_URL, row)
        lead["sheets_sent"] = True
        if sender_id:
            fresh = _load_leads(is_test)
            if sender_id in fresh:
                fresh[sender_id]["sheets_sent"] = True
                _save_leads(fresh, is_test)
        logger.info("[SHEETS:APPENDED] phone=%s | one row written — will not send again", row.get("phone"))
    except Exception as exc:
        _record_error("send_fail", sender_id, f"sheets: {exc}")
        _queue_sheets_retry(row, is_test, sender_id, exc)


async def _send_incomplete_lead_to_sheets(sender: str, is_test: bool) -> None:
    """
    Send a partial lead row to Sheets when a conversation closes without completion.
    Fires only if:
      • Complete lead was NOT already sent (sheets_sent is False)
      • At least one topic was detected
      • Customer sent at least one message (not a silent bounce)
    Row is flagged "❗ דורש מעקב" so the sales team knows to follow up manually.
    """
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return

    # Guard: complete lead already sent — don't add a second row
    leads    = _load_leads(is_test)
    lead_rec = leads.get(sender, {})
    if lead_rec.get("sheets_sent") or lead_rec.get("partial_lead_sent"):
        return

    # Guard: need at least one detected topic
    conv_state = _router_conv_state.get(sender, {})
    active_topics = conv_state.get("active_topics") or []
    if not active_topics:
        return

    # Guard: customer must have sent at least one message
    history = _conv_history.get(sender, [])
    if not any(m.get("role") == "user" for m in history):
        return

    # ── Phone: clean WhatsApp sender ID → Israeli format ─────────────────────
    raw_phone = sender
    phone_clean = raw_phone.replace("@c.us", "").strip()
    if phone_clean.startswith("972") and len(phone_clean) >= 11:
        phone_clean = "0" + phone_clean[3:]
    phone_digits = phone_clean.replace("-", "").replace(" ", "")
    if len(phone_digits) == 10 and phone_digits.isdigit():
        phone_clean = phone_digits[:3] + "-" + phone_digits[3:]

    # ── Service field: same logic as complete leads ───────────────────────────
    parts_svc: list[str] = []
    if "entrance_doors" in active_topics:
        lbl = "דלת כניסה"
        style = conv_state.get("entrance_style")
        if style == "flat":     lbl += " חלקה"
        elif style == "designed": lbl += " מעוצבת"
        elif style == "zero_line": lbl += " קו אפס"
        scope = conv_state.get("entrance_scope")
        if scope == "with_frame": lbl += " כולל משקוף"
        elif scope == "door_only": lbl += " דלת בלבד"
        parts_svc.append(lbl)
    if "interior_doors" in active_topics:
        lbl = "דלתות פנים"
        qty = conv_state.get("interior_quantity")
        if qty: lbl += f" {qty} יח'"
        style = conv_state.get("interior_style")
        if style == "flat":     lbl += " חלקות"
        elif style == "designed": lbl += " מעוצבות"
        parts_svc.append(lbl)
    if "mamad" in active_topics:
        lbl = 'דלת ממ"ד'
        mamad_type = conv_state.get("mamad_type")
        if mamad_type == "new":         lbl += " חדשה"
        elif mamad_type == "replacement": lbl += " — החלפה"
        parts_svc.append(lbl)
    if "repair"           in active_topics: parts_svc.append("תיקון")
    if "showroom_meeting" in active_topics: parts_svc.append("ביקור אולם תצוגה")
    service_field = " | ".join(parts_svc) if parts_svc else ""

    # ── Name: prefer what customer said → fallback to WhatsApp display name ──
    name_from_conv = conv_state.get("full_name") or lead_rec.get("full_name", "")
    if not name_from_conv:
        name_from_conv = await green.get_contact_name(sender)

    row = {
        "full_name":               name_from_conv,
        "city":                    conv_state.get("city") or lead_rec.get("city", ""),
        "service_type":            service_field,
        "datetime":                _utc_iso_to_il(lead_rec.get("firstContact", datetime.utcnow().isoformat())),
        "preferred_contact_hours": "",
        "phone":                   phone_clean,
        "notes":                   "❗ דורש מעקב — לא השלים שיחה",
        "conversation_summary":    lead_rec.get("conv_summary", ""),
    }

    try:
        await append_lead(config.GOOGLE_SHEETS_WEBHOOK_URL, row)
        # Mark so we never send again for this conversation
        leads = _load_leads(is_test)
        if sender not in leads:
            leads[sender] = {"phone": sender}
        leads[sender]["partial_lead_sent"] = True
        _save_leads(leads, is_test)
        logger.info(
            "[SHEETS:INCOMPLETE] Partial lead sent | sender=%s | phone=%s | topics=%s",
            sender, phone_clean, active_topics,
        )
    except Exception as exc:
        logger.error("[SHEETS:INCOMPLETE_ERR] sender=%s | %s", sender, exc)


# ── Follow-up tracker ─────────────────────────────────────────────────────────
# {sender: {"last_bot_time": float, "followup_sent": bool, "followup_time": float, "closed": bool}}
_followup: dict[str, dict] = {}


def _load_followup() -> None:
    """Restore active follow-up timers from disk after a restart."""
    try:
        data = json.loads(_FOLLOWUP_FILE.read_text(encoding="utf-8"))
        cutoff = time.time() - 30 * 60  # discard entries older than 30 min
        restored = 0
        for sender, state in data.items():
            if not state.get("closed") and state.get("last_bot_time", 0) > cutoff:
                _followup[sender] = state
                restored += 1
        logger.info("[BOOT] Follow-up state loaded: %d active entries restored", restored)
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("[BOOT] Follow-up state load failed (starting empty): %s", exc)


def _save_followup() -> None:
    try:
        _FOLLOWUP_FILE.write_text(json.dumps(_followup), encoding="utf-8")
    except Exception as exc:
        logger.warning("[FOLLOWUP] State save failed: %s", exc)


# Guard: prevent _attach_summary from running twice for the same conversation
_summary_attached: set[str] = set()

_CLOSE_MSG = (
    "ראיתי שלא חזרתם, אז נסגור את הפנייה לעת עתה 😊\n"
    "אם תרצו לחזור בכל שעה ולהתחיל שיחה חדשה — נשמח לעזור!\n"
    "דלתות מיכאל | 054-2787578"
)


def _followup_reset(sender: str) -> None:
    """Called when the customer sends a message.

    Policy: one follow-up reminder per conversation at most.
    If a reminder was already sent and the customer now responds,
    remove the tracking entry entirely — no more automated messages
    will be sent for this conversation.
    """
    state = _followup.get(sender)
    if state and state.get("followup_sent"):
        # Customer replied after a reminder was already sent — stop tracking.
        # The conversation is clearly alive; no more automated reminders needed.
        _followup.pop(sender, None)
        logger.info("[FOLLOWUP:DONE] Customer replied after reminder — no more follow-ups | sender=%s", sender)
    elif state and state.get("closed"):
        # Conversation was closed but customer wrote again → fresh cycle allowed
        _followup[sender] = {"last_bot_time": time.time(), "followup_sent": False, "followup_time": 0.0, "closed": False}
    elif state:
        state["last_bot_time"] = time.time()
        state["followup_sent"] = False
        state["followup_time"] = 0.0
    else:
        _followup[sender] = {"last_bot_time": time.time(), "followup_sent": False, "followup_time": 0.0, "closed": False}
    _save_followup()


def _followup_mark_bot_replied(sender: str) -> None:
    if sender not in _followup:
        _followup[sender] = {"last_bot_time": time.time(), "followup_sent": False, "followup_time": 0.0, "closed": False}
    else:
        _followup[sender]["last_bot_time"] = time.time()
        _followup[sender]["closed"] = False
    _save_followup()


async def _followup_loop() -> None:
    logger.info("Follow-up loop started")
    _tick = 0
    while True:
        await asyncio.sleep(60)
        _tick += 1
        now = time.time()

        # Hourly cleanup: remove closed conversations older than 2 hours to prevent memory leaks
        if _tick % 60 == 0:
            cutoff = now - 2 * 3600
            stale = [
                s for s, st in _followup.items()
                if st.get("closed") and st.get("followup_time", 0) < cutoff
            ]
            for s in stale:
                _followup.pop(s, None)
                _sender_locks.pop(s, None)
                _summary_attached.discard(s)
            if stale:
                logger.info("Memory cleanup: removed %d stale conversations", len(stale))
                _save_followup()

        # ── Drain outbound send retry queue ───────────────────────────────────
        still_pending_sends: list[dict] = []
        for entry in _failed_sends:
            if now < entry["next_retry"]:
                still_pending_sends.append(entry)
                continue
            try:
                await green.send_message(entry["chat_id"], entry["message"])
                logger.info("[BOT:SEND_RETRY_OK] Retry succeeded | chat_id=%s | attempt=%d",
                            entry["chat_id"], entry["attempts"])
            except Exception as exc:
                entry["attempts"] += 1
                if entry["attempts"] > _SEND_MAX_RETRIES:
                    logger.critical("[BOT:SEND_PERMANENT_FAIL] All retry attempts exhausted — "
                                    "message permanently lost | chat_id=%s | text=%s",
                                    entry["chat_id"], entry["message"][:60])
                else:
                    entry["next_retry"] = now + _SEND_RETRY_DELAY
                    still_pending_sends.append(entry)
                    logger.warning("[BOT:SEND_RETRY_FAIL] attempt=%d | chat_id=%s | %s",
                                   entry["attempts"], entry["chat_id"], exc)
        _failed_sends[:] = still_pending_sends

        # ── Drain Google Sheets retry queue ───────────────────────────────────
        still_pending_sheets: list[dict] = []
        for entry in _sheets_retry_queue:
            if now < entry["next_retry"]:
                still_pending_sheets.append(entry)
                continue
            try:
                await append_lead(config.GOOGLE_SHEETS_WEBHOOK_URL, entry["row"])
                fresh = _load_leads(entry["is_test"])
                if entry["sender"] in fresh:
                    fresh[entry["sender"]]["sheets_sent"] = True
                    _save_leads(fresh, entry["is_test"])
                logger.info("[SHEETS:RETRY_OK] Retry succeeded | phone=%s | attempt=%d",
                            entry["row"].get("phone"), entry["attempts"])
            except Exception as exc:
                entry["attempts"] += 1
                if entry["attempts"] >= _SHEETS_MAX_ATTEMPTS:
                    logger.critical("[SHEETS:PERMANENT_FAIL] All %d attempts failed — lead not in Sheets | "
                                    "phone=%s | %s", _SHEETS_MAX_ATTEMPTS, entry["row"].get("phone"), exc)
                else:
                    entry["next_retry"] = now + _SHEETS_RETRY_DELAY
                    still_pending_sheets.append(entry)
                    logger.warning("[SHEETS:RETRY_FAIL] attempt=%d | phone=%s | %s",
                                   entry["attempts"], entry["row"].get("phone"), exc)
        _sheets_retry_queue[:] = still_pending_sheets

        for sender, state in list(_followup.items()):
            if not _is_individual_chat(sender):
                continue
            if state.get("closed"):
                continue
            last_bot = state.get("last_bot_time", 0.0)
            followup_sent = state.get("followup_sent", False)
            followup_time = state.get("followup_time", 0.0)

            if not followup_sent and now - last_bot >= FOLLOWUP_DELAY:
                history = _conv_history.get(sender, [])

                # Guard: never follow-up if no customer reply is recorded in history.
                # This means the bot sent its initial pitch but never received a reply
                # (webhook miss, poll error, etc.). The customer is not "going silent" —
                # they may never have seen our message. Sending a follow-up would be wrong.
                customer_has_replied = any(m.get("role") == "user" for m in history)
                if not customer_has_replied:
                    logger.info("[BOT:FOLLOWUP_SKIP] No customer reply in history | sender=%s", sender)
                    continue

                # Guard: never follow-up while a send-retry is queued for this sender.
                # The bot's reply may still land — firing the follow-up first is confusing.
                if any(e["chat_id"] == sender for e in _failed_sends):
                    logger.info("[BOT:FOLLOWUP_SKIP] Pending send retry — deferring follow-up | sender=%s", sender)
                    continue

                # If the last bot message was an error, stop watching entirely.
                # Setting followup_sent=True here was a bug: it would trigger the
                # 7-min closing sequence, sending a generic close to a customer who
                # got an error and may simply retry. Instead we drop the watch entry
                # so no follow-up and no close fires; the customer can write again fresh.
                last_bot_text = next((m["content"] for m in reversed(history) if m.get("role") == "assistant"), "")
                if last_bot_text in ERROR_REPLIES:
                    logger.info("[BOT:FOLLOWUP_SKIP] Dropping watch after error reply | sender=%s", sender)
                    _followup.pop(sender, None)
                    _save_followup()
                    continue

                # ── Conversation-complete guards ──────────────────────────────
                # Guard 1: router state — preferred_contact_hours or handoff_to_human
                # mean the conversation reached Stage 7 (callback time answered / farewell sent).
                # Either one is sufficient — close silently, no reminder.
                conv_state = _router_conv_state.get(sender, {})
                if (
                    conv_state.get("handoff_to_human")
                    or conv_state.get("preferred_contact_hours")
                ):
                    logger.info(
                        "[BOT:FOLLOWUP_SKIP] Conv complete (handoff=%s callback=%s) — "
                        "closing silently | sender=%s",
                        conv_state.get("handoff_to_human"),
                        bool(conv_state.get("preferred_contact_hours")),
                        sender,
                    )
                    state["closed"] = True
                    _save_followup()
                    continue

                # Guard 2: lead record — already sent to Sheets or handoff recorded.
                lead_rec = _load_leads(config.TEST_MODE).get(sender, {})
                if lead_rec.get("sheets_sent") or lead_rec.get("handoff_to_human"):
                    logger.info(
                        "[BOT:FOLLOWUP_SKIP] Lead already complete "
                        "(sheets_sent=%s handoff=%s) | sender=%s",
                        lead_rec.get("sheets_sent"), lead_rec.get("handoff_to_human"), sender,
                    )
                    state["closed"] = True
                    _save_followup()
                    continue

                # Guard 3: conversation history — last bot message was a farewell.
                if last_bot_text in _FAREWELL_TEXTS:
                    logger.info(
                        "[BOT:FOLLOWUP_SKIP] Farewell already sent in history | sender=%s", sender
                    )
                    state["closed"] = True
                    _save_followup()
                    continue

                # Guard 4: last bot message is not a question — nothing to wait for.
                # If the bot's last reply has no "?" it wasn't waiting for a customer
                # answer (e.g. "אשמח לעזור כשנחזור לעבודה ביום רביעי 😊"), so skip
                # the follow-up entirely and close the watch entry quietly.
                if "?" not in last_bot_text:
                    logger.info(
                        "[BOT:FOLLOWUP_SKIP] Last bot message has no question — nothing to follow up | sender=%s",
                        sender,
                    )
                    state["closed"] = True
                    _save_followup()
                    continue

                try:
                    msg = await get_followup_message(sender, config.ANTHROPIC_API_KEY)
                    await green.send_message(sender, msg)
                    state["followup_sent"] = True
                    state["followup_time"] = time.time()
                    _save_followup()
                    logger.info("[BOT:FOLLOWUP] Sent | sender=%s", sender)
                except Exception as exc:
                    _record_error("followup", sender, str(exc))
                    logger.error("[BOT:FOLLOWUP_ERR] sender=%s | %s", sender, exc)

            elif followup_sent and now - followup_time >= CLOSE_AFTER_FOLLOWUP:
                # Close silently — no message sent to customer.
                # We still close the state internally and save the incomplete lead to Sheets.
                state["closed"] = True
                _save_followup()
                logger.info("[BOT:CLOSE] Inquiry closed silently (no-response) | sender=%s", sender)
                try:
                    await _attach_summary(sender, "נסגרה ללא מענה", config.TEST_MODE)
                    await _send_incomplete_lead_to_sheets(sender, config.TEST_MODE)
                except Exception as exc:
                    logger.error("Close (silent) error | sender=%s | %s", sender, exc)


# ── Session helpers (test mode) ───────────────────────────────────────────────
_sessions: dict[str, float] = {}
try:
    _sessions = json.loads(_SESSIONS_FILE.read_text(encoding="utf-8"))
except Exception:
    pass


def _save_sessions() -> None:
    try:
        _SESSIONS_FILE.write_text(json.dumps(_sessions), encoding="utf-8")
    except Exception:
        pass


def _has_active_session(sender: str) -> bool:
    ts = _sessions.get(sender)
    if ts is None:
        return False
    if time.time() - ts > SESSION_TIMEOUT:
        del _sessions[sender]
        _save_sessions()
        return False
    return True


def _open_session(sender: str) -> None:
    _sessions[sender] = time.time()
    _save_sessions()
    clear_conversation(sender)
    logger.info("TEST SESSION | Opened | %s", sender)


def _touch_session(sender: str) -> None:
    _sessions[sender] = time.time()
    _save_sessions()


def _close_session(sender: str) -> None:
    _sessions.pop(sender, None)
    _save_sessions()
    logger.info("TEST SESSION | Closed by #endtest | %s", sender)


# ── Message processor ─────────────────────────────────────────────────────────
def _is_individual_chat(sender: str) -> bool:
    return sender.endswith("@c.us")


# Per-sender locks: messages from the same sender are processed one at a time;
# messages from different senders run in parallel without blocking each other.
_sender_locks: dict[str, asyncio.Lock] = {}


def _get_sender_lock(sender: str) -> asyncio.Lock:
    if sender not in _sender_locks:
        _sender_locks[sender] = asyncio.Lock()
    return _sender_locks[sender]


# ── Debounce helpers ──────────────────────────────────────────────────────────

def _schedule_debounced(sender: str, text: str) -> None:
    """Buffer text for sender and (re)start the debounce timer.

    Called from both the webhook handler and the poll loop.  Returns immediately;
    actual processing happens DEBOUNCE_WINDOW seconds after the *last* call for
    this sender, via a background asyncio Task.
    """
    # The deterministic key-message flow answers immediately — skip the 2-minute
    # owner-intercept debounce (that window exists only for the AI conversation
    # engine). Without this, the closing message would arrive 2 minutes late.
    if config.BOT_ENGINE == "keymessage":
        asyncio.create_task(_process_message(sender, text))
        return

    _pending_messages.setdefault(sender, []).append(text)

    # Cancel any outstanding timer — a new message resets the window
    existing = _debounce_tasks.get(sender)
    if existing and not existing.done():
        existing.cancel()
    else:
        # First message in this batch — record start time for history check
        _message_batch_start[sender] = time.time()

    task = asyncio.create_task(_debounce_wrapper(sender))
    _debounce_tasks[sender] = task
    logger.info(
        "[DEBOUNCE:SCHED] sender=%s | buffer=%d msg(s) | window=%.1fs",
        sender, len(_pending_messages[sender]), DEBOUNCE_WINDOW,
    )


async def _debounce_wrapper(sender: str) -> None:
    """Sleep for DEBOUNCE_WINDOW, then flush all buffered messages."""
    try:
        await asyncio.sleep(DEBOUNCE_WINDOW)
    except asyncio.CancelledError:
        return  # a newer message arrived — the new task will handle flushing
    await _flush_pending(sender)


async def _flush_pending(sender: str) -> None:
    """Combine all buffered messages for sender and run the pipeline once."""
    _debounce_tasks.pop(sender, None)
    parts = _pending_messages.pop(sender, [])
    if not parts:
        return

    # Safety net: if the owner sent a manual reply during the 2-minute window
    # and triggered human-takeover, discard the buffered bot reply.
    if sender in _human_takeover:
        logger.info(
            "[DEBOUNCE:SKIP] sender=%s — owner took over during window, discarding %d buffered msg(s)",
            sender, len(parts),
        )
        return

    # ── Owner-active check via chat history ──────────────────────────────────
    # Query Green API for outgoing messages sent MANUALLY (not via API) from
    # the business number.  sendByApi=False means the owner sent it directly
    # from their phone or WhatsApp Web — NOT through Green API's API.
    #
    # We look back 30 minutes so we catch:
    #   • Owner messages sent BEFORE the customer replied (proactive outreach)
    #   • Owner messages sent DURING the 2-minute window (interception)
    # Any manual send in that window = human is managing → bot stays silent.
    _message_batch_start.pop(sender, None)   # clean up; not used for timestamp
    _OWNER_LOOKBACK = 30 * 60               # 30 minutes in seconds
    _check_since = time.time() - _OWNER_LOOKBACK
    try:
        _history = await green.get_chat_history(sender, count=20)
        _owner_msg = next(
            (
                m for m in _history
                if m.get("type") == "outgoing"
                and not m.get("sendByApi", True)   # False = manual (phone/WhatsApp Web)
                and int(m.get("timestamp", 0)) >= int(_check_since)
            ),
            None,
        )
        if _owner_msg:
            logger.info(
                "[FLUSH:OWNER_ACTIVE] Manual owner message detected (sendByApi=False) "
                "at ts=%s — activating takeover, discarding bot reply | sender=%s",
                _owner_msg.get("timestamp"), sender,
            )
            _takeover_activate(sender)
            return
    except Exception as _hist_exc:
        logger.warning(
            "[FLUSH:HIST_ERR] getChatHistory failed — proceeding without owner check "
            "| sender=%s | %s", sender, _hist_exc,
        )

    combined = "\n".join(parts)
    if len(parts) > 1:
        logger.info(
            "[DEBOUNCE:FLUSH] sender=%s | merged %d messages → %d chars | texts=%s",
            sender, len(parts), len(combined),
            " | ".join(p[:40] for p in parts),
        )
    await _process_message(sender, combined)


async def _handle_owner_command(sender: str, text: str) -> None:
    """
    Handle admin commands from the business owner's personal phone.
    Called when an incoming message arrives from config.OWNER_PHONE.

    Supported commands (case-insensitive, no # required):
      בוט הכל          — release ALL customers back to bot
      בוט <phone>       — release one customer (e.g. "בוט 0501234567")
      סטטוס             — list all customers currently under human takeover
    """
    t = text.strip()

    # ── Release ALL customers back to bot ─────────────────────────────────────
    if re.match(r'^(?:#?בוט|#?bot)\s+(?:הכל|all)$', t, re.IGNORECASE):
        count = len(_human_takeover)
        if count == 0:
            await green.send_message(sender, "ℹ️ אין שיחות במצב השתלטות — הבוט כבר פעיל בכולן.")
        else:
            _human_takeover.clear()
            _takeover_save()
            logger.info("[TAKEOVER:RELEASE_ALL] Owner released all %d takeovers", count)
            await green.send_message(
                sender,
                f"✅ הבוט חזר לפעול בכל {count} השיחות.\n"
                f"לקוחות יקבלו מענה אוטומטי מהפנייה הבאה שלהם."
            )
        return

    # ── Release a specific customer back to bot ───────────────────────────────
    release_match = re.search(
        r'^#?(?:בוט|bot)\s+([\d\s\-\+]+)$',
        t, re.IGNORECASE,
    )
    if release_match:
        raw_phone = release_match.group(1).strip()
        chat_id   = _normalize_to_chat_id(raw_phone)
        if not chat_id:
            await green.send_message(sender, "❌ מספר לא תקין. דוגמה: בוט 0501234567")
            return
        if chat_id in _human_takeover:
            _takeover_release(chat_id)
            await green.send_message(
                sender,
                f"✅ הבוט חזר לפעול עם {raw_phone}\n"
                f"הלקוח יקבל מענה אוטומטי מהפנייה הבאה שלו."
            )
        else:
            await green.send_message(
                sender,
                f"ℹ️ {raw_phone} לא היה במצב השתלטות — הבוט כבר פעיל."
            )
        return

    # ── Status: list all active takeovers ─────────────────────────────────────
    if re.match(r'^#?(?:סטטוס|status)$', t, re.IGNORECASE):
        if not _human_takeover:
            await green.send_message(sender, "ℹ️ אין כרגע שיחות במצב השתלטות אנושית.")
        else:
            lines = ["📋 שיחות תחת שליטה אנושית כרגע:"]
            for chat in sorted(_human_takeover):
                num = chat.replace("@c.us", "")
                lines.append(f"  • {num}")
            lines.append("\nלשחרר הכל: בוט הכל\nלשחרר אחד: בוט <מספר>")
            await green.send_message(sender, "\n".join(lines))
        return

    # ── Unknown command — show help ────────────────────────────────────────────
    await green.send_message(
        sender,
        "🤖 פקודות זמינות:\n"
        "  בוט הכל         — החזר את הבוט לכל השיחות\n"
        "  בוט 0501234567  — החזר לקוח ספציפי לבוט\n"
        "  סטטוס           — רשימת שיחות שהבוט שותק בהן\n\n"
        "ℹ️ הבוט נשתק אוטומטית גם כשמסיים שיחה עם לקוח.\n"
        "כדי שיחזור לענות ללקוח ספציפי: בוט <מספר>"
    )


async def _km_airtable_sync(sender: str, lead: dict, action: str, is_test: bool) -> None:
    """Airtable sync for the key-message flow. Never raises.

    Maps the minimal key-message data to the customer's single Airtable table:
      טלפון     ← WhatsApp number
      נושא פנייה ← the customer's free-text reply (city + how many doors)
      תאריך פנייה ← first contact
      סטטוס     ← collecting (first message) → waiting (after the reply)

    First message  → CREATE (status collecting).
    After reply    → COMPLETE (status waiting, topic filled from the reply).
    """
    if not airtable_store.enabled():
        return
    try:
        reply = lead.get("lead_reply") or ""
        # Detect the door type from the customer's free-text reply so it appears
        # both as a clean "סוג שירות" value and inside "נושא פנייה".
        door_type = flow_machine.inquiry_type_label(reply)
        # Put the door type in "נושא פנייה" too, but avoid duplicating it when the
        # customer already wrote the same label in their reply.
        if door_type and reply and door_type not in reply:
            topic = f"{door_type} | {reply}"
        else:
            topic = reply or door_type
        # Inbound leads have no name from a form → use the WhatsApp profile name so
        # the Airtable "שם לקוח" column is still filled.
        name = lead.get("full_name") or ""
        if not name:
            try:
                name = (await green.get_contact_name(sender)) or ""
                if name:
                    lead["full_name"] = name
            except Exception:
                name = ""
        values = {
            "full_name":  name,        # → "שם לקוח" (empty values are dropped)
            "phone":      _format_il_phone(lead.get("phone") or sender),
            "service":    door_type,   # → "סוג שירות" (empty values are dropped)
            "topic":      topic,       # → "נושא פנייה" (door type + the raw reply)
            "created_at": _il_date_display(lead.get("firstContact")),
        }
        record_id = lead.get("airtable_record_id")
        completed = lead.get("airtable_completed")
        # Returning lead whose previous inquiry was completed → open a fresh record.
        if record_id and completed:
            record_id = None
        # Recover an active record after a restart wiped the local mapping.
        if not record_id:
            record_id = await airtable_store.find_active_lead_by_phone(values["phone"])

        if not record_id:
            values["status"] = airtable_store.STATUS_COLLECTING
            record_id = await airtable_store.create_lead(values)
            if not record_id:
                return
            lead["airtable_record_id"] = record_id
            lead["airtable_completed"] = False
            logger.info("[KEYMSG:AIRTABLE] Lead created | sender=%s | record=%s", sender, record_id)
            if action != "complete":
                return  # created on the first message; nothing more to do yet

        if action == "complete":
            ok = await airtable_store.complete_lead(record_id, values)
            if ok:
                lead["airtable_record_id"] = record_id
                lead["airtable_completed"] = True
                logger.info("[KEYMSG:AIRTABLE] Lead completed | sender=%s | record=%s", sender, record_id)
        else:
            await airtable_store.update_lead(record_id, values)
            lead["airtable_record_id"] = record_id
            logger.info("[KEYMSG:AIRTABLE] Lead updated | sender=%s | record=%s", sender, record_id)
    except Exception as exc:
        logger.warning("[KEYMSG:AIRTABLE] sync failed (non-fatal) | sender=%s | %s", sender, exc)


async def _km_send_to_sheets(sender: str, lead: dict, is_test: bool) -> None:
    """Google Sheets write for the key-message flow — one row per lead, on the
    completion turn (after the customer replies). The legacy engine writes to
    Sheets via _maybe_send_to_sheets, which the keymessage path never reaches;
    this is the equivalent hook for the new engine. Never raises; failures are
    queued for retry just like the legacy path."""
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return
    if lead.get("sheets_sent"):
        return

    reply = lead.get("lead_reply") or ""
    door_type = flow_machine.inquiry_type_label(reply)
    if door_type and reply and door_type not in reply:
        service_field = f"{door_type} | {reply}"
    else:
        service_field = reply or door_type

    row = {
        "full_name":               lead.get("full_name", "") or "",
        "city":                    lead.get("city", "") or "",
        "service_type":            service_field,
        # ISO-8601 with offset (e.g. 2026-10-05T11:00:00+03:00) — the format the
        # Apps Script parses reliably. A DD/MM/YYYY string makes new Date() fail and
        # fall back to epoch 0 (01/01/1970) for any day > 12.
        "datetime":                _utc_iso_to_il(lead.get("firstContact") or datetime.utcnow().isoformat()),
        "preferred_contact_hours": "",
        "phone":                   _format_il_phone(lead.get("phone") or sender),
        "notes":                   "ליד יזום (טופס)" if lead.get("source") == "website_form"
                                   else "פנייה נכנסת (וואטסאפ)",
        "conversation_summary":    reply,
    }
    try:
        await append_lead(config.GOOGLE_SHEETS_WEBHOOK_URL, row)
        lead["sheets_sent"] = True
        leads = _load_leads(is_test)
        if sender in leads:
            leads[sender]["sheets_sent"] = True
            _save_leads(leads, is_test)
        logger.info("[KEYMSG:SHEETS] row appended | sender=%s | phone=%s", sender, row["phone"])
    except Exception as exc:
        _record_error("send_fail", sender, f"km-sheets: {exc}")
        _queue_sheets_retry(row, is_test, sender, exc)
        logger.warning("[KEYMSG:SHEETS] append failed — queued for retry | sender=%s | %s", sender, exc)


def _has_prior_human_chat(history: list) -> bool:
    """True if Michael already conducted a manual conversation with this contact.

    The signal is a manual OUTGOING message in the WhatsApp history — a message
    the owner typed and sent by hand (type='outgoing' and NOT sendByApi). Bot/API
    sends have sendByApi=True and are ignored, so this only trips on a genuine
    human conversation the owner already had with the number.
    """
    for m in history or []:
        if not isinstance(m, dict):
            continue
        if m.get("type") == "outgoing" and not m.get("sendByApi", False):
            return True
    return False


# Final handoff message for PROACTIVE (website-form) leads — distinct wording
# from the inbound key-message handoff. Sent once, after the lead replies, then
# the bot goes silent on that track (human takes over).
FORM_HANDOFF_MESSAGE = "מעולה! הפנייה מועברת לטיפול אנושי, ניצור איתכם קשר בהקדם."


async def _key_message_turn(sender: str, text: str, is_media: bool = False) -> None:
    """Minimal deterministic key-message flow over Green API. Never raises.

    Sends the opening key message on the first inbound, then a handoff message on
    the reply, then silences the bot (human takeover). Airtable sync is added in
    the next step, per the agreed sequence.

    Numbers Michael already has a manual conversation with are never engaged
    (see _has_prior_human_chat / KEYMSG_SKIP_KNOWN_CONTACTS): the bot responds
    only to brand-new contacts with no prior human chat.
    """
    # Permanent exclude list — the bot never engages these numbers (owner/helper's
    # own number, numbers that must always go straight to a human).
    if sender in config.BOT_EXCLUDE_PHONES:
        logger.info("[KEYMSG:EXCLUDED] number on BOT_EXCLUDE_PHONES — bot stays silent | sender=%s", sender)
        return

    is_test = config.TEST_MODE
    now = datetime.utcnow().isoformat()
    try:
        leads = _load_leads(is_test)
        existing = leads.get(sender)
        lead = existing or {"phone": sender, "firstContact": now, "messages": []}

        # Already classified as a pre-existing human conversation → stay silent.
        if lead.get("km_skip"):
            logger.info("[KEYMSG:SKIP_KNOWN] Known human contact — ignored | sender=%s", sender)
            return

        # First time we EVER see this number: if Michael already had a manual
        # conversation with it, never engage — leave it entirely to the human.
        if existing is None and config.KEYMSG_SKIP_KNOWN_CONTACTS and not is_test:
            try:
                history = await green.get_chat_history(sender, count=25)
            except Exception as hist_err:
                history = []
                logger.warning("[KEYMSG] chat-history check failed (engaging) | sender=%s | %s",
                               sender, hist_err)
            if _has_prior_human_chat(history):
                lead["km_skip"] = True
                lead["km_bot_enabled"] = False
                lead["lastMessage"] = now
                leads[sender] = lead
                _save_leads(leads, is_test)
                logger.info("[KEYMSG:SKIP_KNOWN] Prior human chat found — bot stays silent | sender=%s", sender)
                return

        # Reconstruct the pure flow state from the persisted lead.
        bot_enabled = lead.get("km_bot_enabled", True)
        state = {
            "currentStep": lead.get("km_step", key_message.START),
            "botEnabled": bot_enabled,
            "conversationMode": "WAITING_FOR_AGENT" if not bot_enabled else "BOT_COLLECTING",
            "collectedData": {"lead_reply": lead["lead_reply"]} if lead.get("lead_reply") else {},
            "handoffReason": lead.get("handoffReason"),
        }

        result = key_message.process(state, text, is_media=is_media)
        ns = result["state"]

        # Proactive (website-form) leads get their own final handoff wording on
        # the closing turn; after it the bot stays silent on this track.
        if result["intents"].get("terminal") and lead.get("source") == "website_form":
            result["replies"] = [FORM_HANDOFF_MESSAGE]

        # Record inbound + persist flow state.
        lead.setdefault("messages", []).append(
            {"from": "customer", "text": "[media]" if is_media else text, "time": now}
        )
        lead["km_step"] = ns["currentStep"]
        lead["km_bot_enabled"] = ns["botEnabled"]
        if ns["collectedData"].get("lead_reply"):
            lead["lead_reply"] = ns["collectedData"]["lead_reply"]
        if ns.get("handoffReason"):
            lead["handoffReason"] = ns["handoffReason"]
        lead["lastMessage"] = now
        leads[sender] = lead
        _save_leads(leads, is_test)

        # Send the reply (this flow produces exactly one message per turn).
        for reply in result["replies"]:
            try:
                await green.send_message(sender, reply)
                lead.setdefault("messages", []).append(
                    {"from": "bot", "text": reply, "time": datetime.utcnow().isoformat()}
                )
                logger.info("[KEYMSG:SEND] sender=%s | %s", sender, reply[:40])
            except Exception as send_err:
                _record_error("send_fail", sender, str(send_err))
                logger.error("[KEYMSG:SEND_FAIL] sender=%s | %s", sender, send_err)
                _queue_send_retry(sender, reply)
        _save_leads(leads, is_test)

        # Airtable sync: create on the first message, complete after the reply.
        km_action = result["intents"].get("airtable")
        if km_action:
            await _km_airtable_sync(sender, lead, km_action, is_test)
            # Mirror the lead into Google Sheets once, on the completion turn.
            if km_action == "complete":
                await _km_send_to_sheets(sender, lead, is_test)
            leads[sender] = lead
            _save_leads(leads, is_test)

        # On handoff → silence the bot so the human rep continues uninterrupted.
        if result["intents"]["terminal"] and _is_individual_chat(sender):
            _takeover_activate(sender)
            logger.info("[KEYMSG:HANDOFF] Bot silenced, human takes over | sender=%s", sender)
    except Exception as exc:
        _record_error("unhandled", sender, f"keymsg: {exc}")
        logger.error("[KEYMSG:UNHANDLED] sender=%s | %s", sender, exc)


async def _process_message(sender: str, text: str) -> None:
    # ── Owner personal phone → admin commands only ────────────────────────────
    if config.OWNER_PHONE and sender == config.OWNER_PHONE:
        await _handle_owner_command(sender, text)
        return

    # ── Human takeover — bot stays completely silent ───────────────────────────
    if sender in _human_takeover:
        logger.info("[TAKEOVER] Bot silent — human in control | sender=%s | text=%s",
                    sender, text[:60])
        return

    # Manual blocklist — silently ignore without any reply
    if _is_blocked(sender):
        logger.info("[BOT:BLOCKED_MANUAL] Silently ignoring blocked sender | sender=%s", sender)
        return

    # Rate limiting — checked before acquiring lock so flooded senders don't queue (Fix 6)
    if _is_rate_limited(sender):
        logger.warning("[BOT:RATE_LIMIT] Dropped message | sender=%s | text=%s", sender, text[:40])
        return

    # Truncate extreme-length input before acquiring lock
    if len(text) > _MAX_MSG_CHARS:
        logger.warning("[BOT:TRUNCATE] Input truncated %d→%d | sender=%s", len(text), _MAX_MSG_CHARS, sender)
        text = text[:_MAX_MSG_CHARS]

    async with _get_sender_lock(sender):
        try:
            if not _is_individual_chat(sender):
                logger.info("[BOT:SKIP] Non-individual chat | sender=%s", sender)
                return
            if config.TEST_MODE:
                if sender != config.TEST_PHONE:
                    logger.info("[BOT:BLOCKED] TEST_MODE blocked sender=%s", sender)
                    return
                if text.strip() == "#reset":
                    clear_conversation(sender)
                    _followup.pop(sender, None)
                    _summary_attached.discard(sender)
                    await green.send_message(sender, "שיחה אופסה ✓")
                    return

            logger.info("[BOT:RECV] sender=%s | chars=%d | text=%s", sender, len(text), text[:60])

            # ── Key-message engine ────────────────────────────────────────────
            # Minimal deterministic auto-responder (BOT_ENGINE=keymessage).
            # Runs AFTER all the safety guards above (human-takeover, blocklist,
            # rate-limit, group/test-mode) and bypasses the Claude conversation.
            if config.BOT_ENGINE == "keymessage":
                await _key_message_turn(sender, text)
                return

            # Customer replied — reset follow-up timer
            _followup_reset(sender)

            # Smart closing: if customer says goodbye/thanks mid-conversation, close gracefully
            conv_turns = len(_conv_history.get(sender, []))
            last_bot_msg = ""
            history = _conv_history.get(sender, [])
            for msg in reversed(history):
                if msg.get("role") == "assistant":
                    last_bot_msg = msg.get("content", "")
                    break
            # Fix 7: suppress closing intent if the bot's last message was a question
            # (covers "הכל נכון?", "מה מספרך?", "מתי נוח?", etc.)
            # Exception: holiday/explicit farewells bypass this suppression even after a question.
            # "תודה אני אברר חג שמח" / "שבוע טוב" / "שנה טובה" etc. are unambiguous closings.
            import re as _re
            _HOLIDAY_FAREWELL_RE = _re.compile(
                r'חג\s+שמח|שנה\s+טובה|שבוע\s+טוב|לילה\s+טוב|יום\s+טוב',
                _re.IGNORECASE,
            )
            bot_last_is_question = "?" in last_bot_msg
            _is_holiday_farewell = bool(_HOLIDAY_FAREWELL_RE.search(text))
            # Holiday farewells bypass the "?" suppression — they're always unambiguous
            _suppress_closing = bot_last_is_question and not _is_holiday_farewell
            if is_closing_intent(text, conv_turns) and not _suppress_closing:
                stripped_text = text.strip()
                if _is_already_handled_intent(stripped_text):
                    close_reason = "handled"
                elif _is_deferral_intent(stripped_text):
                    close_reason = "deferred"
                else:
                    close_reason = "farewell"
                logger.info("[BOT:CLOSE] Closing intent | reason=%s | sender=%s", close_reason, sender)
                closing_msg = await get_closing_message(sender, config.ANTHROPIC_API_KEY, reason=close_reason)
                try:
                    await green.send_message(sender, closing_msg)
                    logger.info("[BOT:SEND] Closing message sent | sender=%s", sender)
                    _followup[sender] = {
                        "last_bot_time": time.time(),
                        "followup_sent": True,
                        "followup_time": time.time(),
                        "closed": True,
                    }
                    _save_followup()
                    await _attach_summary(sender, "סגירה בידידות", config.TEST_MODE)
                    # Silence the bot after farewell — owner takes over from here.
                    _takeover_activate(sender)
                    logger.info("[TAKEOVER:AUTO] Bot silenced after closing message | sender=%s", sender)
                except Exception as send_err:
                    _record_error("send_fail", sender, str(send_err))
                    logger.error("[BOT:SEND_FAIL] Closing send failed | sender=%s | %s", sender, send_err)
                    _queue_send_retry(sender, closing_msg)
                return

            _claude_call_start = time.time()
            result = await get_reply(sender, text, config.ANTHROPIC_API_KEY)

            # ── Pre-send takeover checks (two layers) ────────────────────────
            # Layer A — fast: webhook/poll already activated takeover in _human_takeover
            if sender in _human_takeover:
                logger.info(
                    "[TAKEOVER:PRESEND_A] outgoingMessageReceived fired during Claude "
                    "— discarding bot reply | sender=%s", sender,
                )
                return

            # Layer B — authoritative: query getChatHistory for manual owner messages
            # sent during Claude's processing time (typically 5-15 s).
            # sendByApi=False means the owner sent directly from phone / WhatsApp Web,
            # not through Green API's API.  We look back 90 s to cover the full
            # window from the last _flush_pending check through now.
            try:
                _presend_history = await green.get_chat_history(sender, count=10)
                _presend_owner = next(
                    (
                        m for m in _presend_history
                        if m.get("type") == "outgoing"
                        and not m.get("sendByApi", True)
                        and int(m.get("timestamp", 0)) >= int(_claude_call_start) - 90
                    ),
                    None,
                )
                if _presend_owner:
                    logger.info(
                        "[TAKEOVER:PRESEND_B] Manual owner message detected in history "
                        "(ts=%s) — discarding bot reply | sender=%s",
                        _presend_owner.get("timestamp"), sender,
                    )
                    _takeover_activate(sender)
                    return
            except Exception as _presend_exc:
                logger.warning(
                    "[TAKEOVER:PRESEND_B_ERR] getChatHistory failed — sending anyway "
                    "| sender=%s | %s", sender, _presend_exc,
                )

            lead = _record_lead(sender, text, result, config.TEST_MODE)
            await _maybe_send_to_sheets(lead, result, config.TEST_MODE)
            await upsert_lead(lead)
            if result.get("handoff_to_human"):
                await _attach_summary(sender, "הועבר לנציג", config.TEST_MODE)
            # Direct Airtable sync — runs after _attach_summary so the completed
            # record can include the full conversation summary. Non-fatal on error.
            await _airtable_sync(sender, lead, result, config.TEST_MODE)
            reply_text = _enforce_single_question(result["reply_text"])
            reply_text_2 = result.get("reply_text_2")  # second pulse (opening message only)
            is_fallback = reply_text in ERROR_REPLIES

            # ── Per-turn outbound guard ──────────────────────────────────────
            # Counts every send in this turn; blocks + logs CRITICAL if > MAX_OUTBOUND_PER_TURN.
            _guard = _TurnGuard(sender)

            try:
                await _guard.send(green, reply_text)
                if is_fallback:
                    _record_error("parse", sender, "fallback reply sent after error")
                    logger.warning("[BOT:FALLBACK] Error fallback sent | sender=%s", sender)
                else:
                    logger.info("[BOT:SEND] Reply sent | sender=%s | chars=%d", sender, len(reply_text))
            except Exception as send_err:
                _record_error("send_fail", sender, str(send_err))
                logger.error("[BOT:SEND_FAIL] Reply delivery failed | sender=%s | %s", sender, send_err)
                if not is_fallback:
                    _queue_send_retry(sender, reply_text)

            # Shabbat notice — sent once per sender, right after the pitch,
            # only during Shabbat hours (Friday 16:00 – Saturday 20:00 IL).
            # Condition: reply_text is exactly the PITCH string (opening turn),
            # which is more reliable than checking reply_text_2 (can be non-null
            # on other turns too, e.g. after catalog).
            # On the opening Shabbat turn, we SKIP reply_text_2 (the product question)
            # entirely — the Shabbat notice already says "leave your details".
            # Subsequent messages during Shabbat are processed normally.
            _is_opening_shabbat = (
                not is_fallback
                and sender not in _shabbat_notified
                and reply_text == PITCH
                and _is_shabbat_il()
            )
            if _is_opening_shabbat:
                reply_text_2 = None  # suppress product question — Shabbat notice takes its place
                try:
                    await asyncio.sleep(1.5)
                    await _guard.send(green, _SHABBAT_MSG)
                    _shabbat_notified.add(sender)
                    logger.info("[BOT:SHABBAT] Shabbat notice sent (replaced product question) | sender=%s", sender)
                except Exception as shabbat_err:
                    logger.error("[BOT:SHABBAT_FAIL] Shabbat notice failed | sender=%s | %s", sender, shabbat_err)

            # Second pulse (opening message split) — separate try so a failure here
            # never blocks follow-up tracking or retries the first pulse redundantly.
            if reply_text_2 and not is_fallback:
                try:
                    await asyncio.sleep(2.5)  # generous pause to avoid Green API rate limit
                    await _guard.send(green, reply_text_2)
                    logger.info("[BOT:SEND2] Second pulse sent | sender=%s", sender)
                except Exception as send_err2:
                    _record_error("send_fail", sender, f"pulse2: {send_err2}")
                    logger.error("[BOT:SEND2_FAIL] Second pulse failed | sender=%s | %s", sender, send_err2)
                    _queue_send_retry(sender, reply_text_2)

            # Update follow-up state regardless of whether the second pulse succeeded
            if result.get("handoff_to_human") or result.get("close_followup"):
                # Conversation complete OR customer expressed frustration — stop tracking
                if result.get("close_followup") and not result.get("handoff_to_human"):
                    logger.info("[FOLLOWUP:FRUSTRATED] Closing follow-up after customer frustration | sender=%s", sender)
                if sender in _followup:
                    _followup[sender]["closed"] = True
                else:
                    _followup[sender] = {
                        "last_bot_time": time.time(),
                        "followup_sent": True,
                        "followup_time": time.time(),
                        "closed": True,
                    }
                _save_followup()

                # ── Auto-takeover after farewell/handoff ─────────────────────
                # Once the bot sends a farewell (handoff_to_human=True), the human
                # rep takes over. Activate takeover immediately so the bot stays
                # silent if the customer replies with "תודה" or any follow-up.
                # Owner re-activates the bot with "בוט <number>" if needed.
                if result.get("handoff_to_human") and _is_individual_chat(sender):
                    _takeover_activate(sender)
                    logger.info(
                        "[TAKEOVER:AUTO] Bot silenced after farewell | sender=%s", sender
                    )
            else:
                _followup_mark_bot_replied(sender)
        except Exception as exc:
            _record_error("unhandled", sender, str(exc))
            logger.error("[BOT:UNHANDLED] _process_message crash | sender=%s | %s", sender, exc)
            # Clear follow-up watch — the conversation state is unknown after a crash.
            # Without this, a follow-up would fire 15 min later from a broken history state.
            _followup.pop(sender, None)
            _save_followup()
            try:
                if _is_individual_chat(sender):
                    await green.send_message(sender, _BOT_ERROR_MSG)
                    logger.info("[BOT:FALLBACK] Sent fallback after crash | sender=%s", sender)
            except Exception:
                pass


# ── Polling loop (fallback when no webhook configured) ────────────────────────
async def _poll_loop() -> None:
    logger.info("Polling loop started (fallback mode)")
    _consecutive_errors = 0
    while True:
        try:
            notification = await green.receive_notification()
            _consecutive_errors = 0  # reset on success
            if not notification:
                await asyncio.sleep(2)
                continue

            receipt_id = notification.get("receiptId")
            body = notification.get("body", {})

            poll_type = body.get("typeWebhook", "")

            # Owner manual reply → activate human takeover (poll mode)
            if poll_type == "outgoingMessageReceived":
                # Try all known field locations for the recipient chat ID.
                # Log the full senderData so we can spot format mismatches.
                _sender_data = body.get("senderData", {})
                customer_chat = (
                    body.get("chatId")
                    or _sender_data.get("chatId")
                    or body.get("messageData", {}).get("chatId")
                    or ""
                )
                logger.info(
                    "[TAKEOVER:OUTGOING] outgoingMessageReceived | "
                    "chatId=%s | senderData=%s | body_keys=%s",
                    customer_chat, _sender_data, list(body.keys()),
                )
                if customer_chat and _is_individual_chat(customer_chat):
                    _takeover_activate(customer_chat)
                elif customer_chat:
                    logger.warning(
                        "[TAKEOVER:OUTGOING] chatId=%s not @c.us — skipped (group/broadcast?)",
                        customer_chat,
                    )

            if poll_type == "incomingMessageReceived":
                sender   = body.get("senderData", {}).get("chatId", "")
                msg_data = body.get("messageData", {})
                msg_id   = body.get("idMessage", "")
                text = (
                    msg_data.get("textMessageData", {}).get("textMessage")
                    or msg_data.get("extendedTextMessageData", {}).get("text")
                    or ""
                )
                msg_timestamp = body.get("timestamp", 0)
                if msg_timestamp and int(msg_timestamp) < int(_bot_start_time) and not _bypass_blocks(sender):
                    if sender:
                        _pre_boot_senders.add(sender)
                    logger.info(
                        "[BOT:SKIP_OLD] Poll pre-boot message — sender blocked | id=%s | sender=%s",
                        msg_id, sender,
                    )
                elif sender in _pre_boot_senders and not _bypass_blocks(sender):
                    logger.info("[BOT:SKIP_PREBOOT] Poll blocked sender | sender=%s", sender)
                elif sender in _pre_existing_contacts and not _bypass_blocks(sender):
                    logger.info("[BOT:SKIP_PREEXISTING] Poll pre-bot human contact | sender=%s", sender)
                elif sender and msg_id and _is_duplicate(msg_id):
                    logger.info("[BOT:DEDUP] Poll duplicate skipped | id=%s | sender=%s", msg_id, sender)
                elif sender and not text and _is_individual_chat(sender):
                    msg_type = msg_data.get("typeMessage", "")
                    if msg_type and msg_type not in ("textMessage", "extendedTextMessage", ""):
                        logger.info("[BOT:NON_TEXT] type=%s | sender=%s", msg_type, sender)
                        await _handle_non_text(sender, msg_type)
                elif sender and text:
                    _image_catalog_sent.discard(sender)  # text reply clears image escalation
                    _track_msg_id(msg_id)
                    if _is_emoji_only(text):
                        # Emoji-only = acknowledgment ("👌", "😊" etc.) — reset timer, no reply.
                        _followup_reset(sender)
                        logger.info("[BOT:EMOJI_ACK] Emoji-only msg, timer reset | sender=%s", sender)
                    elif sender in _human_takeover and not _bypass_blocks(sender):
                        # Human-takeover gate (poll path) — same guard as webhook path.
                        logger.info(
                            "[BOT:TAKEOVER_GATE] Poll incoming dropped — owner in control | sender=%s | text=%s",
                            sender, text[:50],
                        )
                    else:
                        logger.info("[BOT:RECV] Poll | sender=%s | text=%s", sender, text[:60])
                        _schedule_debounced(sender, text)

            if receipt_id:
                await green.delete_notification(receipt_id)

        except Exception as exc:
            _consecutive_errors += 1
            backoff = min(5 * (2 ** (_consecutive_errors - 1)), 120)
            _record_error("webhook", "", f"poll_loop error #{_consecutive_errors}: {exc}")
            logger.error("[BOT:POLL_ERR] count=%d %s — retry in %ds", _consecutive_errors, exc, backoff)
            await asyncio.sleep(backoff)


# ── Background task supervisor ────────────────────────────────────────────────
async def _supervised(name: str, coro_fn) -> None:
    """Run an infinite-loop background task, restarting it if it ever crashes."""
    while True:
        try:
            await coro_fn()
        except asyncio.CancelledError:
            logger.info("Background task %s cancelled", name)
            raise
        except Exception as exc:
            logger.critical("Background task %s crashed — restarting in 5s | %s", name, exc)
            await asyncio.sleep(5)


# ── FastAPI app ───────────────────────────────────────────────────────────────
_poll_task: Optional[asyncio.Task] = None
_followup_task: Optional[asyncio.Task] = None
_bot_start_time: float = 0.0


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _poll_task, _followup_task, _bot_start_time
    _bot_start_time = time.time()

    logger.info("=== BOT STARTING ===")
    logger.info("TEST_MODE=%s | TEST_PHONE=%s", config.TEST_MODE, config.TEST_PHONE or "(not set)")
    logger.info("GREEN_API_INSTANCE=%s | URL=%s", config.GREEN_API_INSTANCE_ID, config.GREEN_API_URL)
    logger.info("ANTHROPIC_API_KEY set=%s", bool(config.ANTHROPIC_API_KEY))
    logger.info("GOOGLE_SHEETS configured=%s", bool(config.GOOGLE_SHEETS_WEBHOOK_URL))
    logger.info("AIRTABLE configured=%s", airtable_store.enabled())
    logger.info("WEBHOOK_SECRET set=%s", bool(config.WEBHOOK_SECRET))
    logger.info("DATA_DIR=%s", str(_DATA_DIR))

    for _warn in config._PROD_WARNINGS:
        logger.critical("[BOOT:PROD_WARNING] %s", _warn)

    if config.TEST_MODE and not config.TEST_PHONE:
        logger.warning("TEST_MODE is ON but TEST_PHONE is not set — ALL incoming messages will be blocked!")

    _load_dedup_cache()
    _load_followup()

    # Load system prompt and FAQ from Supabase (overrides file-based fallback)
    await _refresh_system_prompt()
    await _refresh_faq()

    # Load conversation history from Supabase (fills in what's not already in memory)
    supabase_convs = await load_all_conversations()
    for sender, msgs in supabase_convs.items():
        if sender not in _conv_history:
            _conv_history[sender] = msgs
    if supabase_convs:
        logger.info("[BOOT] Supabase conversations loaded: %d senders", len(supabase_convs))

    # ── Pre-existing contacts (first-boot population) ─────────────────────────
    # If the file doesn't exist yet, this is the first time the bot runs on this
    # number.  Fetch all existing WhatsApp chats via Green API and save them as
    # "pre-existing contacts" — conversations the bot never managed.
    # Contacts already in _conv_history (existing bot conversations) are excluded
    # so returning bot customers are never blocked.
    global _pre_existing_contacts
    if not _PRE_EXISTING_FILE.exists():
        logger.info("[BOOT] Pre-existing contacts file not found — fetching from Green API…")
        try:
            all_chats = await green.get_chats()
            bot_known = set(_conv_history.keys())
            new_pre_existing = {c for c in all_chats if c not in bot_known}
            _pre_existing_contacts = new_pre_existing
            _PRE_EXISTING_FILE.write_text(
                json.dumps(sorted(_pre_existing_contacts), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(
                "[BOOT] Pre-existing contacts saved: %d (of %d total chats, %d excluded as bot history)",
                len(_pre_existing_contacts), len(all_chats), len(bot_known),
            )
        except Exception as exc:
            logger.warning("[BOOT] Could not fetch pre-existing contacts: %s — no contacts blocked", exc)

    # ── Ensure Green API delivers the notifications the bot needs ──────────────
    # ALWAYS enable incomingWebhook (customer messages) + outgoingWebhook (owner
    # manual sends → takeover). Without incomingWebhook=yes the bot never receives
    # replies — the #1 symptom on a freshly-created instance. Runs regardless of
    # OWNER_PHONE so a new instance self-configures.
    ok = await green.enable_outgoing_webhook()
    logger.info("[BOOT] Green API webhooks ensured (incoming+outgoing)=%s", ok)
    if config.OWNER_PHONE:
        logger.info("[BOOT] Human-takeover ready | OWNER_PHONE=%s", config.OWNER_PHONE)
    else:
        logger.info("[BOOT] OWNER_PHONE not set — admin commands disabled")

    _poll_task    = asyncio.create_task(_supervised("poll_loop",    _poll_loop))
    # Follow-up reminders disabled — bot does not send "still here?" messages.
    # _followup_task = asyncio.create_task(_supervised("followup_loop", _followup_loop))
    # Paces out rate-limited proactive form-lead sends (ban protection).
    _proactive_task = asyncio.create_task(_supervised("proactive_drain", _proactive_drain_loop))
    yield
    _poll_task.cancel()
    _proactive_task.cancel()
    # if _followup_task: _followup_task.cancel()
    logger.info("=== BOT SHUTTING DOWN ===")


app = FastAPI(lifespan=_lifespan)


@app.get("/", response_class=JSONResponse)
async def health():
    uptime_s = int(time.time() - _bot_start_time) if _bot_start_time else 0
    return {
        "status": "ok",
        "bot_engine": config.BOT_ENGINE,
        "airtable_enabled": airtable_store.enabled(),
        "uptime_seconds": uptime_s,
        "active_conversations": len(_conv_history),
        "active_followups": sum(1 for s in _followup.values() if not s.get("closed")),
        "poll_task_alive": _poll_task is not None and not _poll_task.done(),
        "followup_task_alive": _followup_task is not None and not _followup_task.done(),
        "test_mode": config.TEST_MODE,
        "admin_secret_set": bool(config.ADMIN_SECRET),
        "admin_secret_len": len(config.ADMIN_SECRET),
        "owner_phone_set": bool(config.OWNER_PHONE),
        "human_takeover_active": sorted(_human_takeover),
    }


@app.get("/takeover-status", response_class=JSONResponse)
async def takeover_status(admin: str = Query(default="")):
    """Show human-takeover state and Green API outgoing webhook setting."""
    if config.ADMIN_SECRET and admin != config.ADMIN_SECRET:
        return JSONResponse({"ok": False}, status_code=403)
    settings = await green.get_settings()
    return {
        "human_takeover_active": sorted(_human_takeover),
        "owner_phone_configured": config.OWNER_PHONE or "(not set)",
        "green_api_outgoing_webhook": settings.get("outgoingWebhook", "(unknown)"),
        "green_api_outgoing_api_webhook": settings.get("outgoingAPIMessageWebhook", "(unknown)"),
    }


@app.post("/webhook")
async def webhook(request: Request, token: str = Query(default="")):
    # Fix 5: reject requests that don't carry the expected secret token (if configured).
    # Register the webhook URL in Green-API as: https://your-app.onrender.com/webhook?token=SECRET
    if config.WEBHOOK_SECRET and token != config.WEBHOOK_SECRET:
        logger.warning("[BOT:AUTH_FAIL] Webhook rejected — bad/missing token from %s",
                       getattr(request.client, "host", "unknown"))
        return JSONResponse({"ok": False}, status_code=403)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=400)

    webhook_type = body.get("typeWebhook", "")
    logger.info("Webhook received: typeWebhook=%s", webhook_type)

    # ── Owner manual reply → activate human takeover ─────────────────────────
    # Green API fires outgoingMessageReceived when the owner sends a message
    # MANUALLY from the business WhatsApp (WhatsApp Web / connected device),
    # as opposed to outgoingAPIMessageReceived which is fired for bot API sends.
    if webhook_type == "outgoingMessageReceived":
        customer_chat = (
            body.get("chatId")
            or body.get("senderData", {}).get("chatId")
            or body.get("messageData", {}).get("chatId")
            or ""
        )
        logger.info(
            "[TAKEOVER:OUTGOING] outgoingMessageReceived | chatId=%s | body_keys=%s",
            customer_chat, list(body.keys()),
        )
        if customer_chat and _is_individual_chat(customer_chat):
            _takeover_activate(customer_chat)
            logger.info("[TAKEOVER:AUTO] Owner manual msg to %s — bot silenced", customer_chat)
        return JSONResponse({"ok": True})

    if webhook_type != "incomingMessageReceived":
        return JSONResponse({"ok": True})

    sender   = body.get("senderData", {}).get("chatId", "")
    msg_data = body.get("messageData", {})
    msg_id   = body.get("idMessage", "")
    text = (
        msg_data.get("textMessageData", {}).get("textMessage")
        or msg_data.get("extendedTextMessageData", {}).get("text")
        or ""
    )

    # ── Pre-boot sender block ─────────────────────────────────────────────────
    # Layer 1: timestamp filter — message predates bot startup → mark sender
    msg_timestamp = body.get("timestamp", 0)
    if msg_timestamp and int(msg_timestamp) < int(_bot_start_time) and not _bypass_blocks(sender):
        if sender:
            _pre_boot_senders.add(sender)
        logger.info(
            "[BOT:SKIP_OLD] Pre-boot message — sender blocked | id=%s | sender=%s | "
            "msg_ts=%d | boot_ts=%d",
            msg_id, sender, int(msg_timestamp), int(_bot_start_time),
        )
        return JSONResponse({"ok": True})

    # Layer 2: sender already known to have pre-boot history → block all their messages
    if sender in _pre_boot_senders and not _bypass_blocks(sender):
        logger.info("[BOT:SKIP_PREBOOT] Blocked sender has pre-boot history | sender=%s", sender)
        return JSONResponse({"ok": True})

    # Pre-existing contacts — human conversations before bot was connected.
    # Never respond to these; the bot was not part of their conversation history.
    # EXCEPTION: a proactive lead the bot itself opened (awaiting their reply).
    if sender in _pre_existing_contacts and not _bypass_blocks(sender):
        logger.info("[BOT:SKIP_PREEXISTING] Pre-bot human contact — staying silent | sender=%s", sender)
        return JSONResponse({"ok": True})

    # Deduplication — webhook and poll loop can both deliver the same message
    if sender and msg_id:
        if _is_duplicate(msg_id):
            logger.info("[BOT:DEDUP] Webhook duplicate skipped | id=%s | sender=%s", msg_id, sender)
            return JSONResponse({"ok": True})
        _track_msg_id(msg_id)

    # Manual blocklist check — before any processing
    if sender and _is_blocked(sender):
        logger.info("[BOT:BLOCKED_MANUAL] Webhook: silently ignoring blocked sender | sender=%s", sender)
        return JSONResponse({"ok": True})

    # Non-text messages (images, voice notes, stickers, etc.)
    if sender and not text and _is_individual_chat(sender):
        msg_type = msg_data.get("typeMessage", "")
        if msg_type and msg_type not in ("textMessage", "extendedTextMessage", ""):
            logger.info("[BOT:NON_TEXT] type=%s | sender=%s", msg_type, sender)
            await _handle_non_text(sender, msg_type)
        return JSONResponse({"ok": True})

    if sender and text:
        _image_catalog_sent.discard(sender)  # text reply clears image escalation state
        if _is_emoji_only(text):
            _followup_reset(sender)
            logger.info("[BOT:EMOJI_ACK] Emoji-only msg, timer reset | sender=%s", sender)
            return JSONResponse({"ok": True})

        # ── Human-takeover gate ───────────────────────────────────────────────
        # If the owner already sent a manual message to this customer (takeover
        # is active), drop the incoming message immediately — do NOT even buffer
        # it.  This is the primary guard; _flush_pending has a secondary check.
        if sender in _human_takeover and not _bypass_blocks(sender):
            logger.info(
                "[BOT:TAKEOVER_GATE] Webhook incoming dropped — owner in control | sender=%s | text=%s",
                sender, text[:50],
            )
            return JSONResponse({"ok": True})

        logger.info("[BOT:RECV] Webhook | sender=%s | chars=%d | text=%s", sender, len(text), text[:60])
        # Fire-and-forget: buffer the message and let the debounce timer decide
        # when to process.  Multiple messages sent in quick succession are merged
        # into one pipeline call after DEBOUNCE_WINDOW seconds of silence.
        _schedule_debounced(sender, text)

    return JSONResponse({"ok": True})


@app.get("/debug-test", response_class=JSONResponse)
async def debug_test():
    """Full synchronous test — processes message and returns result."""
    try:
        sender = "972500000000@c.us"
        text = "שלום"
        result = await get_reply(sender, text, config.ANTHROPIC_API_KEY)
        _record_lead(sender, text, result, False)
        leads = _load_leads(False)
        return {
            "ok": True,
            "reply": result["reply_text"],
            "green_api_url": config.GREEN_API_URL,
            "leads_path": str(_LEADS_FILE),
            "leads_count": len(leads),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.post("/test-chat")
async def test_chat(request: Request):
    """Browser test UI endpoint — processes a message without sending to WhatsApp.
    Set mock=true to skip Anthropic API entirely (no credits used)."""
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON"}, status_code=400)

    sender  = (data.get("sender") or "test_ui_default@c.us").strip()
    message = (data.get("message") or "").strip()
    reset   = bool(data.get("reset", False))
    mock    = bool(data.get("mock", True))

    if reset:
        clear_conversation(sender)
        return JSONResponse({"ok": True, "reset": True})

    if not message:
        return JSONResponse({"ok": False, "error": "empty message"}, status_code=400)

    api_key = config.ANTHROPIC_API_KEY if not mock else "mock"
    result  = await get_reply(sender, message, api_key, mock_claude=mock)
    lead = _record_lead(sender, message, result, True)

    # Airtable dry-run preview — ALWAYS computed locally, no network call, no
    # writes. Shows exactly what would be sent to Airtable this turn, so the full
    # pipeline can be validated with no Airtable account and no extra table.
    airtable_preview = _airtable_preview(sender, lead, result, is_test=True)

    # Optional real write — ONLY if a separate test table is configured. Never
    # touches the customer's production table.
    if airtable_store.enabled():
        test_tid = airtable_store.test_table_id()
        if test_tid:
            await _airtable_sync(sender, lead, result, is_test=True, table_id=test_tid)
            airtable_preview["written_to_test_table"] = test_tid

    return JSONResponse({"ok": True, "airtable": airtable_preview, **result})


@app.post("/test-key-send")
async def test_key_send(request: Request):
    """Run ONE turn of the REAL key-message flow (BOT_ENGINE=keymessage) WITHOUT a
    connected WhatsApp number and WITHOUT sending anything over Green API.

    It executes the real deterministic flow (key_message.process) and the real
    Airtable sync, so you can verify the full pipeline from the browser:
      turn 1 → the key message  + a row is CREATED in Airtable (status collecting)
      turn 2 → the handoff msg   + the row is COMPLETED (topic filled, status waiting)

    State is kept in an ISOLATED test lead store (never the production leads.json).
    Airtable rows ARE written to the real table so you can see them — they are
    plainly test rows you can delete. Send {"write_airtable": false} to skip writes.
    """
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON"}, status_code=400)

    sender         = (data.get("sender") or "test_key_1").strip()
    if not sender.endswith("@c.us"):
        sender = re.sub(r"[^a-zA-Z0-9_]", "_", sender) + "@c.us"
    message        = (data.get("message") or "").strip()
    reset          = bool(data.get("reset", False))
    write_airtable = bool(data.get("write_airtable", True))

    is_test = True  # always use the isolated test lead store
    now = datetime.utcnow().isoformat()

    leads = _load_leads(is_test)
    if reset:
        leads.pop(sender, None)
        _save_leads(leads, is_test)
        return JSONResponse({"ok": True, "reset": True, "sender": sender})

    if not message:
        return JSONResponse({"ok": False, "error": "empty message"}, status_code=400)

    lead = leads.get(sender) or {"phone": sender, "firstContact": now, "messages": []}

    # Reconstruct the pure flow state from the persisted test lead (same as live).
    bot_enabled = lead.get("km_bot_enabled", True)
    state = {
        "currentStep": lead.get("km_step", key_message.START),
        "botEnabled": bot_enabled,
        "conversationMode": "WAITING_FOR_AGENT" if not bot_enabled else "BOT_COLLECTING",
        "collectedData": {"lead_reply": lead["lead_reply"]} if lead.get("lead_reply") else {},
        "handoffReason": lead.get("handoffReason"),
    }

    result = key_message.process(state, message)
    ns = result["state"]

    lead["km_step"] = ns["currentStep"]
    lead["km_bot_enabled"] = ns["botEnabled"]
    if ns["collectedData"].get("lead_reply"):
        lead["lead_reply"] = ns["collectedData"]["lead_reply"]
    if ns.get("handoffReason"):
        lead["handoffReason"] = ns["handoffReason"]
    lead["lastMessage"] = now
    leads[sender] = lead
    _save_leads(leads, is_test)

    # Dry-run preview of exactly what this turn maps to Airtable columns.
    reply_text = lead.get("lead_reply") or ""
    door_type = flow_machine.inquiry_type_label(reply_text)
    if door_type and reply_text and door_type not in reply_text:
        topic = f"{door_type} | {reply_text}"
    else:
        topic = reply_text or door_type
    preview_values = {
        "phone":      _format_il_phone(lead.get("phone") or sender),
        "service":    door_type,
        "topic":      topic,
        "created_at": _il_date_display(lead.get("firstContact")),
    }

    km_action = result["intents"].get("airtable")
    airtable_info: dict = {
        "action": km_action,
        "enabled": airtable_store.enabled(),
        "preview": airtable_store.preview_fields(preview_values),
        "written": False,
    }
    if km_action and write_airtable and airtable_store.enabled():
        await _km_airtable_sync(sender, lead, km_action, is_test)
        leads[sender] = lead
        _save_leads(leads, is_test)
        airtable_info["written"] = True
        airtable_info["record_id"] = lead.get("airtable_record_id")
        airtable_info["completed"] = bool(lead.get("airtable_completed"))

    return JSONResponse({
        "ok": True,
        "sender": sender,
        "step": ns["currentStep"],
        "bot_enabled": ns["botEnabled"],
        "replies": result["replies"],
        "terminal": bool(result["intents"]["terminal"]),
        "airtable": airtable_info,
    })


@app.get("/test-key", response_class=HTMLResponse)
async def test_key_ui():
    """Mobile-friendly browser tester for the key-message flow — no WhatsApp needed."""
    return HTMLResponse(_TEST_KEY_HTML)


_TEST_KEY_HTML = """<!DOCTYPE html>
<html dir="rtl" lang="he">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>בדיקת בוט המפתח — דלתות מיכאל</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#e5ddd5;height:100vh;display:flex;flex-direction:column}
#header{background:#075e54;color:#fff;padding:12px 16px;flex-shrink:0}
#header h1{font-size:16px;font-weight:600}
#header p{font-size:12px;opacity:.85;margin-top:3px}
#bar{background:#0a6b5f;color:#d0ede9;padding:6px 16px;font-size:12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#bar input{padding:4px 8px;border-radius:4px;border:none;font-size:13px;width:120px;direction:ltr}
#bar button{background:#128c7e;color:#fff;border:none;padding:5px 10px;border-radius:4px;font-size:12px}
#chat{flex:1;overflow-y:auto;padding:14px 16px;display:flex;flex-direction:column;gap:8px}
.row{display:flex;max-width:80%}
.row.me{align-self:flex-start}
.row.bot{align-self:flex-end}
.bubble{padding:9px 13px;border-radius:9px;font-size:15px;line-height:1.55;white-space:pre-wrap;word-break:break-word;box-shadow:0 1px 2px rgba(0,0,0,.15)}
.me .bubble{background:#dcf8c6;border-bottom-left-radius:2px}
.bot .bubble{background:#fff;border-bottom-right-radius:2px}
.sys{align-self:center;background:rgba(255,255,255,.75);color:#444;font-size:12px;padding:5px 12px;border-radius:12px;text-align:center;white-space:pre-wrap;direction:rtl}
.sys.ok{background:#c8e6c9;color:#1b5e20}
.sys.err{background:#ffcdd2;color:#b71c1c}
#input-area{background:#f0f0f0;padding:9px 12px;display:flex;gap:8px;align-items:flex-end;flex-shrink:0}
#msg{flex:1;padding:11px 14px;border-radius:20px;border:none;font-size:15px;font-family:inherit;resize:none;max-height:120px;outline:none;direction:rtl}
#send{background:#075e54;color:#fff;border:none;border-radius:50%;width:46px;height:46px;font-size:21px;flex-shrink:0}
#send:disabled{background:#aaa}
</style>
</head>
<body>
<div id="header">
  <h1>🚪 בדיקת "בוט המפתח" — דלתות מיכאל</h1>
  <p>סימולציה מלאה בלי וואטסאפ. כל שיחה כותבת שורה אמיתית ל-Airtable (אפשר למחוק).</p>
</div>
<div id="bar">
  <span>מספר לקוח לבדיקה:</span>
  <input id="sender" value="test_1" placeholder="שם/מספר">
  <button id="reset">🔄 שיחה חדשה</button>
  <label style="display:flex;gap:4px;align-items:center"><input type="checkbox" id="writeAt" checked> כתוב ל-Airtable</label>
</div>
<div id="chat"></div>
<div id="input-area">
  <textarea id="msg" rows="1" placeholder="כתוב הודעה כמו לקוח..."></textarea>
  <button id="send">➤</button>
</div>
<script>
const chat=document.getElementById('chat'),msg=document.getElementById('msg'),
      send=document.getElementById('send'),senderEl=document.getElementById('sender'),
      resetBtn=document.getElementById('reset'),writeAt=document.getElementById('writeAt');
function down(){chat.scrollTop=chat.scrollHeight;}
function bubble(text,side){const r=document.createElement('div');r.className='row '+side;
  const b=document.createElement('div');b.className='bubble';b.textContent=text;r.appendChild(b);chat.appendChild(r);down();}
function sys(text,cls){const d=document.createElement('div');d.className='sys '+(cls||'');d.textContent=text;chat.appendChild(d);down();}
async function post(body){const r=await fetch('/test-key-send',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json();}
async function doSend(){
  const text=msg.value.trim(); if(!text) return;
  send.disabled=true; bubble(text,'me'); msg.value='';
  try{
    const res=await post({sender:senderEl.value.trim()||'test_1',message:text,write_airtable:writeAt.checked});
    if(!res.ok){sys('שגיאה: '+(res.error||'לא ידוע'),'err');}
    else{
      (res.replies||[]).forEach(t=>bubble(t,'bot'));
      const a=res.airtable||{};
      if(a.written){
        const act=a.completed?'עודכנה והושלמה':'נוצרה';
        sys('✅ שורה '+act+' ב-Airtable\\nטלפון: '+(a.preview&&a.preview['טלפון']||'')+(a.record_id?('\\nמזהה: '+a.record_id):''),'ok');
      }else if(a.action&&!a.enabled){sys('⚠️ Airtable לא מחובר (בדוק AIRTABLE_TOKEN)','err');}
      if(res.terminal) sys('🤝 הבוט השתתק — מכאן נציג אנושי ממשיך. (שלח "שיחה חדשה" לבדיקה נוספת)');
    }
  }catch(e){sys('שגיאת רשת: '+e,'err');}
  send.disabled=false; msg.focus();
}
async function doReset(){
  try{await post({sender:senderEl.value.trim()||'test_1',reset:true});}catch(e){}
  chat.innerHTML=''; sys('שיחה חדשה. כתוב הודעה ראשונה כדי לקבל את הודעת המפתח.');
}
send.addEventListener('click',doSend);
msg.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();doSend();}});
resetBtn.addEventListener('click',doReset);
sys('ברוכה הבאה לבדיקה 👋 כתבי הודעה ראשונה (כאילו את לקוח) כדי לקבל את הודעת המפתח.');
</script>
</body>
</html>"""


@app.get("/test-ui", response_class=HTMLResponse)
async def test_ui():
    """Browser-based chat tester — open http://localhost:3000/test-ui"""
    return HTMLResponse(_TEST_UI_HTML)


_TEST_UI_HTML = """<!DOCTYPE html>
<html dir="rtl" lang="he">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>בוט דלתות מיכאל — בדיקות</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#e5ddd5;height:100vh;display:flex;flex-direction:column}
#header{background:#075e54;color:#fff;padding:12px 16px;display:flex;align-items:center;gap:12px;flex-shrink:0}
#header h1{font-size:17px;font-weight:600;flex:1}
#sender-wrap{display:flex;align-items:center;gap:6px;font-size:13px}
#sender-input{padding:4px 8px;border-radius:4px;border:none;font-size:13px;width:180px;direction:ltr}
#btn-reset{background:#128c7e;color:#fff;border:none;padding:5px 10px;border-radius:4px;cursor:pointer;font-size:13px}
#btn-reset:hover{background:#0d6f63}
#mock-toggle{display:flex;align-items:center;gap:5px;font-size:12px;color:#d0ede9}
#mock-toggle input{cursor:pointer}
#chat{flex:1;overflow-y:auto;padding:12px 16px;display:flex;flex-direction:column;gap:6px}
.msg-row{display:flex;max-width:75%}
.msg-row.user{align-self:flex-start;flex-direction:row-reverse}
.msg-row.bot{align-self:flex-end}
.bubble{padding:8px 12px;border-radius:8px;font-size:14px;line-height:1.5;white-space:pre-wrap;word-break:break-word;box-shadow:0 1px 2px rgba(0,0,0,.15)}
.user .bubble{background:#dcf8c6;border-bottom-left-radius:2px}
.bot .bubble{background:#fff;border-bottom-right-radius:2px}
.bubble.mock{background:#fff3cd;border-right:3px solid #ffc107}
.bubble.scripted{background:#e8f5e9;border-right:3px solid #4caf50}
.bubble.handoff{background:#e3f2fd;border-right:3px solid #2196f3}
.msg-time{font-size:10px;color:#999;margin-top:3px;text-align:left}
.msg-label{font-size:10px;padding:1px 5px;border-radius:10px;margin-bottom:2px;display:inline-block;align-self:flex-end}
.label-scripted{background:#c8e6c9;color:#1b5e20}
.label-mock{background:#fff3cd;color:#856404}
.label-claude{background:#e1f5fe;color:#01579b}
.label-handoff{background:#e3f2fd;color:#0d47a1;font-weight:600}
#meta{background:#f0f0f0;border-top:1px solid #ccc;padding:8px 16px;font-size:12px;color:#555;direction:ltr;min-height:28px;font-family:monospace;white-space:pre-wrap}
#input-area{background:#f0f0f0;padding:8px 12px;display:flex;gap:8px;align-items:flex-end;flex-shrink:0}
#msg-input{flex:1;padding:10px 14px;border-radius:20px;border:none;font-size:14px;font-family:inherit;resize:none;max-height:120px;outline:none;direction:rtl}
#btn-send{background:#075e54;color:#fff;border:none;border-radius:50%;width:44px;height:44px;cursor:pointer;font-size:20px;display:flex;align-items:center;justify-content:center;flex-shrink:0}
#btn-send:hover{background:#128c7e}
#btn-send:disabled{background:#aaa;cursor:not-allowed}
.typing{color:#888;font-style:italic;font-size:13px;align-self:flex-end;padding:4px 12px}
.system-msg{text-align:center;font-size:12px;color:#888;background:rgba(255,255,255,.6);padding:4px 12px;border-radius:10px;align-self:center}
</style>
</head>
<body>
<div id="header">
  <h1>🚪 בוט דלתות מיכאל — ממשק בדיקות</h1>
  <label id="mock-toggle"><input type="checkbox" id="mock-cb" checked> מוק (ללא קרדיטים)</label>
  <div id="sender-wrap">
    <span>לקוח:</span>
    <input id="sender-input" value="test_1" placeholder="שם לקוח">
  </div>
  <button id="btn-reset">איפוס שיחה</button>
</div>
<div id="chat"></div>
<div id="meta">מוכן לבדיקה</div>
<div id="input-area">
  <textarea id="msg-input" rows="1" placeholder="כתוב הודעה..."></textarea>
  <button id="btn-send">➤</button>
</div>

<script>
const chat    = document.getElementById('chat');
const input   = document.getElementById('msg-input');
const sendBtn = document.getElementById('btn-send');
const meta    = document.getElementById('meta');
const mockCb  = document.getElementById('mock-cb');

function getSender(){
  const v = document.getElementById('sender-input').value.trim() || 'test_1';
  return v.replace(/[^a-zA-Z0-9_]/g,'_') + '@c.us';
}

function now(){
  return new Date().toLocaleTimeString('he-IL',{hour:'2-digit',minute:'2-digit'});
}

function addSystemMsg(txt){
  const d=document.createElement('div');
  d.className='system-msg';d.textContent=txt;
  chat.appendChild(d);scrollDown();
}

function addMsg(text, side, type=''){
  const row=document.createElement('div');
  row.className='msg-row '+side;
  let labelHtml='';
  if(type==='scripted') labelHtml='<div class="msg-label label-scripted">📋 תסריט</div>';
  else if(type==='mock')   labelHtml='<div class="msg-label label-mock">🤖 מוק</div>';
  else if(type==='claude') labelHtml='<div class="msg-label label-claude">✨ קלוד</div>';
  else if(type==='handoff')labelHtml='<div class="msg-label label-handoff">✅ הועבר לנציג</div>';
  const bubbleClass='bubble'+(type?' '+type:'');
  row.innerHTML=`
    <div>
      ${labelHtml}
      <div class="${bubbleClass}">${escHtml(text)}</div>
      <div class="msg-time">${now()}</div>
    </div>`;
  chat.appendChild(row);scrollDown();
}

function escHtml(s){
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function scrollDown(){chat.scrollTop=chat.scrollHeight;}

function setMeta(obj){
  const parts=[];
  if(obj.summary) parts.push('📝 '+obj.summary);
  if(obj.service_type) parts.push('🚪 '+obj.service_type);
  if(obj.city) parts.push('📍 '+obj.city);
  if(obj.full_name) parts.push('👤 '+obj.full_name);
  if(obj.phone) parts.push('📞 '+obj.phone);
  if(obj.preferred_contact_hours) parts.push('⏰ '+obj.preferred_contact_hours);
  if(obj.handoff_to_human) parts.push('✅ HANDOFF');
  let line = parts.length ? parts.join(' | ') : 'אין מטאדאטה';
  if(obj.airtable){
    const a = obj.airtable;
    const cols = a.fields ? Object.keys(a.fields).map(k=>k+'='+a.fields[k]).join(' · ') : '';
    line += '\\n🗂️ Airtable ['+a.action+']'+(cols?'  →  '+cols:'')
          + (a.written_to_test_table ? '  (נכתב לטבלת בדיקה)' : '  (תצוגה בלבד — לא נכתב)');
  }
  meta.textContent = line;
}

async function send(){
  const text=input.value.trim();
  if(!text) return;
  input.value='';input.style.height='';
  sendBtn.disabled=true;

  addMsg(text,'user');

  const typing=document.createElement('div');
  typing.className='typing';typing.textContent='מקליד תשובה...';
  chat.appendChild(typing);scrollDown();

  try{
    const resp=await fetch('/test-chat',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({sender:getSender(),message:text,mock:mockCb.checked})
    });
    const data=await resp.json();
    typing.remove();

    if(!data.ok){meta.textContent='שגיאה: '+(data.error||'?');return;}

    const isMock=data.reply_text&&data.reply_text.startsWith('🤖 [מוק');
    const isHandoff=data.handoff_to_human;
    const type = isHandoff?'handoff': isMock?'mock':'scripted_or_claude';

    // Determine if this is a scripted scenario response (doesn't start with 🤖)
    const finalType = isMock ? 'mock' : (isHandoff ? 'handoff' : (mockCb.checked ? 'scripted' : 'claude'));

    addMsg(data.reply_text, 'bot', finalType);
    if(data.reply_text_2){
      setTimeout(()=>{
        addMsg(data.reply_text_2,'bot', isMock?'mock':'scripted');
      },400);
    }
    setMeta(data);
    if(isHandoff) addSystemMsg('✅ הפרטים הועברו לנציג');
  }catch(e){
    typing.remove();
    meta.textContent='שגיאת רשת: '+e.message;
  }finally{
    sendBtn.disabled=false;
    input.focus();
  }
}

document.getElementById('btn-reset').onclick=async()=>{
  await fetch('/test-chat',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({sender:getSender(),reset:true})});
  chat.innerHTML='';
  meta.textContent='שיחה אופסה';
  addSystemMsg('שיחה חדשה התחילה');
};

sendBtn.onclick=send;
input.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}
});
input.addEventListener('input',()=>{
  input.style.height='auto';
  input.style.height=Math.min(input.scrollHeight,120)+'px';
});

addSystemMsg('ממשק בדיקות — הודעות לא נשלחות לוואטסאפ');
</script>
</body>
</html>"""


def _check_admin(admin: str) -> Optional[JSONResponse]:
    """Return 403 response if ADMIN_SECRET is set and token doesn't match, else None."""
    if config.ADMIN_SECRET and admin != config.ADMIN_SECRET:
        return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
    return None


@app.get("/green-status", response_class=JSONResponse)
async def green_status(admin: str = Query(default="")):
    """Diagnostic: confirm the bot's Green API token works and report the instance
    authorization state (does NOT expose the token)."""
    if (denied := _check_admin(admin)):
        return denied
    dbg = await green.get_state_debug()
    state = dbg.get("state") or ""
    # Classify the failure so we stop guessing: 401 ⇒ bad token, connect/timeout ⇒
    # network/DNS (wrong host or Render can't reach Green API), else ⇒ see body.
    hs = dbg.get("http_status")
    if state:
        diagnosis = "ok"
    elif hs == 401:
        diagnosis = "BAD_TOKEN (401) — GREEN_API_TOKEN is wrong for this instance"
    elif hs == 403:
        diagnosis = "FORBIDDEN (403) — instance/account not active or blocked"
    elif hs is None:
        diagnosis = "NETWORK — cannot reach Green API host (wrong api_url or outage)"
    else:
        diagnosis = f"UNEXPECTED (HTTP {hs}) — see body"
    # Report the notification settings — incomingWebhook MUST be "yes" for the bot
    # to receive customer replies.
    settings = await green.get_settings() if state else {}
    incoming = settings.get("incomingWebhook", "(unknown)")
    return {
        "ok": bool(state),
        "token_valid": bool(state),
        "state": state or "(not available)",
        "diagnosis": diagnosis,
        "incoming_webhook": incoming,
        "incoming_ok": incoming == "yes",
        "outgoing_webhook": settings.get("outgoingWebhook", "(unknown)"),
        "webhook_url_set": bool(settings.get("webhookUrl")),
        "http_status": hs,
        "green_error": dbg.get("error"),
        "green_body": dbg.get("body"),
        "connected": state == "authorized",
        "needs_qr": state in ("notAuthorized", "starting"),
        "instance_id": config.GREEN_API_INSTANCE_ID,
        "token_length": len(config.GREEN_API_TOKEN),
        "api_url": config.GREEN_API_URL,
        "request_url": dbg.get("url"),
    }


@app.get("/green-qr", response_class=HTMLResponse)
async def green_qr(admin: str = Query(default="")):
    """Serve the WhatsApp pairing QR directly from the bot (bypasses the Green API
    console). Uses the bot's own token, so success here proves the production token
    works. Auto-refreshes every 15s because a QR expires after ~20s.

    Protected by ADMIN_SECRET when set (anyone who scans a live QR could link their
    own WhatsApp to this instance, so keep the URL private)."""
    if config.ADMIN_SECRET and admin != config.ADMIN_SECRET:
        return HTMLResponse("<h2>403 — הוסף ?admin=הסוד_שלך לכתובת</h2>", status_code=403)

    state = await green.get_state()
    refresh = '<meta http-equiv="refresh" content="15">'
    style = (
        "<style>body{font-family:Arial,sans-serif;background:#e5ddd5;text-align:center;"
        "padding:24px 16px;direction:rtl}h1{color:#075e54;font-size:20px}"
        ".card{background:#fff;max-width:420px;margin:16px auto;padding:20px;border-radius:14px;"
        "box-shadow:0 2px 8px rgba(0,0,0,.15)}img{width:280px;max-width:80vw;height:auto}"
        ".ok{color:#1b5e20;font-size:18px;font-weight:600}.err{color:#b71c1c;font-weight:600}"
        ".muted{color:#666;font-size:13px;margin-top:10px;line-height:1.6}code{background:#f0f0f0;padding:2px 5px;border-radius:4px}</style>"
    )

    if not state:
        body = (
            "<div class='card'><p class='err'>❌ הטוקן של Green API נדחה (או תקלת רשת)</p>"
            "<p class='muted'>המשתנה <code>GREEN_API_TOKEN</code> ב-Render כנראה שגוי/ישן. "
            "זו בדיוק הסיבה ל-401 ב-console. צריך טוקן תקין — פני אליי ונעדכן אותו.</p></div>"
        )
        return HTMLResponse(f"<!doctype html><html dir='rtl' lang='he'><head><meta charset='utf-8'>"
                            f"<meta name='viewport' content='width=device-width,initial-scale=1'>{style}</head>"
                            f"<body><h1>🚪 חיבור וואטסאפ — מיכאל דלתות</h1>{body}</body></html>")

    if state == "authorized":
        body = ("<div class='card'><p class='ok'>✅ המספר כבר מחובר!</p>"
                "<p class='muted'>הבוט מחובר לוואטסאפ ומוכן לעבודה. אין צורך לסרוק QR.</p></div>")
        return HTMLResponse(f"<!doctype html><html dir='rtl' lang='he'><head><meta charset='utf-8'>"
                            f"<meta name='viewport' content='width=device-width,initial-scale=1'>{style}</head>"
                            f"<body><h1>🚪 חיבור וואטסאפ — מיכאל דלתות</h1>{body}</body></html>")

    qr = await green.get_qr()
    if qr.get("type") == "qrCode" and qr.get("message"):
        img = qr["message"]
        src = img if img.startswith("data:") else f"data:image/png;base64,{img}"
        body = (
            f"<div class='card'><img src='{src}' alt='QR'>"
            "<p class='muted'>בטלפון של מיכאל: <b>WhatsApp Business</b> ← הגדרות ← "
            "<b>מכשירים מקושרים</b> ← <b>קישור מכשיר</b> ← וסרקו את הקוד.<br>"
            "⏱️ הקוד מתרענן כל 15 שניות אוטומטית — פשוט סרקו את מה שמופיע.</p></div>"
        )
    elif qr.get("type") == "alreadyLogged":
        body = "<div class='card'><p class='ok'>✅ המספר כבר מחובר!</p></div>"
        refresh = ""
    else:
        body = (f"<div class='card'><p class='err'>לא התקבל QR</p>"
                f"<p class='muted'>מצב: <code>{state}</code> · תגובה: <code>{qr.get('type')}</code><br>"
                f"{qr.get('message','')[:200]}</p></div>")
    return HTMLResponse(
        f"<!doctype html><html dir='rtl' lang='he'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>{refresh}{style}</head>"
        f"<body><h1>🚪 חיבור וואטסאפ — מיכאל דלתות</h1>"
        f"<p class='muted'>מצב נוכחי: <code>{state}</code></p>{body}</body></html>"
    )


# ── Website form → proactive WhatsApp outreach ───────────────────────────────
_FORM_CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-Form-Token",
}

# Last few payloads received by /form-lead — lets /form-last show exactly what
# field names the website form sends, so a missing mapping is obvious.
_last_form_payloads: list = []


def _form_lead_message(name: str, door_type: str = "", door_key: Optional[str] = None) -> str:
    """Proactive opener for a website-form lead. Greets by name and, when the form
    already told us the door type, ACKNOWLEDGES that interest and asks only for the
    remaining details; otherwise asks the full qualifying question. Either way a
    single message collects what fills the Airtable row."""
    greeting = f"היי {name}," if name else "שלום 👋"
    opening = f"{greeting} תודה שהשארתם פרטים באתר של דלתות מיכאל!"
    closing = "אפשר פשוט להשיב להודעה הזו ונחזור אליכם בהקדם! 🙂"
    # Acknowledge the interest only for a concrete door type; anything else
    # (unrecognised / "other") falls through to the general question — no "אחר".
    if door_key in ("ENTRANCE_DOOR", "INTERIOR_DOORS", "MAMAD_DOOR"):
        if door_key == "ENTRANCE_DOOR":
            detail = "• האם אתם מעוניינים בדלת חלקה או מעוצבת?"
        elif door_key == "INTERIOR_DOORS":
            detail = ("• בכמה דלתות אתם מעוניינים?\n"
                      "• האם מדובר בדלתות חלקות או מעוצבות?")
        else:  # MAMAD_DOOR
            detail = "• כמות דלתות מוערכת?"
        return (
            f"{opening}\n"
            f"ראינו שאתם מתעניינים ב{door_type} 🙂\n"
            "כדי שנוכל לתת לכם את ההצעה הכי מדויקת, נשמח לדעת:\n"
            "• באיזו עיר ההתקנה?\n"
            f"{detail}\n"
            f"{closing}"
        )
    return (
        f"{opening}\n"
        "כדי שנוכל לתת לכם את ההצעה הכי מדויקת, נשמח לדעת:\n"
        "• באיזו עיר ההתקנה?\n"
        "• מה סוג הדלתות? (פנים / כניסה / גם וגם)\n"
        "• כמות דלתות מוערכת?\n"
        f"{closing}"
    )


@app.options("/form-lead")
async def form_lead_options():
    return Response(status_code=204, headers=_FORM_CORS_HEADERS)


def _pick_field(data: dict, keys: list, contains: str = "") -> str:
    """Pick the first non-empty value among the given keys (case-insensitive),
    then, if still empty and `contains` is given, any key whose name contains it."""
    lower = {str(k).lower(): v for k, v in data.items()}
    for k in keys:
        v = lower.get(k.lower())
        if v not in (None, "", []):
            return str(v).strip()
    if contains:
        for k, v in data.items():
            kl = str(k).lower()
            if contains in kl and "user" not in kl and "file" not in kl and v not in (None, "", []):
                return str(v).strip()
    return ""


async def _process_form_lead(data: dict) -> tuple:
    """Core of the website-form flow: send the proactive opener (rate-limited)
    and create the Airtable row. Returns (result_dict, http_status). Shared by
    POST /form-lead (the live path) and GET /form-test (browser diagnosis).

    Field names are matched flexibly (any casing + common aliases) so the site
    form can send e.g. name/fullName/customerName without extra mapping."""
    if not isinstance(data, dict):
        data = {}
    # Some form tools wrap the real fields under one key — unwrap a common wrapper.
    for _wrapper in ("data", "record", "body", "form", "fields", "payload", "values", "input", "formData"):
        _inner = data.get(_wrapper)
        if isinstance(_inner, dict) and _inner:
            _merged = dict(_inner)
            for _k, _v in data.items():
                if _k != _wrapper:
                    _merged.setdefault(_k, _v)
            data = _merged
            break
    received_keys = sorted(str(k) for k in data.keys())
    logger.info("[FORM_LEAD:RECV] keys=%s", received_keys)
    try:
        _last_form_payloads.append({
            "at": datetime.utcnow().isoformat(),
            "keys": received_keys,
            "data": {str(k): str(v)[:80] for k, v in data.items()},
        })
        del _last_form_payloads[:-5]
    except Exception:
        pass

    name = _pick_field(data, [
        "name", "full_name", "fullName", "fullname", "customerName", "customer_name",
        "clientName", "client_name", "firstName", "first_name", "contactName",
        "contact_name", "שם", "שם מלא", "שם_מלא",
    ], contains="name")
    phone_raw = _pick_field(data, [
        "phone", "telephone", "tel", "phoneNumber", "phone_number", "mobile",
        "whatsapp", "טלפון", "נייד",
    ], contains="phone")
    door_type = _pick_field(data, [
        "door_type", "doorType", "service", "doortype", "type", "subject",
        "סוג", "סוג דלת", "נושא", "נושא הפנייה", "נושא פנייה", "נושא הפניה", "נושא פניה",
    ])
    quantity = _pick_field(data, [
        "quantity", "amount", "qty", "count", "כמות",
    ])
    city = _pick_field(data, ["city", "town", "location", "עיר"])
    note = _pick_field(data, ["note", "message", "notes", "comment", "הערה", "הודעה"])

    # The "דברו איתנו" form packs the real door type + city inside the free-text
    # message, e.g. "עיר: נתניה | תחומי עניין: דלתות כניסה". If the subject field
    # isn't itself a door type, recover them from the message.
    if not city and note:
        _m = re.search(r"עיר\s*[:：]\s*([^|,\n]+)", note)
        if _m:
            city = _m.group(1).strip()
    if note and not flow_machine.detect_inquiry_type(door_type):
        _interest = re.search(r"(?:תחומי עניין|עניין|סוג)\s*[:：]\s*([^|,\n]+)", note)
        if _interest and flow_machine.detect_inquiry_type(_interest.group(1)):
            door_type = _interest.group(1).strip()
        elif flow_machine.detect_inquiry_type(note):
            door_type = note

    if not phone_raw:
        return {"ok": False, "error": "missing phone"}, 400
    sender = _normalize_to_chat_id(phone_raw)
    if not sender or not _is_individual_chat(sender):
        return {"ok": False, "error": "invalid phone"}, 400

    # No name on the form → fall back to the WhatsApp profile name so the Airtable
    # row (and the greeting) still has a name.
    if not name:
        try:
            name = (await green.get_contact_name(sender)) or ""
        except Exception:
            name = ""

    is_test = config.TEST_MODE
    now = datetime.utcnow().isoformat()
    sent = False
    airtable_id = None
    airtable_error = None
    duplicate = False
    try:
        leads = _load_leads(is_test)
        lead = leads.get(sender) or {"phone": sender, "firstContact": now, "messages": []}
        # A TEST number always re-runs the full flow (no dedup) so it can be
        # tested repeatedly without clearing state.
        duplicate = bool(lead.get("form_sent")) and sender not in config.BOT_TEST_PHONES

        # Clean door-type label (detects synonyms like "פלדלת" → "דלת כניסה").
        door_label = flow_machine.inquiry_type_label(door_type) or door_type

        if not duplicate:
            msg = _form_lead_message(name, door_label, flow_machine.detect_inquiry_type(door_type))
            did_send = False
            # Rate-limit proactive sends to protect the number from bans — but a
            # TEST number sends immediately and isn't counted toward the cap.
            _is_test_phone = sender in config.BOT_TEST_PHONES
            if _is_test_phone or _proactive_can_send_now():
                try:
                    await green.send_message(sender, msg)
                    if not _is_test_phone:
                        _proactive_record_send()
                    did_send = True
                except Exception as send_err:
                    _record_error("send_fail", sender, f"form_lead: {send_err}")
                    logger.error("[FORM_LEAD:SEND_FAIL] sender=%s | %s", sender, send_err)
            if did_send:
                sent = True
                lead.setdefault("messages", []).append({"from": "bot", "text": msg, "time": now})
                logger.info("[FORM_LEAD:SEND] sender=%s | name=%s", sender, name[:20])
            else:
                # Over the rate limit (or a send error) → queue for paced sending,
                # so the lead is never dropped. The Airtable row is still created.
                _proactive_queue.append({"chat_id": sender, "message": msg, "attempts": 0})
                logger.info("[FORM_LEAD:QUEUED] queued for paced send | sender=%s | queue=%d",
                            sender, len(_proactive_queue))

            lead["form_sent"] = True
            lead["form_sent_at"] = now
            lead["source"] = "website_form"
            if name:
                lead["full_name"] = name
            # We ASKED the qualifying question — now wait for the lead's one reply,
            # which the normal key-message flow captures and writes to Airtable,
            # then hands off to the human. (Do NOT take over yet.)
            lead["km_step"] = key_message.AWAITING_REPLY
            lead["km_bot_enabled"] = True
            # Fresh bot-driven exchange → clear any stale human-takeover / pre-boot
            # block on this number so the lead's reply is actually processed.
            _takeover_release(sender)
            _pre_boot_senders.discard(sender)

        leads[sender] = lead
        _save_leads(leads, is_test)

        # Create the Airtable row now (status: collecting) with whatever the form
        # gave us. When the lead replies, the key-message flow COMPLETES this same
        # row — door type / quantity / city from their answer, status → waiting.
        if airtable_store.enabled() and not duplicate:
            parts = [p for p in [
                door_label,
                (f"{quantity} דלתות" if quantity else ""),
                (note or ""),
                "מהאתר",
            ] if p]
            values = {
                "full_name":  name,
                "phone":      _format_il_phone(sender),
                "city":       city,
                "service":    door_label,
                "topic":      " | ".join(parts),
                "created_at": _il_date_display(now),
                "status":     airtable_store.STATUS_COLLECTING,
            }
            airtable_id = await airtable_store.create_lead(values)
            if airtable_id:
                lead["airtable_record_id"] = airtable_id
                lead["airtable_completed"] = False
                leads[sender] = lead
                _save_leads(leads, is_test)
            else:
                airtable_error = "create_lead returned no id (check /test-airtable)"
        elif not airtable_store.enabled():
            airtable_error = "airtable not configured (AIRTABLE_TOKEN missing)"
    except Exception as exc:
        logger.error("[FORM_LEAD:UNHANDLED] sender=%s | %s", sender, exc)
        return {"ok": False, "error": f"server error: {exc}"}, 500

    return {
        "ok": True,
        "sent": sent,
        "queued": (not sent and not duplicate),   # rate-limited → will send soon
        "duplicate": duplicate,
        "airtable_enabled": airtable_store.enabled(),
        "airtable_id": airtable_id,
        "airtable_error": airtable_error,
        "phone": sender,
        "parsed_name": name,          # what we extracted — empty means the form's
        "received_keys": received_keys,  # name field used an unexpected key (see here)
    }, 200


@app.post("/form-lead")
async def form_lead(request: Request, token: str = Query(default="")):
    """Proactive outreach for website-form leads (the live path the site calls).

    The site form (Lovable) POSTs the lead here; the bot sends ONE WhatsApp
    message and writes a row to the SAME Airtable table, then hands any reply to
    the human. Secured by FORM_SECRET (falls back to WEBHOOK_SECRET) via ?token=…
    or the X-Form-Token header. Accepted JSON (phone required): name/full_name,
    phone, city, door_type/service, quantity, note/message.
    """
    secret = config.FORM_SECRET or config.WEBHOOK_SECRET
    hdr_token = request.headers.get("X-Form-Token", "")
    if secret and token != secret and hdr_token != secret:
        return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403, headers=_FORM_CORS_HEADERS)
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON"}, status_code=400, headers=_FORM_CORS_HEADERS)
    result, status = await _process_form_lead(data)
    return JSONResponse(result, status_code=status, headers=_FORM_CORS_HEADERS)


@app.get("/form-last", response_class=JSONResponse)
async def form_last(token: str = Query(default=""), admin: str = Query(default="")):
    """Show the last few payloads /form-lead received — reveals exactly what field
    names the website form (Lovable) sends, so a missing mapping is obvious.
    Protected by FORM_SECRET (?token=) or ADMIN_SECRET (?admin=)."""
    secret = config.FORM_SECRET or config.WEBHOOK_SECRET
    ok_token = bool(secret) and token == secret
    ok_admin = bool(config.ADMIN_SECRET) and admin == config.ADMIN_SECRET
    if secret and not ok_token and not ok_admin:
        return JSONResponse({"ok": False, "error": "forbidden — add ?token=<FORM_SECRET>"}, status_code=403)
    return Response(
        content=json.dumps(
            {"ok": True, "count": len(_last_form_payloads),
             "payloads": list(reversed(_last_form_payloads))},
            ensure_ascii=False,
        ),
        media_type="application/json; charset=utf-8",
    )


@app.get("/lead-status", response_class=JSONResponse)
async def lead_status(token: str = Query(default=""), admin: str = Query(default=""),
                      phone: str = Query(default="")):
    """Show why the bot would or wouldn't respond to a given number: whether it is
    excluded, under human-takeover, a known-contact skip, and its key-message
    state. Protected by FORM_SECRET (?token=) or ADMIN_SECRET (?admin=)."""
    secret = config.FORM_SECRET or config.WEBHOOK_SECRET
    ok_token = bool(secret) and token == secret
    ok_admin = bool(config.ADMIN_SECRET) and admin == config.ADMIN_SECRET
    if secret and not ok_token and not ok_admin:
        return JSONResponse({"ok": False, "error": "forbidden — add ?token=<FORM_SECRET>"}, status_code=403)
    if not phone:
        return JSONResponse({"ok": False, "error": "add ?phone=05XXXXXXXX"}, status_code=400)
    sender = _normalize_to_chat_id(phone)
    lead = (_load_leads(False).get(sender) or {})
    excluded = sender in config.BOT_EXCLUDE_PHONES
    in_takeover = sender in _human_takeover
    km_skip = bool(lead.get("km_skip"))
    # Explain, in order, the first reason the bot would stay silent on an inbound.
    if excluded:
        would_respond, why = False, "number is in BOT_EXCLUDE_PHONES"
    elif in_takeover:
        would_respond, why = False, "number is under human-takeover (reply goes to Michael)"
    elif km_skip:
        would_respond, why = False, "number flagged as a known human contact (km_skip)"
    elif lead.get("km_step") == key_message.DONE or lead.get("km_bot_enabled") is False:
        would_respond, why = False, "flow already finished for this number (DONE / bot disabled)"
    else:
        would_respond, why = True, "bot would process an inbound reply"
    return JSONResponse({
        "ok": True,
        "phone": sender,
        "would_respond_to_inbound": would_respond,
        "why": why,
        "excluded": excluded,
        "in_takeover": in_takeover,
        "km_skip": km_skip,
        "lead_exists": bool(lead),
        "km_step": lead.get("km_step"),
        "km_bot_enabled": lead.get("km_bot_enabled"),
        "source": lead.get("source"),
        "airtable_record_id": lead.get("airtable_record_id"),
        "airtable_completed": lead.get("airtable_completed"),
    })


@app.get("/form-reset", response_class=JSONResponse)
async def form_reset(token: str = Query(default=""), admin: str = Query(default=""),
                     phone: str = Query(default="")):
    """Clear a phone's lead + takeover (no message sent) so the proactive form flow
    runs fresh again. Use between real website-form submissions when testing every
    inquiry type on the same number. Token/admin protected."""
    secret = config.FORM_SECRET or config.WEBHOOK_SECRET
    ok_token = bool(secret) and token == secret
    ok_admin = bool(config.ADMIN_SECRET) and admin == config.ADMIN_SECRET
    if secret and not ok_token and not ok_admin:
        return JSONResponse({"ok": False, "error": "forbidden — add ?token=<FORM_SECRET>"}, status_code=403)
    if not phone:
        return JSONResponse({"ok": False, "error": "add ?phone=05XXXXXXXX"}, status_code=400)
    sender = _normalize_to_chat_id(phone)
    cleared = False
    for _tst in (False, True):
        lds = _load_leads(_tst)
        if lds.pop(sender, None) is not None:
            _save_leads(lds, _tst)
            cleared = True
    if sender in _human_takeover:
        _human_takeover.discard(sender)
        _takeover_save()
    _pre_boot_senders.discard(sender)
    return JSONResponse({"ok": True, "phone": sender, "cleared": cleared,
                         "note": "מאופס — אפשר למלא שוב את הטופס עם המספר הזה"})


@app.get("/form-test", response_class=JSONResponse)
async def form_test(token: str = Query(default=""), admin: str = Query(default=""),
                    phone: str = Query(default=""), name: str = Query(default=""),
                    door_type: str = Query(default=""), quantity: str = Query(default=""),
                    city: str = Query(default=""), reset: str = Query(default="")):
    """Browser diagnostic for the form → bot → Airtable path (bypasses the site).
    Open e.g.:  /form-test?token=FORM_SECRET&phone=0501234567&name=בדיקה
    Add &reset=1 to clear a previous test for that phone so it runs fresh again.
    Auth: ?token=FORM_SECRET  (or ?admin=ADMIN_SECRET). Proves the bot endpoint
    and Airtable work independently of the website — if a row appears here, the
    problem is the Lovable wiring, not the bot."""
    secret = config.FORM_SECRET or config.WEBHOOK_SECRET
    ok_token = bool(secret) and token == secret
    ok_admin = bool(config.ADMIN_SECRET) and admin == config.ADMIN_SECRET
    if secret and not ok_token and not ok_admin:
        return JSONResponse({"ok": False, "error": "forbidden — add ?token=<FORM_SECRET>"}, status_code=403)
    if not phone:
        return JSONResponse({"ok": False, "error": "add ?phone=05XXXXXXXX (and optionally &name=...)"}, status_code=400)
    # Optional: clear a prior test for this phone so it is not treated as a duplicate.
    if reset and reset not in ("0", "false", "no"):
        sender = _normalize_to_chat_id(phone)
        for _tst in (False, True):
            _lds = _load_leads(_tst)
            if _lds.pop(sender, None) is not None:
                _save_leads(_lds, _tst)
        _human_takeover.discard(sender)
        _takeover_save()
    data = {"phone": phone, "name": name, "door_type": door_type, "quantity": quantity, "city": city}
    result, status = await _process_form_lead(data)
    return JSONResponse(result, status_code=status)


# ── Outcome classification (status → sales-funnel bucket) ─────────────────────
# Michael's team uses the Airtable "סטטוס" column as a full CRM pipeline, so the
# raw status has many values. We fold them into a few business-meaningful buckets.
# Rules are ordered: the FIRST bucket whose keyword appears in the status wins
# (so "נסגר ללא מענה" is lost, not deal). Unmatched statuses → "other".
_OUTCOME_ORDER = ["deal", "advanced", "waiting", "collecting", "lost", "other"]
_OUTCOME_LABEL = {
    "deal":       "עסקה שיצאה לפועל",
    "advanced":   "בתהליך מתקדם",
    "waiting":    "ממתין לנציג",
    "collecting": "טרם ענו · איסוף",
    "lost":       "לא יצאה לפועל",
    "other":      "אחר / שירות",
}
# (background, text) colour per bucket — green=won, blue=in progress, pink=live,
# amber=not answered yet, red=lost, grey=other.
_OUTCOME_COLOR = {
    "deal":       ("#e7f6ec", "#1a7f45"),
    "advanced":   ("#eef0ff", "#4a46c6"),
    "waiting":    ("#fdf0f7", "#e6007e"),
    "collecting": ("#fff6e8", "#b9730a"),
    "lost":       ("#f4eaea", "#b03a3a"),
    "other":      ("#f3f3f4", "#6b6a6e"),
}
_OUTCOME_RULES = [
    ("lost",       ["לא יצא", "לא רלוונט", "בוטל", "ביטול", "סירב", "ללא מענה",
                    "לא ענה", "אבוד", "לא מתאים", "לא מעוניין", "דחה", "נסגר ללא"]),
    ("deal",       ["עסקה", "ביצור", "בוצע", "שולם", "הזמנה", "בהצלחה", "זכי"]),
    ("advanced",   ["הצעת מחיר", "מדיד", "ייעוץ", "קטלוג", "פגיש", 'מו"מ',
                    "משא ומתן", "תואמה", "תיאום"]),
    ("waiting",    ["ממתין", "נציג"]),
    ("collecting", ["איסוף", "ליד חדש", "חדש"]),
]


def _lead_outcome(status: str) -> str:
    """Fold a raw Airtable status into one of the funnel buckets above."""
    s = (status or "").strip()
    if not s or s == "—":
        return "other"
    for bucket, kws in _OUTCOME_RULES:
        if any(kw in s for kw in kws):
            return bucket
    return "other"


# Rows that are obviously internal test/demo data — excluded from the real numbers
# (the production table accumulated some test leads during development).
_TEST_CITY   = {"טסט", "בדיקה", "מיכאל", "ליטל", "test"}
_TEST_NAME   = {"טסט", "בדיקה", "test"}
_TEST_DIGITS = {"972524674204", "524674204", "972529330102", "529330102"}


def _is_test_row(name: str, city: str, phone: str, status: str) -> bool:
    c, n, st = (str(city or "").strip(), str(name or "").strip(), str(status or "").strip())
    if c in _TEST_CITY or n in _TEST_NAME:
        return True
    for v in (c, n, st):
        if "בדיק" in v or "טסט" in v or "test" in v.lower():
            return True
    d = re.sub(r"\D", "", str(phone or ""))
    return bool(d) and d in _TEST_DIGITS


def _mask_phone(raw: str) -> str:
    """Partial phone for the detail table — keep only the last 4 digits."""
    d = re.sub(r"\D", "", str(raw or ""))
    if len(d) < 4:
        return "—"
    return "•••" + d[-4:]


async def _compute_lead_stats(is_test: bool = False) -> dict:
    """Aggregate the whole Airtable table into report statistics. Non-raising —
    returns {"ok": False, ...} when Airtable is unreachable/unconfigured.

    Obvious internal test rows are dropped from the real numbers, each status is
    folded into a sales-funnel bucket, and an engagement rate (leads that replied
    and moved past the opening stage) is computed alongside the deal count. A
    per-lead `rows` list powers the detail table (dropped from the /stats JSON)."""
    if not airtable_store.enabled():
        return {"ok": False, "error": "airtable not configured", "total": 0}

    table_id = airtable_store.test_table_id() if is_test else None
    records = await airtable_store.fetch_all_records(table_id)

    test_rows = 0
    by_status: dict = {}
    by_service: dict = {}
    by_city: dict = {}
    by_month: dict = {}
    by_outcome: dict = {k: 0 for k in _OUTCOME_ORDER}
    rows: list = []

    for rec in records:
        f = rec.get("fields") or {}
        name    = airtable_store.read_field(f, "full_name")
        city    = airtable_store.read_field(f, "city")
        phone   = airtable_store.read_field(f, "phone")
        status  = airtable_store.read_field(f, "status") or "—"
        topic   = airtable_store.read_field(f, "topic")
        service = airtable_store.read_field(f, "service")

        # Drop obvious internal test/demo rows from the real numbers.
        if not is_test and _is_test_row(name, city, phone, status):
            test_rows += 1
            continue

        by_status[status] = by_status.get(status, 0) + 1
        outcome = _lead_outcome(status)
        by_outcome[outcome] += 1

        # Door type / service is a Multiple-Select; ignore e-mail-shaped junk.
        svc_values = service if isinstance(service, list) else ([service] if service else [])
        svc_clean: list = []
        for sv in svc_values:
            sv = str(sv).strip()
            if sv and "@" not in sv:
                by_service[sv] = by_service.get(sv, 0) + 1
                svc_clean.append(sv)

        if city:
            city_s = str(city).strip()
            if city_s:
                by_city[city_s] = by_city.get(city_s, 0) + 1

        created = rec.get("createdTime") or ""   # Airtable's reliable UTC timestamp
        if len(created) >= 7:
            by_month[created[:7]] = by_month.get(created[:7], 0) + 1

        rows.append({
            "name":    (str(name).strip() if name else "") or "—",
            "city":    (str(city).strip() if city else "") or "—",
            "service": " / ".join(svc_clean) or "—",
            "status":  str(status).strip() or "—",
            "topic":   (str(topic).strip() if topic else "") or "—",
            "phone":   _mask_phone(phone),
            "outcome": outcome,
            "created": created,
            "date":    _il_date_display(created) if created else "",
        })

    total      = len(rows)
    deal       = by_outcome["deal"]
    advanced   = by_outcome["advanced"]
    waiting    = by_outcome["waiting"]
    collecting = by_outcome["collecting"]
    lost       = by_outcome["lost"]
    # Engagement = the lead actually replied and moved past the opening stage.
    engaged         = deal + advanced + waiting + lost
    engagement_rate = round(100.0 * engaged / total, 1) if total else 0.0
    deal_rate       = round(100.0 * deal / total, 1) if total else 0.0

    rows.sort(key=lambda r: r["created"], reverse=True)   # newest first

    # Reporting period: earliest → latest lead (the whole automation history).
    created_list = [r["created"] for r in rows if r["created"]]
    period_start = min(created_list)[:10] if created_list else ""
    period_end   = max(created_list)[:10] if created_list else ""

    return {
        "ok": True,
        "source": "airtable",
        "is_test": is_test,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "period_start": period_start,
        "period_end": period_end,
        "total": total,
        "test_rows_excluded": test_rows,
        "engaged": engaged,
        "engagement_rate": engagement_rate,
        "deal": deal,
        "deal_rate": deal_rate,
        "advanced": advanced,
        "waiting": waiting,
        "collecting": collecting,
        "lost": lost,
        "completed": waiting,            # back-compat
        "completion_rate": round(100.0 * waiting / total, 1) if total else 0.0,
        "by_outcome": by_outcome,
        "by_status": dict(sorted(by_status.items(), key=lambda kv: kv[1], reverse=True)),
        "by_service": dict(sorted(by_service.items(), key=lambda kv: kv[1], reverse=True)),
        "by_city": dict(sorted(by_city.items(), key=lambda kv: kv[1], reverse=True)),
        "by_month": dict(sorted(by_month.items())),
        "rows": rows,
    }


@app.get("/stats", response_class=JSONResponse)
async def stats(test: str = "false", admin: str = Query(default="")):
    """Machine-readable activity statistics, aggregated from the Airtable table."""
    if (denied := _check_admin(admin)):
        return denied
    data = await _compute_lead_stats(is_test=test.lower() == "true")
    data.pop("rows", None)   # keep the JSON aggregate-only (no per-lead PII)
    return data


# ── One-time backfill: Airtable leads → Google Sheets ─────────────────────────
# The keymessage engine (live since ~October) wrote leads to Airtable only, so
# the Sheet is missing everything from then on. This pushes those rows across.
# Runs in the background (hundreds of Apps Script POSTs take minutes) with a
# status snapshot the endpoint can report. Idempotent only by DATE WINDOW — run
# it once per window, or it will duplicate rows (the Sheet can't be de-duped).
_sheets_backfill: dict = {
    "running": False, "done": False, "since": "", "total_records": 0,
    "sent": 0, "failed": 0, "skipped_before_since": 0, "skipped_test_rows": 0,
    "started_at": "", "finished_at": "", "errors": [],
}


async def _run_sheets_backfill(since: str, limit: int) -> None:
    st = _sheets_backfill
    st.update({"running": True, "done": False, "since": since, "sent": 0,
               "failed": 0, "skipped_before_since": 0, "skipped_test_rows": 0,
               "started_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
               "finished_at": "", "errors": []})
    try:
        records = await airtable_store.fetch_all_records()
        st["total_records"] = len(records)
        for rec in records:
            if st["sent"] >= limit:
                break
            f = rec.get("fields") or {}
            name    = airtable_store.read_field(f, "full_name")
            city    = airtable_store.read_field(f, "city")
            phone   = airtable_store.read_field(f, "phone")
            status  = airtable_store.read_field(f, "status") or ""
            topic   = airtable_store.read_field(f, "topic")
            service = airtable_store.read_field(f, "service")
            created = rec.get("createdTime") or ""

            if created[:10] < since:            # outside the window → leave for the old rows
                st["skipped_before_since"] += 1
                continue
            if _is_test_row(name, city, phone, status):
                st["skipped_test_rows"] += 1
                continue

            svc_values = service if isinstance(service, list) else ([service] if service else [])
            svc = " | ".join(str(v).strip() for v in svc_values if v and "@" not in str(v))
            service_field = " | ".join(x for x in [svc, (str(topic).strip() if topic else "")] if x)
            row = {
                "full_name":               (str(name).strip() if name else ""),
                "city":                    (str(city).strip() if city else ""),
                "service_type":            service_field or (str(topic).strip() if topic else ""),
                # ISO-8601 with offset — reliably parsed by the Apps Script. A
                # DD/MM/YYYY string makes new Date() fall back to 01/01/1970.
                "datetime":                _utc_iso_to_il(created) if created else "",
                "preferred_contact_hours": "",
                "phone":                   _format_il_phone(str(phone or "")),
                "notes":                   f"הועבר מ-Airtable · סטטוס: {status}".strip(),
                "conversation_summary":    (str(topic).strip() if topic else ""),
            }
            try:
                await append_lead(config.GOOGLE_SHEETS_WEBHOOK_URL, row)
                st["sent"] += 1
                await asyncio.sleep(0.3)        # gentle pacing for Apps Script
            except Exception as exc:
                st["failed"] += 1
                if len(st["errors"]) < 5:
                    st["errors"].append(str(exc)[:200])
    except Exception as exc:
        if len(st["errors"]) < 5:
            st["errors"].append(f"fatal: {str(exc)[:200]}")
    finally:
        st["running"] = False
        st["done"] = True
        st["finished_at"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        logger.info("[BACKFILL:SHEETS] done | sent=%d failed=%d", st["sent"], st["failed"])


async def _gap_leads_preview(since: str) -> list:
    """The leads missing from the Sheet (Airtable, created on/after `since`, test
    rows removed), each as a flat dict, sorted ascending by date. Powers both the
    preview JSON and the exported table — the authoritative clean list."""
    records = await airtable_store.fetch_all_records()
    items: list = []
    for rec in records:
        f = rec.get("fields") or {}
        name    = airtable_store.read_field(f, "full_name")
        city    = airtable_store.read_field(f, "city")
        phone   = airtable_store.read_field(f, "phone")
        status  = airtable_store.read_field(f, "status") or ""
        topic   = airtable_store.read_field(f, "topic")
        service = airtable_store.read_field(f, "service")
        created = rec.get("createdTime") or ""
        if created[:10] < since:
            continue
        if _is_test_row(name, city, phone, status):
            continue
        svc_values = service if isinstance(service, list) else ([service] if service else [])
        svc = " | ".join(str(v).strip() for v in svc_values if v and "@" not in str(v))
        items.append({
            "created":   created,
            "date":      _il_date_display(created) if created else "",
            "full_name": (str(name).strip() if name else ""),
            "city":      (str(city).strip() if city else ""),
            "phone":     _format_il_phone(str(phone or "")),
            "service":   svc or (str(topic).strip() if topic else ""),
            "status":    str(status).strip(),
            "summary":   (str(topic).strip() if topic else ""),
        })
    items.sort(key=lambda x: x["created"])   # ascending by date
    return items


@app.get("/backfill-sheets-from-airtable", response_class=JSONResponse)
async def backfill_sheets_from_airtable(
    admin: str = Query(default=""),
    since: str = Query(default="2026-10-01"),
    limit: int = Query(default=1000),
    status: str = Query(default="false"),
    preview: str = Query(default="false"),
):
    """ONE-TIME backfill of Airtable leads (created on/after `since`) into Google
    Sheets, to fill the gap left when the keymessage engine began writing to
    Airtable only. Launches a background job and returns immediately.
      Preview: /backfill-sheets-from-airtable?admin=<secret>&preview=true  (no send)
      Start:   /backfill-sheets-from-airtable?admin=<secret>&since=2026-10-01
      Status:  /backfill-sheets-from-airtable?admin=<secret>&status=true
    Run ONCE per date window — re-running duplicates rows in the Sheet."""
    if (denied := _check_admin(admin)):
        return denied
    if status.lower() == "true":
        return _sheets_backfill
    if not airtable_store.enabled():
        return JSONResponse({"ok": False, "error": "airtable not configured"}, status_code=400)
    if preview.lower() == "true":
        items = await _gap_leads_preview(since)
        return {"ok": True, "preview": True, "since": since, "count": len(items), "items": items}
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return JSONResponse({"ok": False, "error": "GOOGLE_SHEETS_WEBHOOK_URL not set"}, status_code=400)
    if _sheets_backfill.get("running"):
        return {"ok": True, "already_running": True, **_sheets_backfill}
    asyncio.create_task(_run_sheets_backfill(since, limit))
    return {"ok": True, "started": True, "since": since,
            "note": "running in the background — poll with ?status=true"}


_REPORT_MONTHS_HE = {
    "01": "ינואר", "02": "פברואר", "03": "מרץ", "04": "אפריל",
    "05": "מאי", "06": "יוני", "07": "יולי", "08": "אוגוסט",
    "09": "ספטמבר", "10": "אוקטובר", "11": "נובמבר", "12": "דצמבר",
}


def _report_bars(counts: dict, *, limit: int = 12, month: bool = False) -> str:
    """Render a dict of label→count as accessible horizontal CSS bars."""
    if not counts:
        return '<p class="empty">אין נתונים בקטגוריה זו עדיין.</p>'
    items = list(counts.items())[:limit]
    peak = max(c for _, c in items) or 1
    total = sum(counts.values()) or 1
    html = ['<div class="bars">']
    for label, count in items:
        if month and len(label) == 7:
            y, m = label.split("-")
            label = f"{_REPORT_MONTHS_HE.get(m, m)} {y}"
        pct_total = round(100.0 * count / total)
        width = max(4, round(100.0 * count / peak))
        safe = str(label).replace("<", "&lt;")
        html.append(
            '<div class="bar-row">'
            f'<span class="bar-label">{safe}</span>'
            '<span class="bar-track">'
            f'<span class="bar-fill" style="width:{width}%"></span></span>'
            f'<span class="bar-val">{count} · {pct_total}%</span>'
            "</div>"
        )
    html.append("</div>")
    return "".join(html)


def _esc(t) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _report_outcome_tiles(by_outcome: dict) -> str:
    """Render the sales-funnel buckets as coloured count tiles."""
    tiles = []
    for b in _OUTCOME_ORDER:
        bg, fg = _OUTCOME_COLOR[b]
        tiles.append(
            f'<div class="otile" style="background:{bg}">'
            f'<span class="onum" style="color:{fg}">{by_outcome.get(b, 0)}</span>'
            f'<span class="ocap">{_OUTCOME_LABEL[b]}</span></div>'
        )
    return '<div class="otiles">' + "".join(tiles) + "</div>"


def _report_leads_table(rows: list) -> str:
    """Per-lead detail table: name, city, door type, status, what happened, date."""
    if not rows:
        return '<p class="empty">אין פניות להצגה.</p>'
    body = []
    for r in rows:
        bg, fg = _OUTCOME_COLOR.get(r["outcome"], _OUTCOME_COLOR["other"])
        body.append(
            "<tr>"
            f'<td class="nm">{_esc(r["name"])}</td>'
            f'<td>{_esc(r["city"])}</td>'
            f'<td>{_esc(r["service"])}</td>'
            f'<td><span class="st" style="background:{bg};color:{fg}">{_esc(r["status"])}</span></td>'
            f'<td class="topic">{_esc(r["topic"])}</td>'
            f'<td class="num">{_esc(r["phone"])}</td>'
            f'<td class="dt">{_esc(r["date"])}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="leads"><thead><tr>'
        "<th>שם</th><th>עיר</th><th>סוג דלת</th><th>סטטוס</th>"
        "<th>מה קרה בפנייה</th><th>טלפון</th><th>תאריך</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


@app.get("/report", response_class=HTMLResponse)
async def report(test: str = "false", admin: str = Query(default="")):
    """Branded, right-to-left statistics report of the bot's activity, computed
    live from the Airtable leads table. Designed in the TIPOGRAPH brand colors."""
    if (denied := _check_admin(admin)):
        return denied

    is_test = test.lower() == "true"
    s = await _compute_lead_stats(is_test=is_test)
    gen_il = _il_date_display(s.get("generated_at", "")) if s.get("ok") else ""

    def _ymd_il(ymd: str) -> str:
        try:
            y, m, d = ymd.split("-")
            return f"{d}/{m}/{y}"
        except Exception:
            return ymd
    period = ""
    if s.get("ok") and s.get("period_start"):
        period = (
            '<div class="period">התקופה: '
            f'{_ymd_il(s["period_start"])} – היום '
            f'({_ymd_il(s["period_end"])})</div>'
        )

    if not s.get("ok"):
        body = (
            '<div class="notice">⚠️ לא ניתן לטעון נתונים מ-Airtable כרגע '
            f'({s.get("error", "שגיאה")}). ודאו שה-Airtable מחובר ונסו שוב.</div>'
        )
    else:
        subnote = "מעורבות = פניות שהגיבו והתקדמו מעבר לשלב הפתיחה."
        if s.get("test_rows_excluded"):
            subnote += f' · {s["test_rows_excluded"]} שורות טסט/פנימיות הוחרגו מהמספרים.'
        body = (
            '<section class="kpis">'
            f'<div class="kpi"><span class="kpi-num">{s["total"]}</span><span class="kpi-cap">סה"כ פניות</span></div>'
            f'<div class="kpi accent"><span class="kpi-num">{s["engagement_rate"]}%</span><span class="kpi-cap">מעורבות</span></div>'
            f'<div class="kpi"><span class="kpi-num">{s["deal"]}</span><span class="kpi-cap">עסקאות שיצאו לפועל</span></div>'
            f'<div class="kpi"><span class="kpi-num">{s["lost"]}</span><span class="kpi-cap">לא יצאו לפועל</span></div>'
            "</section>"
            f'<p class="subnote">{subnote}</p>'
            '<section class="block"><h2>תוצאות הפניות (לפי שלב)</h2>' + _report_outcome_tiles(s["by_outcome"]) + "</section>"
            '<section class="block"><h2>לפי סוג דלת / שירות</h2>' + _report_bars(s["by_service"]) + "</section>"
            '<section class="block"><h2>לפי עיר</h2>' + _report_bars(s["by_city"]) + "</section>"
            '<section class="block"><h2>פניות לאורך זמן</h2>' + _report_bars(s["by_month"], month=True) + "</section>"
            '<section class="block"><h2>כל הסטטוסים (מפורט)</h2>' + _report_bars(s["by_status"], limit=30) + "</section>"
            '<section class="block"><h2>פירוט פניות — מה קרה עם כל ליד</h2>' + _report_leads_table(s["rows"]) + "</section>"
        )

    mode_links = (
        '<a href="/report?test=false">פרודקשן</a> · '
        '<a href="/report?test=true">טסט</a> · '
        '<a href="/stats">JSON</a>'
    )
    test_tag = ' <span class="test-tag">מצב טסט</span>' if is_test else ""

    page = _REPORT_TEMPLATE
    page = page.replace("__GEN__", gen_il or "—")
    page = page.replace("__PERIOD__", period)
    page = page.replace("__MODE_LINKS__", mode_links)
    page = page.replace("__TEST_TAG__", test_tag)
    page = page.replace("__BODY__", body)
    return page


_REPORT_TEMPLATE = """<!DOCTYPE html>
<html dir="rtl" lang="he">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>דוח פעילות · דלתות מיכאל</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700;800&display=swap" rel="stylesheet">
<style>
  :root{ --pink:#e6007e; --ink:#1b1a1c; --muted:#6b6a6e; --line:#ececee;
         --soft:#fdf0f7; --bg:#f4f4f6; --card:#ffffff; }
  *{ box-sizing:border-box; }
  body{ margin:0; background:var(--bg); color:var(--ink);
        font-family:'Heebo',Arial,sans-serif; line-height:1.6; padding:24px 16px; }
  .sheet{ max-width:860px; margin:0 auto; background:var(--card);
          border-radius:18px; overflow:hidden; box-shadow:0 8px 30px rgba(27,26,28,.10); }
  .topbar{ height:8px; background:linear-gradient(90deg,var(--pink),#ff5bb0); }
  header{ padding:26px 30px 18px; border-bottom:1px solid var(--line); }
  header h1{ margin:0; font-size:26px; font-weight:800; letter-spacing:-.5px; }
  header .period{ color:var(--pink); font-size:13.5px; font-weight:700; margin-top:6px; }
  header .sub{ color:var(--muted); font-size:14px; margin-top:4px; }
  .brand{ color:var(--pink); font-weight:800; }
  .test-tag{ background:var(--soft); color:var(--pink); font-size:12px; font-weight:700;
             padding:2px 10px; border-radius:20px; vertical-align:middle; }
  main{ padding:24px 30px 30px; }
  .kpis{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:10px; }
  .kpi{ background:#fafafb; border:1px solid var(--line); border-radius:14px;
        padding:16px 12px; text-align:center; }
  .kpi.accent{ background:var(--soft); border-color:#f7cfe6; }
  .kpi-num{ display:block; font-size:30px; font-weight:800; line-height:1.1; }
  .kpi.accent .kpi-num{ color:var(--pink); }
  .kpi-cap{ display:block; color:var(--muted); font-size:12.5px; margin-top:6px; }
  .block{ margin-top:26px; }
  .block h2{ font-size:16px; font-weight:700; margin:0 0 12px;
             padding-right:12px; border-right:4px solid var(--pink); }
  .bars{ display:flex; flex-direction:column; gap:9px; }
  .bar-row{ display:grid; grid-template-columns:150px 1fr auto; align-items:center; gap:12px; }
  .bar-label{ font-size:13.5px; font-weight:500; white-space:nowrap; overflow:hidden;
              text-overflow:ellipsis; }
  .bar-track{ background:#f0eef1; border-radius:8px; height:20px; overflow:hidden; }
  .bar-fill{ display:block; height:100%; border-radius:8px;
             background:linear-gradient(90deg,var(--pink),#ff6bb5); }
  .bar-val{ font-size:12.5px; color:var(--muted); font-weight:600; white-space:nowrap; }
  .empty{ color:var(--muted); font-size:13.5px; }
  .subnote{ color:var(--muted); font-size:12.5px; margin:8px 2px 0; }
  .otiles{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
  .otile{ border-radius:12px; padding:14px 10px; text-align:center; }
  .onum{ display:block; font-size:24px; font-weight:800; line-height:1.1; }
  .ocap{ display:block; font-size:12px; color:var(--ink); margin-top:4px; opacity:.82; }
  .table-wrap{ overflow-x:auto; border:1px solid var(--line); border-radius:12px; }
  table.leads{ border-collapse:collapse; width:100%; font-size:13px; min-width:640px; }
  table.leads th{ background:#faf7f9; text-align:right; padding:9px 12px; font-weight:700;
                  border-bottom:1px solid var(--line); white-space:nowrap; }
  table.leads td{ padding:9px 12px; border-bottom:1px solid #f3f1f3; vertical-align:top; }
  table.leads tr:last-child td{ border-bottom:none; }
  table.leads .nm{ font-weight:600; white-space:nowrap; }
  table.leads .topic{ max-width:280px; color:var(--muted); }
  table.leads .num{ white-space:nowrap; color:var(--muted); direction:ltr; }
  table.leads .dt{ white-space:nowrap; color:var(--muted); }
  .st{ display:inline-block; padding:2px 8px; border-radius:20px; font-size:11.5px;
       font-weight:700; white-space:nowrap; }
  .notice{ background:var(--soft); border:1px solid #f7cfe6; border-radius:12px;
           padding:16px; font-size:14px; }
  footer{ padding:16px 30px 22px; border-top:1px solid var(--line);
          color:var(--muted); font-size:12px; display:flex; justify-content:space-between;
          flex-wrap:wrap; gap:8px; }
  footer a{ color:var(--pink); text-decoration:none; }
  @media (max-width:620px){
    .kpis{ grid-template-columns:repeat(2,1fr); }
    .otiles{ grid-template-columns:repeat(2,1fr); }
    .bar-row{ grid-template-columns:96px 1fr auto; gap:8px; }
    header,main,footer{ padding-left:18px; padding-right:18px; }
  }
</style>
</head>
<body>
  <div class="sheet">
    <div class="topbar"></div>
    <header>
      <h1>דוח פעילות הבוט · דלתות מיכאל__TEST_TAG__</h1>
      __PERIOD__
      <div class="sub">נכון ל-__GEN__ · הופק אוטומטית ממאגר הלידים</div>
    </header>
    <main>__BODY__</main>
    <footer>
      <span>מערכת אוטומציה · <span class="brand">TIPOGRAPH</span></span>
      <span>__MODE_LINKS__</span>
    </footer>
  </div>
</body>
</html>"""


@app.get("/diag", response_class=JSONResponse)
async def diag(admin: str = Query(default="")):
    """Lightweight diagnostics endpoint — runtime state, error counts, recent errors."""
    if (denied := _check_admin(admin)):
        return denied
    uptime_s = int(time.time() - _bot_start_time) if _bot_start_time else 0
    return {
        "uptime_seconds": uptime_s,
        "test_mode": config.TEST_MODE,
        "config": {
            "green_api_instance": config.GREEN_API_INSTANCE_ID[:4] + "...",
            "anthropic_key_set":  bool(config.ANTHROPIC_API_KEY),
            "sheets_configured":  bool(config.GOOGLE_SHEETS_WEBHOOK_URL),
            **_ROUTER_DIAG,
        },
        "tasks": {
            "poll_alive":    _poll_task is not None and not _poll_task.done(),
            "followup_alive": _followup_task is not None and not _followup_task.done(),
        },
        "conversations": {
            "active":      len(_conv_history),
            "total_turns": sum(len(v) for v in _conv_history.values()),
        },
        "followups": {
            "watching": sum(1 for s in _followup.values() if not s.get("closed")),
            "closed":   sum(1 for s in _followup.values() if s.get("closed")),
        },
        "dedup_cache_size": len(_processed_ids_set),
        "retry_queues": {
            "failed_sends": len(_failed_sends),
            "sheets_pending": len(_sheets_retry_queue),
        },
        "rate_limit": {
            "window_seconds": _RATE_WINDOW,
            "max_per_window": _RATE_MAX_MSG,
            "tracked_senders": len(_sender_msg_times),
        },
        "disk": {
            "data_dir": str(_DATA_DIR),
            "ephemeral_warning": not bool(config.DATA_DIR),
        },
        "error_counts": _error_counts,
        "recent_errors": list(_recent_errors),
    }


@app.get("/reload", response_class=JSONResponse)
async def reload_config(admin: str = Query(default="")):
    """Reload system prompt and FAQ from disk immediately — no restart needed."""
    if (denied := _check_admin(admin)):
        return denied
    t0 = time.time()
    await _refresh_system_prompt()
    await _refresh_faq()
    elapsed = round(time.time() - t0, 2)
    return {
        "ok": True,
        "reloaded_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "elapsed_s": elapsed,
        "system_prompt_chars": _ROUTER_DIAG.get("system_prompt_chars"),
        "faq_count": _ROUTER_DIAG.get("faq_count"),
    }


@app.get("/test-sheets", response_class=JSONResponse)
async def test_sheets(admin: str = Query(default="")):
    """Send a test row to Google Sheets and report the result.
    Use this to verify the webhook URL is correct after updating it in Render."""
    if (denied := _check_admin(admin)):
        return denied
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return JSONResponse({"ok": False, "error": "GOOGLE_SHEETS_WEBHOOK_URL is not set in environment"}, status_code=400)

    url = config.GOOGLE_SHEETS_WEBHOOK_URL
    # Show partial URL for debugging (hide token if present)
    url_display = url[:60] + "..." if len(url) > 60 else url

    test_row = {
        "full_name":               "טסט בוט",
        "city":                    "נתיבות",
        "service_type":            "בדיקת חיבור — דלת כניסה מעוצבת",
        "datetime":                _utc_iso_to_il(datetime.utcnow().isoformat()),
        "preferred_contact_hours": "בוקר",
        "phone":                   "050-0000000",
        "notes":                   "שורת טסט — אפשר למחוק",
    }

    import httpx
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
            r = await client.post(url, json=test_row)
        elapsed = round(time.time() - t0, 2)
        success = r.status_code in (200, 201, 302)
        return {
            "ok": success,
            "http_status": r.status_code,
            "elapsed_s": elapsed,
            "url_prefix": url_display,
            "row_sent": test_row,
            "response_body": r.text[:300] if r.text else None,
            "note": "302 = Apps Script success (normal). 200/201 also OK." if success else "Unexpected status — check URL and Apps Script deployment",
        }
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        return JSONResponse({
            "ok": False,
            "error": str(exc)[:300],
            "elapsed_s": elapsed,
            "url_prefix": url_display,
        }, status_code=500)


@app.get("/test-airtable", response_class=JSONResponse)
async def test_airtable(admin: str = Query(default=""), table: str = Query(default="")):
    """Write a test row to Airtable and report the result.
    Use this after setting the AIRTABLE_* env vars to verify the connection and
    that the column names match. The test row is clearly marked and can be
    deleted from Airtable afterwards.
    Open: /test-airtable?admin=<secret>  (production table)
          /test-airtable?admin=<secret>&table=test  (the separate test table)"""
    if (denied := _check_admin(admin)):
        return denied
    if not airtable_store.enabled():
        return JSONResponse(
            {"ok": False,
             "error": "Airtable not configured — one of the 3 variables is empty.",
             "AIRTABLE_TOKEN_set":    bool(airtable_store._TOKEN),
             "AIRTABLE_BASE_ID_set":  bool(airtable_store._BASE_ID),
             "AIRTABLE_TABLE_ID_set": bool(airtable_store._TABLE_ID),
             "base_id_value":  airtable_store._BASE_ID or "(empty)",
             "table_id_value": airtable_store._TABLE_ID or "(empty)",
             "token_length":   len(airtable_store._TOKEN),
             "hint": "The 'false' one is the empty/misnamed variable in Render.",
             },
            status_code=400,
        )

    target_table = None
    if table == "test":
        target_table = airtable_store.test_table_id()
        if not target_table:
            return JSONResponse(
                {"ok": False,
                 "error": "AIRTABLE_TEST_TABLE_ID is not set — no test table configured."},
                status_code=400,
            )

    test_values = {
        "full_name":  "בדיקת חיבור",
        "city":       "בדיקה",
        "phone":      "000-0000000",
        "service":    "בדיקה",
        "topic":      "שורת טסט — אפשר למחוק",
        "created_at": _il_date_display(),
        "status":     airtable_store.STATUS_COLLECTING,
    }
    t0 = time.time()
    res = await airtable_store.selftest_create(test_values, target_table)
    res["target_table"] = "test" if target_table else "production"
    # Diagnostics for the token value (length only — never the token itself).
    # A valid Airtable PAT is ~82 chars and contains a "." — a much shorter length
    # or a missing dot means it was copied incompletely.
    res["token_length"] = len(airtable_store._TOKEN)
    res["token_has_dot"] = "." in airtable_store._TOKEN
    res["token_prefix_ok"] = airtable_store._TOKEN.startswith("pat")
    # Real column names present in the table (best-effort) — helps align the code.
    res["actual_field_names"] = await airtable_store.list_record_fields(target_table)
    res["elapsed_s"] = round(time.time() - t0, 2)
    res["columns_expected"] = list(airtable_store.FIELD_MAP.values())
    if res.get("ok"):
        res["note"] = ("החיבור עובד! נוצרה שורת בדיקה ב-Airtable — אפשר למחוק אותה. "
                       "Connection OK — a test row was created; you may delete it.")
    else:
        res["note"] = ("נכשל. אם ה-status הוא 422, בדוק/י ששמות העמודות ב-Airtable "
                       "זהים בדיוק לרשימה ב-columns_expected (רווחים כלולים).")
    status_code = 200 if res.get("ok") else 500
    # Force ASCII escaping so Hebrew field names in the (Airtable) error render as
    # \uXXXX and stay readable regardless of the browser charset.
    import json as _json
    return Response(
        content=_json.dumps(res, ensure_ascii=True),
        media_type="application/json",
        status_code=status_code,
    )


@app.get("/test-ai", response_class=JSONResponse)
async def test_ai():
    """Fire a single real AI call and report which provider responded. No auth required."""
    from .engine import simple_router as _sr
    t0 = time.time()
    try:
        result = await _sr._call_ai(
            system="You are a test assistant. Reply with exactly: OK",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=100,
            api_key=config.ANTHROPIC_API_KEY,
            timeout=20.0,
        )
        elapsed = round(time.time() - t0, 2)
        return {
            "ok": True,
            "provider_used": _ROUTER_DIAG.get("last_ai_provider"),
            "response": result.strip()[:50],
            "elapsed_s": elapsed,
            "openrouter_key_set": _ROUTER_DIAG.get("openrouter_key_set"),
            "openrouter_failures": _ROUTER_DIAG.get("openrouter_failures", 0),
            "last_openrouter_error": _ROUTER_DIAG.get("last_openrouter_error"),
        }
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        return JSONResponse({
            "ok": False,
            "error": str(exc)[:200],
            "elapsed_s": elapsed,
            "openrouter_key_set": _ROUTER_DIAG.get("openrouter_key_set"),
        }, status_code=500)


@app.get("/conversations", response_class=HTMLResponse)
async def conversations(test: str = "false", format: str = "html", admin: str = Query(default="")):
    if (denied := _check_admin(admin)):
        return denied
    is_test = test.lower() == "true"
    leads = _load_leads(is_test)
    entries = list(leads.values())

    if format == "json":
        return JSONResponse(leads)

    # ── Summary cards ─────────────────────────────────────────────────────────
    _STATUS_COLOR = {
        "הועבר לנציג":       "#e8f5e9",
        "סגירה בידידות":     "#e3f2fd",
        "נסגרה ללא מענה":    "#fff8e1",
    }
    _STATUS_BADGE = {
        "הועבר לנציג":       "#2e7d32",
        "סגירה בידידות":     "#1565c0",
        "נסגרה ללא מענה":    "#f57f17",
    }

    summary_cards = ""
    for lead in sorted(entries, key=lambda l: l.get("close_time", l.get("firstContact", "")), reverse=True):
        s = lead.get("conv_summary")
        if not s:
            continue
        phone_clean = lead["phone"].replace("@c.us", "")
        name = lead.get("full_name") or phone_clean
        reason = lead.get("close_reason", "—")
        close_dt = ""
        if lead.get("close_time"):
            try:
                close_dt = datetime.fromisoformat(lead["close_time"]).strftime("%d/%m/%Y %H:%M")
            except Exception:
                close_dt = lead["close_time"][:16]
        bg = _STATUS_COLOR.get(reason, "#fafafa")
        badge_color = _STATUS_BADGE.get(reason, "#666")
        summary_safe = s.replace("<", "&lt;").replace("\n", "<br>")
        summary_cards += f"""
  <div class="card" style="background:{bg}">
    <div class="card-header">
      <span class="name">{name}</span>
      <span class="phone">{phone_clean}</span>
      <span class="badge" style="background:{badge_color}">{reason}</span>
      <span class="dt">{close_dt}</span>
    </div>
    <div class="card-body">{summary_safe}</div>
  </div>"""

    # ── Message rows ──────────────────────────────────────────────────────────
    rows = ""
    for lead in entries:
        for m in lead.get("messages", []):
            is_bot = m["from"] == "bot"
            css = "bot" if is_bot else "customer"
            sender_label = "🤖 בוט" if is_bot else "👤 לקוח"
            text_safe = m["text"].replace("<", "&lt;")
            try:
                time_str = datetime.fromisoformat(m["time"]).strftime("%d/%m/%Y %H:%M")
            except Exception:
                time_str = m.get("time", "")[:16]
            rows += f'<tr class="{css}"><td>{lead["phone"].replace("@c.us","")}</td><td>{sender_label}</td><td style="white-space:pre-wrap">{text_safe}</td><td>{time_str}</td></tr>'

    total_msgs = sum(len(l.get("messages", [])) for l in entries)
    summarized = sum(1 for l in entries if l.get("conv_summary"))

    return f"""<!DOCTYPE html>
<html dir="rtl" lang="he">
<head>
  <meta charset="UTF-8">
  <title>שיחות בוט - דלתות מיכאל</title>
  <style>
    body {{ font-family: Arial, sans-serif; padding: 20px; background: #f0f2f5; }}
    h1 {{ color: #333; margin-bottom: 4px; }}
    h2 {{ color: #555; font-size: 16px; margin: 24px 0 10px; }}
    .meta {{ color: #888; font-size: 12px; margin-bottom: 16px; }}
    a {{ color: #075e54; }}
    .card {{ border-radius: 10px; padding: 14px 18px; margin-bottom: 12px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
    .card-header {{ display: flex; gap: 12px; align-items: center; margin-bottom: 8px; flex-wrap: wrap; }}
    .name {{ font-weight: bold; font-size: 15px; }}
    .phone {{ color: #555; font-size: 13px; }}
    .badge {{ color: white; padding: 2px 9px; border-radius: 12px; font-size: 12px; }}
    .dt {{ color: #888; font-size: 12px; margin-right: auto; }}
    .card-body {{ font-size: 14px; line-height: 1.7; color: #333; white-space: pre-wrap; }}
    table {{ border-collapse: collapse; width: 100%; background: white; border-radius: 8px;
             overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }}
    th {{ background: #075e54; color: white; padding: 10px 14px; text-align: right; }}
    td {{ padding: 8px 14px; border-bottom: 1px solid #eee; vertical-align: top; max-width: 400px; }}
    tr.bot td {{ background: #dcf8c6; }}
    tr.customer td {{ background: #fff; }}
    tr:hover td {{ opacity: 0.85; }}
  </style>
</head>
<body>
  <h1>שיחות בוט — דלתות מיכאל</h1>
  <p class="meta">{len(entries)} לידים | {total_msgs} הודעות | {summarized} סיכומים
    &nbsp;|&nbsp; <a href="/conversations?test=false">פרודקשן</a>
    &nbsp;|&nbsp; <a href="/conversations?test=true">טסט</a>
    &nbsp;|&nbsp; <a href="/conversations?format=json">JSON</a>
  </p>

  <h2>📋 סיכומי פניות</h2>
  {summary_cards or '<p style="color:#999;font-size:14px">אין סיכומים עדיין — יופיעו כאשר פניות ייסגרו.</p>'}

  <h2>💬 כל ההודעות</h2>
  <table>
    <thead><tr><th>מספר</th><th>שולח</th><th>הודעה</th><th>זמן</th></tr></thead>
    <tbody>{rows or '<tr><td colspan="4" style="text-align:center;color:#999">אין שיחות עדיין</td></tr>'}</tbody>
  </table>
</body>
</html>"""


@app.post("/inject-state", response_class=JSONResponse)
async def inject_state(request: Request, admin: str = Query(default="")):
    """Inject contact fields into an existing conversation state.
    Useful after a server restart wipes in-memory state mid-conversation.

    Body (JSON):
      sender   — phone number (with or without @c.us)
      full_name, phone, city, service_type, active_topics (list), preferred_contact_hours
      (all optional — only provided fields are updated)

    Usage: POST /inject-state?admin=<secret>
    """
    if (denied := _check_admin(admin)):
        return denied
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)

    sender_raw = body.get("sender", "")
    if not sender_raw:
        return JSONResponse({"ok": False, "error": "sender required"}, status_code=400)

    chat_id = sender_raw if sender_raw.endswith("@c.us") else f"{sender_raw}@c.us"

    # Load or create state — use existing or start with empty dict
    state = _router_conv_state.get(chat_id) or {}

    # Apply provided fields
    updatable = ("full_name", "phone", "city", "service_type", "preferred_contact_hours",
                 "active_topics", "entrance_scope", "entrance_style", "entrance_model",
                 "interior_project_type", "interior_quantity", "interior_style",
                 "interior_model", "mamad_type", "customer_gender")
    updated = {}
    for field in updatable:
        if field in body and body[field] is not None:
            state[field] = body[field]
            updated[field] = body[field]

    # Support explicit field clearing: "clear_fields": ["full_name", "phone", ...]
    for field in (body.get("clear_fields") or []):
        if field in updatable:
            state[field] = None
            updated[f"CLEARED:{field}"] = None

    _router_conv_state[chat_id] = state
    _save_conv_state()

    # Also persist in leads file
    leads = _load_leads(config.TEST_MODE)
    if chat_id not in leads:
        leads[chat_id] = {"phone": chat_id, "firstContact": datetime.utcnow().isoformat()}
    for field in ("full_name", "city", "service_type", "preferred_contact_hours"):
        if field in updated:
            leads[chat_id][field] = updated[field]
    if "phone" in updated:
        leads[chat_id]["callback_phone"] = updated["phone"]
    if "active_topics" in updated:
        leads[chat_id]["active_topics"] = updated["active_topics"]
    _save_leads(leads, config.TEST_MODE)

    logger.info("[ADMIN] State injected | sender=%s | fields=%s", chat_id, list(updated.keys()))
    return {"ok": True, "sender": chat_id, "updated_fields": updated, "state_snapshot": {
        k: state.get(k) for k in ("full_name", "phone", "city", "service_type",
                                   "active_topics", "preferred_contact_hours")
    }}


@app.get("/close-followup", response_class=JSONResponse)
async def close_followup(sender: str = Query(default=""), admin: str = Query(default="")):
    """Close the follow-up timer for a specific sender so no reminder is sent.
    Usage: /close-followup?sender=972535248428&admin=<secret>
    Sender can be with or without @c.us suffix.
    """
    if (denied := _check_admin(admin)):
        return denied
    if not sender:
        return JSONResponse({"ok": False, "error": "sender required"}, status_code=400)
    # Normalize — ensure @c.us suffix
    chat_id = sender if sender.endswith("@c.us") else f"{sender}@c.us"
    if chat_id in _followup:
        _followup[chat_id]["closed"] = True
        _save_followup()
        logger.info("[ADMIN] Follow-up closed manually | sender=%s", chat_id)
        return {"ok": True, "sender": chat_id, "action": "closed"}
    return {"ok": False, "sender": chat_id, "error": "sender not found in followup state"}


@app.post("/force-send-lead", response_class=JSONResponse)
async def force_send_lead(request: Request, admin: str = Query(default="")):
    """Force-send a specific lead to Google Sheets by phone number.
    Builds the row using the same code path as the real bot.
    Ignores sheets_sent guard so it can be used to fix/resend a specific lead.

    POST body: { "sender": "972XXXXXXXXX" }
    """
    if (denied := _check_admin(admin)):
        return denied
    body = await request.json()
    raw_sender = str(body.get("sender", "")).strip()
    if not raw_sender:
        return JSONResponse({"ok": False, "error": "sender required"}, status_code=400)

    # Normalise: accept with or without @c.us
    chat_id = raw_sender if raw_sender.endswith("@c.us") else raw_sender + "@c.us"

    leads = _load_leads(config.TEST_MODE)
    lead = leads.get(chat_id)
    if not lead:
        return JSONResponse({"ok": False, "error": f"Lead not found: {chat_id}"}, status_code=404)

    # Temporarily clear sheets_sent so _maybe_send_to_sheets won't skip it
    was_sent = lead.pop("sheets_sent", None)
    try:
        await _maybe_send_to_sheets(lead, {"handoff_to_human": True}, config.TEST_MODE)
        result_flag = lead.get("sheets_sent", False)
    except Exception as exc:
        if was_sent:
            lead["sheets_sent"] = was_sent
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    if result_flag:
        _save_leads(leads, config.TEST_MODE)
        return {"ok": True, "sender": chat_id, "full_name": lead.get("full_name"),
                "phone": lead.get("callback_phone"), "city": lead.get("city"),
                "firstContact": lead.get("firstContact"),
                "contact_collected_at": lead.get("contact_collected_at"),
                "datetime_sent": _utc_iso_to_il(
                    lead.get("contact_collected_at") or lead.get("firstContact") or datetime.utcnow().isoformat()
                )}
    else:
        if was_sent:
            lead["sheets_sent"] = was_sent
        return JSONResponse({"ok": False, "error": "Lead incomplete — missing full_name, callback_phone, or city"}, status_code=422)


@app.get("/backfill-incomplete-leads", response_class=JSONResponse)
async def backfill_incomplete_leads(admin: str = Query(default="")):
    """
    One-shot backfill: scan conversations from the last 24 hours and send
    incomplete leads to Sheets for manual follow-up.

    Criteria for inclusion:
      • firstContact within last 24 hours
      • Last bot activity > 2 hours ago
      • At least one topic detected
      • Complete lead NOT already sent (sheets_sent=False)
      • Partial lead NOT already sent (partial_lead_sent=False)
    """
    if (denied := _check_admin(admin)):
        return denied
    if not config.GOOGLE_SHEETS_WEBHOOK_URL:
        return JSONResponse({"ok": False, "error": "GOOGLE_SHEETS_WEBHOOK_URL not set"}, status_code=400)

    now         = time.time()
    cutoff_24h  = now - 24 * 3600
    cutoff_2h   = now -  2 * 3600

    leads      = _load_leads(config.TEST_MODE)
    processed  = []
    skipped    = []

    # All candidate senders: from leads file + active conv history in memory
    candidates = set(leads.keys()) | set(_conv_history.keys())

    for sender in candidates:
        lead_rec   = leads.get(sender, {})
        conv_state = _router_conv_state.get(sender, {})

        # Filter: only last 24 hours (based on firstContact)
        first_contact_str = lead_rec.get("firstContact", "")
        try:
            first_contact_ts = datetime.fromisoformat(first_contact_str).timestamp()
        except Exception:
            first_contact_ts = 0.0
        if first_contact_ts < cutoff_24h:
            skipped.append({"sender": sender[-10:], "reason": "older than 24h"})
            continue

        # Filter: already in Sheets
        if lead_rec.get("sheets_sent") or lead_rec.get("partial_lead_sent"):
            skipped.append({"sender": sender[-10:], "reason": "already in sheets"})
            continue

        # Filter: at least one topic detected
        active_topics = conv_state.get("active_topics") or []
        if not active_topics:
            skipped.append({"sender": sender[-10:], "reason": "no topics detected"})
            continue

        # Filter: last bot activity > 2 hours ago
        followup_state = _followup.get(sender, {})
        last_activity  = followup_state.get("last_bot_time") or first_contact_ts
        if last_activity > cutoff_2h:
            skipped.append({"sender": sender[-10:], "reason": "activity < 2h ago"})
            continue

        # Eligible — send partial lead to Sheets
        try:
            await _send_incomplete_lead_to_sheets(sender, config.TEST_MODE)
            processed.append({
                "sender": sender[-10:],
                "topics": active_topics,
                "name":   conv_state.get("full_name") or "",
            })
            logger.info("[BACKFILL] Sent | sender=%s | topics=%s", sender, active_topics)
        except Exception as exc:
            skipped.append({"sender": sender[-10:], "reason": f"error: {exc}"})
            logger.error("[BACKFILL_ERR] sender=%s | %s", sender, exc)

    return JSONResponse({
        "ok":        True,
        "sent":      len(processed),
        "skipped":   len(skipped),
        "processed": processed,
        "skip_log":  skipped,
    })
