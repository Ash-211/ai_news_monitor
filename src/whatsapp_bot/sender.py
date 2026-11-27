"""
sender.py — WhatsApp message sender via Twilio WhatsApp API or Meta Cloud API.

Automatically uses Twilio if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN are set,
otherwise falls back to Meta's WhatsApp Business Cloud API.

Twilio environment variables:
    TWILIO_ACCOUNT_SID    – Twilio Account SID
    TWILIO_AUTH_TOKEN     – Twilio Auth Token
    TWILIO_WHATSAPP_FROM  – Sandbox/sender number (default: whatsapp:+14155238886)

Meta environment variables (fallback):
    WHATSAPP_TOKEN        – Permanent access token from Meta Developer dashboard.
    WHATSAPP_PHONE_ID     – Phone number ID from the WhatsApp Business API setup.
"""

import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("whatsapp_bot.sender")

# Twilio config
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
TWILIO_WHATSAPP_FROM = os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886").strip()

# Meta fallback config
GRAPH_API_VERSION = "v21.0"
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "").strip()
WHATSAPP_PHONE_ID = os.getenv("WHATSAPP_PHONE_ID", "").strip()
BASE_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{WHATSAPP_PHONE_ID}/messages"


def _use_twilio() -> bool:
    return bool(TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN)


def _format_twilio_number(number: str) -> str:
    num = number.strip()
    if num.startswith("whatsapp:"):
        return num
    if not num.startswith("+"):
        num = f"+{num}"
    return f"whatsapp:{num}"


async def send_whatsapp_message(to: str, body: str, reply_collector: list = None) -> dict:
    """
    Send a plain-text WhatsApp message to a recipient via TwiML collector, Twilio REST, or Meta.
    """
    if reply_collector is not None:
        reply_collector.extend(_split_message(body, 1550))
        return {"status": "collected_for_twiml"}
    if _use_twilio():
        return await _send_via_twilio(to, body)
    return await _send_via_meta(to, body)


async def _send_via_twilio(to: str, body: str) -> dict:
    url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}/Messages.json"
    from_num = _format_twilio_number(TWILIO_WHATSAPP_FROM or "+14155238886")
    to_num = _format_twilio_number(to)

    # Twilio WhatsApp limit is 1600 characters per message
    chunks = _split_message(body, 1550)
    last_response = {}

    async with httpx.AsyncClient(timeout=30.0) as client:
        for idx, chunk in enumerate(chunks, start=1):
            try:
                resp = await client.post(
                    url,
                    auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN),
                    data={"From": from_num, "To": to_num, "Body": chunk},
                )
                last_response = resp.json()
                if resp.status_code not in (200, 201):
                    logger.error("⚠️ Twilio API error (status %s): %s", resp.status_code, last_response)
                else:
                    logger.info("✅ Twilio message sent to %s (chunk %d/%d)", to_num, idx, len(chunks))
            except httpx.HTTPError as e:
                logger.exception("❌ HTTP error sending Twilio WhatsApp message: %s", e)
                return {"error": str(e)}

    return last_response


async def _send_via_meta(to: str, body: str) -> dict:
    if not WHATSAPP_TOKEN or not WHATSAPP_PHONE_ID:
        logger.error("❌ Neither Twilio nor Meta WhatsApp credentials are configured.")
        return {"error": "WhatsApp credentials not configured."}

    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }

    # Meta WhatsApp has a 4096 character limit per message.
    chunks = _split_message(body, 4096)

    last_response = {}
    async with httpx.AsyncClient(timeout=30.0) as client:
        for idx, chunk in enumerate(chunks, start=1):
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to.replace("whatsapp:", "").lstrip("+"),
                "type": "text",
                "text": {"preview_url": True, "body": chunk},
            }

            try:
                resp = await client.post(BASE_URL, headers=headers, json=payload)
                last_response = resp.json()

                if resp.status_code != 200:
                    logger.error(
                        "⚠️ WhatsApp API error (status %s): %s",
                        resp.status_code,
                        last_response,
                    )
                else:
                    logger.info("✅ Message sent to %s (chunk %d/%d)", to, idx, len(chunks))

            except httpx.HTTPError as e:
                logger.exception("❌ HTTP error sending WhatsApp message: %s", e)
                return {"error": str(e)}

    return last_response


async def send_interactive_buttons(
    to: str, body: str, buttons: list, header: str = None, footer: str = None, reply_collector: list = None
) -> dict:
    if reply_collector is not None or _use_twilio():
        cmd_map = {
            "more_news": "more",
            "show_categories": "categories",
            "show_help": "help",
        }
        options = "  •  ".join(
            f"*{cmd_map.get(btn['id'], btn['title'])}*" for btn in buttons[:3]
        )
        msg = f"{body}\nReply with: {options}"
        return await send_whatsapp_message(to, msg, reply_collector=reply_collector)

    if not WHATSAPP_TOKEN or not WHATSAPP_PHONE_ID:
        logger.error("❌ WHATSAPP_TOKEN or WHATSAPP_PHONE_ID not set in environment.")
        return {"error": "WhatsApp credentials not configured."}

    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }

    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "interactive",
        "interactive": {
            "type": "button",
            "body": {"text": body},
            "footer": {"text": footer or "Powered by DailyNewsAI"},
            "action": {
                "buttons": [
                    {"type": "reply", "reply": {"id": btn["id"], "title": btn["title"]}}
                    for btn in buttons[:3]
                ]
            }
        }
    }
    if header:
        payload["interactive"]["header"] = {"type": "text", "text": header}

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(BASE_URL, headers=headers, json=payload)
            response_json = resp.json()
            if resp.status_code != 200:
                logger.error("⚠️ WhatsApp API error (status %s): %s", resp.status_code, response_json)
            else:
                logger.info("✅ Interactive buttons sent to %s", to)
            return response_json
        except httpx.HTTPError as e:
            logger.exception("❌ HTTP error sending WhatsApp interactive buttons: %s", e)
            return {"error": str(e)}


async def send_interactive_list(
    to: str, body: str, button_text: str, sections: list, header: str = None, footer: str = None, reply_collector: list = None
) -> dict:
    if reply_collector is not None or _use_twilio():
        lines = []
        if header:
            lines.append(f"*{header}*\n")
        lines.append(body)
        for sec in sections:
            for idx, row in enumerate(sec.get("rows", []), start=1):
                desc = f" ({row['description']})" if row.get("description") else ""
                lines.append(f"{idx}. *{row['title']}*{desc}")
        lines.append("\n_Reply with:_ *category <name>* (e.g. `category World`)")
        return await send_whatsapp_message(to, "\n".join(lines), reply_collector=reply_collector)

    if not WHATSAPP_TOKEN or not WHATSAPP_PHONE_ID:
        logger.error("❌ WHATSAPP_TOKEN or WHATSAPP_PHONE_ID not set in environment.")
        return {"error": "WhatsApp credentials not configured."}

    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }

    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "interactive",
        "interactive": {
            "type": "list",
            "body": {"text": body},
            "footer": {"text": footer or "Powered by DailyNewsAI"},
            "action": {
                "button": button_text,
                "sections": sections
            }
        }
    }
    if header:
        payload["interactive"]["header"] = {"type": "text", "text": header}

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(BASE_URL, headers=headers, json=payload)
            response_json = resp.json()
            if resp.status_code != 200:
                logger.error("⚠️ WhatsApp API error (status %s): %s", resp.status_code, response_json)
            else:
                logger.info("✅ Interactive list sent to %s", to)
            return response_json
        except httpx.HTTPError as e:
            logger.exception("❌ HTTP error sending WhatsApp interactive list: %s", e)
            return {"error": str(e)}


def _split_message(text: str, max_len: int) -> list[str]:
    """
    Split a long message into chunks that fit within WhatsApp's character limit.
    Tries to split on newlines to preserve formatting.
    """
    if len(text) <= max_len:
        return [text]

    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break

        # Try to split at the last newline before the limit
        split_at = text.rfind("\n", 0, max_len)
        if split_at == -1 or split_at < max_len // 2:
            # No good newline found, split at a space
            split_at = text.rfind(" ", 0, max_len)
        if split_at == -1:
            # No space found either, hard-split
            split_at = max_len

        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")

    return chunks
