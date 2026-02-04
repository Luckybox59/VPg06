import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from tools.cat_facts import get_cat_fact
from tools.dog_breed import analyze_dog_from_image_url
from tools.weather import get_weather
from tools.url_utils import extract_first_url
from loguru import logger


@dataclass(frozen=True)
class BotAction:
    """
    Telegram-side action produced by the agent.
    """

    type: str  # "text" | "photo"
    text: Optional[str] = None
    photo_url: Optional[str] = None
    caption: Optional[str] = None


def _build_system_prompt_en() -> str:
    # Keep it short and strict: JSON-only output to simplify bot integration.
    return (
        "You are a Telegram assistant. You MUST answer the user in Russian.\n"
        "You can call tools to get facts about cats, get weather, or identify a dog breed from an image URL.\n"
        "\n"
        "Return ONLY a single JSON object (no markdown, no prose), in one of the forms:\n"
        '  {\"type\":\"text\",\"text\":\"...\"}\n'
        '  {\"type\":\"photo\",\"photo_url\":\"https://...\",\"caption\":\"...\"}\n'
        "\n"
        "Rules:\n"
        "- Even if tool outputs are in English, rewrite/translate them to Russian before returning.\n"
        "- If the user provides an URL that looks like an image, you MAY call the dog-breed tool.\n"
        "- If the dog-breed tool says it is not a dog / no breed recognized, return type=text.\n"
        "- For weather, ask the weather tool with a location string.\n"
        "- For cat facts, call the cat fact tool.\n"
        "- Use the provided long-term memory as additional context, but do not invent facts.\n"
    )


def _safe_json_loads(s: str) -> Dict[str, Any]:
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _extract_text_from_agent_result(res: Any) -> str:
    """
    Best-effort extraction across haystack Agent versions:
    - res["replies"] often contains list[ChatMessage]
    - res["replies"] / res["reply"] might also be plain strings
    - res may include "last_message" etc.
    """
    if isinstance(res, str):
        return res
    if not isinstance(res, dict):
        return str(res)

    # Common haystack shape: {"replies": [ChatMessage, ...], ...}
    replies = res.get("replies")
    if isinstance(replies, list) and replies:
        first = replies[0]
        if isinstance(first, str) and first.strip():
            return first
        if isinstance(first, dict):
            content = first.get("content")
            if isinstance(content, str) and content.strip():
                return content
            return str(first)
        text = getattr(first, "text", None)
        if isinstance(text, str) and text.strip():
            return text

    # Newer/alternative shape: {"last_message": ChatMessage, "messages": [ChatMessage, ...]}
    last_message = res.get("last_message")
    if last_message:
        if isinstance(last_message, str) and last_message.strip():
            return last_message
        if isinstance(last_message, dict):
            content = last_message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            return str(last_message)
        text = getattr(last_message, "text", None)
        if isinstance(text, str) and text.strip():
            return text

    msgs = res.get("messages")
    if isinstance(msgs, list) and msgs:
        # Prefer last assistant message if present; otherwise, last message.
        for m in reversed(msgs):
            text = getattr(m, "text", None)
            role = getattr(m, "role", None)
            # Some versions use ChatRole enum; compare by string as best-effort.
            if text and (str(role).lower().endswith("assistant") or str(role).lower() == "assistant"):
                if isinstance(text, str) and text.strip():
                    return text
        last = msgs[-1]
        text = getattr(last, "text", None)
        if isinstance(text, str) and text.strip():
            return text

    candidates = [
        res.get("reply"),
        res.get("replies"),
        res.get("content"),
        res.get("answer"),
        res.get("last_message"),
        res.get("result"),
        res.get("outputs"),
    ]
    for c in candidates:
        if not c:
            continue
        if isinstance(c, str):
            return c
        if isinstance(c, list) and c:
            first = c[0]
            # ChatMessage has .content
            content = getattr(first, "content", None)
            if isinstance(content, str) and content.strip():
                return content
            return str(first)
        # Some objects might have .content
        content = getattr(c, "content", None)
        if isinstance(content, str) and content.strip():
            return content

    return ""


def _describe_agent_result(res: Any) -> str:
    try:
        if isinstance(res, dict):
            keys = sorted(list(res.keys()))
            parts = [f"keys={keys}"]
            replies = res.get("replies")
            if isinstance(replies, list):
                parts.append(f"replies_len={len(replies)}")
                if replies:
                    parts.append(f"replies0_type={type(replies[0]).__name__}")
                    t = getattr(replies[0], "text", None)
                    if isinstance(t, str):
                        parts.append(f"replies0_text_prefix={t[:120]!r}")
            lm = res.get("last_message")
            if lm is not None:
                parts.append(f"last_message_type={type(lm).__name__}")
                t = getattr(lm, "text", None)
                if isinstance(t, str):
                    parts.append(f"last_message_text_prefix={t[:120]!r}")
            return " ".join(parts)
        return f"type={type(res).__name__} value_prefix={str(res)[:200]!r}"
    except Exception as e:
        return f"<describe_failed {e}>"

def tool_cat_fact() -> str:
    # Source fact might be English; normalize user-facing output to Russian.
    logger.info("Tool invoke: cat_fact")
    fact = get_cat_fact()
    return f"Факт о кошках: {fact}"


def tool_weather(location: str) -> str:
    logger.info("Tool invoke: weather location={!r}", location)
    return get_weather(location=location)


def tool_dog_breed_from_image_url(image_url: str) -> str:
    logger.info("Tool invoke: dog_breed_from_image_url image_url={!r}", image_url)
    # Return JSON string so the LLM can reliably use fields.
    return json.dumps(analyze_dog_from_image_url(image_url=image_url), ensure_ascii=False)


class HaystackBotAgent:
    """
    Haystack-based tool-calling agent.

    Notes:
    - Imports Haystack lazily so the project can be syntax-checked without installing deps.
    - Uses OpenAI-compatible endpoint (GPTunnel) via OpenAIChatGenerator.
    """

    def __init__(self) -> None:
        self._chat_model = os.getenv("CHAT_MODEL", "o4-mini")
        self._api_key = os.getenv("GPTUNNEL_API_KEY") or ""
        self._api_base_url = os.getenv("GPTUNNEL_BASE_URL", "https://gptunnel.ru/v1/")
        self._system_prompt = _build_system_prompt_en()

        if not self._api_key:
            raise RuntimeError("Missing env var: GPTUNNEL_API_KEY")

        self._agent = self._init_agent()

    def _init_agent(self) -> Any:
        try:
            # Haystack v2 style
            from haystack.components.agents import Agent  # type: ignore
            # OpenAIChatGenerator lives under haystack.components.generators.chat in haystack-ai>=2.x
            from haystack.components.generators.chat import OpenAIChatGenerator  # type: ignore
            from haystack.utils.auth import Secret  # type: ignore
            from haystack.tools import Tool  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Haystack import failed. Ensure `haystack-ai` is installed and compatible."
            ) from e

        generator = OpenAIChatGenerator(
            api_key=Secret.from_token(self._api_key),
            api_base_url=self._api_base_url,
            model=self._chat_model,
            tools_strict=True,
        )

        tools = [
            Tool(
                name="cat_fact",
                description="Get one random cat fact.",
                parameters={"type": "object", "properties": {}, "required": []},
                function=tool_cat_fact,
            ),
            Tool(
                name="weather",
                description="Get current weather and today's range for a location string.",
                parameters={
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
                function=tool_weather,
            ),
            Tool(
                name="dog_breed_from_image_url",
                description="Identify dog breed from an image URL. Returns JSON.",
                parameters={
                    "type": "object",
                    "properties": {"image_url": {"type": "string"}},
                    "required": ["image_url"],
                },
                function=tool_dog_breed_from_image_url,
            ),
        ]

        return Agent(
            chat_generator=generator,
            tools=tools,
            system_prompt=self._system_prompt,
        )

    def run(self, *, user_text: str, memories_block: str) -> BotAction:
        user_text = (user_text or "").strip()
        memories_block = (memories_block or "").strip()

        # Give the agent the raw user input and the memory context.
        # Also hint the extracted URL (if any) to reduce tool-call friction.
        url = extract_first_url(user_text) or ""
        user_payload = (
            f"Long-term memory:\n{memories_block or '(none)'}\n\n"
            f"User message:\n{user_text}\n\n"
            f"First URL (if any): {url or '(none)'}"
        )

        # Ask for JSON-only response. Some models respect OpenAI JSON mode;
        # Haystack Agent forwards generation kwargs to the generator.
        generation_kwargs = {"response_format": {"type": "json_object"}, "temperature": 0.2}

        # Haystack Agent expects Haystack ChatMessage objects (not raw dicts).
        from haystack.dataclasses import ChatMessage  # type: ignore

        messages = [ChatMessage.from_user(user_payload)]

        res = self._agent.run(messages=messages, generation_kwargs=generation_kwargs)

        raw = _extract_text_from_agent_result(res).strip()
        if not raw:
            logger.warning("Empty agent reply. {}", _describe_agent_result(res))
            return BotAction(type="text", text="Не смог сформировать ответ.")

        obj = _safe_json_loads(raw)
        if not obj:
            logger.warning("Agent returned non-JSON: {}", raw[:500])
            # Fallback: show raw text to user, but keep it Russian-only requirement.
            return BotAction(type="text", text=raw)
        t = str(obj.get("type", "text")).strip().lower()

        if t == "photo":
            photo_url = str(obj.get("photo_url", "")).strip() or None
            caption = str(obj.get("caption", "")).strip() or None
            if not photo_url:
                # Fallback to text if malformed.
                return BotAction(type="text", text="Не смог сформировать ответ с картинкой.")
            return BotAction(type="photo", photo_url=photo_url, caption=caption or "")

        text = str(obj.get("text", "")).strip()
        return BotAction(type="text", text=text or "Не смог сформировать ответ.")
