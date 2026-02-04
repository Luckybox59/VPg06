import sys
sys.dont_write_bytecode = True

import os
from typing import List

from dotenv import load_dotenv
import telebot
from loguru import logger

from gptunnel_openai import get_openai_client, get_models
from haystack_agent import HaystackBotAgent
from logging_setup import setup_logging
from pinecone_memory_manager import PineconeMemoryManager
from tools.dog_breed_llm import dog_photo_with_breed_fact
from tools.http_client import get_http_session
from tools.url_utils import extract_first_url, is_probably_image_url


def _format_memories(matches) -> str:
    lines: List[str] = []
    for i, m in enumerate(matches, start=1):
        text = (m.metadata or {}).get("text", "")
        if not text:
            continue
        lines.append(f"{i}. ({m.score:.3f}) {text}")
    return "\n".join(lines).strip()


def main() -> None:
    load_dotenv()

    setup_logging()

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Missing env var: TELEGRAM_BOT_TOKEN")

    openai_client = get_openai_client()
    _chat_model, embedding_model = get_models()

    memory = PineconeMemoryManager(
        openai_client=openai_client,
        embedding_model=embedding_model,
        index_name=os.getenv("PINECONE_INDEX", "nemo"),
        namespace_prefix=os.getenv("PINECONE_NAMESPACE_PREFIX", "chat"),
        similarity_threshold=float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.85")),
        top_k=int(os.getenv("MEMORY_TOP_K", "3")),
    )

    agent = HaystackBotAgent()

    # Ensure Telegram polling doesn't die because of a broken system proxy.
    # We share the same requests session with tools.
    telebot.apihelper.SESSION = get_http_session()

    bot = telebot.TeleBot(token)

    @bot.message_handler(content_types=["text"])
    def on_text(message: telebot.types.Message) -> None:
        user_text = (message.text or "").strip()
        if not user_text:
            return

        chat_id = int(message.chat.id)
        user_id = int(message.from_user.id) if message.from_user else 0

        memory.upsert_message(chat_id=chat_id, user_id=user_id, text=user_text)
        """
        Достаём из Pinecone самые похожие записи долговременной памяти, чтобы добавить их в промпт.
        `MEMORY_TOP_K` — сколько максимум записей добавлять в промпт,
        `MEMORY_SIMILARITY_THRESHOLD` — порог, ниже которого запись отбрасывается.
        """
        prompt_top_k = int(os.getenv("MEMORY_TOP_K", "3"))
        prompt_min_score = float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.85"))
        matches = memory.search(
            chat_id=chat_id,
            query_text=user_text,
            top_k=prompt_top_k,
            min_score=prompt_min_score,
        )
        memories_block = _format_memories(matches)

        # If user sent a URL (likely an image), prefer the dog pipeline:
        # LLM identifies breed from image, TheDogAPI provides facts, send as one photo message.
        url = extract_first_url(user_text)
        if url and is_probably_image_url(url):
            try:
                action = dog_photo_with_breed_fact(image_url=url)
            except Exception as e:
                logger.exception("Dog pipeline error")
                bot.send_message(chat_id, f"Ошибка обработки картинки: {e}")
                return

            if action.get("type") == "photo" and action.get("photo_url"):
                bot.send_photo(chat_id, action["photo_url"], caption=action.get("caption", "") or "")
                return
            if action.get("type") == "text":
                bot.send_message(chat_id, str(action.get("text", "")).strip() or "Не смог обработать ссылку.")
                return

        try:
            action = agent.run(user_text=user_text, memories_block=memories_block)
        except Exception as e:
            logger.exception("Agent error")
            bot.send_message(chat_id, f"Ошибка агента: {e}")
            return

        if action.type == "photo" and action.photo_url:
            bot.send_photo(chat_id, action.photo_url, caption=action.caption or "")
            return

        bot.send_message(chat_id, (action.text or "").strip() or "Не смог сформировать ответ.")

    bot.infinity_polling(skip_pending=True)


if __name__ == "__main__":
    main()
