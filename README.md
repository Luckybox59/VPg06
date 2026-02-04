# Telegram чат-бот с долговременной памятью (Pinecone)

Проект: телеграм‑бот на `pyTelegramBotAPI`, который сохраняет сообщения в Pinecone как “долговременную память” и подмешивает похожие записи в промпт модели.

## Как это работает

1. Каждое входящее сообщение превращается в embedding.
2. По embedding делается поиск в Pinecone по cosine similarity.
3. Если лучший матч `< MEMORY_SIMILARITY_THRESHOLD` — создаётся новая запись.
4. Если лучший матч `>= MEMORY_SIMILARITY_THRESHOLD` — запись обновляется (upsert).
5. Для ответа в LLM подмешиваются до `MEMORY_TOP_K` записей, у которых `score >= MEMORY_SIMILARITY_THRESHOLD`.

Индекс Pinecone по умолчанию: `nemo`.

## Установка

```bash
pip install -r requirements.txt
```

## Настройка

1. Скопируй `.env.example` в `.env` и заполни значения.
2. Убедись, что в Pinecone создан индекс `nemo`:
   - метрика: cosine
   - размерность: должна совпадать с размерностью выбранной модели эмбеддингов (`EMBEDDING_MODEL`)

## Запуск

```bash
python telegram_bot.py
```

## Переменные окружения

Обязательные:
- `TELEGRAM_BOT_TOKEN`
- `GPTUNNEL_API_KEY`
- `PINECONE_API_KEY`

Ключевые для памяти:
- `MEMORY_SIMILARITY_THRESHOLD` — порог “новое vs обновить”
- `MEMORY_TOP_K` — сколько записей искать/передавать в промпт

Инструменты (tools) + Haystack агент:
- `THEDOGAPI_API_KEY` — ключ TheDogAPI для определения породы собаки по картинке (нужен для dog tool)
- `THEDOGAPI_BASE_URL` — база TheDogAPI (по умолчанию `https://api.thedogapi.com/v1`)
- `CATFACT_API_BASE_URL` — база catfact.ninja (по умолчанию `https://catfact.ninja`)
- `OPEN_METEO_BASE_URL` — база Open-Meteo forecast (по умолчанию `https://api.open-meteo.com/v1`)
- `OPEN_METEO_GEOCODING_BASE_URL` — база Open-Meteo geocoding (по умолчанию `https://geocoding-api.open-meteo.com/v1`)

## Примеры запросов

- “дай факт о кошках”
- “погода в Москве”
- отправь URL на картинку с собакой (бот попытается определить породу и отправит фото + подпись одним сообщением)

## Логи

В логах видно, когда память создаётся/обновляется:
- `Pinecone memory NEW ...`
- `Pinecone memory UPDATE ...`
