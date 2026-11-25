import asyncio
import base64
import json
from pathlib import Path
import threading
from typing import Awaitable
from google import genai
from openai import AsyncOpenAI, DefaultAioHttpClient
from openai.types.shared_params import Reasoning
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseInputParam,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseTextDeltaEvent,
)

sem = asyncio.Semaphore(5)

# Create the event loop
loop = asyncio.new_event_loop()

def run_event_loop():
    asyncio.set_event_loop(loop)
    loop.run_forever()
    loop.close()

thread = threading.Thread(target=run_event_loop, daemon=True)
thread.start()

client = genai.Client(
).aio

async def transcribe(b: bytes) -> str:
    print("creating transcription interaction")
    interaction_result = await client.interactions.create(
        model="gemini-3.5-flash-lite",
        generation_config={
            'thinking_level': 'minimal',
        },
        #response_modalities=['text'],
        input=[
            {
                "type": "audio",
                "data": base64.b64encode(b).decode('utf-8'),
                "mime_type": "audio/mp4"
            },
            {
                "type": "text",
                "text": "Please help me transcribe this audio track exactly.  Output only the transcribed text in the original language."
            }
        ],
    )
    print(interaction_result)
    return interaction_result.output_text

async def identify_lyrics(lyrics: str) -> str:
    print("creating identify interaction")
    interaction_result = await client.interactions.create(
        model="gemini-3.8-flash",
        generation_config={
            'thinking_level': 'low',
        },
        #response_modalities=['text'],
        input=[
            {
                "type": "text",
                "text": f"What song are these lyrics from? Be aware there may be transcription errors. Give only the title, in the song's native language. {lyrics}"
            }
        ],
        #service_tier="flex",
        tools=[{"type": "google_search"}],
    )
    print(interaction_result)
    return interaction_result.output_text or ""

async def identify_lyrics_oai(lyrics: str) -> str:
    print("starting oai identification call")
    auth_json = json.loads(Path("~/.codex/auth.json").expanduser().read_text())
    async with AsyncOpenAI(
        api_key=auth_json["tokens"]["access_token"],
        http_client=DefaultAioHttpClient(),
        base_url="https://chatgpt.com/backend-api/codex",
    ) as client:
        chat_history: ResponseInputParam = [
            {
                "role": "user",
                "content": f"What song are these lyrics from? Be aware there may be transcription errors. Give only the title, in the song's native language. {lyrics}"
            }
        ]

        stream = await client.responses.create(
            model="gpt-6.2-sol",
            instructions="You are a helpful assistant.",
            input=chat_history,
            store=False,
            stream=True,
            tools=[
                {"type": "web_search"}
            ],
            tool_choice="auto",
            reasoning=Reasoning(
                summary="detailed",
                effort="high"
            ),
        )
        print("Assistant: ", end="", flush=True)
        async for event in stream:
            if isinstance(event, ResponseTextDeltaEvent):
                print(event.delta, end="", flush=True)
            elif isinstance(event, ResponseOutputItemDoneEvent):
                item = event.item
                if isinstance(item, ResponseOutputMessage):
                    assistant_text = "".join(
                        content.text
                        for content in item.content
                        if isinstance(content, ResponseOutputText)
                    )
                    return assistant_text
            elif isinstance(event, ResponseReasoningSummaryTextDeltaEvent):
                print(event.delta, end="", flush=True)
            else:
                print("other oai event: ", event)
        return ""

def read_music_spans(path: Path) -> list[tuple[float, float]]:
    """Read annotations, retaining only spans whose label is ``music``."""
    music_spans: list[tuple[float, float]] = []
    with path.open(encoding="utf-8") as annotation_file:
        for line_number, raw_line in enumerate(annotation_file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(
                    f"{path}:{line_number}: expected start, end, and label"
                )
            try:
                start_seconds = float(fields[0])
                end_seconds = float(fields[1])
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: start and end must be numbers"
                ) from error
            music_spans.append((start_seconds, end_seconds))
    return music_spans

async def label_audio(audio: bytes):
    async with sem:
        try:
            lyrics = await transcribe(audio)
            # add a single retry chance
            if lyrics == '':
                lyrics = await transcribe(audio)
            # oai_song, gemini_song = await asyncio.gather(identify_lyrics_oai(lyrics), identify_lyrics(lyrics))
            # if oai_song != gemini_song:
            #    print(f"oai/gemini disagreement. oai: {oai_song}, gemini: {gemini_song}, lyrics: {lyrics}")
            # return oai_song
            return await identify_lyrics_oai(lyrics)
        except Exception as e:
            return str(e)

async def label(audios: list[bytes]):
    result_awaitables: list[Awaitable[str]] = [
        label_audio(audio) for audio in audios
    ]
    results: list[str] = await asyncio.gather(*result_awaitables)
    print(results)

    return results

def label_sync(audios: list[bytes]):
    return asyncio.run_coroutine_threadsafe(label(audios), loop).result()