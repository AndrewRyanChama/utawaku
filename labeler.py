import asyncio
import base64
from pathlib import Path
import threading
import time
from google import genai
import sys

from inference_span_cleanup import TimeSpan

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

async def identify(p: Path):
    print("creating interaction")
    interaction_result = await client.interactions.create(
        model="gemini-3.5-flash-lite",
        generation_config={
            'thinking_level': 'high',
        },
        response_modalities=['text'],
        input=[
            {
                "type": "audio",
                "data": base64.b64encode(p.read_bytes()).decode('utf-8'),
                "mime_type": "audio/mp3"
            },
            {
                "type": "text",
                "text": "What song is this covering?  Give only the title, in the song's native language."
            }
        ],
        tools=[{"type": "google_search"}],
    )
    print(interaction_result)
    return interaction_result.output_text

async def transcribe(b: bytes) -> str:
    print("creating transcription interaction")
    interaction_result = await client.interactions.create(
        model="gemini-3.5-flash-lite",
        generation_config={
            'thinking_level': 'minimal',
        },
        response_modalities=['text'],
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

async def identify_lyrics(lyrics: str):
    print("creating identify interaction")
    interaction_result = await client.interactions.create(
        model="gemini-3.8-flash",
        generation_config={
            'thinking_level': 'low',
        },
        response_modalities=['text'],
        input=[
            {
                "type": "text",
                "text": f"What song song are these lyrics from? Be aware there may be transcription errors. Give only the title, in the song's native language. {lyrics}"
            }
        ],
        #service_tier="flex",
        tools=[{"type": "google_search"}],
    )
    print(interaction_result)
    return interaction_result.output_text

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

async def label(audios: list[bytes]):
    results: list[str] = []
    for audio in audios:
        lyrics = await transcribe(audio)
        results.append(await identify_lyrics(lyrics))
    print(results)

    return results

def label_sync(audios: list[bytes]):
    return asyncio.run_coroutine_threadsafe(label(audios), loop).result()