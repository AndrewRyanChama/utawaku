import hmac
import io
import json
import re
import sqlite3
import threading
from functools import wraps
from pathlib import Path
import time
from typing import Any, Callable, Optional, ParamSpec, TypeVar
from urllib.parse import parse_qs, urlsplit

import av
from flask import Flask, render_template, request, redirect, send_file, url_for, abort
from flask.typing import ResponseReturnValue
from werkzeug.datastructures import WWWAuthenticate

from inference_span_cleanup import TimeSpan, optimize_spans
from inference_classifier import Classifier

import yt_dlp

from labeler import label_sync

DATABASE_PATH = Path("database.db")

app = Flask(__name__)
config = json.loads(Path("config.json").read_text(encoding="utf-8"))
app.config["ADMIN_API_SECRET"] = config.get("auth_token")
app.config["ADMIN_USERNAME"] = config.get("username")
app.config["ADMIN_PASSWORD"] = config.get("password")

classifier = Classifier(
    "/Users/azhao/development/musiclassifier/artifacts/tcn-1000-128-expand4-faketrain2-epoch15-finetune-epoch2",
    "cpu",
)

P = ParamSpec("P")
R = TypeVar("R", bound=ResponseReturnValue)


def require_admin_api_auth(
    view: Callable[P, R],
) -> Callable[P, R]:
    @wraps(view)
    def authenticated_view(*args: P.args, **kwargs: P.kwargs) -> R:
        auth = request.authorization

        if auth is None or auth.type.lower() != "bearer" or auth.token is None:
            abort(401)

        configured_secret = app.config.get(
            "ADMIN_API_SECRET"
        )  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        if configured_secret is None or not isinstance(configured_secret, str):
            abort(500)
        if not hmac.compare_digest(auth.token, configured_secret):
            abort(403)

        return view(*args, **kwargs)

    return authenticated_view


def require_admin_basic_auth(
    view: Callable[P, R],
) -> Callable[P, R]:
    @wraps(view)
    def authenticated_view(*args: P.args, **kwargs: P.kwargs) -> R:
        auth = request.authorization
        if (
            not auth
            or auth.type.lower() != "basic"
            or auth.username is None
            or auth.password is None
        ):
            abort(
                401,
                www_authenticate=WWWAuthenticate(
                    "basic",
                    {"realm": "Admin Area"},
                ),
            )

        admin_username = app.config.get(
            "ADMIN_USERNAME"
        )  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        admin_password = app.config.get(
            "ADMIN_PASSWORD"
        )  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

        if admin_username is None or not isinstance(admin_username, str):
            abort(500)
        if admin_password is None or not isinstance(admin_password, str):
            abort(500)

        if not hmac.compare_digest(
            auth.username, admin_username
        ) or not hmac.compare_digest(auth.password, admin_password):
            abort(
                401,
                www_authenticate=WWWAuthenticate(
                    "basic",
                    {"realm": "Admin Area"},
                ),
            )

        return view(*args, **kwargs)

    return authenticated_view


# DB Helpers


def get_video(id: str) -> Optional[tuple[str, int, str, int]]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT title, timestamp, name, downloaded
            FROM videos
            LEFT JOIN channels
            ON videos.channel_id = channels.id 
            WHERE videos.id = ?
            """,
            (id,),
        ).fetchone()


# TODO videos for channel
def get_videos() -> list[tuple[str, str, int, str, str]]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT videos.id, title, timestamp, name, channels.id
            FROM videos
            LEFT JOIN channels
            ON videos.channel_id = channels.id 
            ORDER BY timestamp DESC
            """,
        ).fetchall()


def insert_video(video_id: str) -> None:
    with sqlite3.connect(DATABASE_PATH) as con:
        con.execute(
            """
            INSERT INTO videos (id)
            VALUES (?)
            ON CONFLICT(id) DO NOTHING
            """,
            (video_id,),
        )


def save_downloaded_data(id: str, sanitized_info: dict[str, Any]) -> None:
    with sqlite3.connect(DATABASE_PATH) as con:
        con.execute(
            """
            UPDATE videos
            SET downloaded = TRUE, channel_id = ?, title = ?, timestamp = ?
            WHERE id = ?
            """,
            (
                sanitized_info["channel_id"],
                sanitized_info["title"],
                sanitized_info["release_timestamp"],
                id,
            ),
        )
        con.execute(
            """
            INSERT INTO channels (id, name)
            VALUES (?, ?)
            ON CONFLICT DO UPDATE SET name = ?
            """,
            (
                sanitized_info["channel_id"],
                sanitized_info["channel"],
                sanitized_info["channel"],
            ),
        )
        con.execute(
            """
            INSERT INTO video_info (id, info)
            VALUES (?, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            (id, json.dumps(sanitized_info)),
        )


def insert_segments(
    video_id: str, segments: list[tuple[TimeSpan, bytes, str]], timestamp: int
):
    query_str = """
        INSERT INTO video_segments (video_id, start_seconds, end_seconds, title, timestamp)
        VALUES
        """ + ",\n".join(["(?, ?, ?, ?, ?)"] * len(segments))
    query_params: list[str | float] = []
    for segment in segments:
        query_params.extend(
            [
                video_id,
                segment[0].start_seconds,
                segment[0].end_seconds,
                segment[2],
                timestamp,
            ]
        )
    with sqlite3.connect(DATABASE_PATH) as con:
        con.execute(query_str, query_params)
        con.execute(
            """
            UPDATE videos
            SET segmented = TRUE
            WHERE id = ?
            """,
            (video_id,),
        )


def get_video_segments(video_id: str) -> list[tuple[float, float, str, str, int]]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT start_seconds, end_seconds, title, artist, id
            FROM video_segments
            WHERE video_id = ?
            ORDER BY start_seconds ASC
            """,
            (video_id,),
        ).fetchall()


def get_segments(
    title: Optional[str], channel_id: Optional[str]
) -> list[tuple[str, str, str, int, str, str, float, int]]:
    conditions: list[str] = []
    condition_values: list[str] = []
    if channel_id is not None:
        conditions.append("channels.id = ?")
        condition_values.append(channel_id)
    if title is not None:
        conditions.append("video_segments.title = ? COLLATE NOCASE")
        condition_values.append(title)

    if channel_id is not None:
        with sqlite3.connect(DATABASE_PATH) as con:
            # QUERY PLAN: find all the videos from the channel in sorted order, then pull the tracks and filter
            return con.execute(
                f"""
                SELECT video_segments.title, videos.title, channels.name, videos.timestamp, channels.id, videos.id, video_segments.start_seconds, video_segments.id
                FROM video_segments
                JOIN videos ON video_segments.video_id = videos.id
                JOIN channels on videos.channel_id = channels.id
                WHERE {' AND '.join(conditions)}
                ORDER BY videos.timestamp DESC, videos.id, start_seconds ASC
                """,
                condition_values,
            ).fetchall()
    elif title is not None:
        with sqlite3.connect(DATABASE_PATH) as con:
            # QUERY PLAN: Find all the tracks with the title and scan by timestamp and filter
            return con.execute(
                f"""
                SELECT video_segments.title, videos.title, channels.name, videos.timestamp, channels.id, videos.id, video_segments.start_seconds, video_segments.id
                FROM video_segments
                JOIN videos ON video_segments.video_id = videos.id
                JOIN channels on videos.channel_id = channels.id
                WHERE {' AND '.join(conditions)}
                ORDER BY video_segments.timestamp DESC, videos.id, start_seconds ASC
                """,
                condition_values,
            ).fetchall()
    else:
        with sqlite3.connect(DATABASE_PATH) as con:
            # QUERY PLAN: scan videos by timestamp then pull tracks
            return con.execute(
                """
                SELECT video_segments.title, videos.title, channels.name, videos.timestamp, channels.id, videos.id, video_segments.start_seconds, video_segments.id
                FROM video_segments
                JOIN videos ON video_segments.video_id = videos.id
                JOIN channels on videos.channel_id = channels.id
                ORDER BY videos.timestamp DESC, videos.id, start_seconds ASC
                """,
                condition_values,
            ).fetchall()


def get_segment(id: str) -> tuple[str, float, float, str]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT video_id, start_seconds, end_seconds, title
            FROM video_segments
            WHERE id = ?
            """,
            (id,),
        ).fetchone()


LIKE_ESCAPE = str.maketrans(
    {
        "!": "!!",
        "%": "!%",
        "_": "!_",
    }
)


def search_channels(channel_name: str) -> Optional[tuple[str]]:
    if not channel_name or "\x00" in channel_name:
        return None
    prefix = channel_name.translate(LIKE_ESCAPE)
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT id
            FROM channels
            WHERE name LIKE ? ESCAPE '!'
            LIMIT 1
            """,
            (f"{prefix}%",),
        ).fetchone()


def search_titles(title: str) -> Optional[tuple[str]]:
    if not title or "\x00" in title:
        return None
    prefix = title.translate(LIKE_ESCAPE)
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT title
            FROM video_segments
            WHERE title LIKE ? ESCAPE '!'
            LIMIT 1
            """,
            (f"{prefix}%",),
        ).fetchone()


# Helpers


def audio_path(video_id: str):
    return (Path("data") / "audio" / video_id).with_suffix(".m4a")


def validate_video_id(video_id: str):
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id) is None:
        abort(400, "that's not a real video id")


def download_video(video_id: str) -> None:
    url = f"https://www.youtube.com/watch?v={video_id}"
    ytdl_output_path = audio_path(video_id)
    release_timestamp: int = 0

    existing_video = get_video(video_id)
    if existing_video is None or existing_video[3] != 1:

        def match_filter(info, *, incomplete=False):
            if incomplete:
                return
            if info["live_status"] not in {"post_live", "was_live"}:
                return "Not a finished livestream"
            title = info["title"].lower()
            if not any(
                s in title for s in ("歌", "カラオケ", "からおけ", "karaoke", "utawaku")
            ):
                return "Likely not a karaoke stream"
            return None

        ydl_opts = {
            "format": "bestaudio[ext=m4a]",
            "outtmpl": str(ytdl_output_path),
            # TEMP FOR NOW
            "js_runtimes": {"node": {"path": "/opt/homebrew/bin/node"}},
            "remote_components": {"ejs:github"},
            "writethumbnail": True,
            "verbose": True,
            "match_filter": match_filter,
            "break_on_reject": True,
            "cookiesfrombrowser": ("firefox",),
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "m4a",
                },
                {
                    "key": "FFmpegMetadata",
                    "add_metadata": True,
                    "add_chapters": False,
                },
                {
                    "key": "EmbedThumbnail",
                },
            ],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url)
            sanitized_info = ydl.sanitize_info(info)
            save_downloaded_data(video_id, sanitized_info)
            release_timestamp = sanitized_info["release_timestamp"]
    else:
        release_timestamp = existing_video[1]

    # TODO: check for segmentation status in db and skip
    print("loading waveform")
    waveform = classifier.load_audio(ytdl_output_path)
    print("loaded waveform")
    predictions = classifier.predict(waveform)
    duration = waveform.numel() / classifier.sample_rate
    print(
        f"Loaded {duration:.3f}s at {classifier.sample_rate} Hz; "
        f"generated {predictions.numel()} predictions "
        f"({classifier.window_samples} samples each)."
    )

    duration = waveform.numel() / classifier.sample_rate
    cleaned = optimize_spans(
        predictions.numpy(),
        classifier.music_id,
        duration,
        classifier.window_samples / classifier.sample_rate,
    )

    print(f"got the cleaned, result: {cleaned}")

    print(f"Splitting m4a up in memory")

    src = av.open(ytdl_output_path)
    in_stream = src.streams.audio[0]

    current_span = None
    spans = list(cleaned.spans)
    segment_start_dts = 0
    split_audio: list[tuple[TimeSpan, bytes]] = []

    for packet in src.demux(in_stream):
        if packet.dts is None or packet.pts is None:
            continue

        # Original input timestamp, before rebasing.
        t = float(packet.pts * packet.time_base)

        # music span starts, create a new output buffer and stuff
        if current_span is None and spans and t >= spans[0].start_seconds:
            current_span = spans.pop(0)
            buffer = io.BytesIO()
            dst = av.open(buffer, "w", format="mp4")
            out_stream = dst.add_stream_from_template(in_stream)
            segment_start_dts = packet.dts

            # middle of span, mux it
            packet.dts -= segment_start_dts
            packet.pts -= segment_start_dts

            packet.stream = out_stream
            dst.mux(packet)
        elif current_span is not None:
            # music span ends
            if t > current_span.end_seconds:
                dst.close()
                split_audio.append((current_span, buffer.getvalue()))
                current_span = None
            else:
                # middle of span, mux it
                packet.dts -= segment_start_dts
                packet.pts -= segment_start_dts

                packet.stream = out_stream
                dst.mux(packet)
        # current_span == None -> NOP
    src.close()

    labeled_segments = [
        (*item, label)
        for item, label in zip(
            split_audio, label_sync([audio_bytes for _, audio_bytes in split_audio])
        )
    ]
    merged_segments: list[tuple[TimeSpan, bytes, str]] = []
    if len(labeled_segments) > 0:
        segment_iter = iter(labeled_segments)
        previous = next(segment_iter)
        for segment in segment_iter:
            # are the segments very close together?
            if (
                segment[2] == previous[2]
                and segment[0].start_seconds <= previous[0].end_seconds + 60
            ):
                print(f"Combining adjacent segments: {previous[0]}, {segment[0]}")
                previous[0].end_seconds = segment[0].end_seconds
            else:
                merged_segments.append(previous)
                previous = segment
        merged_segments.append(previous)

    insert_segments(video_id, merged_segments, release_timestamp)


# Handlers


@app.route("/video/<string:id>", methods=["GET"])
def video(id: str):
    video = get_video(id)
    if video is None:
        return "404", 404
    video_segments = get_video_segments(id)

    comment: list[str] = ["Set List\n"]
    for segment in video_segments:
        formatted_timestamp = time.strftime("%H:%M:%S", time.gmtime(segment[0]))
        comment.append(f"{formatted_timestamp} {segment[2]}")

    def format_time(total_seconds: float):
        minutes, seconds = divmod(total_seconds, 60)
        return f"{int(minutes):02d}:{seconds:05.2f}"

    formatted_segments = (
        (x[0], x[1], x[2], x[3], format_time(x[0]), format_time(x[1]), str(x[4]))
        for x in video_segments
    )
    return render_template(
        "video.jinja",
        title=video[0],
        timestamp=video[1],
        channel_name=video[2],
        video_id=id,
        segments=formatted_segments,
        comment="\n".join(comment),
    )


@app.route("/video/<string:id>/download", methods=["GET"])
@require_admin_basic_auth
def video_download(id: str):
    validate_video_id(id)
    return send_file(
        audio_path(id),
        as_attachment=True,
        download_name=f"{id}.m4a",
    )


@app.route("/track/<string:id>/download", methods=["GET"])
@require_admin_basic_auth
def download_segment(id: str):
    segment = get_segment(id)
    stream_audio_path = audio_path(segment[0])
    start_seconds = segment[1]
    end_seconds = segment[2]

    src = av.open(stream_audio_path)
    in_stream = src.streams.audio[0]

    src.seek(int(start_seconds / in_stream.time_base), stream=in_stream)

    segment_start_dts: Optional[int] = None
    buffer = io.BytesIO()
    dst = av.open(buffer, "w", format="mp4")
    out_stream = dst.add_stream_from_template(in_stream)

    for packet in src.demux(in_stream):
        if packet.dts is None or packet.pts is None:
            continue

        # Original input timestamp, before rebasing.
        t = float(packet.pts * packet.time_base)

        if t > end_seconds:
            src.close()
            dst.close()
            break
        if t >= start_seconds:
            if segment_start_dts is None:
                segment_start_dts = packet.dts

            # middle of span, mux it
            packet.dts -= segment_start_dts
            packet.pts -= segment_start_dts

            packet.stream = out_stream
            dst.mux(packet)

    buffer.seek(0)
    return send_file(
        buffer,
        mimetype="audio/mp4",
        as_attachment=True,
        download_name=f"{segment[0]}_{id}_{segment[3]}.m4a",
    )


@app.route("/channels")
def channels():
    # idk if we want to have a place to browse the videos of a channel, is it worth?
    pass


@app.route("/")
@app.route("/videos")
def videos():
    videos = get_videos()
    """
    formatted_videos = [
        {
            "id": video[0],
            "title": video[1],
            "timestamp": video[2],
            "channel_name": video[3],
        }
        for video in videos
    ]
    """
    return render_template("videos.jinja", videos=videos)


@app.route("/tracks")
def segments():
    segments = get_segments(request.args.get("title"), request.args.get("channel"))
    return render_template("segments.jinja", segments=segments)


@app.route("/submit", methods=["POST"])
def submit_post():
    video_id = request.form["id"]
    if "youtube.com" in video_id or "youtu.be" in video_id:
        query = urlsplit(video_id).query
        if not query:
            return "wtf invalid"
        parsed_query = parse_qs(query)
        if "v" not in parsed_query:
            return "wtf invalid"
        video_id = parsed_query["v"][0]
    validate_video_id(video_id)
    insert_video(video_id)
    threading.Thread(target=download_video, args=(video_id,), daemon=True).start()
    return redirect(url_for("video", id=video_id))


@app.route("/submit", methods=["GET"])
def submit():
    return render_template("submit.jinja")


@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("query")
    if not query:
        return redirect(url_for("segments"))
    channel_match = search_channels(query)
    if channel_match is not None:
        return redirect(url_for("segments", channel=channel_match))
    video_match = search_titles(query)
    if video_match is not None:
        return redirect(url_for("segments", title=video_match))
    return redirect(url_for("segments"))


def utility_processor() -> dict[str, Callable[..., str]]:
    def patch_query(
        **new_params: str,
    ) -> str:
        args = request.args.to_dict()
        args.update(new_params)

        return url_for(request.endpoint, **args)

    return {"patch_query": patch_query}


if __name__ == "__main__":
    app.run(debug=True, port=9172)

application = app
