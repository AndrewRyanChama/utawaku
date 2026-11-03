import datetime
import hashlib
import hmac
import json
import sqlite3
import xml.etree.ElementTree as ET
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional, ParamSpec, TypeVar

from flask import Flask, render_template, request, redirect, url_for, abort
from flask.typing import ResponseReturnValue
from werkzeug.datastructures import WWWAuthenticate

DATABASE_PATH = Path("database.db")

app = Flask(__name__)
config = json.loads(Path("config.json").read_text(encoding="utf-8"))
app.config["ADMIN_API_SECRET"] = config.get("auth_token")
app.config["ADMIN_USERNAME"] = config.get("username")
app.config["ADMIN_PASSWORD"] = config.get("password")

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

def get_video(id: str) -> tuple[str, str]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT title, status
            FROM videos
            WHERE id = ?
            """,
            (id,),
        ).fetchone()

def get_video_segments(video_id: str) -> list[tuple[float, float, str, str]]:
    with sqlite3.connect(DATABASE_PATH) as con:
        return con.execute(
            """
            SELECT start_seconds, end_seconds, title, artist
            FROM video_segments
            WHERE video_id = ?
            """,
            (video_id,),
        ).fetchall()

@app.route("/video/<string:id>", methods=["GET"])
def video(id: str):
    video = get_video(id)
    video_segments = get_video_segments(id)
    return render_template(
        "video.jinja",
        title=video[0],
    )

if __name__ == "__main__":
    app.run(debug=True, port=9172)

application = app
