#!/usr/bin/env python3
# WARNING!!!!! SLOP!!!!!

import json
import sqlite3
import sys

DB_PATH = "database.db"

db = sqlite3.connect(DB_PATH)

for video_id, info_json in db.execute("SELECT id, info FROM video_info"):
    try:
        info = json.loads(info_json)
    except json.JSONDecodeError as e:
        print(f"ERROR: {video_id}: invalid JSON: {e}", file=sys.stderr)
        continue

    release_timestamp = info.get("release_timestamp")
    if release_timestamp is None:
        print(f"ERROR: {video_id}: missing release_timestamp", file=sys.stderr)
        continue

    db.execute(
        "UPDATE videos SET timestamp = ? WHERE id = ?",
        (release_timestamp, video_id),
    )

    db.execute(
        "UPDATE video_segments SET timestamp = ? WHERE video_id = ?",
        (release_timestamp, video_id),
    )

db.commit()
db.close()