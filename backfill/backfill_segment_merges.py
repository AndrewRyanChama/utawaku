#!/usr/bin/env python3
# WARNING!!!!! SLOP!!!!!
"""Merge consecutive segments of the same song within each video."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path


def merge_video(db: sqlite3.Connection, video_id: str, *, apply: bool) -> int:
    # Finish the read before updating or deleting rows from the same table.
    segments = db.execute(
        """
        SELECT id, start_seconds, end_seconds, title
        FROM video_segments
        WHERE video_id = ?
        ORDER BY start_seconds, id
        """,
        (video_id,),
    ).fetchall()

    kept_id = None
    kept_title = None
    merged_end = 0.0
    removed = 0
    for segment_id, start, end, title in segments:
        if not (
            isinstance(title, str)
            and title.strip()
            and isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and start <= end
        ):
            # An unidentified or incomplete segment breaks the run.
            kept_id = None
            continue

        if kept_id is None or title != kept_title or start > merged_end + 60:
            kept_id, kept_title, merged_end = segment_id, title, end
            continue

        merged_end = max(merged_end, end)
        print(
            f"{video_id} {title!r}: keep {kept_id}, absorb {segment_id}, end {merged_end}s"
        )
        if apply:
            db.execute(
                "UPDATE video_segments SET end_seconds = ? WHERE id = ?",
                (merged_end, kept_id),
            )
            db.execute("DELETE FROM video_segments WHERE id = ?", (segment_id,))
        removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("database.db"),
        help="SQLite database (default: database.db in the current directory)",
    )
    parser.add_argument(
        "--apply", action="store_true", help="commit the merges (default: preview)"
    )
    args = parser.parse_args()

    mode = "rw" if args.apply else "ro"
    uri = f"{args.db.resolve().as_uri()}?mode={mode}"
    merged = affected = 0
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE" if args.apply else "BEGIN")
        videos = db.execute(
            "SELECT DISTINCT video_id FROM video_segments WHERE video_id IS NOT NULL ORDER BY video_id"
        ).fetchall()
        for (video_id,) in videos:
            removed = merge_video(db, video_id, apply=args.apply)
            merged += removed
            if removed:
                affected += 1

    action = "Merged" if args.apply else "Would merge"
    print(
        f"{action} {merged} redundant segment(s) across {affected} of {len(videos)} video(s)."
    )


if __name__ == "__main__":
    main()
