CREATE TABLE videos (
    id TEXT PRIMARY KEY,
    title TEXT,
    status TEXT
);

CREATE TABLE video_segments (
    id INTEGER PRIMARY KEY,
    video_id TEXT REFERENCES videos(id),
    start_seconds REAL,
    end_seconds REAL,
    title TEXT,
    artist TEXT
);

CREATE INDEX video_segments_video_id on video_segments(video_id);

INSERT INTO videos VALUES ("JPQjUXW1zo4", "カフェオレ飲んだらすごく元気になった女【縦型KARAOKE】", "");
