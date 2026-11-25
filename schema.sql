CREATE TABLE videos (
    id TEXT PRIMARY KEY,
    channel_id TEXT,
    title TEXT,
    downloaded INTEGER,
    segmented INTEGER,
    timestamp INTEGER -- upload timestamp
);

CREATE INDEX videos_channel_id_timestamp on videos(channel_id, timestamp);

CREATE TABLE video_segments (
    id INTEGER PRIMARY KEY,
    video_id TEXT REFERENCES videos(id),
    start_seconds REAL,
    end_seconds REAL,
    title TEXT,
    artist TEXT,
    timestamp INTEGER -- store this denormalized otherwise querying may be impossible
);

CREATE INDEX video_segments_video_id on video_segments(video_id);
CREATE INDEX video_segments_title_timestamp on video_segments(title COLLATE NOCASE, timestamp);

CREATE TABLE channels (
    id TEXT PRIMARY KEY,
    name TEXT
);

CREATE INDEX channels_name on channels(name COLLATE NOCASE);

-- backup archive of the ytdl metadata, just in case
CREATE TABLE video_info(
    id TEXT PRIMARY KEY,
    info TEXT
);

INSERT INTO videos(id, title) VALUES ("JPQjUXW1zo4", "カフェオレ飲んだらすごく元気になった女【縦型KARAOKE】");

INSERT INTO video_segments (video_id, start_seconds, end_seconds, title)
VALUES
    ('JPQjUXW1zo4', 125.984, 375.776, 'Honey'),
    ('JPQjUXW1zo4', 551.840, 769.056, 'FRUITS CANDY'),
    ('JPQjUXW1zo4', 1163.424, 1433.728, 'Let Me Be With You'),
    ('JPQjUXW1zo4', 1833.408, 2078.752, '雲は白リンゴは赤'),
    ('JPQjUXW1zo4', 2247.424, 2481.824, 'ふわふわ時間'),
    ('JPQjUXW1zo4', 2691.008, 2961.152, 'ぴゅあぴゅあはーと'),
    ('JPQjUXW1zo4', 3251.680, 3444.160, '冬の日'),
    ('JPQjUXW1zo4', 4372.768, 4667.424, 'キラキラ'),
    ('JPQjUXW1zo4', 4883.136, 5125.376, '残酷な天使のテーゼ'),
    ('JPQjUXW1zo4', 5266.048, 5553.408, 'LOVEマシーン'),
    ('JPQjUXW1zo4', 5728.224, 5964.992, 'サウダージ'),
    ('JPQjUXW1zo4', 6140.160, 6421.536, 'ハネウマライダー'),
    ('JPQjUXW1zo4', 6827.552, 7077.952, '天体観測'),
    ('JPQjUXW1zo4', 7142.592, 7344.288, 'カルマ');