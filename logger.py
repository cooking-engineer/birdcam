import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.expanduser("~/projects/birdcam/logs/detections.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# ── Schema ────────────────────────────────────────────────────────────────────
# We store one row per detection event:
#   id          - auto incrementing primary key
#   timestamp   - when the bird was detected
#   species     - predicted bird name e.g. "northern_cardinal"
#   confidence  - probability the model assigned to its top prediction (0.0-1.0)
#   image_path  - path to the saved capture image on disk

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    species     TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    image_path  TEXT    NOT NULL
)
"""

def get_connection():
    """Open a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    return conn

def init_db():
    """Create the detections table if it doesn't exist yet."""
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        conn.commit()
    print(f"Database ready → {DB_PATH}")

def log_detection(species, confidence, image_path):
    """
    Insert one detection record into the database.
    Called every time the detector identifies a bird.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO detections (timestamp, species, confidence, image_path) "
            "VALUES (?, ?, ?, ?)",
            (timestamp, species, confidence, image_path)
        )
        conn.commit()
    print(f"[{timestamp}] Logged: {species} ({confidence:.1%})")

def get_recent(limit=20):
    """Return the most recent detections, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [dict(row) for row in rows]

def get_species_summary():
    """Return total detection count per species, sorted by most common."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT species, COUNT(*) as count "
            "FROM detections "
            "GROUP BY species "
            "ORDER BY count DESC"
        ).fetchall()
    return [dict(row) for row in rows]

def get_hourly_activity():
    """Return detection counts grouped by hour of day (0-23)."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT strftime('%H', timestamp) as hour, COUNT(*) as count "
            "FROM detections "
            "GROUP BY hour "
            "ORDER BY hour"
        ).fetchall()
    return [dict(row) for row in rows]

def get_daily_history(days=7):
    """Return detection counts grouped by date for the last N days."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT strftime('%Y-%m-%d', timestamp) as date, COUNT(*) as count "
            "FROM detections "
            "GROUP BY date "
            "ORDER BY date DESC "
            "LIMIT ?",
            (days,)
        ).fetchall()
    return [dict(row) for row in rows]

# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()

    # insert a few fake detections to test
    log_detection("northern_cardinal", 0.87, "/captures/motion_20240101_120000.jpg")
    log_detection("blue_jay",          0.91, "/captures/motion_20240101_120045.jpg")
    log_detection("northern_cardinal", 0.76, "/captures/motion_20240101_120130.jpg")
    log_detection("house_sparrow",     0.62, "/captures/motion_20240101_120200.jpg")
    log_detection("blue_jay",          0.88, "/captures/motion_20240101_120300.jpg")

    print("\n--- Recent detections ---")
    for row in get_recent():
        print(f"  [{row['timestamp']}] {row['species']} ({row['confidence']:.1%})")

    print("\n--- Species summary ---")
    for row in get_species_summary():
        print(f"  {row['species']}: {row['count']} visits")

    print("\n--- Hourly activity ---")
    for row in get_hourly_activity():
        print(f"  Hour {row['hour']}: {row['count']} detections")
