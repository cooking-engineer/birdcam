import os
import sys
from flask import Flask, render_template, jsonify

# allow importing logger.py from parent directory
sys.path.append(os.path.expanduser("~/projects/birdcam"))
from logger import init_db, get_recent, get_species_summary, get_hourly_activity, get_daily_history

app = Flask(__name__)

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Main dashboard page."""
    recent  = get_recent(limit=20)
    summary = get_species_summary()
    return render_template("index.html", recent=recent, summary=summary)

@app.route("/api/recent")
def api_recent():
    """JSON endpoint — latest detections, used for live refresh."""
    return jsonify(get_recent(limit=20))

@app.route("/api/summary")
def api_summary():
    """JSON endpoint — species counts."""
    return jsonify(get_species_summary())

@app.route("/api/hourly")
def api_hourly():
    """JSON endpoint — activity by hour of day."""
    return jsonify(get_hourly_activity())

@app.route("/api/daily")
def api_daily():
    """JSON endpoint — detections per day for last 7 days."""
    return jsonify(get_daily_history(days=7))

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    # host="0.0.0.0" makes it accessible from any device on your local network
    # not just localhost
    app.run(host="0.0.0.0", port=5000, debug=False)
