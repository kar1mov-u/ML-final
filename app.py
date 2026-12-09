"""Web app: paste a vacancy -> estimated level and salary.

    python app.py                       # http://127.0.0.1:8000
    HOST=0.0.0.0 PORT=8000 python app.py   # on the server

Routes
    GET  /             the page with the form
    GET  /dashboard    weekly market view: postings per week, top skills, salary by level
    GET  /monitor      monitoring: predictions per day, live metric per new week, odd inputs
    POST /             form submit -> result on the page
    POST /feedback     the user corrects a prediction -> stored as its label
    GET  /cv           CV role finder: paste a CV -> skills found, top 3 IT roles, skills to add
    POST /cv           form submit (the CV text is NOT stored, only the skills found)
    POST /cv/feedback  "my real role is ..." -> stored as the label of that CV's prediction
    POST /api/predict  JSON {"text": "..."} -> JSON result (for testing / other clients)
    GET  /health       "ok" + model version (for uptime checks)
Every successful prediction is written to the prediction_log table.
"""
import os

from flask import Flask, jsonify, render_template, request

import weekly
from jobtracker.db import connect
from jobtracker.models import live_version, released, sync_from_repo
from jobtracker.roles import ROLES
from jobtracker.service import (Predictor, RoleFinder, check_feedback, check_input, check_role_feedback,
                                live_metric, log_prediction, log_roles, market_stats, save_feedback,
                                usage)

app = Flask(__name__)
sync_from_repo()                 # Railway: models live on the volume (no-op on a laptop)
_predictor = Predictor()         # loaded at start-up
weekly.start_timer()             # weekly job inside the app, only if WEEKLY_JOB=on (Railway)


def get_predictor():
    """The model to serve. If models/LIVE now names another version (the weekly retrain promoted
    a model, or someone rolled back), load it, so no restart is needed. If loading fails, keep
    serving the current model and log why."""
    global _predictor
    wanted = live_version()
    if wanted != _predictor.version:
        try:
            _predictor = Predictor(wanted)
            app.logger.warning("now serving model %s", wanted)
        except Exception as exc:                      # broken/missing file: never take the app down
            app.logger.error("could not load model %s, still serving %s: %s",
                             wanted, _predictor.version, exc)
    return _predictor


def answer(text):
    """Shared by the page and the API: check input, predict, log. Returns a dict."""
    error = check_input(text)
    if error:
        return {"error": error}
    result = get_predictor().predict(text)
    conn = connect()
    prediction_id = log_prediction(conn, text, result)
    conn.close()
    return {**result, "id": prediction_id}


@app.route("/", methods=["GET", "POST"])
def index():
    text = request.form.get("text", "") if request.method == "POST" else ""
    result = answer(text) if request.method == "POST" else None
    return render_template("index.html", text=text, result=result, version=get_predictor().version)


@app.post("/feedback")
def feedback():
    error, label = check_feedback(request.form.get("level"), request.form.get("salary_usd"))
    saved = False
    if not error:
        conn = connect()
        saved = save_feedback(conn, request.form.get("id", type=int), label)
        conn.close()
        error = None if saved else "That prediction was not found."
    message = error or "Thank you! Your correction was saved and will help the next model."
    return render_template("index.html", text="", result=None, version=get_predictor().version,
                           message=message)


_role_finder = None


def get_role_finder():
    """The newest role model, loaded on first use (None if there is none yet)."""
    global _role_finder
    if _role_finder is None:
        try:
            _role_finder = RoleFinder()
        except FileNotFoundError:
            return None
    return _role_finder


def cv_page(**kw):
    finder = get_role_finder()
    return render_template("cv.html", roles=ROLES, version=finder.version if finder else None, **kw)


@app.route("/cv", methods=["GET", "POST"])
def cv():
    finder = get_role_finder()
    if request.method == "GET" or finder is None:
        return cv_page(result=None)
    result = finder.find(request.form.get("text", ""))
    if "error" not in result:
        conn = connect()
        result["id"] = log_roles(conn, result)
        conn.close()
    return cv_page(result=result)


@app.post("/cv/feedback")
def cv_feedback():
    error, label = check_role_feedback(request.form.get("role"))
    if not error:
        conn = connect()
        saved = save_feedback(conn, request.form.get("id", type=int), label)
        conn.close()
        error = None if saved else "That prediction was not found."
    return cv_page(result=None, message=error or "Thank you! Your answer was saved and will help "
                                                  "the next model.")


@app.get("/dashboard")
def dashboard():
    conn = connect()
    stats = market_stats(conn)
    conn.close()
    return render_template("dashboard.html", s=stats)


@app.get("/monitor")
def monitor():
    predictor = get_predictor()
    meta = predictor.meta
    offline = {
        "level_f1": meta["cv"]["level"][meta["level_model"]]["macro_f1"],
        "salary_mae": meta["cv"]["salary"][meta["salary_model"]]["mae"],
    }
    conn = connect()
    # before the release, new weeks belong to the frozen test set: no live metric yet
    live = live_metric(conn, predictor, meta["created"]) if released() else None
    page = render_template("monitor.html", meta=meta, offline=offline, usage=usage(conn),
                           live=live)
    conn.close()
    return page


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    result = answer(data.get("text"))
    return jsonify(result), (400 if "error" in result else 200)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": get_predictor().version}


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
