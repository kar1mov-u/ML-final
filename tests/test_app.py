"""The web app and its moving parts: input checks, feedback, level wording, model switching,
the weekly timer and copying models onto the Railway volume."""
from datetime import datetime

import app
import weekly
from jobtracker import models
from jobtracker.config import TASHKENT
from jobtracker.service import check_feedback, check_input


def test_input_checks():
    assert check_input("")                                      # empty
    assert check_input(None)                                    # wrong type
    assert check_input("python dev")                            # too short
    assert check_input("a " * 5000)                             # too long
    assert check_input("We need a Python developer with Django, PostgreSQL and 2 years of "
                       "experience, office in Tashkent, full time") is None
    # English only: the model is trained on English translations
    assert check_input("Ищем Middle Python разработчика в финтех-команду. Опыт от 2 лет. Django, "
                       "PostgreSQL, Redis, Docker. Офис в Ташкенте, полный день, хорошие условия.")
    assert check_input("Junior Frontend dasturchi kerak! Talablar: React, JavaScript, HTML, CSS "
                       "bilimi, Git bilan ishlay olish. Tajriba talab qilinmaydi, o'qitamiz.")


def test_feedback_checks():
    assert check_feedback("senior", "1500") == (None, {"level": "senior", "salary_usd": 1500.0})
    assert check_feedback("", "")[0]                            # nothing sent
    assert check_feedback("boss", "")[0]                        # unknown level
    assert check_feedback("", "5")[0]                           # absurd salary
    assert check_feedback("", "abc")[0]                         # not a number


def test_prediction_has_level_confidence_and_salary_range():
    result = app.get_predictor().predict("We are hiring a Senior Java developer: 5+ years of "
                                         "experience with Spring, PostgreSQL, Kafka and Docker.")
    assert result["level"] in ("junior", "middle", "senior")
    assert result["confidence"] is None or 0 < result["confidence"] <= 1
    assert result["salary_low"] <= result["salary_usd"] <= result["salary_high"]


def test_health_and_missing_model_keeps_current(monkeypatch):
    client = app.app.test_client()
    assert client.get("/health").get_json()["model_version"] == app.get_predictor().version
    current = app.get_predictor().version
    monkeypatch.setattr(app, "live_version", lambda: "v999")      # file does not exist
    assert app.get_predictor().version == current               # a bad LIVE never takes it down


def test_weekly_job_runs_once_on_monday_morning():
    monday_7am = datetime(2026, 11, 30, 7, 0, tzinfo=TASHKENT)
    assert weekly.due(monday_7am, "")[0]
    assert not weekly.due(monday_7am, monday_7am.strftime("%G-W%V"))[0]       # already ran
    assert not weekly.due(datetime(2026, 11, 30, 5, 0, tzinfo=TASHKENT), "")[0]   # too early
    assert not weekly.due(datetime(2026, 12, 1, 7, 0, tzinfo=TASHKENT), "")[0]    # Tuesday


def test_week_is_claimed_before_the_job_runs(tmp_path, monkeypatch):
    """A crashed job must not start again (that caused a crash loop on 2026-11-30)."""
    marker = tmp_path / "weekly_last_run.txt"
    monkeypatch.setattr(weekly, "MARKER", marker)

    class Killed:
        returncode = -9                                         # like an out-of-memory kill

    def fake_run(*args, **kwargs):
        assert marker.read_text() == "2026-W49"                 # claimed BEFORE the job starts
        return Killed()

    monkeypatch.setattr(weekly.subprocess, "run", fake_run)
    weekly.run_job("2026-W49")
    assert not weekly.due(datetime(2026, 11, 30, 7, 0, tzinfo=TASHKENT), marker.read_text())[0]


def test_sync_copies_new_models_and_newer_live(tmp_path, monkeypatch):
    repo, volume = tmp_path / "repo", tmp_path / "volume"
    repo.mkdir(), volume.mkdir()
    for name in ["model_v0.json", "model_v1.json"]:
        (repo / name).write_text("{}")
    (repo / "LIVE").write_text("v1\n")
    (volume / "model_v0.json").write_text('{"on": "volume"}')   # must not be overwritten
    (volume / "LIVE").write_text("v0\n")
    monkeypatch.setattr(models, "REPO_MODELS_DIR", repo)
    monkeypatch.setattr(models, "MODELS_DIR", volume)
    monkeypatch.setattr(models, "LIVE_FILE", volume / "LIVE")

    models.sync_from_repo()
    assert (volume / "model_v1.json").exists()                  # new release copied
    assert (volume / "model_v0.json").read_text() == '{"on": "volume"}'
    assert (volume / "LIVE").read_text().strip() == "v1"        # newer git release wins
    (volume / "LIVE").write_text("v2\n")                        # promoted on the server
    models.sync_from_repo()
    assert (volume / "LIVE").read_text().strip() == "v2"        # stays


def test_estimate_form_works_after_feedback():
    """Bug 2026-12-09: after sending feedback the page is /feedback, and the estimate form (no
    action) posted the next vacancy to /feedback. It must always post to /."""
    client = app.app.test_client()
    page = client.post("/feedback", data={}).get_data(as_text=True)   # error path: nothing saved
    assert '<form method="post" action="/" id="estimate">' in page
