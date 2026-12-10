"""The CV role finder (roles.py): role labels, skill finder, smart baseline, input checks, page."""
import pytest

import app
from jobtracker import db
from jobtracker.models import versions
from jobtracker.roles import SkillFinder, SkillVoteRole, role_from_title, skill_vocabulary
from jobtracker.service import check_cv


def test_role_from_title():
    assert role_from_title("Python Backend Developer") == "backend"
    assert role_from_title("QA Automation Engineer (Python)") == "qa"            # QA wins
    assert role_from_title("Flutter Developer") == "mobile"
    assert role_from_title("UI/UX Designer") == "ui/ux design"
    assert role_from_title("Business Analyst") == "business analyst"
    assert role_from_title("Data Analyst") == "data / ml"
    assert role_from_title("Python Mentor") is None                             # teaching: left out
    assert role_from_title("IT specialist") is None                             # no rule fits


def test_skill_finder_whole_words_longest_first():
    vocab = skill_vocabulary([["React", "React Native", "C#", ".NET", "Go", "Docker"]] * 3)
    assert "go" not in vocab                                                   # an ordinary word
    finder = SkillFinder(vocab)
    found = finder.find("React Native and React apps, C# / .NET backend. Let's go! Dockerfile.")
    assert found == ["react native", "react", "c#", ".net"]                    # not "docker" in "Dockerfile"


def test_skill_vote_baseline():
    rule = SkillVoteRole().fit(["python|django", "react|css", "python"], ["backend", "frontend", "backend"])
    assert list(rule.predict(["python", "css", ""])) == ["backend", "frontend", "backend"]


def test_cv_input_checks():
    assert check_cv(None, [])                                                  # wrong type
    assert check_cv("   ", [])                                                 # empty
    assert check_cv("x" * 30000, ["python", "sql"])                            # too long
    assert check_cv("I like computers", [])                                    # too few skills
    assert check_cv("Python, SQL", ["python", "sql"]) is None


@pytest.mark.skipif(not versions("roles"), reason="no role model saved yet")
def test_cv_page_logs_skills_not_the_cv(tmp_path, monkeypatch):
    test_db = tmp_path / "t.db"
    monkeypatch.setattr(app, "connect", lambda: db.connect(test_db))
    client = app.app.test_client()
    cv = "Anvar Karimov, Tashkent. Skills: Python, Django, PostgreSQL, Docker, Git, REST API."
    page = client.post("/cv", data={"text": cv}).get_data(as_text=True)
    assert "Roles that fit these skills" in page
    row = db.connect(test_db).execute("SELECT input, model_version FROM prediction_log").fetchone()
    assert row["input"].startswith("skills: python") and "Anvar" not in row["input"]
    assert row["model_version"].startswith("roles_v")
