import pytest
import sqlite3
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

import app

def test_clean_text():
    assert app.clean_text("  hello   world  ") == "hello world"
    assert app.clean_text(None) == ""

def test_normalize_text():
    assert app.normalize_text("Hello, World!") == "hello  world "

def test_split_lines():
    text = "  Line 1 \n\n Line 2 \n  "
    assert app.split_lines(text) == ["Line 1", "Line 2"]

def test_calculate_match_score():
    profile = "Senior Sales Director FMCG P&L management"
    job_title = "Sales Director"
    job_desc = "Looking for FMCG Sales Director responsible for P&L."
    keywords = ["FMCG", "Sales", "P&L"]

    score = app.calculate_match_score(profile, job_title, job_desc, keywords)
    assert score > 0
    assert score <= 100

def test_database_operations(tmp_path):
    test_db = tmp_path / "test_jobs.db"
    with patch("app.DB_PATH", test_db):
        app.initialize_database()

        job_data = {
            "title": "General Manager",
            "company": "Test FMCG Co",
            "location": "Dubai",
            "country": "UAE",
            "url": "https://example.com/job/123",
            "source": "example.com",
            "posted_date": "2025-01-01",
            "description": "General Manager position",
            "match_score": 85.5,
            "status": "New",
            "notes": "Test note"
        }

        app.save_job(job_data)

        df = app.load_jobs()
        assert len(df) == 1
        job_id = int(df.iloc[0]["id"])
        assert df.iloc[0]["title"] == "General Manager"

        app.update_status(job_id, "Applied")
        df_updated = app.load_jobs()
        assert df_updated.iloc[0]["status"] == "Applied"

        app.update_notes(job_id, "Updated notes")
        df_notes = app.load_jobs()
        assert df_notes.iloc[0]["notes"] == "Updated notes"
