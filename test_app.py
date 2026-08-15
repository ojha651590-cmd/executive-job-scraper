import pytest
import sqlite3
import pandas as pd
from unittest.mock import patch, MagicMock
from pathlib import Path

import app


@pytest.fixture(autouse=True)
def setup_test_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_jobs.db"
    monkeypatch.setattr(app, "DB_PATH", test_db)
    app.initialize_database()
    yield
    if test_db.exists():
        test_db.unlink()


def test_clean_and_normalize_text():
    raw = "  General   Manager \n Operations  \t "
    cleaned = app.clean_text(raw)
    assert cleaned == "General Manager Operations"

    normalized = app.normalize_text("Senior Director, P&L (FMCG)!")
    assert "senior director" in normalized
    assert "p l" in normalized or "fmcg" in normalized


def test_calculate_match_score():
    profile = "Senior FMCG professional with experience in sales, distribution, and P&L management."
    keywords = ["FMCG", "Sales", "Distribution", "P&L"]

    # Matching job
    score_high = app.calculate_match_score(
        profile,
        "Commercial Director - FMCG",
        "Responsible for distribution, sales, and P&L growth across regions.",
        keywords
    )
    assert score_high > 10.0

    # Irrelevant job
    score_low = app.calculate_match_score(
        profile,
        "Software Development Engineer",
        "Writing Python backend microservices and Docker containers.",
        keywords
    )
    assert score_low < score_high


def test_database_crud_operations():
    job_data = {
        "title": "Regional Director",
        "company": "Apex Consumer Goods",
        "location": "Dubai",
        "country": "UAE",
        "url": "https://example.com/job/regional-director",
        "source": "example.com",
        "posted_date": "2026-03-01",
        "description": "Leading sales and operations in UAE.",
        "match_score": 85.5,
        "status": "New"
    }

    # Save
    app.save_job(job_data)

    # Load
    df = app.load_jobs()
    assert len(df) == 1
    job_id = int(df.iloc[0]["id"])
    assert df.iloc[0]["title"] == "Regional Director"
    assert df.iloc[0]["status"] == "New"

    # Update Status & Notes
    app.update_status(job_id, "Applied")
    app.update_notes(job_id, "Applied via portal on March 1st.")

    updated_df = app.load_jobs()
    assert updated_df.iloc[0]["status"] == "Applied"
    assert updated_df.iloc[0]["notes"] == "Applied via portal on March 1st."

    # Delete
    app.delete_job(job_id)
    empty_df = app.load_jobs()
    assert len(empty_df) == 0


def test_scrape_public_page_json_ld():
    mock_html = """
    <html>
    <head>
    <script type="application/ld+json">
    {
      "@context": "https://schema.org/",
      "@type": "JobPosting",
      "title": "General Manager - Operations",
      "hiringOrganization": {"@type": "Organization", "name": "Global FMCG Corp"},
      "jobLocation": {"@type": "Place", "address": {"@type": "PostalAddress", "addressLocality": "Riyadh", "addressCountry": "Saudi Arabia"}},
      "description": "<p>Leading supply chain and commercial operations.</p>",
      "datePosted": "2026-02-28"
    }
    </script>
    </head>
    <body><h1>General Manager</h1></body>
    </html>
    """

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = mock_html

    with patch("requests.get", return_value=mock_resp):
        scraped = app.scrape_public_page("https://example.com/jobs/gm")
        assert scraped["title"] == "General Manager - Operations"
        assert scraped["company"] == "Global FMCG Corp"
        assert scraped["location"] == "Riyadh"
        assert scraped["country"] == "Saudi Arabia"
        assert "supply chain" in scraped["description"]


def test_automated_job_discovery_engine():
    mock_arbeitnow = [
        {
            "title": "Country Manager FMCG",
            "company_name": "Procter Group",
            "location": "Jeddah",
            "url": "https://arbeitnow.com/job/100",
            "created_at": 1700000000,
            "description": "Leading distribution and sales management."
        }
    ]

    mock_remoteok = [
        {
            "position": "Director of Commercial Operations",
            "company": "Global Logistics",
            "location": "Remote",
            "url": "https://remoteok.com/job/200",
            "date": "2026-02-20",
            "description": "Remote commercial head managing P&L and distributor network.",
            "tags": ["fmcg", "sales"]
        }
    ]

    with patch("app.fetch_arbeitnow_jobs", return_value=[{
        "title": "Country Manager FMCG",
        "company": "Procter Group",
        "location": "Jeddah",
        "country": "",
        "url": "https://arbeitnow.com/job/100",
        "source": "arbeitnow.com",
        "posted_date": "2026-02-20",
        "description": "Leading distribution and sales management."
    }]), patch("app.fetch_remoteok_jobs", return_value=[{
        "title": "Director of Commercial Operations",
        "company": "Global Logistics",
        "location": "Remote",
        "country": "Remote",
        "url": "https://remoteok.com/job/200",
        "source": "remoteok.com",
        "posted_date": "2026-02-20",
        "description": "Remote commercial head managing P&L and distributor network."
    }]), patch("app.fetch_google_news_jobs", return_value=[]):

        res = app.run_automated_job_discovery(
            target_titles="Country Manager\nDirector",
            target_locations="Jeddah",
            target_industries="FMCG",
            priority_keywords="P&L\nSales",
            profile_text=app.DEFAULT_PROFILE,
            sources=["Arbeitnow", "RemoteOK"]
        )

        assert res["total_discovered"] == 2
        assert res["unique_saved"] == 2

        df = app.load_jobs()
        assert len(df) == 2
