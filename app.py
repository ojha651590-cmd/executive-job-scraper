import streamlit as st
import pandas as pd
import requests
import re
import sqlite3
import json
from bs4 import BeautifulSoup
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, quote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# CONFIGURATION & DEFAULTS
# ============================================================

DB_PATH = Path("jobs.db")

DEFAULT_PROFILE = """
Senior FMCG techno-commercial professional with 19+ years of experience
across India, Middle East and Sub-Saharan Africa.

Expertise:
Sales, Distribution, Operations, Business Development, P&L Management,
Route-to-Market, Distributor Management, Commercial Strategy,
Profitability Improvement, Cost Reduction, Productivity, Team Leadership,
Food & Beverage, Dairy, Brewery and Consumer Goods.

Target seniority:
CEO, Managing Director, General Manager, Business Director,
Commercial Director, Sales Director.
"""

DEFAULT_TITLES = """
CEO
Managing Director
General Manager
Business Director
Commercial Director
Sales Director
Commercial Head
Country Manager
Business Head
Regional Director
"""

DEFAULT_LOCATIONS = """
Saudi Arabia
UAE
Qatar
Oman
Kuwait
Bahrain
India
Nigeria
Ghana
Kenya
Tanzania
Uganda
South Africa
Africa
Middle East
"""

DEFAULT_INDUSTRIES = """
FMCG
Food & Beverage
Dairy
Brewery
Consumer Goods
Food
Beverages
Retail
Distribution
"""

DEFAULT_KEYWORDS = """
P&L
Profit & Loss
Distribution
Route to Market
Distributor
Commercial
Sales
Operations
Business Development
Revenue
Profitability
GTM
Go To Market
Leadership
General Management
"""

# ============================================================
# DATABASE
# ============================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            company TEXT,
            location TEXT,
            country TEXT,
            url TEXT UNIQUE,
            source TEXT,
            posted_date TEXT,
            description TEXT,
            match_score REAL DEFAULT 0,
            status TEXT DEFAULT 'New',
            notes TEXT DEFAULT '',
            created_at TEXT,
            updated_at TEXT
        )
    """)
    conn.commit()
    conn.close()


initialize_database()

# ============================================================
# HELPERS
# ============================================================

def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text):
    text = clean_text(text)
    return re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    ).lower()


def split_lines(text):
    return [
        clean_text(x)
        for x in str(text).split("\n")
        if clean_text(x)
    ]


# ============================================================
# MATCHING ENGINE
# ============================================================

def calculate_match_score(
    profile,
    job_title,
    job_description,
    keywords
):
    profile = clean_text(profile)
    job_text = clean_text(f"{job_title} {job_description}")

    if not job_text:
        return 0.0

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
        matrix = vectorizer.fit_transform(
            [profile, job_text]
        )
        similarity = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]
        semantic_score = similarity * 100
    except Exception:
        semantic_score = 0.0

    normalized_job = normalize_text(job_text)
    keyword_hits = 0

    for keyword in keywords:
        kw_norm = normalize_text(keyword)
        if kw_norm and kw_norm in normalized_job:
            keyword_hits += 1

    keyword_bonus = min(25, keyword_hits * 2.5)
    final_score = (semantic_score * 0.75) + keyword_bonus

    return round(min(100.0, float(final_score)), 1)


# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def save_job(job):
    now = datetime.now().isoformat()
    conn = get_connection()

    url = job.get("url", "")
    if not url:
        url = f"manual://{job.get('title', '')}-{job.get('company', '')}-{datetime.now().timestamp()}"

    conn.execute("""
        INSERT INTO jobs (
            title,
            company,
            location,
            country,
            url,
            source,
            posted_date,
            description,
            match_score,
            status,
            notes,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(url)
        DO UPDATE SET
            title = excluded.title,
            company = excluded.company,
            location = excluded.location,
            country = excluded.country,
            source = excluded.source,
            posted_date = excluded.posted_date,
            description = excluded.description,
            match_score = excluded.match_score,
            updated_at = excluded.updated_at
    """, (
        job.get("title", ""),
        job.get("company", ""),
        job.get("location", ""),
        job.get("country", ""),
        url,
        job.get("source", ""),
        job.get("posted_date", ""),
        job.get("description", ""),
        job.get("match_score", 0),
        job.get("status", "New"),
        job.get("notes", ""),
        now,
        now
    ))

    conn.commit()
    conn.close()


def load_jobs():
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT *
        FROM jobs
        ORDER BY match_score DESC, created_at DESC
        """,
        conn
    )
    conn.close()
    return df


def update_status(job_id, status):
    conn = get_connection()
    conn.execute(
        """
        UPDATE jobs
        SET status = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            status,
            datetime.now().isoformat(),
            job_id
        )
    )
    conn.commit()
    conn.close()


def update_notes(job_id, notes):
    conn = get_connection()
    conn.execute(
        """
        UPDATE jobs
        SET notes = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            notes,
            datetime.now().isoformat(),
            job_id
        )
    )
    conn.commit()
    conn.close()


def delete_job(job_id):
    conn = get_connection()
    conn.execute(
        "DELETE FROM jobs WHERE id = ?",
        (job_id,)
    )
    conn.commit()
    conn.close()


# ============================================================
# PUBLIC PAGE SCRAPER
# ============================================================

def scrape_public_page(url):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    result = {
        "title": "",
        "company": "",
        "location": "",
        "country": "",
        "posted_date": "",
        "description": ""
    }

    # Structured JSON-LD extraction (Schema.org/JobPosting)
    json_ld_tags = soup.find_all("script", type="application/ld+json")
    for tag in json_ld_tags:
        if not tag.string:
            continue
        try:
            data = json.loads(tag.string)
            items = data if isinstance(data, list) else [data]
            for item in items:
                if isinstance(item, dict) and item.get("@type") == "JobPosting":
                    result["title"] = clean_text(item.get("title", ""))

                    org = item.get("hiringOrganization")
                    if isinstance(org, dict):
                        result["company"] = clean_text(org.get("name", ""))
                    elif isinstance(org, str):
                        result["company"] = clean_text(org)

                    loc = item.get("jobLocation")
                    if isinstance(loc, dict):
                        address = loc.get("address")
                        if isinstance(address, dict):
                            result["location"] = clean_text(
                                address.get("addressLocality") or address.get("streetAddress", "")
                            )
                            result["country"] = clean_text(
                                address.get("addressCountry", "")
                            )
                    result["posted_date"] = clean_text(item.get("datePosted", ""))

                    desc = item.get("description", "")
                    if desc:
                        result["description"] = clean_text(
                            BeautifulSoup(desc, "html.parser").get_text(" ")
                        )
                    break
        except Exception:
            pass

    # Clean HTML tags for general parsing
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    if not result["title"] and soup.title:
        result["title"] = clean_text(soup.title.get_text(" "))

    if not result["description"]:
        result["description"] = clean_text(soup.get_text(" "))

    return result


# ============================================================
# AUTOMATED JOB DISCOVERY CONNECTORS
# ============================================================

def fetch_arbeitnow_jobs(limit=30):
    jobs = []
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        r = requests.get("https://www.arbeitnow.com/api/job-board-api", headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json().get("data", [])
            for item in data[:limit]:
                desc_text = clean_text(BeautifulSoup(item.get("description", ""), "html.parser").get_text(" "))
                jobs.append({
                    "title": clean_text(item.get("title", "")),
                    "company": clean_text(item.get("company_name", "")),
                    "location": clean_text(item.get("location", "")),
                    "country": "",
                    "url": clean_text(item.get("url", "")),
                    "source": "arbeitnow.com",
                    "posted_date": clean_text(str(item.get("created_at", ""))),
                    "description": desc_text
                })
    except Exception as e:
        print(f"Arbeitnow connector alert: {e}")
    return jobs


def fetch_remoteok_jobs(limit=30):
    jobs = []
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        r = requests.get("https://remoteok.com/api", headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "position" in item:
                        desc_text = clean_text(BeautifulSoup(item.get("description", ""), "html.parser").get_text(" "))
                        tags = ", ".join(item.get("tags", []))
                        if tags:
                            desc_text = f"Tags: {tags}\n\n{desc_text}"
                        jobs.append({
                            "title": clean_text(item.get("position", "")),
                            "company": clean_text(item.get("company", "")),
                            "location": clean_text(item.get("location", "Remote")),
                            "country": "Remote",
                            "url": clean_text(item.get("url", "")),
                            "source": "remoteok.com",
                            "posted_date": clean_text(str(item.get("date", ""))),
                            "description": desc_text
                        })
                        if len(jobs) >= limit:
                            break
    except Exception as e:
        print(f"RemoteOK connector alert: {e}")
    return jobs


def fetch_google_news_jobs(query, max_results=15):
    jobs = []
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        encoded_q = quote_plus(f"{query} job")
        rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
        r = requests.get(rss_url, headers=headers, timeout=15)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "xml")
            items = soup.find_all("item")
            for item in items[:max_results]:
                full_title = item.title.text if item.title else ""
                title_parts = full_title.rsplit(" - ", 1)
                job_title = clean_text(title_parts[0])
                company_name = clean_text(title_parts[1]) if len(title_parts) > 1 else "Google News Source"

                link = item.link.text if item.link else ""
                pub_date = item.pubDate.text if item.pubDate else ""
                desc = clean_text(
                    BeautifulSoup(item.description.text if item.description else "", "html.parser").get_text(" ")
                )

                jobs.append({
                    "title": job_title,
                    "company": company_name,
                    "location": query,
                    "country": "",
                    "url": link,
                    "source": "news.google.com",
                    "posted_date": pub_date,
                    "description": f"Query: {query}\n\n{desc}"
                })
    except Exception as e:
        print(f"Google News connector alert: {e}")
    return jobs


def run_automated_job_discovery(
    target_titles,
    target_locations,
    target_industries,
    priority_keywords,
    profile_text,
    sources=None
):
    if sources is None:
        sources = ["Arbeitnow", "RemoteOK", "Google News"]

    titles_list = split_lines(target_titles)
    locations_list = split_lines(target_locations)
    keywords_list = split_lines(priority_keywords)

    raw_jobs = []

    # 1. Arbeitnow API
    if "Arbeitnow" in sources:
        raw_jobs.extend(fetch_arbeitnow_jobs(limit=40))

    # 2. RemoteOK API
    if "RemoteOK" in sources:
        raw_jobs.extend(fetch_remoteok_jobs(limit=40))

    # 3. Google News RSS search queries
    if "Google News" in sources and titles_list:
        sample_titles = titles_list[:3]
        sample_locs = locations_list[:2] if locations_list else [""]
        for t in sample_titles:
            for l in sample_locs:
                query = f"{t} {l}".strip()
                if query:
                    raw_jobs.extend(fetch_google_news_jobs(query, max_results=10))

    saved_count = 0
    high_priority_count = 0

    seen_urls = set()
    unique_jobs = []
    for j in raw_jobs:
        u = j.get("url")
        if u and u not in seen_urls:
            seen_urls.add(u)
            unique_jobs.append(j)

    for job in unique_jobs:
        score = calculate_match_score(
            profile=profile_text,
            job_title=job.get("title", ""),
            job_description=job.get("description", ""),
            keywords=keywords_list
        )
        job["match_score"] = score
        job["status"] = "New"
        save_job(job)
        saved_count += 1
        if score >= 80:
            high_priority_count += 1

    return {
        "total_discovered": len(raw_jobs),
        "unique_saved": saved_count,
        "high_priority": high_priority_count
    }


# ============================================================
# APPLICATION MAIN UI
# ============================================================

def main():
    st.set_page_config(
        page_title="Executive Job Scraper",
        page_icon="💼",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    with st.sidebar:
        st.header("⚙️ Search Profile")

        profile = st.text_area(
            "Master Career Profile",
            value=DEFAULT_PROFILE,
            height=220
        )

        target_titles = st.text_area(
            "Target Job Titles",
            value=DEFAULT_TITLES,
            height=150
        )

        target_locations = st.text_area(
            "Target Countries / Regions",
            value=DEFAULT_LOCATIONS,
            height=180
        )

        target_industries = st.text_area(
            "Target Industries",
            value=DEFAULT_INDUSTRIES,
            height=150
        )

        priority_keywords = st.text_area(
            "Priority Keywords",
            value=DEFAULT_KEYWORDS,
            height=180
        )

        minimum_score = st.slider(
            "High Priority Match %",
            0,
            100,
            80
        )

        st.divider()
        if st.button("🚀 Run Automated Job Search", use_container_width=True, type="primary"):
            with st.spinner("Connecting to live job discovery sources..."):
                res = run_automated_job_discovery(
                    target_titles,
                    target_locations,
                    target_industries,
                    priority_keywords,
                    profile
                )
                st.success(
                    f"Discovery complete! Discovered {res['total_discovered']} jobs, "
                    f"saved {res['unique_saved']} unique opportunities ({res['high_priority']} high-priority matches)."
                )

    st.title("💼 Executive Job Scraper")
    st.caption("Discover • Analyse • Score • Track • Apply")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔎 Add / Scrape Job",
            "📥 Bulk Import",
            "⭐ Best Matches",
            "📋 Applications",
            "📊 Analytics",
            "⚙️ Search Settings"
        ],
        horizontal=True
    )

    if page == "🏠 Dashboard":
        df = load_jobs()

        c1, c2 = st.columns([3, 1])
        with c1:
            st.subheader("Overview")
        with c2:
            if st.button("🚀 Trigger Quick Discovery", type="primary"):
                with st.spinner("Searching job feeds..."):
                    res = run_automated_job_discovery(
                        target_titles,
                        target_locations,
                        target_industries,
                        priority_keywords,
                        profile
                    )
                    st.success(f"Discovered {res['unique_saved']} jobs!")
                    df = load_jobs()

        if df.empty:
            st.info(
                "Your job database is currently empty. "
                "Click 'Trigger Quick Discovery' above or go to 'Add / Scrape Job' to start."
            )
        else:
            total_jobs = len(df)
            high_priority = len(df[df["match_score"] >= minimum_score])
            applications = len(df[df["status"] == "Applied"])
            interviews = len(df[df["status"] == "Interview"])
            offers = len(df[df["status"] == "Offer"])

            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Total Jobs", total_jobs)
            col2.metric("High Priority", high_priority)
            col3.metric("Applied", applications)
            col4.metric("Interviews", interviews)
            col5.metric("Offers", offers)

            st.subheader("🔥 Highest Match Opportunities")

            display = df[
                [
                    "id",
                    "title",
                    "company",
                    "location",
                    "country",
                    "match_score",
                    "status",
                    "source"
                ]
            ].copy()

            display["match_score"] = (
                display["match_score"]
                .round(1)
                .astype(str)
                + "%"
            )

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )

    elif page == "🔎 Add / Scrape Job":
        tab1, tab2 = st.tabs(["🔗 Scrape Public Web Page", "🤖 Automated Multi-Source Search"])

        with tab1:
            st.header("🔎 Scrape a Public Job Page")
            st.warning(
                "Use only public pages and sources that permit automated access. "
                "This platform automatically extracts metadata and Schema.org/JobPosting JSON-LD."
            )

            url = st.text_input("Public Job URL")

            if st.button("🔎 Extract Job Page", type="primary"):
                if not url:
                    st.error("Please enter a job URL.")
                else:
                    try:
                        scraped_data = scrape_public_page(url)
                        st.session_state["scraped_title"] = scraped_data.get("title", "")
                        st.session_state["scraped_company"] = scraped_data.get("company", "")
                        st.session_state["scraped_location"] = scraped_data.get("location", "")
                        st.session_state["scraped_country"] = scraped_data.get("country", "")
                        st.session_state["scraped_posted"] = scraped_data.get("posted_date", "")
                        st.session_state["scraped_text"] = scraped_data.get("description", "")
                        st.success("Job page extracted successfully.")
                    except Exception as e:
                        st.error(f"Unable to scrape this page: {e}")

            title = st.text_input("Job Title", value=st.session_state.get("scraped_title", ""))
            company = st.text_input("Company", value=st.session_state.get("scraped_company", ""))
            location = st.text_input("Location", value=st.session_state.get("scraped_location", ""))
            country = st.text_input("Country / Region", value=st.session_state.get("scraped_country", ""))
            posted_date = st.text_input("Posted Date", value=st.session_state.get("scraped_posted", ""))
            description = st.text_area("Job Description", value=st.session_state.get("scraped_text", ""), height=300)

            if st.button("⭐ Score & Save Job"):
                keywords = split_lines(priority_keywords)
                match = calculate_match_score(
                    profile,
                    title,
                    description,
                    keywords
                )

                source = ""
                if url:
                    source = urlparse(url).netloc

                save_job({
                    "title": title,
                    "company": company,
                    "location": location,
                    "country": country,
                    "url": url or f"manual://{title}-{company}-{datetime.now().timestamp()}",
                    "source": source,
                    "posted_date": posted_date,
                    "description": description,
                    "match_score": match,
                    "status": "New"
                })

                st.success(f"Job saved successfully — Match Score: {match}%")
                if match >= minimum_score:
                    st.success("🔥 HIGH PRIORITY — Strong match.")
                elif match >= 60:
                    st.info("🟠 REVIEW — Potential match.")
                else:
                    st.warning("⚪ LOW PRIORITY — Weak match.")

        with tab2:
            st.header("🤖 Live Automated Multi-Source Job Discovery")
            st.write("Search live job sources using your current Target Positions and Target Geography settings.")

            selected_sources = st.multiselect(
                "Select Connected Job Sources",
                ["Arbeitnow", "RemoteOK", "Google News"],
                default=["Arbeitnow", "RemoteOK", "Google News"]
            )

            if st.button("🚀 Run Multi-Source Discovery", type="primary"):
                if not selected_sources:
                    st.error("Please select at least one job source.")
                else:
                    with st.spinner("Connecting to job sources and extracting postings..."):
                        res = run_automated_job_discovery(
                            target_titles,
                            target_locations,
                            target_industries,
                            priority_keywords,
                            profile,
                            sources=selected_sources
                        )
                        st.success(
                            f"Search complete! Found {res['total_discovered']} job postings, "
                            f"saved {res['unique_saved']} unique jobs ({res['high_priority']} high priority)."
                        )

    elif page == "📥 Bulk Import":
        st.header("📥 Bulk Job Import")
        st.write("Upload a CSV containing multiple job listings.")

        st.code(
            """
title,company,location,country,url,source,posted_date,description
            """
        )

        uploaded_file = st.file_uploader("Upload Job CSV", type=["csv"])

        if uploaded_file:
            try:
                incoming = pd.read_csv(uploaded_file).fillna("")
                st.subheader("Preview")
                st.dataframe(incoming.head(20), use_container_width=True)

                if st.button("🚀 Import & Score Jobs", type="primary"):
                    keywords = split_lines(priority_keywords)
                    progress = st.progress(0)

                    for index, row in incoming.iterrows():
                        title = clean_text(row.get("title", ""))
                        description = clean_text(row.get("description", ""))

                        match = calculate_match_score(
                            profile,
                            title,
                            description,
                            keywords
                        )

                        save_job({
                            "title": title,
                            "company": clean_text(row.get("company", "")),
                            "location": clean_text(row.get("location", "")),
                            "country": clean_text(row.get("country", "")),
                            "url": clean_text(row.get("url", "")),
                            "source": clean_text(row.get("source", "")),
                            "posted_date": clean_text(row.get("posted_date", "")),
                            "description": description,
                            "match_score": match,
                            "status": "New"
                        })

                        progress.progress((index + 1) / len(incoming))

                    st.success(f"{len(incoming)} jobs imported successfully.")

            except Exception as e:
                st.error(f"Import error: {e}")

    elif page == "⭐ Best Matches":
        st.header("⭐ Best Job Matches")
        df = load_jobs()

        if df.empty:
            st.info("No jobs available yet.")
        else:
            min_match = st.slider("Minimum Match Score", 0, 100, minimum_score)
            matches = df[df["match_score"] >= min_match].copy()

            st.write(f"{len(matches)} jobs match your criteria.")

            for _, job in matches.iterrows():
                with st.container():
                    st.subheader(f"[{job['id']}] {job['title']} — {job['company']}")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Match", f"{job['match_score']:.1f}%")
                    c2.write(f"📍 {job['location'] or 'N/A'}")
                    c3.write(f"🌍 {job['country'] or 'N/A'}")
                    c4.write(f"📌 {job['status']}")

                    if job["url"]:
                        st.markdown(f"[🔗 Open Original Job]({job['url']})")

                    with st.expander("View Job Description"):
                        st.write(job["description"])

                    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
                    with col_btn1:
                        if st.button(f"Mark Applied #{job['id']}", key=f"app_{job['id']}"):
                            update_status(job['id'], "Applied")
                            st.rerun()
                    with col_btn2:
                        if st.button(f"Mark Approved #{job['id']}", key=f"appr_{job['id']}"):
                            update_status(job['id'], "Approved")
                            st.rerun()

                    st.divider()

    elif page == "📋 Applications":
        st.header("📋 Application Pipeline")
        df = load_jobs()

        if df.empty:
            st.info("No applications yet.")
        else:
            statuses = [
                "New", "Review", "Approved", "Applied",
                "Recruiter Contact", "Interview", "Offer", "Rejected", "Closed"
            ]

            selected_status = st.selectbox("Filter by Status", ["All"] + statuses)
            if selected_status == "All":
                view = df
            else:
                view = df[df["status"] == selected_status]

            st.dataframe(
                view[
                    [
                        "id",
                        "title",
                        "company",
                        "location",
                        "match_score",
                        "status",
                        "url"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Update Application Status & Notes")

            job_options = df.to_dict("records")
            selected_job_record = st.selectbox(
                "Select Job",
                job_options,
                format_func=lambda j: f"[{j['id']}] {j['title']} — {j['company']} ({j['status']})"
            )

            if selected_job_record:
                job_id = selected_job_record["id"]
                current_status = selected_job_record["status"]
                current_notes = selected_job_record["notes"] or ""

                col_a, col_b = st.columns(2)
                with col_a:
                    status_index = statuses.index(current_status) if current_status in statuses else 0
                    new_status = st.selectbox("New Status", statuses, index=status_index)
                with col_b:
                    notes = st.text_area("Notes", value=current_notes)

                col_u1, col_u2 = st.columns([1, 4])
                with col_u1:
                    if st.button("💾 Save Update", type="primary"):
                        update_status(int(job_id), new_status)
                        update_notes(int(job_id), notes)
                        st.success("Application updated successfully.")
                        st.rerun()
                with col_u2:
                    if st.button("🗑️ Delete Job Record"):
                        delete_job(int(job_id))
                        st.warning("Job deleted.")
                        st.rerun()

            st.divider()
            st.download_button(
                "📥 Export Application Database",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="executive_job_pipeline.csv",
                mime="text/csv"
            )

    elif page == "📊 Analytics":
        st.header("📊 Career Search Analytics")
        df = load_jobs()

        if df.empty:
            st.info("Analytics will appear after jobs are collected.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Jobs by Status")
                status_counts = df["status"].value_counts()
                st.bar_chart(status_counts)

            with col2:
                st.subheader("Match Score Distribution")
                st.bar_chart(
                    df["match_score"]
                    .round()
                    .value_counts()
                    .sort_index()
                )

            st.subheader("Top Companies by Number of Opportunities")
            company_counts = df["company"].value_counts().head(15)
            st.bar_chart(company_counts)

    elif page == "⚙️ Search Settings":
        st.header("⚙️ Search Strategy & Active Connections")

        st.subheader("Connected Discovery Sources")
        st.success("✅ Connected Sources: Arbeitnow API, RemoteOK API, Google News RSS Search")

        if st.button("🚀 Test All Connected Discovery Sources", type="primary"):
            with st.spinner("Testing API and feed connections..."):
                res = run_automated_job_discovery(
                    target_titles,
                    target_locations,
                    target_industries,
                    priority_keywords,
                    profile
                )
                st.success(
                    f"Connection test complete! Discovered {res['total_discovered']} jobs, "
                    f"saved {res['unique_saved']} unique jobs ({res['high_priority']} high priority matches)."
                )

        st.subheader("Target Positions")
        st.write(target_titles)

        st.subheader("Target Geography")
        st.write(target_locations)

        st.subheader("Target Industries")
        st.write(target_industries)

        st.subheader("Priority Keywords")
        st.write(priority_keywords)

        st.subheader("Minimum High Priority Score")
        st.metric("Threshold", f"{minimum_score}%")

    st.divider()
    st.caption("Executive Job Scraper • V2 • Connected Multi-Source Job Discovery Engine")


if __name__ == "__main__":
    main()
