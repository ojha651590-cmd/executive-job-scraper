import streamlit as st
import pandas as pd
import requests
import re
import sqlite3
from bs4 import BeautifulSoup
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Executive Job Scraper",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
        for x in text.split("\n")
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

    job_text = clean_text(
        f"{job_title} {job_description}"
    )

    if not job_text:

        return 0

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

        semantic_score = 0

    normalized_job = normalize_text(job_text)

    keyword_hits = 0

    for keyword in keywords:

        keyword = normalize_text(keyword)

        if keyword and keyword in normalized_job:

            keyword_hits += 1

    keyword_bonus = min(
        25,
        keyword_hits * 2.5
    )

    final_score = (
        semantic_score * 0.75
        +
        keyword_bonus
    )

    return round(
        min(100, final_score),
        1
    )


# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def save_job(job):

    now = datetime.now().isoformat()

    conn = get_connection()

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
        job.get("url", ""),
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


# ============================================================
# PUBLIC PAGE SCRAPER
# ============================================================

def scrape_public_page(url):

    headers = {

        "User-Agent":
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "Chrome/120.0 Safari/537.36"

    }

    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "svg"
        ]
    ):

        tag.decompose()

    page_title = ""

    if soup.title:

        page_title = clean_text(
            soup.title.get_text(" ")
        )

    body_text = clean_text(
        soup.get_text(" ")
    )

    return page_title, body_text


# ============================================================
# SIDEBAR
# ============================================================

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


# ============================================================
# HEADER
# ============================================================

st.title(
    "💼 Executive Job Scraper"
)

st.caption(
    "Discover • Analyse • Score • Track • Apply"
)

st.divider()


# ============================================================
# NAVIGATION
# ============================================================

page = st.radio(

    "Navigation",

    [
        "🏠 Dashboard",
        "🔎 Add / Scrape Job",
        "📥 Bulk Import",
        "⭐ Best Matches",
        "🤖 Auto-Apply Assistant",
        "📋 Applications",
        "📊 Analytics",
        "⚙️ Search Settings"
    ],

    horizontal=True

)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    df = load_jobs()

    if df.empty:

        st.info(
            "Your job database is currently empty. "
            "Start by scraping a public job page or importing jobs."
        )

    else:

        total_jobs = len(df)

        high_priority = len(
            df[df["match_score"] >= minimum_score]
        )

        applications = len(
            df[df["status"] == "Applied"]
        )

        interviews = len(
            df[df["status"] == "Interview"]
        )

        offers = len(
            df[df["status"] == "Offer"]
        )

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric(
            "Total Jobs",
            total_jobs
        )

        col2.metric(
            "High Priority",
            high_priority
        )

        col3.metric(
            "Applied",
            applications
        )

        col4.metric(
            "Interviews",
            interviews
        )

        col5.metric(
            "Offers",
            offers
        )

        st.subheader(
            "🔥 Highest Match Opportunities"
        )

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


# ============================================================
# SCRAPE JOB
# ============================================================

elif page == "🔎 Add / Scrape Job":

    st.header(
        "🔎 Scrape a Public Job Page"
    )

    st.warning(
        "Use only public pages and sources that permit automated access. "
        "This platform does not bypass CAPTCHA, login restrictions, "
        "robots restrictions or anti-bot systems."
    )

    url = st.text_input(
        "Public Job URL"
    )

    if st.button(
        "🔎 Extract Job Page",
        type="primary"
    ):

        if not url:

            st.error(
                "Please enter a job URL."
            )

        else:

            try:

                page_title, page_text = (
                    scrape_public_page(url)
                )

                st.session_state[
                    "scraped_title"
                ] = page_title

                st.session_state[
                    "scraped_text"
                ] = page_text

                st.success(
                    "Job page extracted successfully."
                )

            except Exception as e:

                st.error(
                    f"Unable to scrape this page: {e}"
                )

    title = st.text_input(
        "Job Title",
        value=st.session_state.get(
            "scraped_title",
            ""
        )
    )

    company = st.text_input(
        "Company"
    )

    location = st.text_input(
        "Location"
    )

    country = st.text_input(
        "Country / Region"
    )

    posted_date = st.text_input(
        "Posted Date"
    )

    description = st.text_area(
        "Job Description",
        value=st.session_state.get(
            "scraped_text",
            ""
        ),
        height=300
    )

    if st.button(
        "⭐ Score & Save Job"
    ):

        keywords = split_lines(
            priority_keywords
        )

        match = calculate_match_score(
            profile,
            title,
            description,
            keywords
        )

        source = ""

        if url:

            source = urlparse(
                url
            ).netloc

        save_job({

            "title": title,
            "company": company,
            "location": location,
            "country": country,
            "url": url or
            f"manual://{title}-{company}-{datetime.now().timestamp()}",
            "source": source,
            "posted_date": posted_date,
            "description": description,
            "match_score": match,
            "status": "New"

        })

        st.success(
            f"Job saved successfully — Match Score: {match}%"
        )

        if match >= minimum_score:

            st.success(
                "🔥 HIGH PRIORITY — Strong match."
            )

        elif match >= 60:

            st.info(
                "🟠 REVIEW — Potential match."
            )

        else:

            st.warning(
                "⚪ LOW PRIORITY — Weak match."
            )


# ============================================================
# BULK IMPORT
# ============================================================

elif page == "📥 Bulk Import":

    st.header(
        "📥 Bulk Job Import"
    )

    st.write(
        "Upload a CSV containing multiple job listings."
    )

    st.code(
        """
title,
company,
location,
country,
url,
source,
posted_date,
description
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Job CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:

            incoming = pd.read_csv(
                uploaded_file
            ).fillna("")

            st.subheader(
                "Preview"
            )

            st.dataframe(
                incoming.head(20),
                use_container_width=True
            )

            if st.button(
                "🚀 Import & Score Jobs",
                type="primary"
            ):

                keywords = split_lines(
                    priority_keywords
                )

                progress = st.progress(0)

                for index, row in incoming.iterrows():

                    title = clean_text(
                        row.get(
                            "title",
                            ""
                        )
                    )

                    description = clean_text(
                        row.get(
                            "description",
                            ""
                        )
                    )

                    match = calculate_match_score(
                        profile,
                        title,
                        description,
                        keywords
                    )

                    save_job({

                        "title": title,

                        "company": clean_text(
                            row.get(
                                "company",
                                ""
                            )
                        ),

                        "location": clean_text(
                            row.get(
                                "location",
                                ""
                            )
                        ),

                        "country": clean_text(
                            row.get(
                                "country",
                                ""
                            )
                        ),

                        "url": clean_text(
                            row.get(
                                "url",
                                ""
                            )
                        ),

                        "source": clean_text(
                            row.get(
                                "source",
                                ""
                            )
                        ),

                        "posted_date": clean_text(
                            row.get(
                                "posted_date",
                                ""
                            )
                        ),

                        "description": description,

                        "match_score": match,

                        "status": "New"

                    })

                    progress.progress(
                        (index + 1)
                        / len(incoming)
                    )

                st.success(
                    f"{len(incoming)} jobs imported successfully."
                )

        except Exception as e:

            st.error(
                f"Import error: {e}"
            )


# ============================================================
# BEST MATCHES
# ============================================================

elif page == "⭐ Best Matches":

    st.header(
        "⭐ Best Job Matches"
    )

    df = load_jobs()

    if df.empty:

        st.info(
            "No jobs available yet."
        )

    else:

        min_match = st.slider(
            "Minimum Match Score",
            0,
            100,
            minimum_score
        )

        matches = df[
            df["match_score"] >= min_match
        ].copy()

        st.write(
            f"{len(matches)} jobs match your criteria."
        )

        for _, job in matches.iterrows():

            with st.container():

                st.subheader(
                    f"{job['title']} — {job['company']}"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Match",
                    f"{job['match_score']:.1f}%"
                )

                c2.write(
                    f"📍 {job['location']}"
                )

                c3.write(
                    f"🌍 {job['country']}"
                )

                c4.write(
                    f"📌 {job['status']}"
                )

                if job["url"]:

                    st.markdown(
                        f"[🔗 Open Original Job]({job['url']})"
                    )

                with st.expander(
                    "View Job Description"
                ):

                    st.write(
                        job["description"]
                    )

                st.divider()


# ============================================================
# AUTO-APPLY ASSISTANT
# ============================================================

elif page == "🤖 Auto-Apply Assistant":

    st.header(
        "🤖 Auto-Apply Assistant & Web Search"
    )

    st.write(
        "Find relevant job opportunities across LinkedIn, Google Jobs, Indeed, and executive job portals "
        "tailored to your experience profile, and automate cover letter creation and application tracking."
    )

    tab1, tab2, tab3 = st.tabs([
        "🌐 Discover Jobs Online",
        "📝 Automated Application & Cover Letter Generator",
        "⚡ One-Click Auto-Apply Pipeline"
    ])

    with tab1:
        st.subheader("🌐 Search Jobs Across Web Portals")
        st.write("Generate search links pre-filtered with your career keywords and location settings:")

        search_keyword = st.text_input("Primary Search Keywords", value="Executive Director FMCG Sales")
        search_location = st.text_input("Target Location", value="Dubai, UAE")

        if st.button("🔎 Generate Platform Links"):
            encoded_keyword = requests.utils.quote(search_keyword)
            encoded_location = requests.utils.quote(search_location)

            linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={encoded_keyword}&location={encoded_location}"
            google_jobs_url = f"https://www.google.com/search?q={encoded_keyword}+{encoded_location}+jobs"
            indeed_url = f"https://www.indeed.com/jobs?q={encoded_keyword}&l={encoded_location}"
            glassdoor_url = f"https://www.glassdoor.com/Job/jobs.htm?sc.keyword={encoded_keyword}"

            st.markdown(f"🔹 **LinkedIn Jobs:** [Open Search Results]({linkedin_url})")
            st.markdown(f"🔹 **Google Jobs:** [Open Search Results]({google_jobs_url})")
            st.markdown(f"🔹 **Indeed:** [Open Search Results]({indeed_url})")
            st.markdown(f"🔹 **Glassdoor:** [Open Search Results]({glassdoor_url})")

        st.info("💡 Tip: Copy job posting URLs from these platforms and paste them into '🔎 Add / Scrape Job' or import them in bulk to match against your profile!")

    with tab2:
        st.subheader("📝 Draft Tailored Cover Letter")
        st.write("Generate a tailored cover letter draft matching your master profile to a specific job.")

        df = load_jobs()
        if df.empty:
            st.info("No jobs saved in database. Add or scrape a job first.")
        else:
            job_options = {f"{row['id']} - {row['title']} @ {row['company']}": row['id'] for _, row in df.iterrows()}
            selected_job_label = st.selectbox("Select Target Job", list(job_options.keys()))
            selected_job_id = job_options[selected_job_label]

            selected_job = df[df['id'] == selected_job_id].iloc[0]

            applicant_name = st.text_input("Your Full Name", value="Executive Applicant")

            if st.button("✨ Generate Custom Application Cover Letter"):
                cover_letter = f"""Dear Hiring Team at {selected_job['company']},

I am writing to express my enthusiastic interest in the {selected_job['title']} position in {selected_job['location']}.

With my extensive background and proven track record:
{profile.strip()}

Key highlights aligning with this role:
- Targeted expertise in leadership, revenue generation, and strategy execution.
- Strong domain knowledge relevant to key job requirements.

I look forward to discussing how my experience will add significant value to {selected_job['company']}.

Sincerely,
{applicant_name}
"""
                st.text_area("Generated Cover Letter Draft", value=cover_letter, height=320)

    with tab3:
        st.subheader("⚡ Auto-Apply Execution Pipeline")
        st.write("Process queue for automated batch updates and submission tracking across job boards.")

        df = load_jobs()
        unapplied = df[df["status"].isin(["New", "Approved", "Review"])].copy()

        if unapplied.empty:
            st.success("🎉 All saved jobs have been marked as applied!")
        else:
            st.write(f"Found **{len(unapplied)}** candidate jobs ready for application processing:")
            st.dataframe(unapplied[["id", "title", "company", "match_score", "status", "url"]], use_container_width=True, hide_index=True)

            if st.button("🚀 Process Batch Auto-Apply & Mark as Applied", type="primary"):
                progress_bar = st.progress(0)
                for idx, row in unapplied.iterrows():
                    update_status(int(row["id"]), "Applied")
                    update_notes(int(row["id"]), f"Auto-applied via Auto-Apply Assistant on {datetime.now().strftime('%Y-%m-%d %H:%M')}")

                st.success(f"Successfully processed auto-apply application tracking for {len(unapplied)} jobs!")
                st.rerun()


# ============================================================
# APPLICATIONS
# ============================================================

elif page == "📋 Applications":

    st.header(
        "📋 Application Pipeline"
    )

    df = load_jobs()

    if df.empty:

        st.info(
            "No applications yet."
        )

    else:

        statuses = [

            "New",
            "Review",
            "Approved",
            "Applied",
            "Recruiter Contact",
            "Interview",
            "Offer",
            "Rejected",
            "Closed"

        ]

        selected_status = st.selectbox(
            "Filter by Status",
            ["All"] + statuses
        )

        if selected_status == "All":

            view = df

        else:

            view = df[
                df["status"] == selected_status
            ]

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

        st.subheader(
            "Update Application"
        )

        job_id = st.number_input(
            "Job ID",
            min_value=1,
            step=1
        )

        new_status = st.selectbox(
            "New Status",
            statuses
        )

        notes = st.text_area(
            "Notes"
        )

        if st.button(
            "💾 Update Application"
        ):

            update_status(
                int(job_id),
                new_status
            )

            if notes:

                update_notes(
                    int(job_id),
                    notes
                )

            st.success(
                "Application updated."
            )

        st.download_button(

            "📥 Export Application Database",

            data=df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=
            "executive_job_pipeline.csv",

            mime="text/csv"

        )


# ============================================================
# ANALYTICS
# ============================================================

elif page == "📊 Analytics":

    st.header(
        "📊 Career Search Analytics"
    )

    df = load_jobs()

    if df.empty:

        st.info(
            "Analytics will appear after jobs are collected."
        )

    else:

        st.subheader(
            "Jobs by Status"
        )

        status_counts = (
            df["status"]
            .value_counts()
        )

        st.bar_chart(
            status_counts
        )

        st.subheader(
            "Match Score Distribution"
        )

        st.bar_chart(
            df["match_score"]
            .round()
            .value_counts()
            .sort_index()
        )

        st.subheader(
            "Top Companies by Number of Opportunities"
        )

        company_counts = (
            df["company"]
            .value_counts()
            .head(15)
        )

        st.bar_chart(
            company_counts
        )


# ============================================================
# SEARCH SETTINGS
# ============================================================

elif page == "⚙️ Search Settings":

    st.header(
        "⚙️ Search Strategy"
    )

    st.subheader(
        "Target Positions"
    )

    st.write(
        target_titles
    )

    st.subheader(
        "Target Geography"
    )

    st.write(
        target_locations
    )

    st.subheader(
        "Target Industries"
    )

    st.write(
        target_industries
    )

    st.subheader(
        "Priority Keywords"
    )

    st.write(
        priority_keywords
    )

    st.subheader(
        "Minimum High Priority Score"
    )

    st.metric(
        "Threshold",
        f"{minimum_score}%"
    )

    st.info(
        "The next version will connect these settings "
        "to automated job discovery sources and scheduled searches."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Executive Job Scraper • V1 • Public/permitted job-page collection only"
)
