import os
from dotenv import load_dotenv
import streamlit as st

from crewai import Agent, Task, Crew, LLM

# -----------------------------
# LOAD ENV
# -----------------------------
load_dotenv()

# -----------------------------
# GEMINI LLM
# -----------------------------
llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------
# STREAMLIT CONFIG
# -----------------------------
st.set_page_config(page_title="AI News Summarizer", layout="wide")
st.title("📰 AI News Summarizer Agent")
st.caption("Summarize news articles in seconds using AI")

# -----------------------------
# SIDEBAR SETTINGS
# -----------------------------
st.sidebar.header("⚙️ Settings")

summary_type = st.sidebar.selectbox(
    "Summary Style",
    ["Short (3-4 lines)", "Medium (bullet points)", "Detailed"]
)

tone = st.sidebar.selectbox(
    "Tone",
    ["Neutral", "Professional", "Casual"]
)

# -----------------------------
# INPUT
# -----------------------------
st.subheader("📥 Enter News Article")

article = st.text_area(
    "Paste your news article here:",
    height=250,
    placeholder="Paste any news article..."
)

# -----------------------------
# BUTTON
# -----------------------------
if st.button("🚀 Summarize", use_container_width=True):

    if not article.strip():
        st.warning("⚠️ Please enter a news article")
        st.stop()

    with st.spinner("🧠 Analyzing and summarizing..."):

        # -----------------------------
        # AGENTS
        # -----------------------------
        analyst = Agent(
            role="News Analyst",
            goal="Extract key insights from news articles",
            backstory="Expert journalist skilled in analyzing complex news",
            llm=llm
        )

        summarizer = Agent(
            role="Summarizer",
            goal="Generate concise summaries",
            backstory="Professional writer specializing in summaries",
            llm=llm
        )

        fact_checker = Agent(
            role="Fact Extractor",
            goal="Extract important factual points",
            backstory="Detail-oriented analyst ensuring key facts are highlighted",
            llm=llm
        )

        # -----------------------------
        # TASKS
        # -----------------------------
        analysis_task = Task(
            description=f"""
            Analyze the following news article:

            ARTICLE:
            {article}

            Extract:
            - Main topic
            - Key events
            - Important people/places/orgs
            """,
            expected_output="""
            Clear structured analysis with bullet points
            """,
            agent=analyst
        )

        summary_task = Task(
            description=f"""
            Using the analysis, create a {summary_type} summary
            in a {tone.lower()} tone.
            """,
            expected_output="""
            Well-structured summary
            """,
            agent=summarizer
        )

        fact_task = Task(
            description="""
            Extract 3-5 important factual takeaways.
            """,
            expected_output="""
            Bullet points of key facts
            """,
            agent=fact_checker
        )

        # -----------------------------
        # CREW
        # -----------------------------
        crew = Crew(
            agents=[analyst, summarizer, fact_checker],
            tasks=[analysis_task, summary_task, fact_task],
            verbose=False
        )

        result = crew.kickoff()

        # ✅ FIX: Extract text from CrewOutput
        output_text = result.raw.strip()

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.success("✅ Summary Ready!")

    # Split output (optional enhancement)
    st.subheader("📝 Summary & Insights")
    st.markdown(output_text)

    # -----------------------------
    # SIDE INFO
    # -----------------------------
    st.subheader("💡 Why this matters")

    st.write("""
    - ⏱ Saves time reading long articles  
    - 🧠 Helps quick understanding  
    - 📊 Extracts key facts instantly  
    """)

    # -----------------------------
    # DOWNLOAD BUTTON (FIXED)
    # -----------------------------
    st.download_button(
        label="⬇️ Download Summary",
        data=output_text,  # ✅ FIXED
        file_name="news_summary.txt",
        mime="text/plain"
    )