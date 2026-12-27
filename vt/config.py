"""Run settings for Vibe Trends 2027, Part 1. Values come from the reusable prompt and the engineering spec."""
from pathlib import Path

import os as _os
RUN_ID = _os.environ.get("VT_RUN", "VT2027_20261224_V2")  # V2: first scripted run; V3 (2026-12-25): relaxed extraction + tech scope
FROM = "2026-10-01"
THROUGH = "2026-12-24"                 # inclusive
SHORT = (2027, 2027)
LONG = (2028, 2030)
TIMEZONE = "Asia/Kolkata"
DRIVE_FOLDER = "17wJdSBQSkbvxxpJ0K3jFzMmLzs8iw6LN"
PILOT_SHEET = "1I6674YwR778T3tQNiE9Lgv9ubmLreNcKCavy_3nVaQE"

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / RUN_ID
DB_PATH = RUN_DIR / "vt.sqlite"
ENV_FILE = ROOT / ".env"   # this project's own keys (git-ignored); moved out of vibe-roll/.env on 2026-12-28

# ---- Models and budget -----------------------------------------------------------------------------
MODEL = "claude-haiku-5-5"
PRICE_IN_PER_M = 0.10                  # USD, prompts up to 100K tokens
PRICE_OUT_PER_M = 0.50
USD_TO_INR = 86.0
BUDGET_INR = 700.0                     # hard stop: no new Claude call once spend reaches this
STAGE_BUDGET_INR = {"extract": 400.0, "extract_v3": 620.0}  # extraction stops here, keeping ~₹100 for review, tags, evidence and history
EFFORT = {"extract": "medium", "review": "medium", "tag": "low", "extract_v3": "low", "trend_canon": "low", "trend_votes": "low", "trend_applied": "low"}

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # all-mpnet-base-v2 is better but a 420 MB download
CLUSTER_THRESHOLD = 0.30               # cosine distance, average linkage; see `sensitivity` output
SENSITIVITY_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

# ---- Search ------------------------------------------------------------------------------------------
TAVILY_MAX_RESULTS = 15
FETCH_WORKERS = 8
LLM_WORKERS = int(_os.environ.get("VT_WORKERS", "4"))
MAX_ARTICLE_CHARS = 60000              # ~15K tokens; longer sources are cut and flagged
# Free pre-filter before extraction: the text must mention a horizon year or forecast language.
FORECAST_PATTERN = r"\b(2027|2028|2029|2030|next year|predict\w*|forecast\w*|by the end of the decade)\b"

# Encyclopedias and AI-generated aggregators restate others' forecasts without being a voice themselves.
# Skipped before extraction (logged with the reason). Extend after looking at the source list.
BLOCKED_SITES = ["grokipedia.com", "wikipedia.org", "w3test.com", "quora.com", "pinterest.com"]

BROAD_QUERIES = [
    "AI predictions 2027",
    "AI forecasts for 2027",
    "AI predictions for 2027 experts",
    "what will happen in AI in 2027",
    "AI trends 2027 predictions report",
    "AI by 2030 forecast",
    "AGI timeline prediction 2027 2028",
    "AI 2028 predictions",
    "artificial intelligence outlook 2027",
    "AI agents predictions 2027",
    "AI model capabilities forecast 2027",
    "AI infrastructure data centers forecast 2027 2030",
    "AI chips compute forecast 2027",
    "robotics physical AI predictions 2027",
    "humanoid robots forecast 2030",
    "AI security predictions 2027",
    "AI regulation predictions 2027",
    "AI jobs labour market forecast 2027 2030",
    "AI economy productivity forecast 2030",
    "AI research breakthroughs predicted 2027",
    "AI coding software engineering predictions 2027",
    "enterprise AI adoption predictions 2027",
    "open source AI models predictions 2027",
    "small language models predictions 2027",
    "JEPA world models predictions",
    "Chinese AI models forecast 2027",
    "AI podcast predictions 2027 transcript",
    "AI 2027 predictions newsletter substack",
    "AI predictions 2027 interview",
    "AI investment bubble forecast 2027",
    # India
    "India AI predictions 2027",
    "India AI outlook 2027 experts",
    "Indian sovereign AI model forecast",
    "IndiaAI Mission 2027 targets predictions",
    "India AI jobs IT services forecast 2027",
    "India AI startups predictions 2027",
    "Indian tech leaders AI predictions 2027",
    "India data centres AI forecast 2030",
    "AI in India 2030 forecast",
    "Indic language AI models predictions",
]

# Seeded from the pilot's 41 voices plus well-known Indian and global forecasters.
# Discovered voices are added by the `expand` stage.
EXPERTS = {
    "India": [
        "Nandan Nilekani", "Rajan Anandan", "Nisheeth Srivastava", "S Krishnan MeitY", "Abhishek Singh IndiaAI",
        "Ashwini Vaishnaw", "Bhavish Aggarwal", "Vishal Sikka", "Salil Parekh", "K Krithivasan",
        "C Vijayakumar", "Vivek Raghavan Sarvam", "Debjani Ghosh", "Kris Gopalakrishnan", "Sridhar Vembu",
        "Kunal Shah", "Paras Chopra", "Rajeev Chandrasekhar", "Anupam Khazanchi", "Javed Anwer",
        "Akash Ambani AI", "Mukesh Ambani AI", "Nikesh Arora", "Arvind Krishna IBM", "Sangeeta Gupta Nasscom",
    ],
    "Global": [
        "Sam Altman", "Dario Amodei", "Demis Hassabis", "Yann LeCun", "Geoffrey Hinton", "Yoshua Bengio",
        "Andrej Karpathy", "Andrew Ng", "Fei-Fei Li", "Satya Nadella", "Sundar Pichai", "Jensen Huang",
        "Mustafa Suleyman", "Jack Clark", "Daniel Kokotajlo", "Ege Erdil", "Dwarkesh Patel", "Gary Marcus",
        "Ethan Mollick", "Nathan Benaich", "Kai-Fu Lee", "Arvind Narayanan", "Max Tegmark", "Stuart Russell",
        "Elon Musk", "Mark Zuckerberg", "Benedict Evans", "Azeem Azhar", "Casey Newton", "Tyler Cowen",
        "Ilya Sutskever", "Matthew Oostveen", "Adam Gleave", "Rumman Chowdhury", "Henry Shevlin",
        "Erik Brynjolfsson", "Daron Acemoglu", "Kevin Scott Microsoft", "Marc Benioff", "Masayoshi Son",
    ],
    "Institution": [
        "Gartner", "Forrester", "IDC", "McKinsey", "Deloitte", "PwC", "Goldman Sachs", "Nasscom",
        "State of AI Report", "Stanford HAI", "Epoch AI", "METR", "CB Insights", "Morgan Stanley", "EY India",
    ],
}

# ---- Evidence features (stored beside the ranking; no weights until approved) ------------------------
CURRENT_PERIOD = ("2025-12-25", "2026-12-24")   # 12 months to the cutoff
PRIOR_PERIOD = ("2024-12-25", "2025-12-24")     # the 12 months before, for growth
# Same organisation under different names (applied after the automatic alias merge)
VOICE_ALIASES = {"Air Street Capital": "State of AI Report", "Nathan Benaich": "State of AI Report",
                 "AI 2027 project": "AI Futures Project"}
CONVICTION_EXCLUDE_SOURCES = ["aggregator_or_content_farm"]   # relevant expertise is an inclusion criterion
DEDUPE_TOP_N = 40                                # merge pass over the top N per category x horizon
EVIDENCE_TOP_N = 15                              # evidence only for the top N by conviction per category x horizon
APPLIED_MAX_RESULTS = 5                          # Tavily results per prediction for deployments/funding
HISTORY_MAX_VOICES = 40                          # voices checked for past forecast accuracy
GITHUB_DELAY_S = 6.5                             # 10 searches/min without a token; set GITHUB_TOKEN for 30/min
REDDIT_DELAY_S = 6.5
UA_RESEARCH = "VibeTrendsResearch/2.0 (https://github.com/ragamudra/vibe-trends; non-commercial AI forecast study)"

# ---- Composite score (weights approved by the user on 2026-12-25; editable in the sheet's Weights tab) ---
# Each group is the mean of its features after percentile scaling to 0-1. Missing -> neutral 0.5, flagged.
SCORE_GROUPS = [
    # (key, label, weight %, features, description)
    ("support", "Expert support", 35, ["support_net"], "distinct supporters minus opponents"),
    ("applied", "Applied maturity and investment", 15,
     ["applied_maturity_level", "applied_deployments", "applied_investing_companies", "applied_funding_rounds"],
     "maturity level, deployments, investing companies, funding rounds (ignored when the results were not relevant)"),
    ("track", "Supporters' track record", 10, ["supporter_pooled_accuracy"],
     "pooled past accuracy of supporters; unknown counts as neutral"),
    ("independence", "Source independence", 10, ["independent_sources", "distinct_sites"],
     "independent articles and distinct sites"),
    ("research", "Research momentum", 10,
     ["openalex_papers_current", "openalex_papers_growth", "openalex_citations_top50_current"],
     "OpenAlex papers, growth and citations"),
    ("developer", "Developer momentum", 10,
     ["github_new_repos_current", "github_new_repos_growth", "github_top10_active_last_90d", "github_stars_top10_new_repos"],
     "GitHub new repositories, growth, recent activity and stars"),
    ("community", "Community attention", 5,
     ["hackernews_stories_current", "hackernews_stories_growth", "hackernews_points_top100_current"],
     "Hacker News stories, growth and points (Reddit blocked)"),
    ("public", "Public interest", 5, ["wikipedia_pageviews_current", "wikipedia_pageviews_growth"],
     "Wikipedia pageviews and growth"),
    ("authority", "Source authority", 0, ["source_authority_max", "source_authority_mean"],
     "standing of the sites a prediction comes from (research body, major outlet ... personal blog); weight 0 until set"),
]
AUTHORITY = {"research_institution": 1.0, "major_publication": 0.9, "industry_analyst": 0.85, "official_body": 0.85,
             "company_official": 0.7, "trade_media": 0.6, "newsletter_or_podcast": 0.5, "personal_blog": 0.3,
             "aggregator_or_content_farm": 0.1, "other": 0.4}
MATURITY_LEVEL = {"research": 0.0, "prototype": 0.25, "pilot": 0.5, "early_deployment": 0.75, "widespread": 1.0}

TAXONOMY = {
    "C01": "Foundational AI Research",
    "C02": "Model Capabilities",
    "C03": "Agentic AI",
    "C04": "Physical AI",
    "C05": "AI Engineering",
    "C06": "AI Infrastructure",
    "C07": "AI Security and Governance",
    "C08": "Applied AI",
    "C09": "AI Economics and Society",
}

# Coverage audit (spec §14). Reported as match / weak / gap; never used to boost rank.
COVERAGE_TOPICS = {
    "Smaller models": "small language models, compact or on-device models, distillation, cheaper smaller models",
    "JEPA": "JEPA, joint embedding predictive architecture, world models, Yann LeCun's non-LLM architectures",
    "AI security": "AI security, AI-enabled cyberattacks, model weight theft, prompt injection, AI safety incidents",
    "Chinese models": "Chinese AI models, DeepSeek, Qwen, Kimi, China's AI labs overtaking or matching US labs",
    "Indian sovereign models": "Indian sovereign AI models, Sarvam, IndiaAI Mission foundation models, Indic language LLMs",
    "Regulation": "AI regulation, AI laws, EU AI Act, US AI legislation, government AI rules",
}
COVERAGE_MATCH, COVERAGE_WEAK = 0.55, 0.40     # cosine similarity cut-offs

# ---- V3 step C (2026-12-25): searches aimed at technology shifts, phrased as prediction questions ----------------
TECH_QUERIES = [
    "predictions for AI models in 2027", "how AI models will change in 2027", "what comes after large language models predictions",
    "next AI architecture after transformers prediction", "AI research predictions 2027", "machine learning predictions for 2027",
    "small language models predictions 2027", "on-device AI predictions 2027", "open-weight models predictions 2027",
    "world models predictions 2027", "reasoning models predictions 2027", "test-time compute scaling predictions",
    "AI agents technology predictions 2027", "multimodal AI predictions 2027", "AI video generation predictions 2027",
    "voice AI predictions 2027", "robotics foundation models predictions 2027", "AI inference efficiency predictions 2027",
    "LLM predictions 2027", "AI engineering predictions 2027", "AI coding agents predictions 2027",
    "continual learning AI predictions", "AI scaling predictions 2027", "open source AI predictions 2027",
    "edge AI hardware predictions 2027", "frontier AI labs what to expect in 2027", "AI 2026 year in review what to expect in 2027",
    "what AI researchers expect next year", "AI trends 2027 for developers", "India AI models predictions 2027",
]
TECH_VOICES = [
    "Andrej Karpathy", "Yann LeCun", "Sebastian Raschka", "Simon Willison", "Nathan Lambert", "Jim Fan", "Shawn Wang swyx",
    "Francois Chollet", "Noam Brown", "Jeff Dean", "Oriol Vinyals", "Percy Liang", "Chip Huyen", "Andrew Ng", "Thomas Wolf",
    "Clem Delangue", "Tri Dao", "Albert Gu", "Jason Wei", "Lilian Weng", "Soumith Chintala", "Pratyush Kumar Sarvam",
    "Vivek Raghavan Sarvam", "Ilya Sutskever", "Demis Hassabis", "Jack Clark", "Dwarkesh Patel", "Ethan Mollick",
    "Arvind Narayanan", "Mustafa Suleyman",
]
