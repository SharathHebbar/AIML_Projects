# PubMed Clinical & Statistical Auditor

A clean, lightweight Streamlit MVP web application that searches PubMed for recent biomedical manuscripts (or ingests uploaded PDFs) and generates structured clinical and statistical summaries using Pydantic-validated LLM outputs.

## Key Features

### 1. PubMed Integration (Finder)
- Queries PubMed directly via the **E-utilities REST API** (`requests` + XML parsing) using preset and user-editable search terms (e.g., *noninvasive prenatal testing*, *single-gene cfDNA*, *fetal RhD*).
- Filters results by publication date range (last 30, 90, 180, or 365 days).
- Displays article **title**, **authors**, **journal**, **publication date**, **abstract**, and a direct **PubMed link**.

### 2. Structured LLM Summarization (Auditor)
- Modular LLM integration supporting **OpenAI**, **Anthropic**, and **Groq**—bring your own API key directly in the sidebar.
- Enforces structured JSON output via **Pydantic** (`ClinicalAuditSummary`) to extract:
  - **Study Design & Cohort:** Study design, sample size (*N*), population type (selected vs. unselected), and follow-up/attrition rate.
  - **Key Metrics:** Sensitivity, specificity, PPV, NPV, confidence intervals, and other notable metrics.
  - **Methodological Caveats:** 1–2 concise bullets flagging potential sample size limitations, selection bias, or missing confirmation.
  - **Clinical Takeaway:** 3 plain-language bullet points tailored for clinicians and genetic counselors.
- Uses native structured outputs (`beta.chat.completions.parse`) for OpenAI, plus explicit schema prompts and safe defaults for Anthropic and Groq.

### 3. Simple UI & Export (Streamlit)
- Single-page Streamlit interface with a sidebar for API key entry, model selection, keyword presets, custom queries, and date filters.
- Supports auditing either fetched PubMed abstracts or locally uploaded PDF manuscripts (via **PyMuPDF**).
- One-click export of all generated audits to **Markdown (`.md`)** or **CSV (`.csv`)**.

---


## Local Setup

```sh
uv sync
```


## To Run

```sh
streamlit run app.py
```


## ScreenShots

![PubMed Finder Page](assets/pubmed_finder.png)
![Audit Reports](assets/audit_reports.png)