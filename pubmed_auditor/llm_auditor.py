import json
from typing import List, Optional
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Pydantic Output Schema
# ---------------------------------------------------------------------------

class StudyDesignCohort(BaseModel):
    study_design: str = Field(
        default="Not reported",
        description="Type of study (e.g., prospective cohort, retrospective case-control, meta-analysis).",
    )
    sample_size_n: str = Field(
        default="Not reported",
        description="Total sample size (N) and key subgroups if reported, else 'Not reported'.",
    )
    population_type: str = Field(
        default="Not reported",
        description="Indicate whether the cohort is selected (e.g., high-risk/referred) vs. unselected (e.g., general screening) and brief context.",
    )
    follow_up_attrition: str = Field(
        default="Not reported",
        description="Follow-up duration and attrition/loss-to-follow-up rate if reported, else 'Not reported'.",
    )


class KeyMetrics(BaseModel):
    sensitivity: str = Field(
        default="Not reported",
        description="Sensitivity with 95% CI if reported, else 'Not reported'.",
    )
    specificity: str = Field(
        default="Not reported",
        description="Specificity with 95% CI if reported, else 'Not reported'.",
    )
    ppv: str = Field(
        default="Not reported",
        description="Positive Predictive Value (PPV) with 95% CI if reported, else 'Not reported'.",
    )
    npv: str = Field(
        default="Not reported",
        description="Negative Predictive Value (NPV) with 95% CI if reported, else 'Not reported'.",
    )
    other_metrics: Optional[str] = Field(
        default="None",
        description="Any other notable statistical metrics (e.g., AUC, no-call rate, failure rate, LOD).",
    )


class ClinicalAuditSummary(BaseModel):
    study_design_cohort: StudyDesignCohort
    key_metrics: KeyMetrics
    methodological_caveats: List[str] = Field(
        default_factory=lambda: ["Not reported."],
        description="1–2 concise bullets flagging potential sample size limitations, spectrum/selection bias, or missing confirmation.",
    )
    clinical_takeaway: List[str] = Field(
        default_factory=lambda: ["Not reported."],
        description="Exactly 3 concise, plain-language bullet points tailored for clinicians and genetic counselors.",
    )


# ---------------------------------------------------------------------------
# 2. Modular Prompt Template (Explicit Top-Level Keys)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert clinical geneticist and biostatistician auditing biomedical manuscripts.
Extract only facts explicitly supported by the provided text. Never fabricate statistics or confidence intervals; if a metric is missing, write "Not reported".

You MUST return a JSON object with these exact top-level keys:
- "study_design_cohort": object with keys "study_design", "sample_size_n", "population_type", "follow_up_attrition"
- "key_metrics": object with keys "sensitivity", "specificity", "ppv", "npv", "other_metrics"
- "methodological_caveats": array of 1–2 strings flagging sample size, selection bias, lack of confirmatory testing, or assay limitations
- "clinical_takeaway": array of exactly 3 strings (plain-language bullets for clinicians and genetic counselors)

Full JSON schema:
{schema}
""".format(schema=json.dumps(ClinicalAuditSummary.model_json_schema(), indent=2))


# ---------------------------------------------------------------------------
# 3. Multi-Provider LLM Runner
# ---------------------------------------------------------------------------

DEFAULT_MODELS = {
    "OpenAI": "gpt-4o-mini",
    "Anthropic": "claude-3-5-sonnet-20241022",
    "Groq": "llama-3.3-70b-versatile",
}


def generate_audit(
    text: str,
    provider: str,
    api_key: str,
    model_name: Optional[str] = None,
    title: str = "",
) -> ClinicalAuditSummary:
    """Routes the text to the selected LLM provider and validates output with Pydantic."""
    if not api_key:
        raise ValueError(f"Please provide a valid {provider} API key in the sidebar.")

    model = model_name or DEFAULT_MODELS[provider]
    user_prompt = f"Manuscript Title: {title}\n\nText to Audit:\n{text}"

    if provider == "OpenAI":
        raw_json = _call_openai(api_key, model, user_prompt)
    elif provider == "Anthropic":
        raw_json = _call_anthropic(api_key, model, user_prompt)
    elif provider == "Groq":
        raw_json = _call_groq(api_key, model, user_prompt)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    return ClinicalAuditSummary.model_validate_json(_strip_code_fences(raw_json))


def _call_openai(api_key: str, model: str, user_prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    resp = client.beta.chat.completions.parse(
        model=model,
        response_format=ClinicalAuditSummary,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return resp.choices[0].message.parsed.model_dump_json()


def _call_groq(api_key: str, model: str, user_prompt: str) -> str:
    from groq import Groq

    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return resp.choices[0].message.content


def _call_anthropic(api_key: str, model: str, user_prompt: str) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=1500,
        temperature=0.1,
        system=SYSTEM_PROMPT + "\nReturn ONLY the raw JSON object with no markdown fences or extra commentary.",
        messages=[{"role": "user", "content": user_prompt}],
    )
    return resp.content[0].text


def _strip_code_fences(text: str) -> str:
    """Removes optional ```json ... ``` wrappers if an LLM includes them."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    return cleaned.strip()


# ---------------------------------------------------------------------------
# 4. Export Helpers
# ---------------------------------------------------------------------------

def summary_to_markdown(title: str, meta: dict, audit: ClinicalAuditSummary) -> str:
    """Formats a ClinicalAuditSummary into a clean Markdown report."""
    caveats_md = "\n".join(f"- {c}" for c in audit.methodological_caveats)
    takeaway_md = "\n".join(f"- {t}" for t in audit.clinical_takeaway)

    return f"""## {title}
- **Authors:** {meta.get('authors', 'N/A')}
- **Journal:** {meta.get('journal', 'N/A')} | **Date:** {meta.get('pub_date', 'N/A')}
- **Source:** {meta.get('url', 'Uploaded PDF')}

### Study Design & Cohort
- **Design:** {audit.study_design_cohort.study_design}
- **Sample Size (N):** {audit.study_design_cohort.sample_size_n}
- **Population:** {audit.study_design_cohort.population_type}
- **Follow-up / Attrition:** {audit.study_design_cohort.follow_up_attrition}

### Key Metrics
- **Sensitivity:** {audit.key_metrics.sensitivity}
- **Specificity:** {audit.key_metrics.specificity}
- **PPV:** {audit.key_metrics.ppv}
- **NPV:** {audit.key_metrics.npv}
- **Other Metrics:** {audit.key_metrics.other_metrics}

### Methodological Caveats
{caveats_md}

### Clinical Takeaway
{takeaway_md}
---
"""


def summary_to_flat_dict(title: str, meta: dict, audit: ClinicalAuditSummary) -> dict:
    """Flattens a ClinicalAuditSummary into a single row for CSV export."""
    return {
        "Title": title,
        "Authors": meta.get("authors", "N/A"),
        "Journal": meta.get("journal", "N/A"),
        "Pub_Date": meta.get("pub_date", "N/A"),
        "URL": meta.get("url", "Uploaded PDF"),
        "Study_Design": audit.study_design_cohort.study_design,
        "Sample_Size_N": audit.study_design_cohort.sample_size_n,
        "Population_Type": audit.study_design_cohort.population_type,
        "Follow_Up_Attrition": audit.study_design_cohort.follow_up_attrition,
        "Sensitivity": audit.key_metrics.sensitivity,
        "Specificity": audit.key_metrics.specificity,
        "PPV": audit.key_metrics.ppv,
        "NPV": audit.key_metrics.npv,
        "Other_Metrics": audit.key_metrics.other_metrics,
        "Methodological_Caveats": " | ".join(audit.methodological_caveats),
        "Clinical_Takeaway": " | ".join(audit.clinical_takeaway),
    }