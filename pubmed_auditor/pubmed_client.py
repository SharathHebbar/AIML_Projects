import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Dict, List
import requests

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search_pubmed(
    query: str,
    days_back: int = 30,
    max_results: int = 10,
    email: str = "researcher@example.com",
) -> List[Dict[str, str]]:
    """
    Searches PubMed using E-utilities (esearch + efetch) and returns
    a list of article metadata dictionaries including abstracts.
    """
    if not query.strip():
        return []

    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days_back)
    date_filter = (
        f'("{start_date.strftime("%Y/%m/%d")}"[Date - Publication] : '
        f'"{end_date.strftime("%Y/%m/%d")}"[Date - Publication])'
    )
    full_term = f"({query}) AND {date_filter}"

    # Step 1: esearch to retrieve PMIDs
    esearch_params = {
        "db": "pubmed",
        "term": full_term,
        "retmax": max_results,
        "retmode": "json",
        "sort": "pub_date",
        "email": email,
    }
    search_resp = requests.get(f"{EUTILS_BASE}/esearch.fcgi", params=esearch_params, timeout=15)
    search_resp.raise_for_status()
    id_list = search_resp.json().get("esearchresult", {}).get("idlist", [])

    if not id_list:
        return []

    # Step 2: efetch to retrieve full XML records
    efetch_params = {
        "db": "pubmed",
        "id": ",".join(id_list),
        "retmode": "xml",
        "email": email,
    }
    fetch_resp = requests.get(f"{EUTILS_BASE}/efetch.fcgi", params=efetch_params, timeout=20)
    fetch_resp.raise_for_status()

    return _parse_pubmed_xml(fetch_resp.text)


def _parse_pubmed_xml(xml_text: str) -> List[Dict[str, str]]:
    """Parses PubMed XML output into structured dictionaries."""
    root = ET.fromstring(xml_text)
    articles: List[Dict[str, str]] = []

    for article_elem in root.findall(".//PubmedArticle"):
        pmid_elem = article_elem.find(".//MedlineCitation/PMID")
        pmid = pmid_elem.text if pmid_elem is not None else "N/A"

        # Title
        title_elem = article_elem.find(".//ArticleTitle")
        title = "".join(title_elem.itertext()).strip() if title_elem is not None else "Untitled"

        # Journal
        journal_elem = article_elem.find(".//Journal/Title")
        journal = journal_elem.text if journal_elem is not None else "Unknown Journal"

        # Publication Date
        pub_date = _extract_pub_date(article_elem)

        # Authors
        authors = []
        for author in article_elem.findall(".//AuthorList/Author"):
            last = author.findtext("LastName", "")
            fore = author.findtext("ForeName", "")
            if last or fore:
                authors.append(f"{fore} {last}".strip())
        author_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")

        # Abstract (handles structured abstracts with multiple AbstractText sections)
        abstract_parts = []
        for abs_elem in article_elem.findall(".//Abstract/AbstractText"):
            label = abs_elem.attrib.get("Label")
            text = "".join(abs_elem.itertext()).strip()
            if label:
                abstract_parts.append(f"{label}: {text}")
            elif text:
                abstract_parts.append(text)
        abstract = "\n".join(abstract_parts) if abstract_parts else "No abstract available."

        articles.append(
            {
                "pmid": pmid,
                "title": title,
                "authors": author_str or "Unknown",
                "journal": journal,
                "pub_date": pub_date,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "abstract": abstract,
            }
        )

    return articles


def _extract_pub_date(article_elem: ET.Element) -> str:
    """Safely extracts the publication date from a PubMedArticle element."""
    pub_date_elem = article_elem.find(".//Journal/JournalIssue/PubDate")
    if pub_date_elem is None:
        return "Unknown"
    year = pub_date_elem.findtext("Year")
    month = pub_date_elem.findtext("Month", "")
    day = pub_date_elem.findtext("Day", "")
    medline_date = pub_date_elem.findtext("MedlineDate")

    if year:
        return " ".join(part for part in [year, month, day] if part)
    return medline_date or "Unknown"