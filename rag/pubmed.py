"""PubMed E-utilities client (ESearch -> PMIDs, EFetch -> title/abstract). Free; abstracts only."""
import re
import threading
import time
import xml.etree.ElementTree as ET

import requests

import config

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_lock = threading.Lock()
_last_call = 0.0


def _throttle():
    """NCBI allows ~3 req/s without a key, ~10 req/s with one. Specialists run in parallel
    threads, so pacing is global."""
    global _last_call
    gap = 0.12 if config.PUBMED_API_KEY else 0.40
    with _lock:
        wait = _last_call + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def request_pubmed(endpoint, params, *, attempts=2, timeout=12):
    base = {"db": "pubmed", "tool": "medical_triage_board", **params}
    if config.PUBMED_EMAIL:
        base["email"] = config.PUBMED_EMAIL
    use_key = bool(config.PUBMED_API_KEY)
    last = "unknown"
    for attempt in range(max(attempts, 2) if use_key else attempts):       # bounded transient retry
        _throttle()
        query = dict(base)
        if use_key:
            query["api_key"] = config.PUBMED_API_KEY
        try:
            response = requests.get(BASE_URL + endpoint, params=query, timeout=timeout)
            if response.status_code in (400, 401, 403) and use_key:
                # An invalid/expired API key must not disable research: retry once without it.
                use_key = False
                last = f"HTTP {response.status_code} (API key rejected; retrying without key)"
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {response.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last = type(exc).__name__          # never expose the URL: it can contain the API key
            time.sleep(1.0)
    raise RuntimeError(f"PubMed request failed ({last}); check internet, API key or rate limit.") from None


def search_papers(query, limit=5, **request_options):
    if not query.strip() or not 1 <= limit <= 100:
        raise ValueError("Enter a search query and a limit from 1 to 100.")
    data = request_pubmed("esearch.fcgi", {"term": query, "retmax": limit,
                                           "retmode": "json", "sort": "relevance"}, **request_options).json()
    return data["esearchresult"]["idlist"]


def parse_papers(xml_text):
    papers = []
    root = ET.fromstring(xml_text)
    if root.find(".//ERROR") is not None:
        raise RuntimeError("PubMed returned an XML error.")
    for record in root.findall("./PubmedArticle"):
        citation = record.find("MedlineCitation")
        if citation is None:
            continue
        article = citation.find("Article")
        pmid = citation.findtext("PMID", "").strip()
        if article is None or not pmid:
            continue
        title_node = article.find("ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else ""
        sections = []
        for node in article.findall("./Abstract/AbstractText"):
            content = "".join(node.itertext()).strip()
            label = node.get("Label", "")
            if content:
                sections.append(f"{label}: {content}" if label else content)
        if not sections:
            continue  # many records have no abstract; they cannot be used as evidence
        year = article.findtext("./Journal/JournalIssue/PubDate/Year") or \
            (article.findtext("./Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        doi = (record.findtext("./PubmedData/ArticleIdList/ArticleId[@IdType='doi']") or
               article.findtext("./ELocationID[@EIdType='doi']") or "").strip()
        papers.append({"pmid": pmid, "title": title, "abstract": "\n".join(sections),
                       "doi": doi if DOI_RE.match(doi) else "",
                       "journal": (article.findtext("./Journal/Title") or "").strip(),
                       "year": year.strip(),
                       "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return papers


def fetch_papers(pmids, **request_options):
    if not pmids:
        return []
    response = request_pubmed("efetch.fcgi", {"id": ",".join(pmids), "retmode": "xml"}, **request_options)
    return parse_papers(response.content)
