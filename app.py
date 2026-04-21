import os
import re
import io
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from PyPDF2 import PdfReader

try:
    from openai import OpenAI  # optional
except Exception:
    OpenAI = None

st.set_page_config(page_title="Fact-Check Agent", layout="wide")

STOPWORDS = {
    'the','and','for','with','from','that','this','was','were','are','has','have','had','but','not','you',
    'your','our','their','they','them','its','into','about','been','will','can','could','should','would',
    'more','most','than','then','when','where','what','which','who','whom','why','how','all','any','each','per'
}

NUMERIC_PATTERN = re.compile(
    r"(\b\d+(?:[.,]\d+)?%?\b|\b\$\d+(?:[.,]\d+)?(?:[mbk]|million|billion)?\b|\b\d{4}\b|\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?\s?(?:kg|g|lbs?|km|m|cm|mm|ms|s|sec|seconds?|minutes?|hours?|days?|weeks?|months?|years?|users|customers|clients|units|GB|TB|MHz|GHz|USD|INR|rs)\b)",
    re.IGNORECASE,
)

CLAIM_HINTS = [
    'million', 'billion', 'percent', '%', '$', 'date', 'year', 'quarter', 'revenue', 'users', 'customers',
    'employees', 'founded', 'launched', 'released', 'faster', 'largest', 'first', 'only', 'increase', 'decrease',
    'latency', 'accuracy', 'conversion', 'market share'
]

@dataclass
class ClaimResult:
    claim: str
    verdict: str
    confidence: str
    evidence: str
    sources: str
    query: str


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text)
    # Basic sentence splitter, good enough for a fast MVP.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    return [p.strip() for p in parts if p.strip()]


def looks_like_claim(sentence: str) -> bool:
    lower = sentence.lower()
    has_number = bool(NUMERIC_PATTERN.search(sentence))
    has_hint = any(h in lower for h in CLAIM_HINTS)
    return has_number or has_hint


def clean_query(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9%$.,\-\s]", " ", text)
    words = [w for w in text.split() if len(w) > 2 and w.lower() not in STOPWORDS]
    return " ".join(words[:14])


def extract_key_facts(text: str) -> Dict[str, List[str]]:
    return {
        'numbers': NUMERIC_PATTERN.findall(text),
        'entities': re.findall(r"\b[A-Z][A-Za-z0-9&.-]{2,}\b", text)[:8],
    }


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results, safesearch='moderate'):
                results.append({
                    'title': r.get('title', ''),
                    'href': r.get('href', ''),
                    'body': r.get('body', ''),
                })
    except Exception as e:
        results.append({'title': 'Search error', 'href': '', 'body': str(e)})
    return results


def fetch_page_text(url: str, timeout: int = 8) -> str:
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36'
    }
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        # Prefer paragraphs and headings.
        chunks = []
        for tag in soup.find_all(['p', 'li', 'h1', 'h2', 'h3', 'h4', 'td', 'th']):
            txt = tag.get_text(' ', strip=True)
            if txt:
                chunks.append(txt)
        text = ' '.join(chunks)
        return re.sub(r"\s+", " ", text)[:12000]
    except Exception:
        return ""


def score_evidence(claim: str, source_text: str, source_snippet: str = "") -> Tuple[str, str]:
    claim_nums = set(NUMERIC_PATTERN.findall(claim))
    text = f"{source_snippet} {source_text}".lower()
    matches = [n for n in claim_nums if n.lower().replace(',', '') in text.replace(',', '')]

    if claim_nums and matches:
        return 'verified', f"Matched numeric/date evidence: {', '.join(matches[:5])}"

    # If the source talks about the same topic but gives a different number/date, mark inaccurate.
    if claim_nums:
        for n in claim_nums:
            if re.search(re.escape(n.lower()), text):
                return 'verified', f"Matched claim figure: {n}"
        # Look for conflicting nearby figures
        if re.search(r"\b(?:20\d{2}|19\d{2})\b", text) or re.search(r"\b\d+(?:\.\d+)?%\b", text):
            return 'inaccurate', 'Found related source evidence, but the number/date does not match the claim exactly.'

    if any(word in text for word in ['not', 'no evidence', 'cannot confirm', 'unsubstantiated']):
        return 'false', 'Search results did not support the claim.'

    return 'false', 'No clear supporting evidence found.'


def optional_llm_extraction(pdf_text: str) -> Optional[List[str]]:
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or OpenAI is None:
        return None
    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            "Extract the 8-12 most fact-checkable claims from the text. "
            "Return ONLY a JSON array of strings. Focus on dates, stats, percentages, financial figures, technical claims.\n\n"
            f"TEXT:\n{pdf_text[:24000]}"
        )
        resp = client.chat.completions.create(
            model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),
            messages=[
                {'role': 'system', 'content': 'You extract fact-checkable claims and output valid JSON only.'},
                {'role': 'user', 'content': prompt},
            ],
            temperature=0,
        )
        content = resp.choices[0].message.content.strip()
        data = json.loads(content)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        return None
    return None


def analyze_claim(claim: str) -> ClaimResult:
    query = clean_query(claim)
    search_results = web_search(query, max_results=4)
    all_sources = []
    evidence_lines = []
    verdict = 'false'
    confidence = 'low'

    for r in search_results:
        title, href, body = r.get('title', ''), r.get('href', ''), r.get('body', '')
        page_text = fetch_page_text(href) if href else ''
        source_text = f"{title} {body} {page_text}"
        label, evidence = score_evidence(claim, source_text, body)
        all_sources.append(f"{title} | {href}")
        if label == 'verified' and verdict != 'verified':
            verdict, confidence = 'verified', 'medium'
            evidence_lines = [evidence, body[:220]]
        elif label == 'inaccurate' and verdict == 'false':
            verdict, confidence = 'inaccurate', 'medium'
            evidence_lines = [evidence, body[:220]]

    if verdict == 'false':
        evidence_lines = ['No supporting evidence found in top live search results.']
    elif verdict == 'verified' and confidence == 'medium':
        # Slightly upgrade confidence if we found matching digits in a page.
        confidence = 'medium'

    return ClaimResult(
        claim=claim,
        verdict=verdict.capitalize(),
        confidence=confidence,
        evidence=' '.join(evidence_lines),
        sources='\n'.join(all_sources[:4]),
        query=query,
    )


def main():
    st.title('Fact-Check Agent')
    st.caption('Upload a PDF, extract claim-like statements, and verify them against live web search.')

    with st.sidebar:
        st.header('Settings')
        max_claims = st.slider('Max claims to analyze', 3, 15, 8)
        st.write('Optional')
        st.text_input('OPENAI_API_KEY detected', value='Yes' if os.getenv('OPENAI_API_KEY') else 'No', disabled=True)

    uploaded = st.file_uploader('Upload PDF', type=['pdf'])
    if not uploaded:
        st.info('Upload a PDF to begin.')
        return

    with st.spinner('Extracting text from PDF...'):
        text = extract_pdf_text(uploaded)

    if not text.strip():
        st.error('Could not extract text from this PDF. If it is scanned, OCR would be needed.')
        return

    st.subheader('Document preview')
    st.text_area('Extracted text', text[:5000], height=220)

    claims = optional_llm_extraction(text)
    if not claims:
        sentences = split_sentences(text)
        claims = [s for s in sentences if looks_like_claim(s)]
        # De-duplicate and keep concise.
        seen = set()
        deduped = []
        for c in claims:
            key = c.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(c)
        claims = deduped

    if not claims:
        st.warning('No strong claims detected. Try a PDF with stats, dates, percentages, or financial numbers.')
        return

    claims = claims[:max_claims]
    st.write(f'Found **{len(claims)}** likely claims.')

    results: List[ClaimResult] = []
    progress = st.progress(0)
    for i, claim in enumerate(claims, start=1):
        with st.spinner(f'Checking claim {i}/{len(claims)}...'):
            results.append(analyze_claim(claim))
        progress.progress(i / len(claims))
        time.sleep(0.05)

    df = pd.DataFrame([asdict(r) for r in results])
    df = df[['claim', 'verdict', 'confidence', 'evidence', 'sources', 'query']]

    st.subheader('Fact-check report')
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button('Download CSV report', csv, file_name='factcheck_report.csv', mime='text/csv')

    st.subheader('Detailed findings')
    for r in results:
        with st.expander(f"{r.verdict} | {r.claim[:120]}"):
            st.write('**Verdict:**', r.verdict)
            st.write('**Confidence:**', r.confidence)
            st.write('**Evidence:**', r.evidence)
            st.write('**Search query:**', r.query)
            st.text(r.sources)

    st.markdown('---')
    st.caption('Deployment tip: Streamlit Cloud works well for this app. Add requirements.txt and set OPENAI_API_KEY only if you want LLM-assisted extraction.')


if __name__ == '__main__':
    main()
