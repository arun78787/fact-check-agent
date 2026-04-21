# Fact-Check Agent 🔍

A web application that automatically verifies factual claims inside PDF documents by cross-referencing them with live web data.

## Overview

Marketing and research documents often contain **outdated statistics, incorrect numbers, or hallucinated facts**.
The Fact-Check Agent acts as a **truth layer** by analyzing uploaded PDFs and verifying claims against real information from the web.

The system extracts claims such as **statistics, dates, and financial or technical figures**, then performs a web search to validate them and classify their accuracy.

## Features

* 📄 **PDF Upload Interface** – Upload any document for automated analysis
* 🔎 **Claim Extraction** – Detects factual statements like numbers, statistics, and dates
* 🌐 **Live Web Verification** – Searches the web to validate each claim
* ✅ **Accuracy Classification**

  * **Verified** – Matches reliable sources
  * **Inaccurate** – Outdated or partially incorrect
  * **False** – No supporting evidence found
* 📊 **Fact-Check Report** – Displays verification results for each claim

## Tech Stack

* **Frontend:** Streamlit
* **PDF Processing:** PyPDF2
* **Web Search:** DuckDuckGo Search API
* **Web Scraping:** BeautifulSoup
* **HTTP Requests:** Requests

## How It Works

1. The user uploads a **PDF document**.
2. The system **extracts textual content** from the PDF.
3. It identifies **claims containing statistics, numbers, and factual statements**.
4. Each claim is **searched on the web** using a search engine.
5. The system compares the extracted claim with information from online sources.
6. A **fact-check report** is generated showing whether the claim is verified, inaccurate, or false.

## Installation

Clone the repository:

```bash
git clone https://github.com/arun78787/fact-check-agent.git
cd fact-check-agent
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

The app will be available at:

```
http://localhost:8501
```

## Use Cases

* Marketing content verification
* Research document validation
* AI-generated content fact-checking
* Detecting outdated statistics in reports

## Future Improvements

* Use **LLMs for smarter claim extraction**
* Add **source citations for verified claims**
* Improve **accuracy scoring**
* Support **multiple document formats**

## Author

Arun Yadav
