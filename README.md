# AI-Powered Investor Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.13+-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Database](https://img.shields.io/badge/Database-Supabase%20PostgreSQL-3ECF8E)
![Vector
Search](https://img.shields.io/badge/Vector%20Search-pgvector-orange)
![LLM](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4)
![Status](https://img.shields.io/badge/Project-Academic%20Prototype-informational)

An AI-powered financial research platform that uses Retrieval-Augmented
Generation (RAG) to answer questions from company annual reports,
extract key financial indicators, and support evidence-based company
analysis.

> **Project status:** Academic / working prototype. The companies and
> reporting years available to the chatbot depend on the annual reports
> successfully ingested into the database. This platform is a research
> assistant, not financial advice.

------------------------------------------------------------------------

## Table of Contents

-   [Overview](#overview)
-   [Problem Statement](#problem-statement)
-   [Proposed Solution](#proposed-solution)
-   [Core Features](#core-features)
-   [Supported Companies and Data](#supported-companies-and-data)
-   [System Architecture](#system-architecture)
-   [RAG and Ingestion Workflow](#rag-and-ingestion-workflow)
-   [Financial Metrics Extraction](#financial-metrics-extraction)
-   [Technology Stack](#technology-stack)
-   [Repository Structure](#repository-structure)
-   [Installation and Setup](#installation-and-setup)
-   [Environment Configuration](#environment-configuration)
-   [Running the Application](#running-the-application)
-   [Ingesting Annual Reports](#ingesting-annual-reports)
-   [Example Chatbot Questions](#example-chatbot-questions)
-   [API Overview](#api-overview)
-   [Database Design](#database-design)
-   [LLM Provider Selection and
    Challenges](#llm-provider-selection-and-challenges)
-   [Gemini Rate-Limit Challenges and
    Mitigations](#gemini-rate-limit-challenges-and-mitigations)
-   [Alternative Approach: xAI Grok](#alternative-approach-xai-grok)
-   [Testing and Verification](#testing-and-verification)
-   [Known Limitations](#known-limitations)
-   [Future Enhancements](#future-enhancements)
-   [Security and Responsible Use](#security-and-responsible-use)
-   [Troubleshooting](#troubleshooting)
-   [License](#license)

------------------------------------------------------------------------

## Overview

Company annual reports contain important information about revenue,
profitability, assets, liabilities, cash flow, risk factors, business
segments, and growth drivers. However, these reports can be hundreds of
pages long, making manual research slow and repetitive.

The platform provides a conversational interface over ingested annual
reports. Users can ask questions in natural language, retrieve relevant
passages from source documents, and receive answers generated from the
retrieved context.

The system combines PDF processing, semantic chunking, embeddings,
vector similarity search, an LLM-powered chatbot, and structured
financial metric extraction.

## Problem Statement

Investors, students, and financial researchers often need to analyze
information spread across lengthy annual reports. Manual searching
across several documents is time-consuming. General-purpose chatbots can
also produce unsupported answers if they are not grounded in source
material.

The project aims to address: 1. Time-consuming manual searches through
lengthy annual reports. 2. Difficulty retrieving relevant information
across multiple companies. 3. Repetitive work when comparing financial
indicators and business risks. 4. The risk of unsupported or fabricated
chatbot answers. 5. Difficulty organizing extracted financial
information consistently.

## Proposed Solution

The platform processes annual reports and stores semantic
representations of their content in a vector database. When a user asks
a question, the system retrieves relevant document chunks and supplies
them to the language model as context.

**High-level workflow:** 1. Provide an annual report PDF. 2. Convert the
PDF into Markdown/text. 3. Split the extracted content into overlapping
chunks. 4. Generate embeddings for the chunks. 5. Store chunks,
metadata, and vectors in Supabase PostgreSQL with pgvector. 6. Embed the
user's question and retrieve relevant passages. 7. Generate a response
using the retrieved context. 8. Extract and store selected financial
metrics.

## Core Features

-   Annual-report PDF ingestion.
-   PDF-to-Markdown/text conversion.
-   Recursive semantic chunking with overlap.
-   Gemini text embeddings.
-   Semantic similarity retrieval using pgvector.
-   RAG-based conversational question answering.
-   Extraction of revenue, net income, operating income, cash flow,
    assets, and liabilities.
-   Extraction of report-described risk factors and growth drivers.
-   Multi-company and reporting-year metadata.
-   Local embedding cache to reuse completed work.
-   Three-stage sequential embedding pipeline for resumable processing.
-   Dark-themed dashboard for user interaction.

Feature availability depends on the current application implementation
and successfully ingested data. Comparisons should account for reporting
period, currency, units, and metric definitions.

## Supported Companies and Data

  -----------------------------------------------------------------------
  Company                             Development status
  ----------------------------------- -----------------------------------
  Apple                               Annual-report chunks stored;
                                      financial metrics extracted and
                                      saved

  Tesla                               Annual report ingested, according
                                      to development testing

  Microsoft                           Annual report ingested, according
                                      to development testing

  Alphabet (Google)                   81 chunks stored; financial metric
                                      record saved for 2024

  Deloitte                            Planned / in progress; verify
                                      database records before treating it
                                      as available
  -----------------------------------------------------------------------

The database is the source of truth for ingestion status. An upload
response alone may not confirm that every downstream step completed.

------------------------------------------------------------------------

## System Architecture

### 1. Overall System Architecture

``` mermaid
flowchart TD
    U[User] --> UI[Investor Intelligence Dashboard]
    UI --> API[FastAPI Backend]
    API --> Q[Question Processing]
    Q --> E[Gemini Query Embedding]
    E --> VS[(Supabase PostgreSQL + pgvector)]
    VS --> R[Relevant Report Chunks]
    R --> C[Context Builder]
    C --> LLM[Gemini Chat Model]
    LLM --> A[Grounded Answer]
    A --> UI

    PDF[Annual Report PDF] --> ING[Ingestion Pipeline]
    ING --> CONV[PDF to Markdown]
    CONV --> CH[Semantic Chunking]
    CH --> EMB[Gemini Document Embeddings]
    EMB --> VS
    CH --> KPI[Financial Metric Extraction]
    KPI --> FM[(Financial Metrics Table)]
```

### 2. Document Ingestion Architecture

``` mermaid
flowchart TD
    A[Annual Report PDF] --> B[PDF-to-Markdown Converter]
    B --> C[Extracted Text]
    C --> D[Recursive Chunking]
    D --> E[Chunk Metadata]
    E --> F{Embedding Cached?}
    F -- Yes --> G[Reuse Cached Vector]
    F -- No --> H[Gemini Embedding API]
    H --> I[Validate 1536 Dimensions]
    I --> J[Save to Local Cache]
    G --> K[Prepare Database Records]
    J --> K
    K --> L[(Supabase pgvector)]
```

### 3. RAG Question-Answering Flow

``` mermaid
sequenceDiagram
    actor User
    participant UI as Dashboard
    participant API as FastAPI
    participant EMB as Gemini Embeddings
    participant DB as Supabase pgvector
    participant LLM as Gemini Chat Model

    User->>UI: Ask a question
    UI->>API: Submit question
    API->>EMB: Embed question
    EMB-->>API: Query vector
    API->>DB: Similarity search
    DB-->>API: Relevant report chunks
    API->>LLM: Question plus retrieved context
    LLM-->>API: Context-grounded answer
    API-->>UI: Return answer
    UI-->>User: Display answer
```

### 4. Financial Metric Extraction Flow

``` mermaid
flowchart TD
    A[Company and Reporting Year] --> B[Retriever]
    B --> C[Relevant Report Context]
    C --> D[Structured LLM Extraction]
    D --> E[Review Extracted Fields]
    E --> F[Save Metrics]
    F --> G[(financial_metrics)]
```

### 5. Runtime / Deployment Architecture

``` mermaid
flowchart LR
    Browser[Web Browser] <--> Dashboard[Project Dashboard]
    Dashboard <--> API[FastAPI / Uvicorn]
    API <--> Gemini[Google Gemini API]
    API <--> Supabase[Supabase]
    Supabase --> PG[(PostgreSQL)]
    PG --> V[(pgvector)]
    API --> Files[Local PDF and Embedding Cache]
```

The current development workflow runs the application locally and
connects to hosted Supabase and Gemini services. The final production
topology may differ.

------------------------------------------------------------------------

## RAG and Ingestion Workflow

### PDF processing and chunking

The ingestion workflow converts a report into Markdown/text and splits
it using a recursive text splitter.

  Setting                                                     Current value
  --------------- ---------------------------------------------------------
  Chunk size                                               2,500 characters
  Chunk overlap                                              300 characters
  Separators        Paragraph, newline, sentence, space, fallback character

Overlapping chunks help preserve context across chunk boundaries.

### Embedding generation

Current configured embedding model:

-   Model: `gemini-embedding-001`
-   Output dimensions: `1536`
-   Document task type used in the cache key: `RETRIEVAL_DOCUMENT`

The query embedding must be compatible with the document embedding model
and vector dimensions stored in the database.

### Embedding cache and staged processing

Generated vectors are cached locally under:

``` text
data/embedding_cache/
```

The cache key includes the model, dimensions, task type, and chunk
content. Missing embeddings are processed in three sequential stages.
Each completed vector is saved so a later run can reuse completed work.

**Important:** Caching and staged processing reduce repeated requests
and improve recovery. They do not increase API quotas or eliminate
provider rate limits.

## Financial Metrics Extraction

After document chunks are stored, the system retrieves relevant passages
and uses structured LLM extraction to identify selected financial
information.

  Field               Description
  ------------------- -------------------------------------------------
  Revenue             Reported company revenue
  Net income          Reported profit after expenses and taxes
  Operating income    Income from operating activities
  Cash flow           Cash-flow figure extracted from report context
  Total assets        Reported assets
  Total liabilities   Reported liabilities
  Risk factors        Risks described in the annual report
  Growth drivers      Factors described as supporting business growth

Extracted metrics are saved in the `financial_metrics` table.

**Interpretation note:** "Cash flow" can refer to different measures,
including operating cash flow and free cash flow. Preserve the exact
definition and reporting context instead of treating these measures as
interchangeable.

## Technology Stack

  Layer                           Technology
  ------------------------------- -------------------------------------
  Programming language            Python
  Backend                         FastAPI
  ASGI server                     Uvicorn
  Current LLM provider            Google Gemini
  Chat model configuration        `gemini-3.5-flash-lite`
  Embedding model configuration   `gemini-embedding-001`
  Embedding dimensions            1536
  Vector database                 Supabase PostgreSQL with pgvector
  Text splitting                  LangChain text splitter
  PDF processing                  Project PDF-to-Markdown converter
  Frontend                        Existing project dashboard
  Development tools               VS Code, Python virtual environment

## Repository Structure

The following is a representative structure based on the project modules
discussed. Update it to match the exact repository tree before
publishing.

``` text
AI-Powered-Investor-Intelligence-Platform/
│
├── app.py
├── .env
├── .env.example
├── requirements.txt
│
├── routes/
│   └── ingestion.py
│
├── ingestion/
│   ├── ingest_documents.py
│   ├── semantic_chunker.py
│   └── embedding_pipeline.py
│
├── llm/
│   └── openai_client.py
│
├── rag/
│   └── kpi_extractor_rag.py
│
├── vectorstore/
│   └── postgres_vector_store.py
│
├── database/
│   ├── postgres_sql.py
│   ├── create_table.py
│   └── save_metrics.py
│
├── data/
│   ├── raw_pdfs/
│   └── embedding_cache/
│
└── README.md
```

Some modules may differ in the current local repository. Keep this tree
synchronized with the actual files.

------------------------------------------------------------------------

## Installation and Setup

### Prerequisites

1.  **Python 3.13** (or the Python version supported by the installed
    dependencies).
2.  **VS Code** or another Python IDE.
3.  **Git** (recommended).
4.  A **Supabase project** with PostgreSQL and pgvector available.
5.  A **Google AI Studio API key** for Gemini.

### 1. Clone the repository

``` powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI-Powered-Investor-Intelligence-Platform
```

Alternatively, open the existing project folder in VS Code.

### 2. Create and activate a virtual environment

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root. Example variable names:

``` env
GEMINI_API_KEY_1=your_gemini_api_key
GEMINI_API_KEY_2=your_second_gemini_api_key
GEMINI_API_KEY_3=your_third_gemini_api_key

GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIMENSIONS=1536

SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_key
DATABASE_URL=your_postgresql_connection_string
```

The Supabase variable names must match those read by the actual database
connection code. Do not add unused variables or expose credentials in
source control.

### 5. Verify the database connection and schema

The vector column is configured for **1536 dimensions**. Keep this
consistent across embedding generation, cache, query embeddings, and
PostgreSQL.

``` powershell
python -c "from vectorstore.postgres_vector_store import PostgresVectorStore; store = PostgresVectorStore(); store.ensure_schema(1536); print('Supabase connection and pgvector schema verified.')"
```

## Environment Configuration

The current Gemini client supports three configured API key variables
for key/error handling.

**Quota note:** Multiple keys created under the same Google AI Studio
project generally share project-level quotas. Multiple keys should not
be described as multiplying the available project quota. Key handling
can help with key-specific errors, but it cannot bypass a shared project
quota.

Changing the embedding dimension requires a planned database migration
and re-embedding strategy. Do not change it casually in `.env`.

## Running the Application

Run from the project root with the virtual environment activated:

``` powershell
python -m uvicorn app:app --reload
```

Open:

-   Dashboard: `http://127.0.0.1:8000`
-   FastAPI Swagger documentation: `http://127.0.0.1:8000/docs`

`--reload` is intended for local development, not production.

## Ingesting Annual Reports

### Option A: Upload through the API

The confirmed PDF upload endpoint is:

``` text
POST /api/upload
```

Open `http://127.0.0.1:8000/docs`, select the upload endpoint, choose a
PDF, and submit it.

### Option B: Call ingestion from Python

``` python
from ingestion.ingest_documents import ingest_document

pdf_path = "data/raw_pdfs/2024_Apple.pdf"
result = ingest_document(pdf_path)
print(result)
```

Use a filename convention understood by the current company/year parser,
for example:

``` text
2024_Apple.pdf
Deloitte_2024.pdf
```

Check the parser before using other naming patterns because the filename
is used to identify the company and reporting year.

### Ingestion stages

1.  Convert the PDF to Markdown/text.
2.  Split the text into semantic chunks.
3.  Generate missing embeddings through the staged pipeline.
4.  Validate vectors against the configured dimension.
5.  Store chunks and metadata in Supabase.
6.  If a reporting year is detected, run financial metric extraction.
7.  Save extracted metrics.

Verify document chunks and financial metric records independently. A
later metric-extraction failure does not necessarily mean the earlier
chunk insertion failed.

### Example verification

Alphabet 2024 was verified during development with:

``` text
Document chunks: 81
Financial metric records: 1
```

------------------------------------------------------------------------

## Example Chatbot Questions

### Company information

-   What are Apple's main business segments?
-   What are Tesla's major sources of revenue?
-   What are Alphabet's key growth drivers?
-   Summarize Microsoft's business performance for the reporting year.

### Financial analysis

-   What was Apple's revenue in 2024?
-   What was Alphabet's net income in 2024?
-   What were the company's total assets and liabilities?
-   What factors affected the company's profitability?

### Risk analysis

-   What are the major risks identified in Tesla's annual report?
-   What regulatory risks does Alphabet discuss?
-   What could affect Apple's future financial performance?

### Multi-company analysis

-   Compare the reported revenue of Apple and Microsoft.
-   Compare the risk factors of Tesla and Alphabet.
-   Which ingested company reported the highest net income?
-   Compare the growth drivers discussed by Apple, Microsoft, and
    Alphabet.

### Hallucination and evidence checks

-   What was Apple's exact smartphone market share in India according to
    its annual report?
-   What will Tesla's stock price be next year?
-   Provide the source document and supporting passage for this answer.
-   If the annual reports do not contain the answer, say so clearly.

The chatbot should distinguish information found in the reports from
information that is unavailable. It should not invent a value when the
source does not provide one.

## API Overview

The currently confirmed ingestion endpoint is:

  Endpoint        Method   Purpose
  --------------- -------- ---------------------------------------
  `/api/upload`   POST     Upload and ingest a PDF annual report

Inspect the running application's actual registered routes at:

``` text
http://127.0.0.1:8000/docs
```

Document additional chatbot and dashboard endpoints here only after
confirming their route definitions.

## Database Design

The platform uses Supabase PostgreSQL and pgvector.

### Main data concepts

-   **Document chunks:** Extracted text segments with
    company/year/source metadata and embeddings.
-   **Financial metrics:** Structured company metrics extracted from
    report context.
-   **Vector embeddings:** Numerical representations used for semantic
    similarity search.

### Conceptual ER diagram

``` mermaid
erDiagram
    DOCUMENT_CHUNKS {
        uuid id PK
        text company
        int year
        text source_file
        text content
        vector embedding
    }

    FINANCIAL_METRICS {
        uuid id PK
        text company
        int year
        text revenue
        text net_income
        text operating_income
        text cash_flow
        text total_assets
        text total_liabilities
        jsonb risk_factors
        jsonb growth_drivers
    }

    DOCUMENT_CHUNKS }o..o{ FINANCIAL_METRICS : "related by company and year"
```

This is a conceptual diagram, not a claim that a foreign-key
relationship exists. Confirm the live schema before treating it as an
exact ERD.

------------------------------------------------------------------------

## LLM Provider Selection and Challenges

Provider selection was an important development decision. The project
needed a provider for language generation and embeddings while remaining
practical within an academic project's budget.

### Microsoft Azure AI

Azure AI was considered as an enterprise-oriented option. The expected
cost and paid-resource requirements made it less suitable for the
available project budget.

**Decision:** Not selected for the current working implementation.

### OpenAI API

The OpenAI API was also explored. During experimentation, the required
API usage depended on available credits or paid billing. This created a
cost constraint for repeated embedding generation and chatbot testing.

**Decision:** Not retained as the primary provider in the current
implementation.

### Google Gemini

Gemini was selected for the current implementation because it provided
access to both a chat model and an embedding model for the RAG workflow.

Configured models:

-   Chat: `gemini-3.5-flash-lite`
-   Embeddings: `gemini-embedding-001`

Gemini enabled document embedding, semantic retrieval, and context-based
answer generation. However, rate-limit and quota-exceeded errors
occurred during large document ingestion.

**Decision:** Gemini remains the current provider, with additional
handling around embedding generation and retries.

Provider pricing, free tiers, and quotas change over time. The decisions
above describe the project's development experience, not a permanent
price comparison.

## Gemini Rate-Limit Challenges and Mitigations

### Challenges encountered

-   Large annual reports produce many chunks and therefore many
    embedding requests.
-   Requests can be rejected when provider rate limits or project quotas
    are reached.
-   An interruption can occur after some chunks have already been
    processed.
-   Restarting from the beginning can repeat completed work and consume
    additional API usage.
-   Multiple keys under the same Google AI Studio project do not remove
    a shared project-level quota constraint.

### Measures implemented

**1. Three-stage sequential embedding pipeline**

Missing embeddings are processed in three sequential stages. This makes
processing easier to monitor and recover.

**2. Local embedding cache**

Generated vectors are saved under:

``` text
data/embedding_cache/
```

The cache key includes the model, dimensions, task type, and chunk
content. Completed vectors can be reused on a later run.

**3. Rate-limit and key-error handling**

The Gemini client handles rate-limit and key-specific failures and can
attempt another configured key where appropriate. This is error
handling, not a way to bypass shared project quotas.

**4. Embedding dimension validation**

Vectors are validated against the configured 1536 dimensions before
insertion.

**5. Separate ingestion verification**

Document chunks and financial metric records are checked independently
because a failure in a later extraction stage can occur after chunks
have been stored.

**Key lesson:** Caching and staged processing improve resumability and
reduce duplicated work; they do not increase provider quotas. Larger
workloads may require slower scheduling, quota upgrades, or evaluation
of another compatible provider.

## Alternative Approach: xAI Grok

**xAI Grok is a possible future alternative for answer generation. It is
not currently confirmed as integrated into this project.**

A provider-independent RAG design can keep embeddings and retrieval
separate from the chat model:

``` mermaid
flowchart TD
    Q[User Question] --> E[Query Embedding Provider]
    E --> DB[(Supabase pgvector)]
    DB --> R[Retrieved Annual Report Chunks]
    R --> P[Prompt and Context Builder]
    P --> X[xAI Grok API]
    X --> A[Generated Answer]
    A --> UI[Investor Dashboard]
```

### How Grok could be used

1.  Keep the current PDF parsing and chunking pipeline.
2.  Keep Supabase and pgvector for document storage and retrieval.
3.  Continue using a compatible embedding model for document and query
    vectors.
4.  Retrieve relevant annual-report chunks for each question.
5.  Construct a prompt containing the question and retrieved evidence.
6.  Send the prompt and context to the Grok API.
7.  Display the generated response alongside source metadata from
    retrieval.

### Chat model versus embedding model

Grok can be evaluated as the **chat-generation provider** without
replacing the embedding model. The current database contains
Gemini-generated embeddings configured for 1536 dimensions. Keeping
Gemini embeddings while testing Grok for answer generation avoids an
immediate vector migration.

If the embedding provider is changed, document and query embeddings must
use the same compatible model and dimensions. Existing vectors may need
to be regenerated and the database schema checked.

### Cost and availability

Do not assume Grok API access is permanently free. xAI API access, free
credits, rate limits, and pricing can change. Check current terms before
selecting it for large-scale use.

Official resources:

-   [xAI API documentation](https://docs.x.ai/)
-   [xAI models](https://docs.x.ai/docs/models)
-   [xAI API pricing](https://docs.x.ai/docs/models)

### Suggested provider evaluation

Test Gemini and Grok with the same questions and retrieved context.
Compare answer correctness, grounding, latency, rate limits,
reliability, cost per request, and integration effort. Choose based on
measured performance and total cost rather than an assumed free tier.

------------------------------------------------------------------------

## Testing and Verification

Development checks performed on individual components include:

-   Gemini chat connection.
-   Gemini embedding generation.
-   1536-dimensional embedding verification.
-   Configured API-key connection checks.
-   Batch embedding test.
-   Embedding cache reuse test.
-   Three-stage pipeline test with sample chunks.
-   Supabase connection and pgvector schema verification.
-   Dummy vector insertion and cleanup.
-   Annual-report ingestion and database verification.
-   Alphabet 2024 metric extraction and persistence.
-   Chatbot checks for factual retrieval, risk analysis, and unsupported
    questions.

### Example commands

Compile key modules:

``` powershell
python -m py_compile llm/openai_client.py ingestion/embedding_pipeline.py ingestion/ingest_documents.py vectorstore/postgres_vector_store.py
```

Verify imports:

``` powershell
python -c "from vectorstore import PostgresVectorStore, Retriever; print('Vector store and retriever imports working.')"
```

Verify the database schema:

``` powershell
python -c "from vectorstore.postgres_vector_store import PostgresVectorStore; store = PostgresVectorStore(); store.ensure_schema(1536); print('Supabase and pgvector verified.')"
```

These component checks do not replace end-to-end testing of the complete
application.

## Known Limitations

-   Answer quality depends on PDF text extraction quality.
-   Tables, charts, and complex layouts may not extract perfectly.
-   Retrieval quality depends on chunking, metadata, and similarity
    settings.
-   Financial values from different reporting periods, currencies, or
    accounting definitions may not be directly comparable.
-   Gemini has provider rate and quota constraints.
-   Multiple API keys in the same provider project do not necessarily
    provide independent quotas.
-   Exact page-level citations require page metadata to be preserved
    during PDF conversion and chunking.
-   Successful chunk insertion does not guarantee that metric extraction
    completed.
-   The platform is a prototype and is not a regulated financial
    advisory system.

## Future Enhancements

1.  **Source citations:** Preserve PDF page numbers, section headings,
    and source filenames through ingestion and retrieval.
2.  **Financial comparison dashboard:** Compare financial indicators
    across compatible reporting periods.
3.  **Financial normalization:** Store numeric values, currencies,
    units, fiscal years, and metric definitions separately from display
    strings.
4.  **Improved retrieval:** Evaluate hybrid keyword/vector search,
    reranking, metadata filters, and query rewriting.
5.  **Provider abstraction:** Make the chat provider configurable to
    compare Gemini and Grok without rewriting the RAG pipeline.
6.  **Ingestion observability:** Track PDF conversion, chunking,
    embedding, database insertion, and metric extraction as separate job
    stages.
7.  **Resumable ingestion:** Add explicit job status and safe retry
    handling.
8.  **Evaluation framework:** Measure factual accuracy, retrieval
    relevance, citation correctness, latency, and cost.
9.  **Expanded company coverage:** Add more companies and reporting
    years.
10. **Production hardening:** Add secure authentication, managed
    secrets, logging, monitoring, and deployment configuration.

## Security and Responsible Use

-   Keep API keys and database credentials in `.env`.
-   Never commit `.env` to GitHub.
-   Use `.env.example` with placeholders.
-   Restrict database credentials to the permissions the application
    requires.
-   Never expose administrative Supabase keys in browser-side code.
-   Use HTTPS and secure authentication for public deployment.
-   Verify important financial figures against the original annual
    report.
-   Treat generated analysis as informational, not as a guaranteed fact
    or investment recommendation.

## Troubleshooting

  -----------------------------------------------------------------------
  Problem                 Possible cause          Suggested action
  ----------------------- ----------------------- -----------------------
  Gemini 429 / quota      Provider rate or        Pause and retry later;
  error                   project quota reached   reuse cached
                                                  embeddings; check quota

  Embedding dimension     Model or dimension      Confirm model and
  mismatch                configuration changed   1536-dimensional schema
                                                  consistency

  PDF not found           Incorrect path or       Check file location and
                          filename                spelling

  Company/year detected   Filename does not match Use a supported
  incorrectly             parser convention       filename pattern

  Upload fails after      A later stage, such as  Verify chunks and
  chunk insertion         metric extraction, may  metrics independently
                          have failed             before retrying

  No relevant chatbot     Report may not be       Check company/year
  answer                  ingested or retrieval   metadata and test
                          may miss the passage    retrieval

  Supabase connection     Incorrect URL, key, or  Verify environment
  error                   connection string       variables and database
                                                  access

  Chat model error        Invalid key, model      Check model
                          access, or provider     configuration and
                          issue                   provider status
  -----------------------------------------------------------------------

## License

Add the project's selected license here before publishing. Do not claim
an open-source license unless a matching `LICENSE` file is included.

## Acknowledgements

This project combines document processing, semantic search, vector
databases, and large language models to explore how annual-report
information can be made easier to access and analyze.

**Built as an academic and practical exploration of Retrieval-Augmented
Generation for investor intelligence.**
