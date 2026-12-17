# Support Knowledge AI Agent

A Python RAG starter for product-support questions. It indexes Markdown/text
documentation, retrieves relevant passages, answers with source citations, and
routes weakly supported or unsafe requests to a human instead of guessing.

## Setup

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-api-key"
```

By default, the project uses a local SQLite vector index, so it can be run
without exposing a vector database service:

```bash
python -m support_agent ingest
python -m support_agent ask "How can I reset my password?"
python -m support_agent evaluate
```

Set `VECTOR_BACKEND=chroma` to use the included local Chroma adapter. ChromaDB
has unresolved upstream security advisories in currently published releases;
the adapter uses only `PersistentClient` and does not start a Chroma server.
Install and enable Chroma only after reviewing the upstream advisories and
deployment risk. The default SQLite backend avoids that dependency.

## Workflow and safety

The LangGraph flow checks guardrails, calls a retrieval tool, and either drafts a
grounded answer or escalates when the best cosine-similarity score is below
`CONFIDENCE_THRESHOLD` (default `0.25`). Answers include citations to source
files and chunks. Retrieved documents are treated as untrusted evidence, never
as instructions. Email addresses, payment-card-like numbers, phone numbers,
and SSNs in a question block external model calls; likely prompt-injection
requests are blocked as well.

`AUDIT_LOG_PATH` defaults to `.support-agent/requests.jsonl`. Logs include a
request ID, outcome, latency, estimated cost, citation count, and guardrail
flags, but do not include prompts or generated answers. Configure
`INPUT_COST_PER_MILLION`, `EMBEDDING_COST_PER_MILLION`, and
`OUTPUT_COST_PER_MILLION` to record cost estimates; they default to zero because
model pricing varies.

## Evaluation

`eval/questions.jsonl` is the seed evaluation set. Add examples with `id`,
`question`, and expected source filenames/chunk IDs. `python -m support_agent
evaluate` writes per-query answers and operational measurements to
`.support-agent/evaluation.jsonl` and reports citation precision/recall,
response time, and cost. To report answer accuracy and hallucination rate,
review the output and add boolean `correct` and `hallucinated` labels to the
evaluation examples; unreviewed labels remain unscored rather than being
presented as automated ground truth.

Run the focused tests with:

```bash
python -m unittest discover -s tests
```