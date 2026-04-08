# Regulation and policy documents (bring your own)

**Legal notice:** This sample does **not** ship authoritative regulatory text. You are
responsible for obtaining, licensing, and retaining the correct documents for your jurisdiction
and use case. Store only what you are allowed to copy and process.

## Where to obtain official sources (examples)

| Source | What to use it for | Typical access |
|--------|------------------------|----------------|
| **U.S. SEC** — [sec.gov/rules](https://www.sec.gov/rules) and [SEC.gov | Regulation](https://www.sec.gov/rules-regulations) | Rules, releases, interpretations | Public HTML/PDF; respect terms of use |
| **SEC EDGAR** — [sec.gov/edgar](https://www.sec.gov/edgar) | Filings, company disclosures | Bulk download / API per SEC guidance |
| **FINRA** — [finra.org/rules-guidance](https://www.finra.org/rules-guidance) | Broker-dealer conduct, communications | Public rules |
| **NIH / non-US** | If you operate outside the U.S., add your local regulator’s rules (e.g., FCA, ESMA, MAS) | Varies |

## How to store files in this repo

1. Create **one file per rule** or **one file per topic**, using **`.md` or `.txt`**.
2. Prefer filenames that start with a **rule id** so the indexer can tag chunks, e.g.
   `SEC-5.2_risk_disclosure.md`, `FINRA-2210_communications.md`.
3. Place files under this directory tree:

```
stock_trading_assistant/sub_agents/finance_compliance/data/policies/
  sample/           # optional examples
  internal/         # your org policies (gitignored if sensitive)
```

4. **Do not commit** confidential or client-specific data. Use `.gitignore` for `internal/` if needed.

## Build the vector index (after adding files)

From `python/agents/financial-advisor` with GCP credentials and Vertex AI embedding access:

```bash
export GOOGLE_CLOUD_PROJECT=your-project
# Embeddings need a **region** (not ``global``). If your app sets GOOGLE_CLOUD_LOCATION=global,
# override for ingest or rely on the default mapping to us-central1:
export COMPLIANCE_EMBEDDING_LOCATION=us-central1
# Optional: model id for vertexai.language_models.TextEmbeddingModel (default: textembedding-gecko@003).
# Do not use text-embedding-004 here; that id uses a different API and returns 404 for this client.
export COMPLIANCE_EMBEDDING_MODEL=textembedding-gecko@003
python -m stock_trading_assistant.tools.compliance.ingest
```

This writes `stock_trading_assistant/sub_agents/finance_compliance/data/compliance_vector_index.json`
(next to this `policies/` folder) with chunked text and embeddings for semantic search.
