# `audit-science-mcp`

Zero-dependency Model Context Protocol (MCP) server for [Audit Science](https://audit.science). Gives AI research agents instant, zero-key access to check paper DOIs, batch-screen bibliographies, search confirmed post-publication forensic findings, and inspect verification scripts.

## Tools

- **`check_doi`** — Check a single DOI (`10.xxxx/...`, `doi:...`, or `https://doi.org/...`) via `GET /api/v1/doi/{doi}`.
- **`check_dois_batch`** — Check up to 100 DOIs in one call via `POST /api/v1/dois`.
- **`search_findings`** — Search confirmed public findings by keyword, title, author, journal, field, or discrepancy modality.
- **`get_finding`** — Retrieve a finding's full dossier, adversarial review rationale, and reproducible verification script.

## Quickstart

Requires Node.js 18+.

### Claude Code

```bash
claude mcp add audit-science -- npx -y audit-science-mcp
```

### Claude Desktop / Cursor / Windsurf (`mcpServers` config)

```json
{
  "mcpServers": {
    "audit-science": {
      "command": "npx",
      "args": ["-y", "audit-science-mcp"]
    }
  }
}
```

### Local development (from this repository)

```bash
node ./mcp/bin/audit-science-mcp.js
```

Set `AUDIT_SCIENCE_BASE_URL` to target a staging or local API server (defaults to `https://audit.science`).

## Running tests

```bash
cd mcp && npm test
```
