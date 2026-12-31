import readline from 'node:readline'
import { AuditScienceClient } from './client.js'

const SERVER_INFO = {
  name: 'audit-science-mcp',
  version: '0.1.0',
}

const SUPPORTED_PROTOCOL_VERSIONS = new Set(['2025-03-26', '2024-11-05'])

export const TOOLS = [
  {
    name: 'check_doi',
    description:
      'Check whether a scientific paper DOI has been audited by Audit Science and retrieve any confirmed, cross-model-verified public findings.',
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
    inputSchema: {
      type: 'object',
      required: ['doi'],
      properties: {
        doi: {
          type: 'string',
          description:
            'Paper DOI (e.g. "10.1038/s41586-022-04754-6", "doi:10.1038/...", or "https://doi.org/10.1038/...").',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'check_dois_batch',
    description:
      'Batch-check up to 100 scientific paper DOIs (for example a reference list or literature review) against Audit Science in a single request.',
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
    inputSchema: {
      type: 'object',
      required: ['dois'],
      properties: {
        dois: {
          type: 'array',
          minItems: 1,
          maxItems: 100,
          items: { type: 'string' },
          description: 'List of up to 100 DOIs or doi.org URLs to check.',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'search_findings',
    description:
      'Search confirmed public Audit Science findings by keyword, paper title, author, DOI, journal, field, or discrepancy modality.',
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
    inputSchema: {
      type: 'object',
      properties: {
        q: {
          type: 'string',
          description: 'Search query (topic, title, author, DOI, PMCID, or year operator like year>=2023).',
        },
        journal: { type: 'string', description: 'Optional canonical journal filter (e.g. "Nature").' },
        field: { type: 'string', description: 'Optional canonical field filter (e.g. "oncology").' },
        issue_type: {
          type: 'string',
          description:
            'Optional modality filter (e.g. "synthetic_or_prng_data", "unexplained_image_duplication", "cross_paper_image_reuse", "vector_or_data_duplication", "impossible_statistics").',
        },
        page: { type: 'integer', minimum: 1, default: 1 },
        page_size: { type: 'integer', minimum: 1, maximum: 25, default: 10 },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'get_finding',
    description:
      'Fetch the full reproducible dossier for an Audit Science finding ID, including plain-English explanation, adversarial review rationale, verification script, and paper metadata.',
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: {
          type: 'integer',
          minimum: 1,
          description: 'Numeric Audit Science finding ID.',
        },
      },
      additionalProperties: false,
    },
  },
]

function formatDoiSummary(result) {
  if (result.status === 'audited_with_findings') {
    const p = result.paper
    const header = `${result.doi}: AUDITED WITH ${result.public_finding_count} CONFIRMED PUBLIC FINDING(S)`
    const paperLine = p
      ? `Paper: ${p.title} (${p.journal}${p.year ? ` ${p.year}` : ''}, ${p.pmcid})`
      : ''
    const urlLine = `Audit dossier: ${result.audit_url}`
    const findings = (result.findings || []).map(
      (f) => `- [#${f.id} | ${f.severity} | ${f.outcome_impact}] ${f.headline}\n  ${f.summary}\n  URL: ${f.url}`,
    )
    return [header, paperLine, urlLine, ...findings].filter(Boolean).join('\n')
  }
  if (result.status === 'audited_clean') {
    const p = result.paper
    const paperLine = p?.title ? ` (${p.title}, ${p.journal}${p.year ? ` ${p.year}` : ''})` : ''
    return `${result.doi}: Audited · 0 confirmed public findings${paperLine}. URL: ${result.doi_url}`
  }
  if (result.status === 'invalid_doi') {
    return `${result.query || result.doi}: Invalid DOI format.`
  }
  return `${result.doi}: Not yet audited by Audit Science. URL: ${result.doi_url}`
}

export async function handleRpcMessage(message, client) {
  if (!message || typeof message !== 'object') {
    return {
      jsonrpc: '2.0',
      id: null,
      error: { code: -32600, message: 'Invalid Request' },
    }
  }
  const { id, method, params } = message

  // JSON-RPC notifications have no id and must not produce a response.
  if (method && id === undefined) {
    return null
  }

  if (method === 'initialize') {
    const requested = params?.protocolVersion
    const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.has(requested) ? requested : '2024-11-05'
    return {
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion,
        capabilities: { tools: {} },
        serverInfo: SERVER_INFO,
        instructions:
          'Use check_doi or check_dois_batch to verify whether scientific papers have confirmed post-publication forensic findings on Audit Science. Report verified findings factually without alleging author intent.',
      },
    }
  }

  if (method === 'ping') {
    return { jsonrpc: '2.0', id, result: {} }
  }

  if (method === 'tools/list') {
    return { jsonrpc: '2.0', id, result: { tools: TOOLS } }
  }

  if (method === 'tools/call') {
    const name = params?.name
    const args = params?.arguments || {}
    try {
      if (name === 'check_doi') {
        const res = await client.checkDoi(args.doi)
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: `${formatDoiSummary(res)}\n\n${JSON.stringify(res, null, 2)}` }],
            structuredContent: res,
          },
        }
      }
      if (name === 'check_dois_batch') {
        const res = await client.checkDoisBatch(args.dois)
        const withFindings = (res.results || []).filter((r) => r.status === 'audited_with_findings')
        const clean = (res.results || []).filter((r) => r.status === 'audited_clean')
        const notAudited = (res.results || []).filter((r) => r.status === 'not_audited')
        const invalid = (res.results || []).filter((r) => r.status === 'invalid_doi')
        const summaryLines = [
          `Checked ${res.count} DOI(s): ${withFindings.length} with confirmed findings, ${clean.length} audited clean, ${notAudited.length} not yet audited${invalid.length ? `, ${invalid.length} invalid` : ''}.`,
          ...withFindings.map(formatDoiSummary),
        ]
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: `${summaryLines.join('\n\n')}\n\n${JSON.stringify(res, null, 2)}` }],
            structuredContent: res,
          },
        }
      }
      if (name === 'search_findings') {
        const res = await client.searchFindings({
          q: args.q,
          journal: args.journal,
          field: args.field,
          issueType: args.issue_type,
          page: args.page,
          pageSize: args.page_size,
        })
        const compact = {
          total: res.total,
          page: res.page,
          page_size: res.page_size,
          items: (res.items || []).map((item) => ({
            id: item.id,
            paper_id: item.paper_id,
            paper_doi: item.paper_doi,
            paper_title: item.paper_title,
            journal: item.journal_canonical,
            year: item.year,
            severity: item.effective_severity,
            outcome_impact: item.conclusion_impact,
            modality: item.issue_type,
            headline: item.lay_title || item.title,
            summary: item.lay_summary || item.summary,
            url: `${client.baseUrl}/finding/${item.id}`,
            paper_url: `${client.baseUrl}/paper/${item.paper_id}`,
          })),
        }
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: JSON.stringify(compact, null, 2) }],
            structuredContent: compact,
          },
        }
      }
      if (name === 'get_finding') {
        const res = await client.getFinding(args.id)
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: JSON.stringify(res, null, 2) }],
            structuredContent: res,
          },
        }
      }
      return {
        jsonrpc: '2.0',
        id,
        error: { code: -32602, message: `Unknown tool: ${name}` },
      }
    } catch (err) {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          isError: true,
          content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
        },
      }
    }
  }

  return {
    jsonrpc: '2.0',
    id,
    error: { code: -32601, message: `Method not found: ${method}` },
  }
}

export function startStdioServer({ baseUrl, input = process.stdin, output = process.stdout, fetchImpl } = {}) {
  const client = new AuditScienceClient({ baseUrl, fetchImpl })
  const rl = readline.createInterface({ input, crlfDelay: Infinity })

  rl.on('line', async (line) => {
    const trimmed = line.trim()
    if (!trimmed) return
    let msg
    try {
      msg = JSON.parse(trimmed)
    } catch {
      const errResp = {
        jsonrpc: '2.0',
        id: null,
        error: { code: -32700, message: 'Parse error' },
      }
      output.write(`${JSON.stringify(errResp)}\n`)
      return
    }
    const resp = await handleRpcMessage(msg, client)
    if (resp !== null) {
      output.write(`${JSON.stringify(resp)}\n`)
    }
  })

  return rl
}
