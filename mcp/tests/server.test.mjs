import assert from 'node:assert/strict'
import http from 'node:http'
import { PassThrough } from 'node:stream'
import test from 'node:test'
import { AuditScienceClient, normalizeDoi } from '../src/client.js'
import { handleRpcMessage, startStdioServer } from '../src/server.js'

function startMockApi() {
  return new Promise((resolve) => {
    const server = http.createServer(async (req, res) => {
      const url = new URL(req.url, 'http://127.0.0.1')
      res.setHeader('Content-Type', 'application/json')

      if (req.method === 'GET' && url.pathname === '/api/v1/doi/10.1038/s41586-022-04754-6') {
        res.end(
          JSON.stringify({
            doi: '10.1038/s41586-022-04754-6',
            status: 'audited_with_findings',
            audited: true,
            audit_url: 'https://audit.science/paper/PMC9123456',
            doi_url: 'https://audit.science/10.1038/s41586-022-04754-6',
            paper: {
              pmcid: 'PMC9123456',
              doi: '10.1038/s41586-022-04754-6',
              title: 'Example Paper',
              authors: ['Alice Smith'],
              journal: 'Nature',
              year: 2022,
              citations: 100,
              is_retracted: false,
              has_correction: false,
              has_expression_of_concern: false,
            },
            public_finding_count: 1,
            findings: [
              {
                id: 42,
                severity: 'critical',
                outcome_impact: 'changes_or_invalidates_outcome',
                modality: 'synthetic_or_prng_data',
                category: 'data_integrity',
                headline: 'Synthetic data in Fig 2',
                summary: 'Exact PRNG match confirmed.',
                has_visual_proof: false,
                cross_model_verified: true,
                url: 'https://audit.science/finding/42',
                created_at: '2026-01-01T00:00:00Z',
              },
            ],
          }),
        )
        return
      }

      if (req.method === 'POST' && url.pathname === '/api/v1/dois') {
        let body = ''
        for await (const chunk of req) body += chunk
        const parsed = JSON.parse(body)
        res.end(
          JSON.stringify({
            count: parsed.dois.length,
            results: parsed.dois.map((q) => ({
              query: q,
              doi: normalizeDoi(q),
              status: q.includes('clean') ? 'audited_clean' : 'not_audited',
              audited: q.includes('clean'),
              audit_url: `https://audit.science/${normalizeDoi(q)}`,
              doi_url: `https://audit.science/${normalizeDoi(q)}`,
              paper: null,
              public_finding_count: 0,
              findings: [],
            })),
          }),
        )
        return
      }

      if (req.method === 'GET' && url.pathname === '/rpc/findings.list') {
        res.end(
          JSON.stringify({
            total: 1,
            page: 1,
            page_size: 10,
            items: [
              {
                id: 42,
                paper_id: 'PMC9123456',
                paper_doi: '10.1038/s41586-022-04754-6',
                paper_title: 'Example Paper',
                journal_canonical: 'Nature',
                year: 2022,
                effective_severity: 'critical',
                conclusion_impact: 'changes_or_invalidates_outcome',
                issue_type: 'synthetic_or_prng_data',
                lay_title: 'Synthetic data in Fig 2',
                lay_summary: 'Exact PRNG match confirmed.',
              },
            ],
          }),
        )
        return
      }

      if (req.method === 'GET' && url.pathname === '/rpc/findings.get' && url.searchParams.get('id') === '42') {
        res.end(JSON.stringify({ finding: { id: 42 }, paper: { pmcid: 'PMC9123456' }, reviews: [] }))
        return
      }

      res.statusCode = 404
      res.end(JSON.stringify({ error: 'Not found' }))
    })
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` })
    })
  })
}

test('normalizeDoi handles bare, URL, and doi: prefixed forms', () => {
  assert.equal(normalizeDoi('10.1038/S41586-022-04754-6'), '10.1038/s41586-022-04754-6')
  assert.equal(normalizeDoi('https://doi.org/10.1038/s41586-022-04754-6?x=1'), '10.1038/s41586-022-04754-6')
  assert.equal(normalizeDoi('doi:10.1126/science.abc1234'), '10.1126/science.abc1234')
  assert.equal(normalizeDoi('not-a-doi'), null)
})

test('MCP server handles initialize, tools/list, and all 4 tools over stdio', async (t) => {
  const { server, baseUrl } = await startMockApi()
  t.after(() => server.close())

  const client = new AuditScienceClient({ baseUrl })

  const init = await handleRpcMessage(
    { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-03-26' } },
    client,
  )
  assert.equal(init.result.protocolVersion, '2025-03-26')
  assert.equal(init.result.serverInfo.name, 'audit-science-mcp')

  const list = await handleRpcMessage({ jsonrpc: '2.0', id: 2, method: 'tools/list' }, client)
  assert.deepEqual(
    list.result.tools.map((tool) => tool.name),
    ['check_doi', 'check_dois_batch', 'search_findings', 'get_finding'],
  )

  const check = await handleRpcMessage(
    {
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'check_doi', arguments: { doi: 'https://doi.org/10.1038/s41586-022-04754-6' } },
    },
    client,
  )
  assert.equal(check.result.structuredContent.status, 'audited_with_findings')
  assert.match(check.result.content[0].text, /CONFIRMED PUBLIC FINDING/)

  const batch = await handleRpcMessage(
    {
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'check_dois_batch', arguments: { dois: ['10.1038/clean-1', '10.1038/miss-2'] } },
    },
    client,
  )
  assert.equal(batch.result.structuredContent.count, 2)
  assert.match(batch.result.content[0].text, /1 audited clean, 1 not yet audited/)

  const search = await handleRpcMessage(
    {
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: { name: 'search_findings', arguments: { q: 'PRNG' } },
    },
    client,
  )
  assert.equal(search.result.structuredContent.items[0].id, 42)

  const detail = await handleRpcMessage(
    {
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: { name: 'get_finding', arguments: { id: 42 } },
    },
    client,
  )
  assert.equal(detail.result.structuredContent.finding.id, 42)

  // Invalid DOI returns tool-level error cleanly without crashing.
  const bad = await handleRpcMessage(
    {
      jsonrpc: '2.0',
      id: 7,
      method: 'tools/call',
      params: { name: 'check_doi', arguments: { doi: 'invalid' } },
    },
    client,
  )
  assert.equal(bad.result.isError, true)

  // Verify newline-delimited stdio transport end-to-end.
  const input = new PassThrough()
  const output = new PassThrough()
  const rl = startStdioServer({ baseUrl, input, output })
  t.after(() => rl.close())

  const linePromise = new Promise((resolve) => {
    output.once('data', (chunk) => resolve(JSON.parse(chunk.toString('utf8').trim())))
  })
  input.write(`${JSON.stringify({ jsonrpc: '2.0', id: 99, method: 'ping' })}\n`)
  const pingResp = await linePromise
  assert.deepEqual(pingResp, { jsonrpc: '2.0', id: 99, result: {} })
})
