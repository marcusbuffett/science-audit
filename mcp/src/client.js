const DEFAULT_BASE_URL = 'https://audit.science'
const DOI_PREFIX_RE = /^(?:https?:\/\/(?:dx\.)?doi\.org\/|https?:\/\/audit\.science\/(?:doi\/)?|(?:dx\.)?doi\.org\/|doi:)/i
const DOI_RE = /^10\.\d{4,9}\/\S+$/

export function normalizeDoi(raw) {
  if (typeof raw !== 'string') return null
  let s = raw.trim().replace(/^\/+/, '')
  const hadPrefix = DOI_PREFIX_RE.test(s)
  if (hadPrefix) {
    s = s.replace(DOI_PREFIX_RE, '').trim()
    s = s.split(/[?#]/, 1)[0].trim()
  }
  s = s.replace(/\/+$/, '')
  if (!DOI_RE.test(s) || s.length > 256 || /[?#\s]/.test(s)) {
    return null
  }
  return s.toLowerCase()
}

export class AuditScienceClient {
  constructor({ baseUrl = DEFAULT_BASE_URL, fetchImpl = globalThis.fetch, userAgent = 'audit-science-mcp/0.1.0' } = {}) {
    this.baseUrl = String(baseUrl || DEFAULT_BASE_URL).replace(/\/+$/, '')
    this.fetch = fetchImpl
    this.userAgent = userAgent
  }

  async _request(path, init = {}) {
    const url = `${this.baseUrl}${path}`
    const headers = {
      Accept: 'application/json',
      'User-Agent': this.userAgent,
      ...(init.headers || {}),
    }
    const resp = await this.fetch(url, { ...init, headers })
    const text = await resp.text()
    let data = null
    try {
      data = text ? JSON.parse(text) : null
    } catch {
      data = null
    }
    if (!resp.ok) {
      const detail = data?.error || text || resp.statusText
      const err = new Error(`Audit Science API ${resp.status}: ${detail}`)
      err.status = resp.status
      err.body = data
      throw err
    }
    return data
  }

  async checkDoi(rawDoi) {
    const normalized = normalizeDoi(rawDoi)
    if (!normalized) {
      throw new Error('Invalid DOI format. Expected e.g. 10.1038/s41586-022-04754-6.')
    }
    const encoded = normalized.split('/').map(encodeURIComponent).join('/')
    return this._request(`/api/v1/doi/${encoded}`)
  }

  async checkDoisBatch(dois) {
    if (!Array.isArray(dois) || dois.length === 0) {
      throw new Error('Provide a non-empty array of DOIs.')
    }
    if (dois.length > 100) {
      throw new Error('Batch limit exceeded: at most 100 DOIs per call.')
    }
    return this._request('/api/v1/dois', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dois }),
    })
  }

  async searchFindings({ q, journal, field, issueType, page = 1, pageSize = 10, sort } = {}) {
    const params = new URLSearchParams()
    if (q) params.set('q', String(q))
    if (journal) params.append('journals', String(journal))
    if (field) params.append('fields', String(field))
    if (issueType) params.append('issue_types', String(issueType))
    if (page && Number(page) > 1) params.set('page', String(page))
    const clampedSize = Math.max(1, Math.min(25, Number(pageSize) || 10))
    params.set('page_size', String(clampedSize))
    if (sort) params.set('sort', String(sort))
    else if (q) params.set('sort', 'relevance')
    const qs = params.toString()
    return this._request(`/rpc/findings.list${qs ? `?${qs}` : ''}`)
  }

  async getFinding(id) {
    const num = Number(id)
    if (!Number.isInteger(num) || num <= 0) {
      throw new Error('Finding ID must be a positive integer.')
    }
    return this._request(`/rpc/findings.get?id=${num}`)
  }
}
