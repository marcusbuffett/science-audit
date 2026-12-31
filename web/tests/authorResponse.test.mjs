import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'
import { getReaderBrief } from '../src/readerBrief.ts'

const {
  module: { AuthorResponseBanner },
} = await runnerImport('./src/Details.tsx')

const renderBanner = (response) =>
  renderToStaticMarkup(createElement(AuthorResponseBanner, { response }))

test('normalizes structured reader_brief.author_response and renders correction_pending with safe link', () => {
  const brief = getReaderBrief({
    reader_brief: {
      author_response: {
        status: 'correction_pending',
        author: 'Quan Wu (corresponding author, Kyoto University)',
        date: '2026-12-31',
        summary: 'Authors confirmed the duplicated panel and submitted a formal correction to the journal.',
        link_url: 'https://example.org/correction-submission.pdf',
        link_label: 'Read author statement',
      },
    },
  })

  assert.deepEqual(brief?.author_response, {
    status: 'correction_pending',
    author: 'Quan Wu (corresponding author, Kyoto University)',
    date: '2026-12-31',
    summary: 'Authors confirmed the duplicated panel and submitted a formal correction to the journal.',
    link_url: 'https://example.org/correction-submission.pdf',
    link_label: 'Read author statement',
  })

  const html = renderBanner(brief?.author_response)
  assert.match(html, /class="notice notice-author notice-author-pending"/)
  assert.match(html, /<strong>Author response — Formal correction pending\.<\/strong>/)
  assert.match(
    html,
    /<span class="notice-author-meta">Quan Wu \(corresponding author, Kyoto University\) · 2026-12-31<\/span>/,
  )
  assert.match(html, /Authors confirmed the duplicated panel and submitted a formal correction to the journal\./)
  assert.match(
    html,
    /<a href="https:\/\/example\.org\/correction-submission\.pdf" target="_blank" rel="noreferrer" class="notice-link">Read author statement ↗<\/a>/,
  )
})

test('renders disputed and responded statuses and falls back to default link label', () => {
  const disputedHtml = renderBanner({
    status: 'disputed',
    author: 'Dr. Jane Doe',
    summary: 'The authors state that the two micrographs were acquired from distinct sections.',
    link_url: 'https://example.org/rebuttal',
  })
  assert.match(disputedHtml, /class="notice notice-author notice-author-disputed"/)
  assert.match(disputedHtml, /<strong>Author response — Disputed\.<\/strong>/)
  assert.match(disputedHtml, /<span class="notice-author-meta">Dr\. Jane Doe<\/span>/)
  assert.match(
    disputedHtml,
    /<a href="https:\/\/example\.org\/rebuttal" target="_blank" rel="noreferrer" class="notice-link">View supporting document ↗<\/a>/,
  )

  const respondedHtml = renderBanner({
    status: 'responded',
    date: '2026-11-04',
    summary: 'Raw source files have been deposited for public inspection.',
  })
  assert.match(respondedHtml, /class="notice notice-author notice-author-responded"/)
  assert.match(respondedHtml, /<strong>Author response\.<\/strong>/)
  assert.match(respondedHtml, /<span class="notice-author-meta">2026-11-04<\/span>/)
  assert.doesNotMatch(respondedHtml, /class="notice-link"/)
})

test('normalizes legacy top-level evidence_json.author_response string with or without reader_brief', () => {
  const text = 'The corresponding author attributed the discrepancy to a spreadsheet copy error.'

  const withBrief = getReaderBrief({
    reader_brief: { what_we_found: 'Duplicated column.' },
    author_response: text,
  })
  assert.deepEqual(withBrief?.author_response, { summary: text })

  const withoutBrief = getReaderBrief({ author_response: `  ${text}  ` })
  assert.deepEqual(withoutBrief, { author_response: { summary: text } })

  const html = renderBanner(withoutBrief?.author_response)
  assert.match(html, /<strong>Author response\.<\/strong>/)
  assert.doesNotMatch(html, /notice-author-meta/)
  assert.match(html, /The corresponding author attributed the discrepancy to a spreadsheet copy error\./)
})

test('strips unsafe non-https URLs in both normalization and direct rendering', () => {
  for (const badUrl of [
    'http://example.org/doc.pdf',
    'javascript:alert(1)',
    'data:text/html,<script>alert(1)</script>',
    'https://',
    '//example.org/doc.pdf',
  ]) {
    const brief = getReaderBrief({
      reader_brief: {
        author_response: {
          status: 'responded',
          summary: 'Authors provided a response.',
          link_url: badUrl,
          link_label: 'Click here',
        },
      },
    })
    assert.equal(brief?.author_response?.link_url, undefined, `expected normalization to reject ${badUrl}`)
    assert.equal(brief?.author_response?.link_label, undefined)

    const directHtml = renderBanner({
      status: 'responded',
      summary: 'Authors provided a response.',
      link_url: badUrl,
      link_label: 'Click here',
    })
    assert.doesNotMatch(directHtml, /<a\b/, `expected renderer to omit link for ${badUrl}`)
  }
})

test('renders nothing when author_response is absent or empty', () => {
  assert.equal(getReaderBrief({}), null)
  assert.equal(getReaderBrief({ author_response: '   ' }), null)
  const emptyBrief = getReaderBrief({
    reader_brief: {
      what_we_found: 'Mismatch.',
      author_response: { summary: '   ' },
    },
  })
  assert.equal(emptyBrief?.author_response, undefined)
  assert.equal(renderBanner(undefined), '')
  assert.equal(renderBanner(null), '')
  assert.equal(renderBanner({ summary: '   ' }), '')
})
