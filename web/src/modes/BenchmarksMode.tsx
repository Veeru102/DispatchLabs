/**
 * The committed benchmark results.
 *
 * This view reads artifacts; it does not run anything. The numbers it shows come from the
 * multi-seed harness (`python scripts/run_benchmark.py`), which runs every strategy against
 * 5–10 shared seeds per configuration and reports spread. A single run launched from this
 * page could produce a number that *looks* the same and would mean far less, so the page
 * does not offer one.
 */

import { useEffect, useMemo, useState } from 'react'

import { api, ApiError, type BenchmarkResponse } from '../api/client'
import { splitReport } from '../replay/reportSections'

export function BenchmarksMode(): React.JSX.Element {
  const [data, setData] = useState<BenchmarkResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .benchmarks()
      .then(setData)
      .catch((caught: unknown) =>
        setError(caught instanceof ApiError ? caught.message : String(caught)),
      )
  }, [])

  if (error) return <div className="empty-stage"><h2>Could not load benchmarks</h2><p>{error}</p></div>
  if (!data) return <div className="empty-stage"><h2>Loading benchmarks…</h2></div>

  if (!data.available || !data.report_markdown) {
    return (
      <div className="empty-stage">
        <h2>No benchmark artifacts yet</h2>
        <p>
          Generate them with <code>{data.source.command}</code>. This view reads the committed
          results rather than recomputing them, so that the figures keep their multi-seed
          methodology.
        </p>
      </div>
    )
  }

  return <Report markdown={data.report_markdown} command={data.source.command} />
}

/**
 * Results first: the generated claims table as cards, then the plots, then the full report
 * folded away. Every card is lifted verbatim from the document below it, so the summary can
 * never say something the report does not.
 */
function Report({ markdown, command }: { markdown: string; command: string }): React.JSX.Element {
  const parts = useMemo(() => splitReport(markdown), [markdown])
  const supported = parts.claims.filter((c) => !c.notClaimed)
  const withheld = parts.claims.filter((c) => c.notClaimed)

  return (
    <div className="benchmarks">
      <header className="benchmark-head">
        <h2>What the benchmark supports</h2>
        <p className="hint">
          {parts.generated} Every figure is a mean over shared seeds with its spread — produced
          by <code>{command}</code>, never a single run.
        </p>
      </header>

      <div className="claim-grid">
        {supported.map((claim) => (
          <div key={claim.claim} className="claim-card">
            <div className="claim-measured">{inline(claim.measured)}</div>
            <div className="claim-text">{inline(claim.claim)}</div>
            <div className="claim-evidence">{inline(claim.evidence)}</div>
          </div>
        ))}
        {withheld.map((claim) => (
          <div key={claim.claim} className="claim-card claim-withheld">
            <div className="claim-measured">Not claimed</div>
            <div className="claim-text">{inline(claim.claim)}</div>
            <div className="claim-evidence">{inline(claim.measured)}</div>
          </div>
        ))}
      </div>

      {parts.plots.length > 0 && (
        <div className="plot-row">
          {parts.plots.map((src) => (
            <img
              key={src}
              className="benchmark-plot"
              src={`/api/docs/${src.replace(/^\.?\//, '').replace(/^docs\//, '')}`}
              alt={src}
              loading="lazy"
            />
          ))}
        </div>
      )}

      <details className="report-details">
        <summary>Full report — method, every sweep, and the road-network comparison</summary>
        <article className="markdown">{renderMarkdown(parts.body)}</article>
      </details>
    </div>
  )
}

/**
 * A deliberately small Markdown renderer.
 *
 * The report is a generated document with a known shape — headings, paragraphs, tables,
 * fenced code, images — so handling those directly is less machinery than a full parser, and
 * avoids rendering arbitrary HTML from a file.
 */
function renderMarkdown(source: string): React.JSX.Element[] {
  const out: React.JSX.Element[] = []
  const lines = source.split('\n')
  let index = 0
  let key = 0

  while (index < lines.length) {
    const line = lines[index] ?? ''

    if (line.trim() === '') {
      index += 1
      continue
    }

    const heading = /^(#{1,6})\s+(.*)$/.exec(line)
    if (heading) {
      const level = heading[1]?.length ?? 1
      const text = heading[2] ?? ''
      const Tag = `h${Math.min(level + 1, 6)}` as 'h2'
      out.push(<Tag key={key++}>{text}</Tag>)
      index += 1
      continue
    }

    if (line.startsWith('```')) {
      const body: string[] = []
      index += 1
      while (index < lines.length && !(lines[index] ?? '').startsWith('```')) {
        body.push(lines[index] ?? '')
        index += 1
      }
      index += 1
      out.push(
        <pre key={key++}>
          <code>{body.join('\n')}</code>
        </pre>,
      )
      continue
    }

    const image = /^!\[(.*?)\]\((.*?)\)$/.exec(line.trim())
    if (image) {
      // Plots live under docs/plots/. The dev server proxies only /api, so they are served
      // from the API host directly.
      const src = (image[2] ?? '').replace(/^\.?\//, '')
      out.push(
        <img
          key={key++}
          className="benchmark-plot"
          src={`/api/docs/${src.replace(/^docs\//, '')}`}
          alt={image[1] ?? ''}
          loading="lazy"
        />,
      )
      index += 1
      continue
    }

    if (line.trimStart().startsWith('|')) {
      const block: string[] = []
      while (index < lines.length && (lines[index] ?? '').trimStart().startsWith('|')) {
        block.push(lines[index] ?? '')
        index += 1
      }
      out.push(<Table key={key++} rows={block} />)
      continue
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = []
      while (index < lines.length) {
        const current = lines[index] ?? ''
        if (/^\s*[-*]\s+/.test(current)) {
          items.push(current.replace(/^\s*[-*]\s+/, ''))
        } else if (/^\s+\S/.test(current) && items.length > 0) {
          // The generator wraps long items at 100 columns; an indented line continues the
          // item above it rather than starting a paragraph.
          items[items.length - 1] += ` ${current.trim()}`
        } else {
          break
        }
        index += 1
      }
      out.push(
        <ul key={key++}>
          {items.map((item, i) => (
            <li key={i}>{inline(item)}</li>
          ))}
        </ul>,
      )
      continue
    }

    const paragraph: string[] = []
    while (
      index < lines.length &&
      (lines[index] ?? '').trim() !== '' &&
      !(lines[index] ?? '').trimStart().startsWith('|') &&
      !/^#{1,6}\s/.test(lines[index] ?? '')
    ) {
      paragraph.push(lines[index] ?? '')
      index += 1
    }
    out.push(<p key={key++}>{inline(paragraph.join(' '))}</p>)
  }
  return out
}

function Table({ rows }: { rows: string[] }): React.JSX.Element {
  const cells = rows.map((row) =>
    row
      .trim()
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((cell) => cell.trim()),
  )
  const header = cells[0] ?? []
  // Row 1 of a Markdown table is the `---` alignment rule, not data.
  const body = cells.slice(2)
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {header.map((cell, i) => (
              <th key={i}>{inline(cell)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j}>{inline(cell)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Bold, italic and inline code. Emitted as elements, never as raw HTML. */
function inline(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = []
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g
  let last = 0
  let key = 0
  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0
    if (start > last) parts.push(text.slice(last, start))
    const token = match[0]
    if (token.startsWith('**')) parts.push(<strong key={key++}>{token.slice(2, -2)}</strong>)
    else if (token.startsWith('`')) parts.push(<code key={key++}>{token.slice(1, -1)}</code>)
    else parts.push(<em key={key++}>{token.slice(1, -1)}</em>)
    last = start + token.length
  }
  if (last < text.length) parts.push(text.slice(last))
  return parts
}
