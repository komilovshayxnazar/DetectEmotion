const EMOJI = {
  angry: '😠',
  disgust: '🤢',
  fear: '😨',
  happy: '😄',
  neutral: '😐',
  sad: '😢',
  surprise: '😮',
}

export default function Results({ result, busy, error }) {
  return (
    <aside className="results" aria-live="polite">
      {error && <p className="error">{error}</p>}
      {!result && !error && <p className="muted">{busy ? 'Analyzing…' : 'Results will appear here.'}</p>}
      {result && (
        <>
          <div className="top">
            <span className="emoji">{EMOJI[result.top.label] ?? '🙂'}</span>
            <div>
              <h2>{result.top.label}</h2>
              <p className="muted">{(result.top.probability * 100).toFixed(1)}% confidence</p>
            </div>
          </div>
          <ul className="bars">
            {result.predictions.map((p) => (
              <li key={p.label}>
                <span className="bar-label">{p.label}</span>
                <span className="bar-track">
                  <span className="bar-fill" style={{ width: `${p.probability * 100}%` }} />
                </span>
                <span className="bar-value">{(p.probability * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ul>
          <p className="meta">
            {result.face
              ? result.faces_found > 1
                ? `${result.faces_found} faces found; the largest was analyzed.`
                : 'Face found and analyzed.'
              : 'No face found; the whole image was analyzed (less reliable).'}{' '}
            {result.elapsed_ms} ms on the server.
          </p>
        </>
      )}
    </aside>
  )
}
