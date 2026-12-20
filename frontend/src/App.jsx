import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchModels, predict } from './api'
import Camera from './components/Camera'
import Preview from './components/Preview'
import Results from './components/Results'

export default function App() {
  const [models, setModels] = useState([])
  const [model, setModel] = useState('')
  const [mode, setMode] = useState('upload') // 'upload' | 'camera'
  const [imageUrl, setImageUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef(null)
  const lastBlob = useRef(null)

  useEffect(() => {
    fetchModels()
      .then((list) => {
        setModels(list)
        const def = list.find((m) => m.default && m.available) ?? list.find((m) => m.available)
        if (def) setModel(def.key)
        else setError('No model files found on the server.')
      })
      .catch((e) => setError(`Cannot reach the backend: ${e.message}`))
  }, [])

  // Replace the shown image, freeing the previous object URL.
  const showImage = useCallback((blob) => {
    setImageUrl((old) => {
      if (old) URL.revokeObjectURL(old)
      return URL.createObjectURL(blob)
    })
  }, [])

  const analyze = useCallback(
    async (blob, { show = true, quiet = false } = {}) => {
      if (!model) return null
      lastBlob.current = blob
      if (show) showImage(blob)
      if (!quiet) setBusy(true)
      setError(null)
      try {
        const r = await predict(blob, model, blob.name ?? 'image.jpg')
        setResult(r)
        return r
      } catch (e) {
        setError(e.message)
        if (!quiet) setResult(null)
        return null
      } finally {
        if (!quiet) setBusy(false)
      }
    },
    [model, showImage],
  )

  // Re-run the current image when the user switches model.
  const changeModel = (key) => {
    setModel(key)
    setResult(null)
  }
  useEffect(() => {
    if (lastBlob.current && model && mode === 'upload') analyze(lastBlob.current, { show: false })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model])

  const onFiles = (files) => {
    const f = files?.[0]
    if (!f) return
    if (!f.type.startsWith('image/')) {
      setError('Please choose an image file.')
      return
    }
    analyze(f)
  }

  const switchMode = (m) => {
    setMode(m)
    setResult(null)
    setError(null)
    lastBlob.current = null
    setImageUrl((old) => {
      if (old) URL.revokeObjectURL(old)
      return null
    })
  }

  const current = models.find((m) => m.key === model)

  return (
    <main className="app">
      <header className="header">
        <h1>Detect Emotion</h1>
        <p className="subtitle">
          Upload a photo or use your camera. The server finds the largest face and predicts one of seven emotions.
        </p>
      </header>

      <section className="toolbar">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={mode === 'upload'} className={mode === 'upload' ? 'active' : ''} onClick={() => switchMode('upload')}>
            Upload
          </button>
          <button role="tab" aria-selected={mode === 'camera'} className={mode === 'camera' ? 'active' : ''} onClick={() => switchMode('camera')}>
            Camera
          </button>
        </div>

        <label className="model-select">
          <span>Model</span>
          <select value={model} onChange={(e) => changeModel(e.target.value)} disabled={!models.length || busy}>
            {models.map((m) => (
              <option key={m.key} value={m.key} disabled={!m.available}>
                {m.name}
                {m.available ? '' : ' (missing)'}
              </option>
            ))}
          </select>
        </label>
      </section>
      {current && <p className="model-note">{current.description}</p>}

      <section className="workspace">
        <div className="stage">
          {mode === 'upload' ? (
            imageUrl ? (
              <div className="stage-inner">
                <Preview src={imageUrl} result={result} />
                <button className="btn secondary" onClick={() => fileInput.current?.click()} disabled={busy}>
                  Choose another image
                </button>
              </div>
            ) : (
              <div
                className={`dropzone ${dragging ? 'dragging' : ''}`}
                onClick={() => fileInput.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragging(false)
                  onFiles(e.dataTransfer.files)
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileInput.current?.click()}
              >
                <strong>Drop an image here</strong>
                <span>or click to browse (JPG, PNG, WebP, up to 10 MB)</span>
              </div>
            )
          ) : (
            <Camera onCapture={analyze} result={result} disabled={!model} busy={busy} />
          )}
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              onFiles(e.target.files)
              e.target.value = ''
            }}
          />
        </div>

        <Results result={result} busy={busy} error={error} />
      </section>
    </main>
  )
}
