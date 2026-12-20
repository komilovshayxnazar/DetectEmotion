import { useEffect, useRef, useState } from 'react'
import FaceBox from './FaceBox'

const LIVE_INTERVAL_MS = 700

// Grab the current video frame as a JPEG blob.
function grabFrame(video) {
  const c = document.createElement('canvas')
  c.width = video.videoWidth
  c.height = video.videoHeight
  c.getContext('2d').drawImage(video, 0, 0)
  return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.9))
}

export default function Camera({ onCapture, result, disabled, busy }) {
  const videoRef = useRef(null)
  const [stream, setStream] = useState(null)
  const [camError, setCamError] = useState(() =>
    navigator.mediaDevices ? null : 'Camera needs HTTPS or localhost.',
  )
  const [live, setLive] = useState(false)

  useEffect(() => {
    let s
    navigator.mediaDevices
      ?.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 } }, audio: false })
      .then((st) => {
        s = st
        setStream(st)
        if (videoRef.current) videoRef.current.srcObject = st
      })
      .catch(() => setCamError('Camera permission was denied or no camera was found.'))
    return () => s?.getTracks().forEach((t) => t.stop())
  }, [])

  // Live mode: send a frame, wait for the answer, pause, repeat.
  useEffect(() => {
    if (!live || !stream) return
    let stop = false
    let timer
    const tick = async () => {
      const v = videoRef.current
      if (stop || !v?.videoWidth) return
      const blob = await grabFrame(v)
      await onCapture(blob, { show: false, quiet: true })
      if (!stop) timer = setTimeout(tick, LIVE_INTERVAL_MS)
    }
    tick()
    return () => {
      stop = true
      clearTimeout(timer)
    }
  }, [live, stream, onCapture])

  const snap = async () => {
    const v = videoRef.current
    if (!v?.videoWidth) return
    onCapture(await grabFrame(v), { show: false })
  }

  if (camError) return <div className="dropzone static">{camError}</div>

  return (
    <div className="stage-inner">
      <div className="media mirrored">
        <video ref={videoRef} autoPlay playsInline muted />
        <FaceBox result={result} />
      </div>
      <div className="row">
        <button className="btn" onClick={snap} disabled={disabled || busy || live || !stream}>
          {busy ? 'Analyzing…' : 'Take snapshot'}
        </button>
        <label className="toggle">
          <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} disabled={disabled || !stream} />
          Live
        </label>
      </div>
    </div>
  )
}
