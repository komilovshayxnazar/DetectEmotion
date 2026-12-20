// Green rectangle over the detected face, positioned in % of the image so it scales with the element.
export default function FaceBox({ result }) {
  if (!result?.face) return null
  const { width: W, height: H } = result.image
  const f = result.face
  return (
    <div
      className="face-box"
      style={{
        left: `${(f.x / W) * 100}%`,
        top: `${(f.y / H) * 100}%`,
        width: `${(f.width / W) * 100}%`,
        height: `${(f.height / H) * 100}%`,
      }}
    >
      <span className="face-label">{result.top.label}</span>
    </div>
  )
}
