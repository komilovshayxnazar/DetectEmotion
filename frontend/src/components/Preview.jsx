import FaceBox from './FaceBox'

export default function Preview({ src, result }) {
  return (
    <div className="media">
      <img src={src} alt="Uploaded" />
      <FaceBox result={result} />
    </div>
  )
}
