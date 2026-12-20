// Base URL of the FastAPI backend. Empty = same origin (Vite proxy in dev, FastAPI serving dist in prod).
const BASE = import.meta.env.VITE_API_URL ?? ''

async function handle(res) {
  if (res.ok) return res.json()
  let msg = `Request failed (${res.status})`
  try {
    const body = await res.json()
    if (body.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
  } catch {
    /* not JSON */
  }
  throw new Error(msg)
}

export async function fetchModels() {
  return handle(await fetch(`${BASE}/api/models`)).then((d) => d.models)
}

export async function predict(blob, model, filename = 'image.jpg') {
  const form = new FormData()
  form.append('file', blob, filename)
  form.append('model', model)
  return handle(await fetch(`${BASE}/api/predict`, { method: 'POST', body: form }))
}
