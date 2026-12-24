const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

export type AnalysisRecord = {
    species: string
    global_id?: string
    status: string
    confidence?: number
    explanation?: string
    top3?: Array<{ species: string; common_name?: string; score: number }>
}

export async function analyzeImage(file: File, metadata: {
    station: string
    time: string
    region: string
}): Promise<AnalysisRecord[]> {
    const form = new FormData()
    form.append('file', file)
    form.append('station', metadata.station)
    form.append('time', metadata.time)
    form.append('region', metadata.region)

    const response = await fetch(`${API_BASE}/api/analyze-image`, {
        method: 'POST',
        body: form,
    })
    const payload = await response.json().catch(() => ({}))
    if (!response.ok) {
        throw new Error(payload.detail ?? `Analysis request failed (${response.status}).`)
    }
    return payload.records ?? []
}

export async function reviewObservation(records: AnalysisRecord[], metadata: {
    location: string
    habitat: string
    notes: string
}): Promise<string> {
    const response = await fetch(`${API_BASE}/api/review-observation`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ records, ...metadata }),
    })
    const payload = await response.json().catch(() => ({}))
    if (!response.ok) {
        throw new Error(payload.detail ?? `Adaption review failed (${response.status}).`)
    }
    return payload.summary ?? ''
}
