const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8001'

export function apiUrl(path: string): string {
    if (path.startsWith('http://') || path.startsWith('https://')) return path
    return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`
}

async function parseError(response: Response): Promise<string> {
    try {
        const data = await response.json()
        if (typeof data?.detail === 'string') return data.detail
        if (Array.isArray(data?.detail)) {
            return data.detail.map((item: { msg?: string }) => item.msg || 'Validation error').join(', ')
        }
    } catch {
        // Ignore JSON parse failures and fall back to HTTP status text.
    }
    return `Request failed (${response.status} ${response.statusText})`
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(apiUrl(path), init)
    if (!response.ok) {
        throw new Error(await parseError(response))
    }
    return response.json() as Promise<T>
}

export type HealthResponse = {
    status: string
    backend: string
    ai_engine: string
    image_ai_initialized?: boolean
}

export type ImageUploadResponse = {
    message: string
    file_id: string
    filename: string
    content_type?: string | null
    file_extension: string
    size_bytes: number
    status: string
    uploaded_at: string
}

export type BoundingBox = {
    x1: number
    y1: number
    x2: number
    y2: number
    width: number
    height: number
    image_width: number
    image_height: number
}

export type TopPrediction = {
    species: string
    common_name?: string | null
    genus?: string | null
    family?: string | null
    class?: string | null
    kingdom?: string | null
    score: number
}

export type ExpertFeedbackSummary = {
    id: string
    detection_id: string
    original_prediction: string
    confirmed_species: string
    expert_note?: string | null
    embedding_saved: boolean
    created_at: string
}

export type ImageDetection = {
    id: string
    detection_type: string
    scientific_name: string
    common_name?: string | null
    global_id?: string | null
    regional_status?: string | null
    status: string
    raw_score: number
    confidence: number
    detector_confidence?: number | null
    bbox?: BoundingBox | null
    taxonomy?: Record<string, string> | null
    top3: TopPrediction[]
    quality?: {
        flags?: string[]
        is_low_quality?: boolean
        crop_px?: number[]
        area_ratio?: number
        blur_var?: number
        brightness?: number
        border_touches?: number
        det_confidence?: number
    } | null
    quality_flags: string[]
    explanation?: string | null
    embedding_saved: boolean
    expert_feedback: ExpertFeedbackSummary[]
    created_at: string
}

export type ImageAnalysisResponse = {
    analysis_id: string
    observation_id: string
    filename: string
    model_name: string
    model_version?: string | null
    status: string
    total_detections: number
    error_message?: string | null
    annotated_image_url?: string | null
    started_at?: string | null
    completed_at?: string | null
    created_at: string
    detections: ImageDetection[]
    disclaimer: string
}

export type ImageHistoryItem = {
    analysis_id: string
    observation_id: string
    filename: string
    model_name: string
    model_version?: string | null
    status: string
    total_detections: number
    top_species?: string | null
    statuses: Record<string, number>
    annotated_image_url?: string | null
    location_description?: string | null
    latitude?: number | null
    longitude?: number | null
    recorded_at?: string | null
    uploaded_at?: string | null
    created_at: string
    completed_at?: string | null
}

export type ImageHistoryResponse = {
    total: number
    limit: number
    offset: number
    items: ImageHistoryItem[]
}

export type ExpertFeedbackResponse = {
    message: string
    feedback_id: string
    detection_id: string
    original_prediction: string
    confirmed_species: string
    expert_note?: string | null
    embedding_saved: boolean
    expert_memory_refreshed: boolean
    created_at: string
}

export type AudioUploadResponse = {
    message: string
    file_id: string
    filename: string
    size_bytes: number
    status: string
}

export type AudioPrediction = {
    scientific_name: string
    ebird_code: string
    score: number
    class_index: number
}

export type AudioSpeciesHistory = {
    scientific_name: string
    raw_score: number
    previously_recorded: boolean
    first_recorded: boolean
    previous_recordings: Array<{
        recording_id: string
        filename: string
        recorded_at: string
        timestamp_source: string
        location?: string | null
        latitude?: number | null
        longitude?: number | null
        raw_score: number
    }>
}

export type AudioAnalysisResponse = {
    status: string
    recording_id: string
    analysis_id: string
    model: string
    metadata: {
        duration_seconds?: number
        sample_rate?: number
        channels?: number
    }
    recording_predictions: AudioPrediction[]
    species_history: AudioSpeciesHistory[]
    windows: Array<{
        window_index: number
        start_seconds: number
        end_seconds: number
        valid_duration_seconds: number
        predictions: AudioPrediction[]
    }>
}

export type OverviewResponse = {
    species_identified: number
    total_observations: number
    audio_analyses: number
    image_analyses: number
    unknown_or_ambiguous: number
    monitoring_locations: number
    expert_feedback_count: number
    recent_activity: Array<{
        id: string
        modality: string
        filename: string
        status: string
        count: number
        model_name: string
        location?: string | null
        created_at: string
    }>
}

export type PlatformSpeciesEvidence = {
    modality: string
    analysis_id: string
    observation_id: string
    detection_id: string
    filename: string
    raw_score: number
    detector_confidence?: number | null
    status: string
    regional_status?: string | null
    location?: string | null
    annotated_image_url?: string | null
    explanation?: string | null
    created_at: string
}

export type PlatformSpecies = {
    id: string
    scientific_name: string
    common_name: string
    category: string
    taxonomy: Record<string, string>
    modalities: string[]
    regions: string[]
    primary_region: string
    status: string
    observation_count: number
    max_raw_score: number
    last_seen?: string | null
    evidence: PlatformSpeciesEvidence[]
}

export type PlatformDiscovery = {
    id: string
    source: string
    cluster: string
    modality: string
    title: string
    status: string
    priority: string
    raw_score?: number | null
    explanation: string
    nearest_examples: string[]
    annotated_image_url?: string | null
    filename?: string | null
    regional_status?: string | null
    quality_flags: string[]
    analysis_id?: string | null
    observation_id?: string | null
    created_at: string
}

export type MapObservation = {
    id: string
    filename: string
    modality: string
    location: string
    species: string
    latitude: number
    longitude: number
    status: string
    timestamp: string
}

export type AnalyticsResponse = {
    total_observations: number
    modality_breakdown: Array<{ name: string; value: number }>
    species_categories: number
    unfamiliar_patterns: number
    monthly_observations: Array<{ month: string; observations: number }>
    taxonomic_distribution: Array<{ name: string; value: number }>
    image_detection_statuses: Record<string, number>
    total_image_detections: number
    total_expert_feedback: number
}

export async function getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/health')
}

export async function uploadImage(
    file: File,
    metadata?: {
        location?: string
        latitude?: number | null
        longitude?: number | null
        recorded_at?: string
    }
): Promise<ImageUploadResponse> {
    const formData = new FormData()
    formData.append('file', file)
    if (metadata?.location) formData.append('location', metadata.location)
    if (metadata?.latitude !== undefined && metadata?.latitude !== null) {
        formData.append('latitude', String(metadata.latitude))
    }
    if (metadata?.longitude !== undefined && metadata?.longitude !== null) {
        formData.append('longitude', String(metadata.longitude))
    }
    if (metadata?.recorded_at) formData.append('recorded_at', metadata.recorded_at)

    return requestJson<ImageUploadResponse>('/image/upload', {
        method: 'POST',
        body: formData,
    })
}

export async function analyzeImage(fileId: string): Promise<ImageAnalysisResponse> {
    return requestJson<ImageAnalysisResponse>(`/image/analyze/${encodeURIComponent(fileId)}`, {
        method: 'POST',
    })
}

export async function getImageResults(analysisId: string): Promise<ImageAnalysisResponse> {
    return requestJson<ImageAnalysisResponse>(`/image/results/${encodeURIComponent(analysisId)}`)
}

export async function getImageHistory(limit = 20, offset = 0): Promise<ImageHistoryResponse> {
    return requestJson<ImageHistoryResponse>(`/image/history?limit=${limit}&offset=${offset}`)
}

export async function submitExpertFeedback(
    detectionId: string,
    payload: { confirmed_species: string; expert_note?: string }
): Promise<ExpertFeedbackResponse> {
    return requestJson<ExpertFeedbackResponse>(`/image/feedback/${encodeURIComponent(detectionId)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    })
}

export async function uploadAudio(file: File): Promise<AudioUploadResponse> {
    const formData = new FormData()
    formData.append('file', file)
    return requestJson<AudioUploadResponse>('/audio/upload', {
        method: 'POST',
        body: formData,
    })
}

export async function analyzeAudio(fileId: string): Promise<AudioAnalysisResponse> {
    return requestJson<AudioAnalysisResponse>(`/audio/analyze/${encodeURIComponent(fileId)}`, {
        method: 'POST',
    })
}

export async function getOverview(): Promise<OverviewResponse> {
    return requestJson<OverviewResponse>('/platform/overview')
}

export async function getSpeciesList(): Promise<{ total: number; items: PlatformSpecies[]; disclaimer: string }> {
    return requestJson('/platform/species')
}

export async function getSpeciesDetail(speciesKey: string): Promise<PlatformSpecies> {
    return requestJson(`/platform/species/${encodeURIComponent(speciesKey)}`)
}

export async function getDiscoveries(): Promise<{ total: number; items: PlatformDiscovery[]; disclaimer: string }> {
    return requestJson('/platform/discoveries')
}

export async function getDiscoveryDetail(discoveryId: string): Promise<PlatformDiscovery> {
    return requestJson(`/platform/discoveries/${encodeURIComponent(discoveryId)}`)
}

export async function getMapObservations(): Promise<{ total: number; items: MapObservation[] }> {
    return requestJson('/platform/map')
}

export async function getAnalytics(): Promise<AnalyticsResponse> {
    return requestJson('/platform/analytics')
}
export type AdaptionReportContent = {
    title: string
    executive_summary: string
    biodiversity_overview: string
    findings: Array<{
        species: string
        scientific_name: string
        identification_type: 'automated_prediction' | 'expert_confirmed'
        evidence: string
        confidence_note: string
    }>
    ecological_interpretation: string
    limitations: string[]
    recommendations: string[]
}

export type AdaptionReportResponse = {
    report_id: string
    analysis_id: string
    observation_id?: string
    modality: 'audio' | 'image'
    model_name: string
    status: string
    report: AdaptionReportContent | null
    error_message?: string | null
    created_at: string
    updated_at?: string
}
export async function generateAdaptionReport(
    modality: 'audio' | 'image',
    analysisId: string
): Promise<AdaptionReportResponse> {
    return requestJson<AdaptionReportResponse>(
        `/reports/generate/${modality}/${encodeURIComponent(analysisId)}`,
        { method: 'POST' }
    )
}

export async function getAdaptionReport(
    reportId: string
): Promise<AdaptionReportResponse> {
    return requestJson<AdaptionReportResponse>(
        `/reports/${encodeURIComponent(reportId)}`
    )
}