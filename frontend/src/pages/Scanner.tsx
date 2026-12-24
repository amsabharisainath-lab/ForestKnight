import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
    Upload,
    Image,
    AudioLines,
    FileCheck,
    X,
    Loader2,
    AlertTriangle,
    CheckCircle2,
    History,
    MessageSquarePlus,
} from 'lucide-react'
import {
    analyzeAudio,
    analyzeImage,
    apiUrl,
    getImageHistory,
    getImageResults,
    generateAdaptionReport,
    submitExpertFeedback,
    uploadAudio,
    uploadImage,
    type AudioAnalysisResponse,
    type ImageAnalysisResponse,
    type ImageDetection,
    type ImageHistoryItem,
} from '../api/client'
import './Scanner.css'

const IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp']
const AUDIO_EXTENSIONS = ['.wav', '.mp3', '.ogg', '.flac']

type WorkflowPhase = 'idle' | 'uploading' | 'analyzing' | 'fetching' | 'done' | 'error'

function hasAllowedExtension(filename: string, allowed: string[]): boolean {
    const lower = filename.toLowerCase()
    return allowed.some(ext => lower.endsWith(ext))
}

function Scanner()
{
    const [mode, setMode] = useState<'image' | 'audio'>('image')
    const [file, setFile] = useState<File | null>(null)
    const [location, setLocation] = useState('')
    const [latitude, setLatitude] = useState('')
    const [longitude, setLongitude] = useState('')
    const [observationDate, setObservationDate] = useState(
        new Date().toISOString().slice(0, 16)
    )

    const [phase, setPhase] = useState<WorkflowPhase>('idle')
    const [statusMessage, setStatusMessage] = useState('')
    const [errorMessage, setErrorMessage] = useState('')
    const [observationId, setObservationId] = useState('')

    const [imageResult, setImageResult] = useState<ImageAnalysisResponse | null>(null)
    const [audioResult, setAudioResult] = useState<AudioAnalysisResponse | null>(null)

    const [historyItems, setHistoryItems] = useState<ImageHistoryItem[]>([])
    const [historyTotal, setHistoryTotal] = useState(0)

    const [feedbackOpenId, setFeedbackOpenId] = useState<string | null>(null)
    const [feedbackSpecies, setFeedbackSpecies] = useState('')
    const [feedbackNote, setFeedbackNote] = useState('')
    const [feedbackSubmitting, setFeedbackSubmitting] = useState(false)
    const [feedbackMessage, setFeedbackMessage] = useState<Record<string, string>>({})
    const [reportGenerating, setReportGenerating] = useState(false)
    const [reportError, setReportError] = useState('')

    const navigate = useNavigate()

    const preview = useMemo(() => (file ? URL.createObjectURL(file) : ''), [file])

    useEffect(() => {
        if (!preview) return
        return () => URL.revokeObjectURL(preview)
    }, [preview])

    async function refreshHistory() {
        try {
            const data = await getImageHistory(10, 0)
            setHistoryItems(data.items)
            setHistoryTotal(data.total)
        } catch {
            // Keep scanner usable if history endpoint is temporarily unavailable.
        }
    }

    useEffect(() => {
        let active = true
        getImageHistory(10, 0)
            .then(data => {
                if (!active) return
                setHistoryItems(data.items)
                setHistoryTotal(data.total)
            })
            .catch(() => {
                // Keep scanner usable if history endpoint is temporarily unavailable.
            })
        return () => { active = false }
    }, [])

    function handleFile(selected: File | undefined)
    {
        if (!selected) return

        const allowed = mode === 'image' ? IMAGE_EXTENSIONS : AUDIO_EXTENSIONS
        if (!hasAllowedExtension(selected.name, allowed))
        {
            setErrorMessage(
                `Please select a valid ${mode} file (${allowed.map(e => e.slice(1).toUpperCase()).join(', ')}).`
            )
            return
        }

        setErrorMessage('')
        setStatusMessage('')
        setFile(selected)
    }

    function changeMode(nextMode: 'image' | 'audio')
    {
        setMode(nextMode)
        setFile(null)
        setErrorMessage('')
        setStatusMessage('')
        setReportError('')
        setImageResult(null)
        setAudioResult(null)
        setPhase('idle')
    }

    async function handleAnalyzeImage()
    {
        if (!file) return

        setPhase('uploading')
        setErrorMessage('')
        setStatusMessage('Uploading image to ForestKnight storage and PostgreSQL...')
        setImageResult(null)
        setAudioResult(null)
        setReportError('')
        setObservationId('')

        try {
            const parsedLat = latitude.trim() === '' ? undefined : Number(latitude)
            const parsedLon = longitude.trim() === '' ? undefined : Number(longitude)
            if (parsedLat !== undefined && Number.isNaN(parsedLat)) {
                throw new Error('Latitude must be a valid number.')
            }
            if (parsedLon !== undefined && Number.isNaN(parsedLon)) {
                throw new Error('Longitude must be a valid number.')
            }

            const upload = await uploadImage(file, {
                location: location.trim() || undefined,
                latitude: parsedLat,
                longitude: parsedLon,
                recorded_at: observationDate ? new Date(observationDate).toISOString() : undefined,
            })

            setObservationId(upload.file_id)
            setPhase('analyzing')
            setStatusMessage(
                'Running MegaDetector V6 (SPARROW), BioCLIP 2, DINOv2, and GBIF regional ranking...'
            )

            const analysis = await analyzeImage(upload.file_id)

            setPhase('fetching')
            setStatusMessage('Retrieving persisted analysis results from PostgreSQL...')

            const persisted = await getImageResults(analysis.analysis_id)
            setImageResult(persisted)
            setPhase('done')
            setStatusMessage(`Analysis complete (${persisted.total_detections} detection record(s)).`)
            await refreshHistory()
        } catch (err) {
            setPhase('error')
            setErrorMessage(err instanceof Error ? err.message : 'Image analysis failed.')
            setStatusMessage('')
        }
    }

    async function handleAnalyzeAudio()
    {
        if (!file) return

        setPhase('uploading')
        setErrorMessage('')
        setStatusMessage('Uploading audio recording to ForestKnight storage and PostgreSQL...')
        setAudioResult(null)
        setImageResult(null)
        setReportError('')
        setObservationId('')

        try {
            const upload = await uploadAudio(file)
            setObservationId(upload.file_id)
            setPhase('analyzing')
            setStatusMessage('Running Perch v2 bioacoustic inference (CPU)...')

            const analysis = await analyzeAudio(upload.file_id)
            setAudioResult(analysis)
            setPhase('done')
            setStatusMessage(`Audio analysis complete (${analysis.windows.length} windows processed).`)
        } catch (err) {
            setPhase('error')
            setErrorMessage(err instanceof Error ? err.message : 'Audio analysis failed.')
            setStatusMessage('')
        }
    }

    async function handleGenerateReport() {
        const analysisId = imageResult?.analysis_id || audioResult?.analysis_id
        const modality = imageResult ? 'image' : audioResult ? 'audio' : null

        if (phase !== 'done' || !analysisId || !modality) {
            setReportError('A completed image or audio analysis is required.')
            return
        }

        setReportGenerating(true)
        setReportError('')

        try {
            const response = await generateAdaptionReport(modality, analysisId)

            if (response.status !== 'completed' || !response.report_id) {
                throw new Error('The report was not completed. Please try again.')
            }

            navigate(`/results/${response.report_id}`)
        } catch (err) {
            setReportError(
                err instanceof Error
                    ? err.message
                    : 'Failed to generate the biodiversity report.'
            )
        } finally {
            setReportGenerating(false)
        }
    }

    async function handleSubmit()
    {
        if (!file)
        {
            setErrorMessage('Please select an observation file first.')
            return
        }
        if (mode === 'image') {
            await handleAnalyzeImage()
        } else {
            await handleAnalyzeAudio()
        }
    }

    async function openHistoryItem(analysisId: string) {
        setMode('image')
        setErrorMessage('')
        setPhase('fetching')
        setStatusMessage('Loading saved analysis from PostgreSQL...')
        try {
            const res = await getImageResults(analysisId)
            setImageResult(res)
            setAudioResult(null)
            setReportError('')
            setObservationId(res.observation_id)
            setPhase('done')
            setStatusMessage(`Loaded analysis ${analysisId.slice(0, 8)} (${res.total_detections} detections).`)
        } catch (err) {
            setPhase('error')
            setErrorMessage(err instanceof Error ? err.message : 'Could not load analysis.')
        }
    }

    function openFeedbackForm(det: ImageDetection) {
        setFeedbackOpenId(det.id)
        setFeedbackSpecies(det.scientific_name || '')
        setFeedbackNote('')
    }

    async function handleFeedbackSubmit(det: ImageDetection) {
        if (!feedbackSpecies.trim()) {
            setErrorMessage('Please enter the expert-confirmed species name.')
            return
        }
        setFeedbackSubmitting(true)
        setErrorMessage('')
        try {
            const res = await submitExpertFeedback(det.id, {
                confirmed_species: feedbackSpecies.trim(),
                expert_note: feedbackNote.trim() || undefined,
            })
            setFeedbackMessage(prev => ({
                ...prev,
                [det.id]: res.message,
            }))
            setFeedbackOpenId(null)
            if (imageResult) {
                const updated = await getImageResults(imageResult.analysis_id)
                setImageResult(updated)
            }
        } catch (err) {
            setErrorMessage(err instanceof Error ? err.message : 'Failed to submit expert feedback.')
        } finally {
            setFeedbackSubmitting(false)
        }
    }

    const busy = phase === 'uploading' || phase === 'analyzing' || phase === 'fetching'

    return (
        <div className="scanner-page">

            <div className="scanner-heading">
                <p className="eyebrow">FIELD TOOLS / ANALYSIS</p>
                <h1>Observation Scanner</h1>
                <p>Upload wildlife images or audio recordings for real AI inference backed by PostgreSQL.</p>
            </div>

            <div className="scanner-tabs">

                <button
                    className={mode === 'image' ? 'selected' : ''}
                    onClick={() => changeMode('image')}
                    disabled={busy}
                >
                    <Image size={18} /> Image Analysis
                </button>

                <button
                    className={mode === 'audio' ? 'selected' : ''}
                    onClick={() => changeMode('audio')}
                    disabled={busy}
                >
                    <AudioLines size={18} /> Audio Analysis
                </button>

            </div>

            <div className="upload-panel">

                <div className="upload-icon">
                    <Upload size={30} />
                </div>

                <h2>
                    Upload {mode === 'image' ? 'Wildlife Image' : 'Audio Recording'}
                </h2>

                <p>Select a file from your device.</p>

                <label className="upload-button">
                    Choose File

                    <input
                        type="file"
                        accept={mode === 'image'
                            ? '.jpg,.jpeg,.png,.webp,.tif,.tiff,.bmp,image/*'
                            : '.wav,.mp3,.ogg,.flac,audio/*'
                        }
                        hidden
                        disabled={busy}
                        onChange={e => handleFile(e.target.files?.[0])}
                    />
                </label>

                <span className="upload-formats">
                    {mode === 'image' ? 'JPG, JPEG, PNG, WEBP, TIFF, BMP (max 50 MB)' : 'WAV, MP3, OGG, FLAC (max 100 MB)'}
                </span>

            </div>

            {file && (
                <>
                    <div className="selected-file">

                        <FileCheck size={22} />

                        <div>
                            <strong>{file.name}</strong>
                            <span>{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
                        </div>

                        <button onClick={() => setFile(null)} disabled={busy} title="Clear file">
                            <X size={18} />
                        </button>

                    </div>

                    <div className="file-preview">

                        <h3>File Preview</h3>

                        {mode === 'image' ? (
                            <img
                                src={preview}
                                alt="Selected wildlife observation"
                                className="image-preview"
                            />
                        ) : (
                            <audio
                                src={preview}
                                controls
                                className="audio-preview"
                            />
                        )}

                    </div>
                </>
            )}

            <div className="metadata-panel">

                <h2>Observation Details</h2>
                <p>
                    {mode === 'image'
                        ? 'Optional field metadata stored with the observation in PostgreSQL.'
                        : 'Audio recordings are analyzed directly with Perch v2 on CPU.'}
                </p>

                {mode === 'image' && (
                    <>
                        <label>
                            Location
                            <input
                                type="text"
                                placeholder="e.g. Nilgiri Hills, Tamil Nadu"
                                value={location}
                                onChange={e => setLocation(e.target.value)}
                                disabled={busy}
                            />
                        </label>

                        <div className="metadata-grid">
                            <label>
                                Latitude (optional)
                                <input
                                    type="number"
                                    step="any"
                                    placeholder="e.g. 11.4064"
                                    value={latitude}
                                    onChange={e => setLatitude(e.target.value)}
                                    disabled={busy}
                                />
                            </label>

                            <label>
                                Longitude (optional)
                                <input
                                    type="number"
                                    step="any"
                                    placeholder="e.g. 76.6932"
                                    value={longitude}
                                    onChange={e => setLongitude(e.target.value)}
                                    disabled={busy}
                                />
                            </label>
                        </div>

                        <label>
                            Observation Date
                            <input
                                type="datetime-local"
                                value={observationDate}
                                onChange={e => setObservationDate(e.target.value)}
                                disabled={busy}
                            />
                        </label>
                    </>
                )}

                <button
                    className="analyze-button"
                    onClick={handleSubmit}
                    disabled={busy || !file}
                >
                    {busy ? (
                        <span className="button-inline">
                            <Loader2 size={16} className="spin" />
                            {phase === 'uploading' && 'Uploading...'}
                            {phase === 'analyzing' && 'Running AI Pipeline...'}
                            {phase === 'fetching' && 'Loading Results...'}
                        </span>
                    ) : (
                        mode === 'image' ? 'Upload & Analyze Image' : 'Upload & Analyze Audio'
                    )}
                </button>

                {statusMessage && (
                    <div className={`scanner-banner ${phase === 'done' ? 'success' : 'info'}`}>
                        {phase === 'done' ? <CheckCircle2 size={17} /> : <Loader2 size={17} className="spin" />}
                        <span>
                            {statusMessage}
                            {observationId ? ` (Observation ID: ${observationId})` : ''}
                        </span>
                    </div>
                )}

                {errorMessage && (
                    <div className="scanner-banner error">
                        <AlertTriangle size={17} />
                        <span>{errorMessage}</span>
                    </div>
                )}

            </div>

            <div className="scanner-info">
                <h3>Analysis Workflow</h3>
                <div className="workflow-steps">
                    <span className={phase === 'uploading' ? 'active-step' : (observationId ? 'done-step' : '')}>01 · Upload</span>
                    <span className={observationId ? 'done-step' : ''}>02 · Observation UUID</span>
                    <span className={phase === 'analyzing' ? 'active-step' : (phase === 'fetching' || phase === 'done' ? 'done-step' : '')}>03 · AI Inference</span>
                    <span className={phase === 'fetching' ? 'active-step' : (phase === 'done' ? 'done-step' : '')}>04 · Retrieve Results</span>
                    <span className={phase === 'done' ? 'done-step' : ''}>05 · Review & Feedback</span>
                </div>
            </div>

            {imageResult && (
                <section className="results-panel">
                    <div className="results-header">
                        <div>
                            <p className="eyebrow">IMAGE ANALYSIS RESULT</p>
                            <h2>{imageResult.filename}</h2>
                            <p className="results-meta">
                                Model: {imageResult.model_name} ({imageResult.model_version}) · Status: <strong>{imageResult.status}</strong> · {imageResult.total_detections} detection(s)
                            </p>
                        </div>
                    </div>

                    <div className="scanner-disclaimer">
                        <AlertTriangle size={16} />
                        <span>{imageResult.disclaimer}</span>
                    </div>

                    {imageResult.annotated_image_url && (
                        <div className="annotated-wrapper">
                            <h3>Annotated Image (MegaDetector V6 / SPARROW)</h3>
                            <img
                                src={apiUrl(imageResult.annotated_image_url)}
                                alt={`Annotated ${imageResult.filename}`}
                                className="image-preview"
                            />
                        </div>
                    )}

                    <div className="detections-list">
                        {imageResult.detections.map((det) => (
                            <article className="detection-card" key={det.id}>
                                <div className="detection-top">
                                    <div>
                                        <span className="detection-type-pill">{det.detection_type}</span>
                                        <h3>
                                            {det.common_name ? `${det.common_name} (${det.scientific_name})` : det.scientific_name}
                                        </h3>
                                        {det.global_id && det.global_id !== det.scientific_name && (
                                            <p className="detection-sub">Global ID: {det.global_id}</p>
                                        )}
                                    </div>
                                    <div className="detection-badges">
                                        <span className={`status-pill status-${det.status}`}>{det.status}</span>
                                        {det.regional_status && (
                                            <span className="regional-pill">{det.regional_status}</span>
                                        )}
                                    </div>
                                </div>

                                <div className="detection-metrics">
                                    <div>
                                        <span>Raw model score</span>
                                        <strong>{det.raw_score.toFixed(4)}</strong>
                                        <small>Not calibrated prob.</small>
                                    </div>
                                    <div>
                                        <span>Detector confidence</span>
                                        <strong>{det.detector_confidence != null ? det.detector_confidence.toFixed(4) : 'N/A'}</strong>
                                        <small>SPARROW MDV6</small>
                                    </div>
                                    <div>
                                        <span>Bounding box</span>
                                        <strong>
                                            {det.bbox
                                                ? `[${det.bbox.x1}, ${det.bbox.y1}, ${det.bbox.x2}, ${det.bbox.y2}]`
                                                : 'Whole image'}
                                        </strong>
                                        {det.bbox && <small>{det.bbox.width}×{det.bbox.height} px</small>}
                                    </div>
                                    <div>
                                        <span>Quality flags</span>
                                        <strong>{det.quality_flags.length > 0 ? det.quality_flags.join(', ') : 'none'}</strong>
                                        {det.quality?.blur_var != null && (
                                            <small>blur {det.quality.blur_var} · bright {det.quality.brightness}</small>
                                        )}
                                    </div>
                                </div>

                                {det.taxonomy && Object.values(det.taxonomy).some(Boolean) && (
                                    <p className="detection-detail-line">
                                        <strong>Taxonomy:</strong>{' '}
                                        {Object.entries(det.taxonomy)
                                            .filter(([, v]) => Boolean(v))
                                            .map(([k, v]) => `${k}: ${v}`)
                                            .join(' · ')}
                                    </p>
                                )}

                                {det.explanation && (
                                    <p className="detection-detail-line">
                                        <strong>Explanation:</strong> {det.explanation}
                                    </p>
                                )}

                                {det.top3.length > 0 && (
                                    <div className="top3-box">
                                        <strong>Top-3 BioCLIP 2 candidates (raw scores)</strong>
                                        <ul>
                                            {det.top3.map((cand, idx) => (
                                                <li key={`${cand.species}-${idx}`}>
                                                    <span>
                                                        {cand.common_name && cand.common_name.toLowerCase() !== cand.species.toLowerCase()
                                                            ? `${cand.common_name} (${cand.species})`
                                                            : cand.species}
                                                    </span>
                                                    <strong>{Number(cand.score).toFixed(4)}</strong>
                                                </li>
                                            ))}
                                        </ul>
                                    </div>
                                )}

                                {det.expert_feedback.length > 0 && (
                                    <div className="saved-feedback-box">
                                        <strong>Expert feedback recorded</strong>
                                        {det.expert_feedback.map((fb) => (
                                            <p key={fb.id}>
                                                Confirmed: <strong>{fb.confirmed_species}</strong> (was {fb.original_prediction})
                                                {fb.expert_note ? ` — "${fb.expert_note}"` : ''}
                                                {fb.embedding_saved ? ' · embedding saved to memory' : ''}
                                            </p>
                                        ))}
                                    </div>
                                )}

                                {feedbackMessage[det.id] && (
                                    <div className="scanner-banner success">
                                        <CheckCircle2 size={15} />
                                        <span>{feedbackMessage[det.id]}</span>
                                    </div>
                                )}

                                {feedbackOpenId === det.id ? (
                                    <div className="feedback-form">
                                        <label>
                                            Confirmed species name
                                            <input
                                                type="text"
                                                value={feedbackSpecies}
                                                onChange={e => setFeedbackSpecies(e.target.value)}
                                                placeholder="e.g. Macaca radiata"
                                            />
                                        </label>
                                        <label>
                                            Expert note (optional)
                                            <textarea
                                                rows={2}
                                                value={feedbackNote}
                                                onChange={e => setFeedbackNote(e.target.value)}
                                                placeholder="Diagnostic traits, habitat context, or review comments..."
                                            />
                                        </label>
                                        <div className="feedback-actions">
                                            <button
                                                className="analyze-button"
                                                onClick={() => handleFeedbackSubmit(det)}
                                                disabled={feedbackSubmitting}
                                            >
                                                {feedbackSubmitting ? 'Saving...' : 'Save Expert Feedback'}
                                            </button>
                                            <button
                                                className="secondary-button"
                                                onClick={() => setFeedbackOpenId(null)}
                                                disabled={feedbackSubmitting}
                                            >
                                                Cancel
                                            </button>
                                        </div>
                                    </div>
                                ) : (
                                    <button
                                        className="secondary-button"
                                        onClick={() => openFeedbackForm(det)}
                                    >
                                        <MessageSquarePlus size={15} />
                                        Submit Expert Correction
                                    </button>
                                )}
                            </article>
                        ))}
                    </div>
                </section>
            )}

            {audioResult && (
                <section className="results-panel">
                    <div className="results-header">
                        <div>
                            <p className="eyebrow">AUDIO ANALYSIS RESULT</p>
                            <h2>{audioResult.model}</h2>
                            <p className="results-meta">
                                Duration: {audioResult.metadata.duration_seconds?.toFixed(1) ?? '—'}s ·
                                Sample rate: {audioResult.metadata.sample_rate ?? '—'} Hz ·
                                Windows: {audioResult.windows.length}
                            </p>
                        </div>
                    </div>

                    <div className="scanner-disclaimer">
                        <AlertTriangle size={16} />
                        <span>Perch v2 outputs are raw uncalibrated model scores, not confirmed species detections.</span>
                    </div>

                    <div className="top3-box">
                        <strong>Top recording-level predictions</strong>
                        <ul>
                            {audioResult.recording_predictions.map((pred) => (
                                <li key={`${pred.class_index}-${pred.scientific_name}`}>
                                    <span>{pred.scientific_name} ({pred.ebird_code})</span>
                                    <strong>{pred.score.toFixed(4)}</strong>
                                </li>
                            ))}
                        </ul>
                    </div>
                </section>
            )}

            {(imageResult || audioResult) && phase === 'done' && (
                <section className="results-panel report-generation-panel">
                    <div className="results-header">
                        <div>
                            <p className="eyebrow">ADAPTION AI CLOUD / FINAL REPORT</p>
                            <h2>Generate biodiversity report</h2>
                            <p className="results-meta">
                                Create a structured report from the completed
                                {imageResult ? ' image' : ' audio'} analysis saved in PostgreSQL.
                            </p>
                        </div>
                    </div>

                    <button
                        className="analyze-button"
                        onClick={handleGenerateReport}
                        disabled={reportGenerating}
                    >
                        {reportGenerating ? (
                            <span className="button-inline">
                                <Loader2 size={16} className="spin" />
                                Generating report...
                            </span>
                        ) : (
                            'Generate AI Report'
                        )}
                    </button>

                    {reportError && (
                        <div className="scanner-banner error">
                            <AlertTriangle size={17} />
                            <span>{reportError}</span>
                        </div>
                    )}
                </section>
            )}

            {historyItems.length > 0 && (
                <section className="results-panel">
                    <div className="results-header">
                        <div>
                            <p className="eyebrow">POSTGRESQL HISTORY</p>
                            <h2 className="history-title"><History size={18} /> Recent Image Analyses ({historyTotal})</h2>
                        </div>
                    </div>

                    <div className="history-list">
                        {historyItems.map((item) => (
                            <button
                                key={item.analysis_id}
                                className="history-row"
                                onClick={() => openHistoryItem(item.analysis_id)}
                            >
                                <div>
                                    <strong>{item.filename}</strong>
                                    <span>
                                        {item.top_species || 'No animal label'} · {item.total_detections} detection(s)
                                        {item.location_description ? ` · ${item.location_description}` : ''}
                                    </span>
                                </div>
                                <div className="history-row-right">
                                    <span className={`status-pill status-${item.status}`}>{item.status}</span>
                                    <small>{new Date(item.created_at).toLocaleString()}</small>
                                </div>
                            </button>
                        ))}
                    </div>
                </section>
            )}

        </div>
    )
}

export default Scanner
