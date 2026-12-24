
import { useEffect, useMemo, useRef, useState } from 'react'
import { Upload, Image, AudioLines, FileCheck, X, Camera, Mic, Square } from 'lucide-react'
import './Scanner.css'
import { analyzeImage, reviewObservation, type AnalysisRecord } from '../api'

function Scanner()
{
    const [mode, setMode] = useState<'image' | 'audio'>('image')
    const [file, setFile] = useState<File | null>(null)
    const preview = useMemo(() => file ? URL.createObjectURL(file) : '', [file])
    const [location, setLocation] = useState('')
    const [habitat, setHabitat] = useState('Forest')
    const [notes, setNotes] = useState('')
    const [observationDate, setObservationDate] = useState(
        new Date().toISOString().slice(0, 16)
    )
    const [cameraStream, setCameraStream] = useState<MediaStream | null>(null)
    const [isRecording, setIsRecording] = useState(false)
    const [captureError, setCaptureError] = useState('')
    const [isSubmitting, setIsSubmitting] = useState(false)
    const [submitError, setSubmitError] = useState('')
    const [results, setResults] = useState<AnalysisRecord[]>([])
    const [review, setReview] = useState('')
    const [reviewError, setReviewError] = useState('')
    const videoRef = useRef<HTMLVideoElement>(null)
    const recorderRef = useRef<MediaRecorder | null>(null)
    const audioChunksRef = useRef<Blob[]>([])

    useEffect(() => () => cameraStream?.getTracks().forEach(track => track.stop()), [cameraStream])
    useEffect(() => {
        if (videoRef.current && cameraStream) videoRef.current.srcObject = cameraStream
    }, [cameraStream])

    useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

    function handleFile(selected: File | undefined)
    {
        if (!selected) return

        const validImage = ['image/jpeg', 'image/png', 'image/webp']
        const validAudio = ['audio/wav', 'audio/mpeg', 'audio/x-wav', 'audio/webm', 'audio/ogg', 'audio/mp4']

        const allowed = mode === 'image' ? validImage : validAudio

        if (!allowed.includes(selected.type))
        {
            alert(`Please select a valid ${mode} file.`)
            return
        }

        setFile(selected)
    }

    function changeMode(nextMode: 'image' | 'audio')
    {
        cameraStream?.getTracks().forEach(track => track.stop())
        setCameraStream(null)
        if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
        setIsRecording(false)
        setCaptureError('')
        setMode(nextMode)
        setFile(null)
    }

    async function startCamera()
    {
        setCaptureError('')
        try { setCameraStream(await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } } })) }
        catch { setCaptureError('Camera access was unavailable. Check your browser permissions and try again.') }
    }

    function takePhoto()
    {
        const video = videoRef.current
        if (!video || !video.videoWidth) return
        const canvas = document.createElement('canvas')
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
        canvas.getContext('2d')?.drawImage(video, 0, 0)
        canvas.toBlob(blob => {
            if (blob) setFile(new File([blob], `field-photo-${Date.now()}.jpg`, { type: 'image/jpeg' }))
            cameraStream?.getTracks().forEach(track => track.stop())
            setCameraStream(null)
        }, 'image/jpeg', 0.92)
    }

    async function toggleRecording()
    {
        setCaptureError('')
        if (isRecording) { recorderRef.current?.stop(); setIsRecording(false); return }
        try
        {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
            const recorder = new MediaRecorder(stream)
            audioChunksRef.current = []
            recorder.ondataavailable = event => { if (event.data.size) audioChunksRef.current.push(event.data) }
            recorder.onstop = () => {
                const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' })
                setFile(new File([blob], `field-audio-${Date.now()}.webm`, { type: blob.type }))
                stream.getTracks().forEach(track => track.stop())
            }
            recorderRef.current = recorder
            recorder.start()
            setIsRecording(true)
        }
        catch { setCaptureError('Microphone access was unavailable. Check your browser permissions and try again.') }
    }

    async function handleSubmit()
    {
        if (!file)
        {
            setSubmitError('Please select an observation file first.')
            return
        }

        if (mode === 'audio')
        {
            setSubmitError('Audio analysis is not available because this project has no audio analysis model yet.')
            return
        }

        setIsSubmitting(true)
        setSubmitError('')
        setResults([])
        setReview('')
        setReviewError('')
        try
        {
            const records = await analyzeImage(file, {
                station: location,
                time: observationDate,
                region: habitat,
            })
            setResults(records)
            try
            {
                const summary = await reviewObservation(records, { location, habitat, notes })
                setReview(summary)
            }
            catch (error)
            {
                setReviewError(error instanceof Error ? error.message : 'Adaption review is unavailable.')
            }
        }
        catch (error)
        {
            setSubmitError(error instanceof Error ? error.message : 'Could not analyze this observation.')
        }
        finally
        {
            setIsSubmitting(false)
        }
    }

    return (
        <div className="scanner-page">

            <div className="scanner-heading">
                <p className="eyebrow">FIELD TOOLS / ANALYSIS</p>
                <h1>Observation Scanner</h1>
                <p>Submit biological observations for multimodal analysis.</p>
            </div>

            <div className="scanner-tabs">

                <button
                    className={mode === 'image' ? 'selected' : ''}
                    onClick={() => changeMode('image')}
                >
                    <Image size={18} /> Image Analysis
                </button>

                <button
                    className={mode === 'audio' ? 'selected' : ''}
                    onClick={() => changeMode('audio')}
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
                            ? 'image/jpeg,image/png,image/webp'
                            : 'audio/wav,audio/mpeg,audio/x-wav'
                        }
                        hidden
                        onChange={e => handleFile(e.target.files?.[0])}
                    />
                </label>

                <span className="upload-formats">
                    {mode === 'image' ? 'PNG, JPG, WEBP' : 'WAV, MP3'}
                </span>

                <div className="capture-actions">
                    {mode === 'image' ? (
                        <button className="capture-button" onClick={cameraStream ? takePhoto : startCamera}>
                            <Camera size={17} /> {cameraStream ? 'Take Photo' : 'Open Camera'}
                        </button>
                    ) : (
                        <button className={`capture-button ${isRecording ? 'recording' : ''}`} onClick={toggleRecording}>
                            {isRecording ? <Square size={16} /> : <Mic size={17} />}
                            {isRecording ? 'Stop Recording' : 'Record Audio'}
                        </button>
                    )}
                </div>
                {cameraStream && <video ref={videoRef} autoPlay playsInline muted className="camera-preview" />}
                {isRecording && <p className="recording-status">Recording from microphone…</p>}
                {captureError && <p className="capture-error" role="alert">{captureError}</p>}

            </div>

            {file && (
                <>
                    <div className="selected-file">

                        <FileCheck size={22} />

                        <div>
                            <strong>{file.name}</strong>
                            <span>{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
                        </div>

                        <button onClick={() => setFile(null)}>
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
                <p>Provide additional information about the field observation.</p>

                <label>
                    Location

                    <input
                        type="text"
                        placeholder="e.g. Nilgiri Hills, Tamil Nadu"
                        value={location}
                        onChange={e => setLocation(e.target.value)}
                    />
                </label>

                <label>
                    Observation Date

                    <input
                        type="datetime-local"
                        value={observationDate}
                        onChange={e => setObservationDate(e.target.value)}
                    />
                </label>

                <label>
                    Habitat Type

                    <select
                        value={habitat}
                        onChange={e => setHabitat(e.target.value)}
                    >
                        <option>Forest</option>
                        <option>Grassland</option>
                        <option>Wetland</option>
                        <option>Mountain</option>
                        <option>Coastal</option>
                        <option>Urban</option>
                        <option>Other</option>
                    </select>
                </label>

                <label>
                    Researcher Notes

                    <textarea
                        placeholder="Describe the observation or environmental conditions..."
                        value={notes}
                        onChange={e => setNotes(e.target.value)}
                        rows={4}
                    />
                </label>

                <button
                    className="analyze-button"
                    onClick={handleSubmit}
                    disabled={isSubmitting}
                >
                    {isSubmitting ? 'Analyzing…' : 'Analyze Observation'}
                </button>
                {submitError && <p className="capture-error" role="alert">{submitError}</p>}
                {results.length > 0 && (
                    <section className="analysis-results" aria-live="polite">
                        <h3>Analysis Results</h3>
                        {results.map((result, index) => (
                            <article key={`${result.species}-${index}`}>
                                <strong>{result.global_id || result.species}</strong>
                                <span>Status: {result.status}</span>
                                {result.confidence != null && <span>Confidence: {(result.confidence * 100).toFixed(1)}%</span>}
                                {result.explanation && <p>{result.explanation}</p>}
                            </article>
                        ))}
                        {review && <div className="adaption-review"><h4>Adaption Field Review</h4><p>{review}</p></div>}
                        {reviewError && <p className="capture-error" role="status">Detection completed; Adaption review unavailable: {reviewError}</p>}
                    </section>
                )}

            </div>

            <div className="scanner-info">
                <h3>Analysis Workflow</h3>

                <div className="workflow-steps">
                    <span>01 · Upload</span>
                    <span>02 · Preprocessing</span>
                    <span>03 · Feature extraction</span>
                    <span>04 · AI recognition</span>
                    <span>05 · Results</span>
                </div>
            </div>

        </div>
    )
}

export default Scanner
