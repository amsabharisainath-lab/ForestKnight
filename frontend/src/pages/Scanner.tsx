
import { useEffect, useState } from 'react'
import { Upload, Image, AudioLines, FileCheck, X } from 'lucide-react'
import './Scanner.css'

function Scanner()
{
    const [mode, setMode] = useState<'image' | 'audio'>('image')
    const [file, setFile] = useState<File | null>(null)
    const [preview, setPreview] = useState('')
    const [location, setLocation] = useState('')
    const [habitat, setHabitat] = useState('Forest')
    const [notes, setNotes] = useState('')
    const [observationDate, setObservationDate] = useState(
        new Date().toISOString().slice(0, 16)
    )

    useEffect(() =>
    {
        if (!file)
        {
            setPreview('')
            return
        }

        const url = URL.createObjectURL(file)
        setPreview(url)

        return () => URL.revokeObjectURL(url)
    }, [file])

    function handleFile(selected: File | undefined)
    {
        if (!selected) return

        const validImage = ['image/jpeg', 'image/png', 'image/webp']
        const validAudio = ['audio/wav', 'audio/mpeg', 'audio/x-wav']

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
        setMode(nextMode)
        setFile(null)
    }

    function handleSubmit()
    {
        if (!file)
        {
            alert('Please select an observation file first.')
            return
        }

        alert('Observation details saved locally. AI analysis will be available after backend integration.')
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
                >
                    Prepare Observation
                </button>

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
