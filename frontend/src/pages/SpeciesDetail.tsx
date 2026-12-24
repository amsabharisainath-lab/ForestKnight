import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, MapPin, Leaf, ShieldCheck } from 'lucide-react'
import { apiUrl, getSpeciesDetail, type PlatformSpecies } from '../api/client'
import './SpeciesDetail.css'

function SpeciesDetail()
{
    const { id } = useParams()
    const [species, setSpecies] = useState<PlatformSpecies | null>(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        if (!id) return
        let active = true
        getSpeciesDetail(id)
            .then(data => {
                if (active) {
                    setError('')
                    setSpecies(data)
                }
            })
            .catch(err => {
                if (active) {
                    setSpecies(null)
                    setError(err instanceof Error ? err.message : 'Species record not found.')
                }
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [id])

    if (loading) return <p>Loading species record...</p>
    if (error || !species) return <h2>{error || 'Species not found.'}</h2>

    const previewUrl = species.evidence.find(e => e.annotated_image_url)?.annotated_image_url

    return (
        <div className="detail-page">

            <Link to="/species" className="back-link">
                <ArrowLeft size={17} /> Back to Species Index
            </Link>

            <div className="detail-hero">
                <div className="detail-image" style={{ overflow: 'hidden' }}>
                    {previewUrl ? (
                        <img
                            src={apiUrl(previewUrl)}
                            alt={species.common_name}
                            style={{ width: '100%', height: '100%', objectFit: 'contain', maxHeight: 380 }}
                        />
                    ) : (
                        <>
                            <Leaf size={60} />
                            <span>NO ANNOTATED IMAGE AVAILABLE</span>
                        </>
                    )}
                </div>

                <div className="detail-heading">
                    <p className="eyebrow">SPECIES RECORD / {species.modalities.join(' + ').toUpperCase()}</p>

                    <h1>{species.common_name}</h1>

                    <p className="detail-scientific">
                        {species.scientific_name}
                    </p>

                    <span className="detail-status">
                        {species.status.replace(/_/g, ' ')}
                    </span>

                    <p className="detail-intro">
                        Aggregated from {species.observation_count} real database detection(s).
                        Max raw model score: {species.max_raw_score.toFixed(4)} (not a calibrated probability).
                    </p>
                </div>
            </div>

            <div className="detail-sections">

                <section className="detail-panel">
                    <Leaf />
                    <h2>Classification</h2>

                    <div className="detail-row">
                        <span>Common name</span>
                        <strong>{species.common_name}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Scientific name</span>
                        <strong>{species.scientific_name}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Taxonomic group</span>
                        <strong>{species.category}</strong>
                    </div>

                    {Object.entries(species.taxonomy || {}).map(([rank, val]) => (
                        val ? (
                            <div className="detail-row" key={rank}>
                                <span>{rank}</span>
                                <strong>{val}</strong>
                            </div>
                        ) : null
                    ))}
                </section>

                <section className="detail-panel">
                    <MapPin />
                    <h2>Geographic information</h2>

                    <div className="detail-row">
                        <span>Recorded regions</span>
                        <strong>
                            {species.regions.length > 0 ? species.regions.join(', ') : 'Not recorded'}
                        </strong>
                    </div>

                    <div className="detail-row">
                        <span>Modalities</span>
                        <strong>{species.modalities.join(', ')}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Latest observation</span>
                        <strong>
                            {species.last_seen ? new Date(species.last_seen).toLocaleString() : 'Unknown'}
                        </strong>
                    </div>
                </section>

                <section className="detail-panel" style={{ gridColumn: '1 / -1' }}>
                    <ShieldCheck />
                    <h2>Detection evidence ({species.evidence.length})</h2>

                    <p className="detail-note" style={{ marginBottom: 14 }}>
                        Scores below are raw model outputs, not scientifically confirmed identifications.
                    </p>

                    {species.evidence.map((ev) => (
                        <div className="detail-row" key={`${ev.modality}-${ev.detection_id}`}>
                            <span>
                                <strong>{ev.modality}</strong> · {ev.filename}
                                {ev.location ? ` · ${ev.location}` : ''}
                                {ev.explanation ? ` — ${ev.explanation}` : ''}
                            </span>
                            <strong>
                                raw score {ev.raw_score.toFixed(4)}
                                {ev.detector_confidence != null ? ` | det ${ev.detector_confidence.toFixed(2)}` : ''}
                            </strong>
                        </div>
                    ))}
                </section>

            </div>

        </div>
    )
}

export default SpeciesDetail
