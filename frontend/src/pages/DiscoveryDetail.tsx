import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, AudioLines, Image, Layers, ShieldAlert } from 'lucide-react'
import { apiUrl, getDiscoveryDetail, type PlatformDiscovery } from '../api/client'
import './DiscoveryDetail.css'

function DiscoveryDetail()
{
    const { id } = useParams()
    const [item, setItem] = useState<PlatformDiscovery | null>(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        if (!id) return
        let active = true
        getDiscoveryDetail(id)
            .then(data => {
                if (active) {
                    setError('')
                    setItem(data)
                }
            })
            .catch(err => {
                if (active) {
                    setItem(null)
                    setError(err instanceof Error ? err.message : 'Observation not found.')
                }
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [id])

    if (loading) return <p>Loading investigation record...</p>
    if (error || !item) return <h2>{error || 'Observation not found.'}</h2>

    return (
        <div className="discovery-detail">

            <Link to="/discoveries" className="back-link">
                <ArrowLeft size={17} /> Back to Discovery Lab
            </Link>

            <div className="detail-heading">
                <p className="eyebrow">INVESTIGATION / {item.cluster}</p>
                <h1>{item.title}</h1>
                <p>Database investigation record ({item.id}).</p>
            </div>

            <div className="investigation-notice">
                <ShieldAlert size={18} />
                Flagged model output requiring expert review. This is not a verified new-species discovery.
            </div>

            <div className="investigation-grid">

                <section className="investigation-panel">
                    <h2>Observation overview</h2>

                    <div className="investigation-visual" style={{ overflow: 'hidden' }}>
                        {item.annotated_image_url ? (
                            <img
                                src={apiUrl(item.annotated_image_url)}
                                alt={item.title}
                                style={{ width: '100%', maxHeight: 320, objectFit: 'contain' }}
                            />
                        ) : (
                            <>
                                {item.modality === 'Audio'
                                    ? <AudioLines size={55} />
                                    : item.modality === 'Image'
                                        ? <Image size={55} />
                                        : <Layers size={55} />
                                }
                                <p>{item.modality} observation</p>
                                <span>No annotated image available</span>
                            </>
                        )}
                    </div>

                    <div className="detail-row">
                        <span>Record ID</span>
                        <strong>{item.id}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Filename</span>
                        <strong>{item.filename || 'N/A'}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Regional status</span>
                        <strong>{item.regional_status || 'N/A'}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Modality</span>
                        <strong>{item.modality}</strong>
                    </div>

                    {item.quality_flags.length > 0 && (
                        <div className="detail-row">
                            <span>Quality flags</span>
                            <strong>{item.quality_flags.join(', ')}</strong>
                        </div>
                    )}
                </section>

                <section className="investigation-panel">
                    <h2>Uncertainty assessment</h2>

                    <div className="detail-novelty">
                        <h3>{item.raw_score != null ? item.raw_score.toFixed(4) : 'N/A'}</h3>
                        <p>Raw model score (not a calibrated probability)</p>

                        <div className="novelty-track">
                            <div
                                className="novelty-fill"
                                style={{ width: `${Math.min(100, Math.max(0, (item.raw_score ?? 0) * 100))}%` }}
                            />
                        </div>
                    </div>

                    <div className="detail-row">
                        <span>Investigation priority</span>
                        <strong>{item.priority}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Current status</span>
                        <strong>{item.status}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Recorded at</span>
                        <strong>{new Date(item.created_at).toLocaleString()}</strong>
                    </div>

                    <h3 className="explanation-title">
                        Model explanation
                    </h3>

                    <p className="model-explanation">
                        {item.explanation}
                    </p>
                </section>

            </div>

            <section className="investigation-panel nearest-panel">
                <h2>Nearest candidate predictions (Top-3)</h2>

                <p className="nearest-description">
                    Raw top-3 classifier candidates returned by BioCLIP 2.
                    Use the Scanner to record expert species confirmation into memory.
                </p>

                {item.nearest_examples.length > 0 ? (
                    item.nearest_examples.map((name, index) => (
                        <div className="detail-row" key={`${name}-${index}`}>
                            <span>Candidate {index + 1}</span>
                            <strong>{name}</strong>
                        </div>
                    ))
                ) : (
                    <p className="nearest-description">No top-3 candidates recorded.</p>
                )}
            </section>

        </div>
    )
}

export default DiscoveryDetail
