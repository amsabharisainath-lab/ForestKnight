import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowUpRight, Bird, Camera, ScanSearch, MapPin, AudioLines, Image } from 'lucide-react'
import { getHealth, getOverview, type HealthResponse, type OverviewResponse } from '../api/client'
import './Overview.css'

function Overview()
{
    const [overview, setOverview] = useState<OverviewResponse | null>(null)
    const [health, setHealth] = useState<HealthResponse | null>(null)
    const [error, setError] = useState('')
    const [loading, setLoading] = useState(true)

    useEffect(() => {
        let active = true
        async function load() {
            try {
                const [ov, h] = await Promise.all([getOverview(), getHealth()])
                if (!active) return
                setOverview(ov)
                setHealth(h)
            } catch (err) {
                if (!active) return
                setError(err instanceof Error ? err.message : 'Unable to reach ForestKnight API.')
            } finally {
                if (active) setLoading(false)
            }
        }
        load()
        return () => { active = false }
    }, [])

    const statusLabel = health
        ? (health.image_ai_initialized ? 'SYSTEM ONLINE · IMAGE AI READY' : 'SYSTEM ONLINE · AI STANDBY')
        : (error ? 'API OFFLINE' : 'CONNECTING...')

    return (
        <div className="overview">

            <div className="page-heading">
                <div>
                    <p className="eyebrow">FOREST KNIGHT / OVERVIEW</p>
                    <h1>Welcome to the Field Station.</h1>
                    <p className="subtitle">
                        Live multimodal biodiversity summary from PostgreSQL.
                    </p>
                </div>

                <span className="system-status">
                    {statusLabel}
                </span>
            </div>

            {error && (
                <div className="overview-notice">
                    Backend connection error: {error}
                </div>
            )}

            <div className="stats-grid">

                <div className="stat-card">
                    <Bird />
                    <p>SPECIES PREDICTIONS</p>
                    <h2>{loading ? '—' : (overview?.species_identified ?? 0)}</h2>
                    <span>Unique model labels (unverified)</span>
                </div>

                <div className="stat-card">
                    <Camera />
                    <p>OBSERVATIONS</p>
                    <h2>{loading ? '—' : (overview?.total_observations ?? 0)}</h2>
                    <span>
                        {overview
                            ? `${overview.image_analyses} image · ${overview.audio_analyses} audio analyses`
                            : 'Loading...'}
                    </span>
                </div>

                <div className="stat-card">
                    <ScanSearch />
                    <p>REVIEW QUEUE</p>
                    <h2>{loading ? '—' : (overview?.unknown_or_ambiguous ?? 0)}</h2>
                    <span>Unknown or ambiguous detections</span>
                </div>

                <div className="stat-card">
                    <MapPin />
                    <p>MONITORING LOCATIONS</p>
                    <h2>{loading ? '—' : (overview?.monitoring_locations ?? 0)}</h2>
                    <span>
                        {overview
                            ? `${overview.expert_feedback_count} expert feedback entries`
                            : 'Loading...'}
                    </span>
                </div>

            </div>

            <div className="section-heading">
                <h2>Recent analyses</h2>
                <span>POSTGRESQL LIVE FEED</span>
            </div>

            {overview && overview.recent_activity.length > 0 ? (
                <div className="activity-list">
                    {overview.recent_activity.map((item) => (
                        <div className="activity-row" key={`${item.modality}-${item.id}`}>
                            <div className="activity-row-icon">
                                {item.modality === 'Image' ? <Image size={18} /> : <AudioLines size={18} />}
                            </div>
                            <div className="activity-row-body">
                                <strong>{item.filename}</strong>
                                <span>
                                    {item.modality} · {item.model_name}
                                    {item.location ? ` · ${item.location}` : ''}
                                </span>
                            </div>
                            <div className="activity-row-meta">
                                <span className={`activity-badge status-${item.status}`}>{item.status}</span>
                                <small>
                                    {item.count} {item.modality === 'Image' ? 'detections' : 'windows'}
                                </small>
                            </div>
                        </div>
                    ))}
                </div>
            ) : (
                !loading && (
                    <div className="activity-row">
                        <div className="activity-row-body">
                            <strong>No analyses recorded yet</strong>
                            <span>Upload an image or audio recording in the Observation Scanner.</span>
                        </div>
                    </div>
                )
            )}

            <div className="section-heading">
                <h2>Research activity</h2>
                <span>FIELD STATION SUMMARY</span>
            </div>

            <Link to="/scanner" className="activity-card">
                <div>
                    <h3>Continue exploring.</h3>
                    <p>
                        Submit wildlife images or audio recordings, inspect MegaDetector V6,
                        BioCLIP 2, and Perch v2 outputs, and record expert feedback to refine memory.
                    </p>
                </div>

                <ArrowUpRight size={24} />
            </Link>

        </div>
    )
}

export default Overview
