import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Search, AudioLines, Image, Layers, ArrowUpRight } from 'lucide-react'
import { getDiscoveries, type PlatformDiscovery } from '../api/client'
import './DiscoveryLab.css'

function DiscoveryLab()
{
    const [items, setItems] = useState<PlatformDiscovery[]>([])
    const [disclaimer, setDisclaimer] = useState('')
    const [search, setSearch] = useState('')
    const [filter, setFilter] = useState('All')
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        let active = true
        getDiscoveries()
            .then(data => {
                if (!active) return
                setItems(data.items)
                setDisclaimer(data.disclaimer)
            })
            .catch(err => {
                if (!active) return
                setError(err instanceof Error ? err.message : 'Failed to load discovery records.')
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [])

    const filtered = items.filter((item) => {
        const q = search.toLowerCase()
        const matchesSearch =
            item.id.toLowerCase().includes(q) ||
            item.title.toLowerCase().includes(q) ||
            item.cluster.toLowerCase().includes(q) ||
            (item.filename || '').toLowerCase().includes(q)

        const matchesFilter =
            filter === 'All' || item.status.toLowerCase() === filter.toLowerCase()

        return matchesSearch && matchesFilter
    })

    return (
        <div className="discovery-page">

            <div className="discovery-heading">
                <p className="eyebrow">RESEARCH / DISCOVERY LAB</p>
                <h1>Unfamiliar Observations</h1>
                <p>
                    Investigate detections flagged for low confidence, taxonomic uncertainty,
                    or regional mismatch in PostgreSQL.
                </p>
            </div>

            <div className="discovery-notice">
                {disclaimer || 'Unfamiliar or ambiguous detections reflect model uncertainty, not verified new-species discoveries.'}
            </div>

            {error && (
                <p className="discovery-empty" style={{ color: '#8A2C2C' }}>
                    Error: {error}
                </p>
            )}

            <div className="discovery-summary">

                <div>
                    <span>TOTAL FLAGGED</span>
                    <h2>{loading ? '—' : items.length}</h2>
                </div>

                <div>
                    <span>UNFAMILIAR</span>
                    <h2>{loading ? '—' : items.filter(d => d.status === 'Unfamiliar').length}</h2>
                </div>

                <div>
                    <span>HIGH PRIORITY</span>
                    <h2>{loading ? '—' : items.filter(d => d.priority === 'High').length}</h2>
                </div>

            </div>

            <div className="discovery-toolbar">

                <div className="discovery-search">
                    <Search size={18} />

                    <input
                        placeholder="Search species, filename, or cluster..."
                        value={search}
                        onChange={e => setSearch(e.target.value)}
                    />
                </div>

                <select
                    value={filter}
                    onChange={e => setFilter(e.target.value)}
                >
                    <option>All</option>
                    <option>Unfamiliar</option>
                    <option>Ambiguous</option>
                    <option>unreviewed</option>
                </select>

            </div>

            <div className="discovery-list">

                {filtered.map(item => (

                    <div className="discovery-card" key={item.id}>

                        <div className="discovery-card-top">

                            <div>
                                <span className="observation-id">{item.filename || item.id.slice(0, 8)}</span>
                                <h3>{item.title}</h3>
                            </div>

                            <span className={`priority ${item.priority.toLowerCase()}`}>
                                {item.priority} Priority
                            </span>

                        </div>

                        <div className="discovery-modality">
                            {item.modality === 'Audio'
                                ? <AudioLines size={17} />
                                : item.modality === 'Image'
                                    ? <Image size={17} />
                                    : <Layers size={17} />
                            }

                            {item.modality} · {item.cluster}
                        </div>

                        <div className="novelty-section">

                            <div className="novelty-label">
                                <span>Raw model score</span>
                                <strong>{item.raw_score != null ? item.raw_score.toFixed(4) : 'N/A'}</strong>
                            </div>

                            <div className="novelty-track">
                                <div
                                    className="novelty-fill"
                                    style={{ width: `${Math.min(100, Math.max(0, (item.raw_score ?? 0) * 100))}%` }}
                                />
                            </div>

                        </div>

                        <p className="discovery-explanation">
                            {item.explanation}
                        </p>

                        <div className="nearest-examples">
                            <span>NEAREST CANDIDATES (TOP-3)</span>

                            <p>
                                {item.nearest_examples.length > 0
                                    ? item.nearest_examples.join(' · ')
                                    : 'No candidate list recorded'}
                            </p>
                        </div>

                        <div className="discovery-card-bottom">
                            <span>{item.status}</span>
                            <Link
                                to={`/discoveries/${item.id}`}
                                className="investigate-link"
                            >
                                Investigate <ArrowUpRight size={15} />
                            </Link>
                        </div>

                    </div>

                ))}

            </div>

            {!loading && !error && filtered.length === 0 && (
                <p className="discovery-empty">
                    No unfamiliar or ambiguous detections found in PostgreSQL yet.
                </p>
            )}

        </div>
    )
}

export default DiscoveryLab
