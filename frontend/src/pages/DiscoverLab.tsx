import { useState } from 'react'
import { Search, AudioLines, Image, Layers, ArrowUpRight } from 'lucide-react'
import { discoveryData } from '../data/DiscoveryData'
import './DiscoveryLab.css'
import { Link } from 'react-router-dom'
function DiscoveryLab()
{
    const [search, setSearch] = useState('')
    const [filter, setFilter] = useState('All')

    const filtered = discoveryData.filter((item) => {
        const matchesSearch =
            item.id.toLowerCase().includes(search.toLowerCase()) ||
            item.cluster.toLowerCase().includes(search.toLowerCase())

        const matchesFilter =
            filter === 'All' || item.status === filter

        return matchesSearch && matchesFilter
    })

    return (
        <div className="discovery-page">

            <div className="discovery-heading">
                <p className="eyebrow">RESEARCH / DISCOVERY LAB</p>
                <h1>Unfamiliar Observations</h1>
                <p>
                    Investigate biological patterns that differ from
                    available reference data.
                </p>
            </div>

            <div className="discovery-notice">
                Demonstration records only. Novelty scores are illustrative,
                not probabilities of discovering a new species.
            </div>

            <div className="discovery-summary">

                <div>
                    <span>TOTAL OBSERVATIONS</span>
                    <h2>{discoveryData.length}</h2>
                </div>

                <div>
                    <span>UNFAMILIAR</span>
                    <h2>{discoveryData.filter(d => d.status === 'Unfamiliar').length}</h2>
                </div>

                <div>
                    <span>HIGH PRIORITY</span>
                    <h2>{discoveryData.filter(d => d.priority === 'High').length}</h2>
                </div>

            </div>

            <div className="discovery-toolbar">

                <div className="discovery-search">
                    <Search size={18} />

                    <input
                        placeholder="Search observation or cluster..."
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
                </select>

            </div>

            <div className="discovery-list">

                {filtered.map(item => (

                    <div className="discovery-card" key={item.id}>

                        <div className="discovery-card-top">

                            <div>
                                <span className="observation-id">{item.id}</span>
                                <h3>{item.cluster}</h3>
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

                            {item.modality}
                        </div>

                        <div className="novelty-section">

                            <div className="novelty-label">
                                <span>Novelty score</span>
                                <strong>{item.noveltyScore}/100</strong>
                            </div>

                            <div className="novelty-track">
                                <div
                                    className="novelty-fill"
                                    style={{ width: `${item.noveltyScore}%` }}
                                />
                            </div>

                        </div>

                        <p className="discovery-explanation">
                            {item.explanation}
                        </p>

                        <div className="nearest-examples">
                            <span>NEAREST KNOWN EXAMPLES</span>

                            <p>{item.nearestExamples.join(' · ')}</p>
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

            {filtered.length === 0 && (
                <p className="discovery-empty">
                    No matching observations found.
                </p>
            )}

        </div>
    )
}

export default DiscoveryLab