import { useEffect, useMemo, useState } from 'react'
import { Search } from 'lucide-react'
import { getSpeciesList, type PlatformSpecies } from '../api/client'
import SpeciesCard from '../components/species/SpeciesCard'
import './SpeciesIndex.css'

function SpeciesIndex()
{
    const [items, setItems] = useState<PlatformSpecies[]>([])
    const [disclaimer, setDisclaimer] = useState('')
    const [search, setSearch] = useState('')
    const [category, setCategory] = useState('All')
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        let active = true
        getSpeciesList()
            .then(data => {
                if (!active) return
                setItems(data.items)
                setDisclaimer(data.disclaimer)
            })
            .catch(err => {
                if (!active) return
                setError(err instanceof Error ? err.message : 'Failed to load species records.')
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [])

    const categories = useMemo(() => {
        const set = new Set(items.map(s => s.category))
        return ['All', ...Array.from(set).sort()]
    }, [items])

    const filteredSpecies = items.filter((species) => {
        const q = search.toLowerCase()
        const matchesSearch =
            species.common_name.toLowerCase().includes(q) ||
            species.scientific_name.toLowerCase().includes(q)

        const matchesCategory =
            category === 'All' || species.category === category

        return matchesSearch && matchesCategory
    })

    return (
        <div className="species-page">

            <div className="species-heading">
                <p className="eyebrow">FIELD DATABASE / SPECIES</p>
                <h1>Species Index</h1>
                <p>Explore biodiversity predictions recorded in PostgreSQL from image and audio analyses.</p>
            </div>

            {disclaimer && (
                <p className="species-count" style={{ marginBottom: 16 }}>
                    {disclaimer}
                </p>
            )}

            {error && (
                <p className="species-count" style={{ color: '#9f2a2a' }}>
                    Error: {error}
                </p>
            )}

            <div className="species-toolbar">

                <div className="species-search">
                    <Search size={18} />
                    <input
                        type="text"
                        placeholder="Search species..."
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                    />
                </div>

                <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                >
                    {categories.map(cat => (
                        <option key={cat} value={cat}>{cat}</option>
                    ))}
                </select>

            </div>

            <p className="species-count">
                {loading
                    ? 'Loading species records...'
                    : `${filteredSpecies.length} species prediction groups from database`}
            </p>

            <div className="species-grid">
                {filteredSpecies.map((species) => (
                    <SpeciesCard key={species.id} species={species} />
                ))}
            </div>

            {!loading && !error && filteredSpecies.length === 0 && (
                <p>No matching species records found yet. Analyze an image or audio recording in the Scanner.</p>
            )}

        </div>
    )
}

export default SpeciesIndex
