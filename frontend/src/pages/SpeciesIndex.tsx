import { useState } from 'react'
import { Search } from 'lucide-react'
import { speciesData } from '../data/speciesData'
import SpeciesCard from '../components/species/SpeciesCard'
import './SpeciesIndex.css'

function SpeciesIndex()
{
    const [search, setSearch] = useState('')
    const [category, setCategory] = useState('All')

    const filteredSpecies = speciesData.filter((species) => {
        const matchesSearch =
            species.commonName.toLowerCase().includes(search.toLowerCase()) ||
            species.scientificName.toLowerCase().includes(search.toLowerCase())

        const matchesCategory =
            category === 'All' || species.category === category

        return matchesSearch && matchesCategory
    })

    return (
        <div className="species-page">

            <div className="species-heading">
                <p className="eyebrow">FIELD DATABASE / SPECIES</p>
                <h1>Species Index</h1>
                <p>Explore the biodiversity recorded across our field regions.</p>
            </div>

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
                    <option>All</option>
                    <option>Mammal</option>
                    <option>Bird</option>
                </select>

            </div>

            <p className="species-count">
                {filteredSpecies.length} species in this demonstration dataset
            </p>

            <div className="species-grid">
                {filteredSpecies.map((species) => (
                    <SpeciesCard key={species.id} species={species} />
                ))}
            </div>

            {filteredSpecies.length === 0 && (
                <p>No matching species found.</p>
            )}

        </div>
    )
}

export default SpeciesIndex