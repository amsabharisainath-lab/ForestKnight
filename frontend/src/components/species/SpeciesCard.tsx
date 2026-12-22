import type { Species } from '../../data/speciesData'
import { ArrowUpRight, Leaf } from 'lucide-react'
import './SpeciesCard.css'
import { Link } from 'react-router-dom'
type Props = {
    species: Species
}

function SpeciesCard({ species }: Props)
{
    return (
        <div className="species-card">

            <div className="species-image">
                <Leaf size={36} />
                <span>{species.id}</span>
            </div>

            <div className="species-info">

                <p className="species-category">
                    {species.category}
                </p>

                <h3>{species.commonName}</h3>

                <p className="scientific-name">
                    {species.scientificName}
                </p>

                <div className="species-meta">
                    <span>{species.region}</span>
                    <span>{species.status}</span>
                </div>

                <Link
    to={`/species/${species.id}`}
    className="species-view"
>
    View species <ArrowUpRight size={15} />
</Link>

            </div>
        </div>
    )
}

export default SpeciesCard