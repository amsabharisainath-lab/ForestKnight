import { ArrowUpRight, Leaf } from 'lucide-react'
import { Link } from 'react-router-dom'
import { apiUrl, type PlatformSpecies } from '../../api/client'
import './SpeciesCard.css'

type Props = {
    species: PlatformSpecies
}

function SpeciesCard({ species }: Props)
{
    const previewUrl = species.evidence.find(e => e.annotated_image_url)?.annotated_image_url

    return (
        <div className="species-card">

            <div className="species-image">
                {previewUrl ? (
                    <img
                        src={apiUrl(previewUrl)}
                        alt={species.common_name}
                        style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                    />
                ) : (
                    <>
                        <Leaf size={36} />
                        <span>{species.modalities.join(' · ')}</span>
                    </>
                )}
            </div>

            <div className="species-info">

                <p className="species-category">
                    {species.category} · {species.modalities.join(', ')}
                </p>

                <h3>{species.common_name}</h3>

                <p className="scientific-name">
                    {species.scientific_name}
                </p>

                <div className="species-meta">
                    <span>{species.observation_count} obs · max {species.max_raw_score.toFixed(2)}</span>
                    <span>{species.status.replace(/_/g, ' ')}</span>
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
