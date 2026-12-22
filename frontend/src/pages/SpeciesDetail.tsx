import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, MapPin, Leaf, ShieldCheck } from 'lucide-react'
import { speciesData } from '../data/speciesData'
import './SpeciesDetail.css'

function SpeciesDetail()
{
    const { id } = useParams()

    const species = speciesData.find(item => item.id === id)

    if (!species)
    {
        return <h2>Species not found.</h2>
    }

    return (
        <div className="detail-page">

            <Link to="/species" className="back-link">
                <ArrowLeft size={17} /> Back to Species Index
            </Link>

            <div className="detail-hero">
                <div className="detail-image">
                    <Leaf size={60} />
                    <span>IMAGE PLACEHOLDER</span>
                </div>

                <div className="detail-heading">
                    <p className="eyebrow">SPECIES RECORD / {species.id}</p>

                    <h1>{species.commonName}</h1>

                    <p className="detail-scientific">
                        {species.scientificName}
                    </p>

                    <span className="detail-status">
                        {species.status}
                    </span>

                    <p className="detail-intro">
                        Biodiversity record from the Forest Knight
                        demonstration species database.
                    </p>
                </div>
            </div>

            <div className="detail-sections">

                <section className="detail-panel">
                    <Leaf />
                    <h2>Classification</h2>

                    <div className="detail-row">
                        <span>Common name</span>
                        <strong>{species.commonName}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Scientific name</span>
                        <strong>{species.scientificName}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Taxonomic group</span>
                        <strong>{species.category}</strong>
                    </div>
                </section>

                <section className="detail-panel">
                    <MapPin />
                    <h2>Geographic information</h2>

                    <div className="detail-row">
                        <span>Recorded region</span>
                        <strong>{species.region}</strong>
                    </div>

                    <p className="detail-note">
                        Regional information is illustrative.
                        Verified range data will be integrated later.
                    </p>
                </section>

                <section className="detail-panel">
                    <ShieldCheck />
                    <h2>Identification evidence</h2>

                    <p className="detail-note">
                        No AI identification results are available
                        for this demonstration record yet.
                    </p>
                </section>

            </div>

        </div>
    )
}

export default SpeciesDetail