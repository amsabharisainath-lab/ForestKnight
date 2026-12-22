import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, AudioLines, Image, Layers, ShieldAlert } from 'lucide-react'
import { discoveryData } from '../data/DiscoveryData'
import './DiscoveryDetail.css'


function DiscoveryDetail()
{
    const { id } = useParams()

    const item = discoveryData.find(d => d.id === id)

    if (!item)
    {
        return <h2>Observation not found.</h2>
    }

    return (
        <div className="discovery-detail">

            <Link to="/discoveries" className="back-link">
                <ArrowLeft size={17} /> Back to Discovery Lab
            </Link>

            <div className="detail-heading">
                <p className="eyebrow">INVESTIGATION / {item.cluster}</p>
                <h1>{item.id}</h1>
                <p>Biological observation investigation record.</p>
            </div>

            <div className="investigation-notice">
                <ShieldAlert size={18} />
                Demonstration record. This is not a verified new-species discovery.
            </div>

            <div className="investigation-grid">

                <section className="investigation-panel">
                    <h2>Observation overview</h2>

                    <div className="investigation-visual">
                        {item.modality === 'Audio'
                            ? <AudioLines size={55} />
                            : item.modality === 'Image'
                                ? <Image size={55} />
                                : <Layers size={55} />
                        }

                        <p>{item.modality} observation</p>
                        <span>Evidence preview unavailable</span>
                    </div>

                    <div className="detail-row">
                        <span>Observation ID</span>
                        <strong>{item.id}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Cluster</span>
                        <strong>{item.cluster}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Modality</span>
                        <strong>{item.modality}</strong>
                    </div>
                </section>

                <section className="investigation-panel">
                    <h2>Novelty assessment</h2>

                    <div className="detail-novelty">
                        <h3>{item.noveltyScore}/100</h3>
                        <p>Illustrative novelty score</p>

                        <div className="novelty-track">
                            <div
                                className="novelty-fill"
                                style={{ width: `${item.noveltyScore}%` }}
                            />
                        </div>
                    </div>

                    <div className="detail-row">
                        <span>Investigation priority</span>
                        <strong>{item.priority}</strong>
                    </div>

                    <div className="detail-row">
                        <span>Current classification</span>
                        <strong>{item.status}</strong>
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
                <h2>Nearest known examples</h2>

                <p className="nearest-description">
                    Reference species for comparison. These are demonstration
                    associations, not verified nearest-neighbour results.
                </p>

                {item.nearestExamples.map((name, index) => (
                    <div className="detail-row" key={name}>
                        <span>Reference {index + 1}</span>
                        <strong>{name}</strong>
                    </div>
                ))}
            </section>

        </div>
    )
}

export default DiscoveryDetail