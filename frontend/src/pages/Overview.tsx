import { ArrowUpRight, Bird, Camera, ScanSearch, MapPin } from 'lucide-react'
import './Overview.css'
function Overview()
{
    return (
        <div className="overview">

            <div className="page-heading">
                <div>
                    <p className="eyebrow">FOREST KNIGHT / OVERVIEW</p>
                    <h1>Welcome to the Field Station.</h1>
                    <p className="subtitle">
                        Your biodiversity research at a glance.
                    </p>
                </div>

                <span className="system-status">
                    SYSTEM ONLINE
                </span>
            </div>

            <div className="stats-grid">

                <div className="stat-card">
                    <Bird />
                    <p>SPECIES IDENTIFIED</p>
                    <h2>248</h2>
                    <span>Illustrative data</span>
                </div>

                <div className="stat-card">
                    <Camera />
                    <p>OBSERVATIONS</p>
                    <h2>1,250</h2>
                    <span>Illustrative data</span>
                </div>

                <div className="stat-card">
                    <ScanSearch />
                    <p>UNKNOWN DISCOVERIES</p>
                    <h2>12</h2>
                    <span>Illustrative data</span>
                </div>

                <div className="stat-card">
                    <MapPin />
                    <p>MONITORING LOCATIONS</p>
                    <h2>18</h2>
                    <span>Illustrative data</span>
                </div>

            </div>

            <div className="section-heading">
                <h2>Research activity</h2>
                <span>FIELD STATION SUMMARY</span>
            </div>

            <div className="activity-card">
                <div>
                    <h3>Continue exploring.</h3>
                    <p>
                        Examine observations, identify known species
                        and investigate unfamiliar biological patterns.
                    </p>
                </div>

                <ArrowUpRight size={24} />
            </div>

        </div>
    )
}

export default Overview