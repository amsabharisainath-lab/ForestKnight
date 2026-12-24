import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
    getAdaptionReport,
    type AdaptionReportResponse,
} from '../api/client'
import './Results.css'

function Results() {
    const { reportId } = useParams<{ reportId: string }>()

    const [data, setData] = useState<AdaptionReportResponse | null>(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState<string | null>(null)

    useEffect(() => {
        let active = true

        async function loadReport() {
            if (!reportId) {
                setError('Report ID is missing.')
                setLoading(false)
                return
            }

            try {
                const response = await getAdaptionReport(reportId)

                if (active) {
                    setData(response)
                }
            } catch (err) {
                if (active) {
                    setError(
                        err instanceof Error
                            ? err.message
                            : 'Unable to load report.'
                    )
                }
            } finally {
                if (active) setLoading(false)
            }
        }

        loadReport()

        return () => {
            active = false
        }
    }, [reportId])

    if (loading) {
        return (
            <div className="results-page">
                <div className="results-state">
                    <div className="results-loader" />
                    <h2>Loading biodiversity report</h2>
                    <p>Retrieving your saved ForestKnight analysis...</p>
                </div>
            </div>
        )
    }

    if (error || !data) {
        return (
            <div className="results-page">
                <div className="results-state">
                    <span className="results-state-icon">!</span>
                    <h2>Unable to load report</h2>
                    <p>{error || 'Report not found.'}</p>
                    <Link to="/scanner" className="results-back-button">
                        Back to Scanner
                    </Link>
                </div>
            </div>
        )
    }

    if (data.status !== 'completed' || !data.report) {
        return (
            <div className="results-page">
                <div className="results-state">
                    <h2>Report not available</h2>
                    <p>
                        Current report status: {data.status}
                    </p>
                    {data.error_message && <p>{data.error_message}</p>}
                    <Link to="/scanner" className="results-back-button">
                        Back to Scanner
                    </Link>
                </div>
            </div>
        )
    }

    const report = data.report

    return (
        <div className="results-page">
            <header className="results-header">
                <div>
                    <span className="results-eyebrow">
                        FORESTKNIGHT / ANALYSIS REPORT
                    </span>
                    <h1>{report.title}</h1>
                    <p>
                        AI-generated biodiversity interpretation
                        based on your completed observation.
                    </p>
                </div>

                <div className="results-header-actions">
                    <span className="results-status">
                        <span />
                        Report completed
                    </span>
                    <Link to="/scanner" className="results-back-button">
                        ← Scanner
                    </Link>
                </div>
            </header>

            <section className="results-metadata">
                <div>
                    <span>MODALITY</span>
                    <strong>{data.modality.toUpperCase()}</strong>
                </div>
                <div>
                    <span>REPORT MODEL</span>
                    <strong>{data.model_name}</strong>
                </div>
                <div>
                    <span>REPORT ID</span>
                    <strong>{data.report_id.slice(0, 12)}...</strong>
                </div>
                <div>
                    <span>GENERATED</span>
                    <strong>
                        {new Date(data.created_at).toLocaleString()}
                    </strong>
                </div>
            </section>

            <section className="results-section results-summary">
                <span className="results-section-label">
                    01 / EXECUTIVE SUMMARY
                </span>
                <h2>Observation at a glance</h2>
                <p>{report.executive_summary}</p>
            </section>

            <section className="results-section">
                <span className="results-section-label">
                    02 / BIODIVERSITY
                </span>
                <h2>Biodiversity overview</h2>
                <p>{report.biodiversity_overview}</p>
            </section>

            <section className="results-section">
                <span className="results-section-label">
                    03 / SPECIES FINDINGS
                </span>
                <h2>Identified observations</h2>

                {report.findings.length === 0 ? (
                    <p>No species findings were reported.</p>
                ) : (
                    <div className="results-findings">
                        {report.findings.map((finding, index) => (
                            <article
                                className="results-finding-card"
                                key={`${finding.scientific_name}-${index}`}
                            >
                                <div className="finding-number">
                                    {String(index + 1).padStart(2, '0')}
                                </div>

                                <div className="finding-content">
                                    <h3>{finding.species}</h3>

                                    <p className="finding-scientific">
                                        {finding.scientific_name}
                                    </p>

                                    <span
                                        className={`finding-badge ${
                                            finding.identification_type ===
                                            'expert_confirmed'
                                                ? 'expert'
                                                : 'automated'
                                        }`}
                                    >
                                        {finding.identification_type ===
                                        'expert_confirmed'
                                            ? 'Expert confirmed'
                                            : 'Automated prediction'}
                                    </span>

                                    <p>{finding.evidence}</p>

                                    <div className="finding-confidence">
                                        <strong>Confidence note:</strong>{' '}
                                        {finding.confidence_note}
                                    </div>
                                </div>
                            </article>
                        ))}
                    </div>
                )}
            </section>

            <section className="results-section">
                <span className="results-section-label">
                    04 / ECOLOGICAL INTERPRETATION
                </span>
                <h2>Understanding the findings</h2>
                <p>{report.ecological_interpretation}</p>
            </section>

            <section className="results-section">
                <span className="results-section-label">
                    05 / LIMITATIONS
                </span>
                <h2>What to keep in mind</h2>

                <ul className="results-list">
                    {report.limitations.map((item, index) => (
                        <li key={index}>{item}</li>
                    ))}
                </ul>
            </section>

            <section className="results-section">
                <span className="results-section-label">
                    06 / RECOMMENDATIONS
                </span>
                <h2>Suggested next steps</h2>

                <ul className="results-list recommendations">
                    {report.recommendations.map((item, index) => (
                        <li key={index}>{item}</li>
                    ))}
                </ul>
            </section>

            <footer className="results-footer">
                <p>
                    ForestKnight · Biodiversity Discovery Platform
                </p>
                <p>
                    Automated model outputs require appropriate
                    scientific validation.
                </p>
            </footer>
        </div>
    )
}

export default Results
