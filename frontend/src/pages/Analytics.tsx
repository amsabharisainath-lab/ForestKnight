import { useEffect, useState } from 'react'
import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid,
    Tooltip, ResponsiveContainer,
    PieChart, Pie, Cell
} from 'recharts'
import { getAnalytics, type AnalyticsResponse } from '../api/client'
import './Analytics.css'

const COLORS = ['#183B2B', '#829B83', '#B6C99B', '#D9C9A3', '#4E7059', '#9EB19C']

function Analytics()
{
    const [data, setData] = useState<AnalyticsResponse | null>(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        let active = true
        getAnalytics()
            .then(res => {
                if (active) setData(res)
            })
            .catch(err => {
                if (active) setError(err instanceof Error ? err.message : 'Failed to load analytics.')
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [])

    const monthlyData = data?.monthly_observations ?? []
    const distributionData = data?.taxonomic_distribution ?? []

    return (
        <div className="analytics-page">

            <div className="analytics-heading">
                <p className="eyebrow">RESEARCH / INSIGHTS</p>
                <h1>Biodiversity Analytics</h1>
                <p>Live observation counts and model prediction distributions from PostgreSQL.</p>
            </div>

            <div className="analytics-notice">
                Live database metrics. Model predictions and unfamiliar counts represent raw AI outputs, not confirmed biodiversity surveys.
            </div>

            {error && (
                <div className="analytics-notice" style={{ color: '#8A2C2C' }}>
                    Error loading analytics: {error}
                </div>
            )}

            <div className="analytics-stats">

                <div className="analytics-stat">
                    <span>Total Observations</span>
                    <h2>{loading ? '—' : (data?.total_observations ?? 0)}</h2>
                    <p>
                        {data
                            ? data.modality_breakdown.map(m => `${m.value} ${m.name}`).join(' · ') || 'No observations yet'
                            : 'Loading...'}
                    </p>
                </div>

                <div className="analytics-stat">
                    <span>Taxonomic Groups</span>
                    <h2>{loading ? '—' : (data?.species_categories ?? 0)}</h2>
                    <p>From completed analyses</p>
                </div>

                <div className="analytics-stat">
                    <span>Flagged for Review</span>
                    <h2>{loading ? '—' : (data?.unfamiliar_patterns ?? 0)}</h2>
                    <p>{data?.total_expert_feedback ?? 0} expert feedback recorded</p>
                </div>

            </div>

            <div className="analytics-charts">

                <div className="analytics-chart-card">
                    <h3>Monthly Observations</h3>
                    <p>Uploads grouped by month</p>

                    {monthlyData.length > 0 ? (
                        <ResponsiveContainer width="100%" height={280}>
                            <BarChart data={monthlyData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="month" />
                                <YAxis allowDecimals={false} />
                                <Tooltip />
                                <Bar
                                    dataKey="observations"
                                    fill="#183B2B"
                                    radius={[5, 5, 0, 0]}
                                />
                            </BarChart>
                        </ResponsiveContainer>
                    ) : (
                        <p style={{ padding: '40px 0', color: '#777E76' }}>No observation history yet.</p>
                    )}
                </div>

                <div className="analytics-chart-card">
                    <h3>Detection Distribution</h3>
                    <p>Predictions by taxonomic class / modality</p>

                    {distributionData.length > 0 ? (
                        <ResponsiveContainer width="100%" height={280}>
                            <PieChart>
                                <Pie
                                    data={distributionData}
                                    dataKey="value"
                                    nameKey="name"
                                    cx="50%"
                                    cy="50%"
                                    outerRadius={95}
                                    label
                                >
                                    {distributionData.map((entry, index) => (
                                        <Cell
                                            key={entry.name}
                                            fill={COLORS[index % COLORS.length]}
                                        />
                                    ))}
                                </Pie>
                                <Tooltip />
                            </PieChart>
                        </ResponsiveContainer>
                    ) : (
                        <p style={{ padding: '40px 0', color: '#777E76' }}>No completed detections yet.</p>
                    )}
                </div>

            </div>

        </div>
    )
}

export default Analytics
