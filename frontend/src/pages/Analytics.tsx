
import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid,
    Tooltip, ResponsiveContainer,
    PieChart, Pie, Cell
} from 'recharts'
import './Analytics.css'

const monthlyData = [
    { month: 'Jan', observations: 42 },
    { month: 'Feb', observations: 58 },
    { month: 'Mar', observations: 47 },
    { month: 'Apr', observations: 75 },
    { month: 'May', observations: 63 },
    { month: 'Jun', observations: 89 }
]

const speciesData = [
    { name: 'Birds', value: 45 },
    { name: 'Mammals', value: 30 },
    { name: 'Reptiles', value: 15 },
    { name: 'Others', value: 10 }
]

const COLORS = ['#183B2B', '#829B83', '#B6C99B', '#D9C9A3']

function Analytics()
{
    return (
        <div className="analytics-page">

            <div className="analytics-heading">
                <p className="eyebrow">RESEARCH / INSIGHTS</p>
                <h1>Biodiversity Analytics</h1>
                <p>Explore observation patterns and biodiversity trends.</p>
            </div>

            <div className="analytics-notice">
                Demonstration data — these figures are illustrative,
                not actual AI-generated observations.
            </div>

            <div className="analytics-stats">

                <div className="analytics-stat">
                    <span>Total Observations</span>
                    <h2>374</h2>
                    <p>Across the sample dataset</p>
                </div>

                <div className="analytics-stat">
                    <span>Species Categories</span>
                    <h2>4</h2>
                    <p>Represented in the sample</p>
                </div>

                <div className="analytics-stat">
                    <span>Unfamiliar Patterns</span>
                    <h2>18</h2>
                    <p>Illustrative records</p>
                </div>

            </div>

            <div className="analytics-charts">

                <div className="analytics-chart-card">
                    <h3>Monthly Observations</h3>
                    <p>Sample observation activity</p>

                    <ResponsiveContainer width="100%" height={280}>
                        <BarChart data={monthlyData}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="month" />
                            <YAxis />
                            <Tooltip />
                            <Bar
                                dataKey="observations"
                                fill="#183B2B"
                                radius={[5, 5, 0, 0]}
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>

                <div className="analytics-chart-card">
                    <h3>Observation Distribution</h3>
                    <p>Sample records by category</p>

                    <ResponsiveContainer width="100%" height={280}>
                        <PieChart>
                            <Pie
                                data={speciesData}
                                dataKey="value"
                                nameKey="name"
                                cx="50%"
                                cy="50%"
                                outerRadius={95}
                                label
                            >
                                {speciesData.map((entry, index) => (
                                    <Cell
                                        key={entry.name}
                                        fill={COLORS[index]}
                                    />
                                ))}
                            </Pie>
                            <Tooltip />
                        </PieChart>
                    </ResponsiveContainer>
                </div>

            </div>

        </div>
    )
}

export default Analytics
