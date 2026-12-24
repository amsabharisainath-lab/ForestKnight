import './StatCard.css'

type StatCardProps = {
    title: string
    value: number
    description: string
}

function StatCard(props: StatCardProps)
{
    return (
        <div className="stat-card">
            <p className="stat-title">{props.title}</p>
            <h1 className="stat-value">{props.value}</h1>
            <p className="stat-description">{props.description}</p>
        </div>
    )
}

export default StatCard