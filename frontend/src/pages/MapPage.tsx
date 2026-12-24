import { useEffect, useState } from 'react'
import {
    MapContainer,
    TileLayer,
    Marker,
    Popup
} from 'react-leaflet'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { getMapObservations, type MapObservation } from '../api/client'
import './MapPage.css'

const observationIcon = L.divIcon({
    className: 'forest-marker',
    html: '<div class="marker-dot"></div>',
    iconSize: [18, 18],
    iconAnchor: [9, 9]
})

function MapPage()
{
    const [observations, setObservations] = useState<MapObservation[]>([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        let active = true
        getMapObservations()
            .then(data => {
                if (active) setObservations(data.items)
            })
            .catch(err => {
                if (active) setError(err instanceof Error ? err.message : 'Failed to load map observations.')
            })
            .finally(() => {
                if (active) setLoading(false)
            })
        return () => { active = false }
    }, [])

    const center: [number, number] = observations.length > 0
        ? [observations[0].latitude, observations[0].longitude]
        : [11.2, 76.6]

    return (
        <div className="map-page">

            <div className="map-heading">
                <p className="eyebrow">RESEARCH / GEOGRAPHICAL DATA</p>
                <h1>Biodiversity Map</h1>
                <p>
                    Explore geolocated observations persisted in PostgreSQL.
                </p>
            </div>

            {error && (
                <div className="map-notice">
                    Error loading observations: {error}
                </div>
            )}

            {!loading && !error && observations.length === 0 && (
                <div className="map-notice">
                    No observations with GPS coordinates yet. Enter latitude and longitude when uploading in the Observation Scanner.
                </div>
            )}

            <div className="map-layout">

                <div className="map-container">

                    <MapContainer
                        center={center}
                        zoom={observations.length > 0 ? 8 : 7}
                        scrollWheelZoom={true}
                        className="leaflet-map"
                        key={`${center[0]}-${center[1]}-${observations.length}`}
                    >

                        <TileLayer
                            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                        />

                        {observations.map(observation => (

                            <Marker
                                key={observation.id}
                                position={[observation.latitude, observation.longitude]}
                                icon={observationIcon}
                            >

                                <Popup>
                                    <strong>{observation.location}</strong>
                                    <br />
                                    {observation.species}
                                    <br />
                                    {observation.modality} · {observation.filename}
                                    <br />
                                    <small>{new Date(observation.timestamp).toLocaleString()}</small>
                                </Popup>

                            </Marker>

                        ))}

                    </MapContainer>

                </div>

                <div className="map-sidebar">

                    <h3>Observation Locations</h3>

                    <p>
                        {loading
                            ? 'Loading locations...'
                            : `${observations.length} geolocated record(s)`}
                    </p>

                    {observations.map(observation => (

                        <div className="map-location" key={observation.id}>

                            <span className="location-dot"></span>

                            <div>
                                <strong>{observation.location}</strong>
                                <span>{observation.species}</span>
                                <small>{observation.modality} · {observation.latitude.toFixed(4)}, {observation.longitude.toFixed(4)}</small>
                            </div>

                        </div>

                    ))}

                </div>

            </div>

        </div>
    )
}

export default MapPage
