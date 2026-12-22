
import {
    MapContainer,
    TileLayer,
    Marker,
    Popup
} from 'react-leaflet'

import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './MapPage.css'

const observations = [
    {
        id: 'OBS-001',
        name: 'Nilgiri Hills',
        species: 'Nilgiri Tahr',
        position: [11.4064, 76.6932] as [number, number]
    },
    {
        id: 'OBS-002',
        name: 'Silent Valley',
        species: 'Lion-tailed Macaque',
        position: [11.0688, 76.4285] as [number, number]
    },
    {
        id: 'OBS-003',
        name: 'Eravikulam',
        species: 'Malabar Giant Squirrel',
        position: [10.1745, 77.0665] as [number, number]
    },
    {
        id: 'OBS-004',
        name: 'Wayanad',
        species: 'Great Hornbill',
        position: [11.6854, 76.1320] as [number, number]
    }
]

const observationIcon = L.divIcon({
    className: 'forest-marker',
    html: '<div class="marker-dot"></div>',
    iconSize: [18, 18],
    iconAnchor: [9, 9]
})

function MapPage()
{
    return (
        <div className="map-page">

            <div className="map-heading">
                <p className="eyebrow">RESEARCH / GEOGRAPHICAL DATA</p>
                <h1>Biodiversity Map</h1>
                <p>
                    Explore geographical observation locations
                    across the Western Ghats.
                </p>
            </div>

            <div className="map-notice">
                Demonstration locations only. These markers are not
                verified wildlife detections.
            </div>

            <div className="map-layout">

                <div className="map-container">

                    <MapContainer
                        center={[11.2, 76.6]}
                        zoom={8}
                        scrollWheelZoom={true}
                        className="leaflet-map"
                    >

                        <TileLayer
                            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                        />

                        {observations.map(observation => (

                            <Marker
                                key={observation.id}
                                position={observation.position}
                                icon={observationIcon}
                            >

                                <Popup>
                                    <strong>{observation.name}</strong>
                                    <br />
                                    {observation.species}
                                    <br />
                                    {observation.id}
                                </Popup>

                            </Marker>

                        ))}

                    </MapContainer>

                </div>

                <div className="map-sidebar">

                    <h3>Observation Locations</h3>

                    <p>{observations.length} sample locations</p>

                    {observations.map(observation => (

                        <div className="map-location" key={observation.id}>

                            <span className="location-dot"></span>

                            <div>
                                <strong>{observation.name}</strong>
                                <span>{observation.species}</span>
                                <small>{observation.id}</small>
                            </div>

                        </div>

                    ))}

                </div>

            </div>

        </div>
    )
}

export default MapPage
