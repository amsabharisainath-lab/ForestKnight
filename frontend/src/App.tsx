import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Sidebar from './components/layout/Sidebar'
import './App.css'
import Overview from './pages/Overview'
import SpeciesIndex from './pages/SpeciesIndex'
import SpeciesDetail from './pages/SpeciesDetail'
import DiscoveryLab from './pages/DiscoverLab'
import DiscoveryDetail from './pages/DiscoveryDetail'
import Scanner from './pages/Scanner'
import Analytics from './pages/Analytics'
import MapPage from './pages/MapPage'
import Results from './pages/Results'

function App()
{
    return (
        <BrowserRouter>
            <div className="app-layout">
                <Sidebar />

                <main className="main-content">
                    <Routes>
                        <Route path="/" element={<Overview />} />
                        <Route path="/species" element={<SpeciesIndex />} />
                        <Route path="/species/:id" element={<SpeciesDetail />} />
                        <Route path="/discoveries" element={<DiscoveryLab />} />
                        <Route path="/discoveries/:id" element={<DiscoveryDetail />} />
                        <Route path="/scanner" element={<Scanner />} />
                        <Route path="/map" element={<MapPage />} />
                        <Route path="/results/:reportId" element={<Results />} />
                        <Route path="/analytics" element={<Analytics />} />
                    </Routes>
                </main>
            </div>
        </BrowserRouter>
    )
}

export default App
