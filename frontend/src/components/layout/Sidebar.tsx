import './Sidebar.css'
import { NavLink } from 'react-router-dom'
import {
    LayoutDashboard,
    Bird,
    ScanSearch,
    AudioLines,
    Map,
    ChartNoAxesCombined,
    Leaf
} from 'lucide-react'

function Sidebar()
{
    return (
        <aside className="sidebar">
            <div className="brand">
                <Leaf size={25} />
                <span>Forest Knight</span>
            </div>

            <p className="nav-label">WORKSPACE</p>

            <nav>
                <NavLink to="/" end>
                    <LayoutDashboard size={18} />
                    Overview
                </NavLink>

                <NavLink to="/species">
                    <Bird size={18} />
                    Species Index
                </NavLink>

                <NavLink to="/discoveries">
                    <ScanSearch size={18} />
                    Discovery Lab
                </NavLink>

                <NavLink to="/scanner">
                    <AudioLines size={18} />
                    Observation Scanner
                </NavLink>

                <NavLink to="/map">
                    <Map size={18} />
                    Biodiversity Map
                </NavLink>

                <NavLink to="/analytics">
                    <ChartNoAxesCombined size={18} />
                    Analytics
                </NavLink>
            </nav>

            <div className="sidebar-footer">
                A DIGITAL FIELD GUIDE
            </div>
        </aside>
    )
}

export default Sidebar