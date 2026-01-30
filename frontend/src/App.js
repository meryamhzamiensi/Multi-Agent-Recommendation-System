import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import { FiHome, FiUsers, FiBookOpen, FiBarChart2, FiSettings, FiLogOut, FiMenu } from 'react-icons/fi';
import Dashboard from './pages/Dashboard';
import Students from './pages/Students';
import Recommendations from './pages/Recommendations';
import Analytics from './pages/Analytics';
import './App.css';

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [user, setUser] = useState({ name: 'Admin', role: 'System Administrator' });

  return (
    <Router>
      <div className="flex h-screen bg-gray-100">
        {/* Sidebar */}
        <aside className={`${sidebarOpen ? 'w-64' : 'w-20'} bg-gradient-to-b from-blue-900 to-blue-800 text-white transition-all duration-300 shadow-lg`}>
          <div className="p-4 border-b border-blue-700">
            <div className="flex items-center justify-between">
              {sidebarOpen && (
                <div>
                  <h1 className="text-xl font-bold">RecoAI</h1>
                  <p className="text-xs text-blue-200">Smart Recommendations</p>
                </div>
              )}
              <button
                onClick={() => setSidebarOpen(!sidebarOpen)}
                className="p-2 hover:bg-blue-700 rounded-lg transition"
              >
                <FiMenu size={20} />
              </button>
            </div>
          </div>

          <nav className="mt-8 space-y-2 px-3">
            <NavLink to="/" icon={<FiHome size={22} />} label="Dashboard" open={sidebarOpen} />
            <NavLink to="/students" icon={<FiUsers size={22} />} label="Students" open={sidebarOpen} />
            <NavLink to="/recommendations" icon={<FiBookOpen size={22} />} label="Recommendations" open={sidebarOpen} />
            <NavLink to="/analytics" icon={<FiBarChart2 size={22} />} label="Analytics" open={sidebarOpen} />
          </nav>

          <div className="absolute bottom-0 left-0 right-0 p-4 border-t border-blue-700">
            <div className={`flex items-center ${sidebarOpen ? 'gap-3' : 'justify-center'}`}>
              <div className="w-10 h-10 bg-blue-500 rounded-full flex items-center justify-center font-bold">
                {user.name[0]}
              </div>
              {sidebarOpen && (
                <div className="flex-1">
                  <p className="text-sm font-medium">{user.name}</p>
                  <p className="text-xs text-blue-200">{user.role}</p>
                </div>
              )}
            </div>
          </div>
        </aside>

        {/* Main Content */}
        <div className="flex-1 flex flex-col overflow-hidden">
          {/* Top Bar */}
          <header className="bg-white border-b border-gray-200 shadow-sm">
            <div className="px-8 py-4 flex justify-between items-center">
              <h2 className="text-2xl font-bold text-gray-800">Multi-Agent Recommendation System</h2>
              <button className="p-2 hover:bg-gray-100 rounded-lg transition">
                <FiLogOut size={22} className="text-gray-600" />
              </button>
            </div>
          </header>

          {/* Content Area */}
          <main className="flex-1 overflow-y-auto p-8">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/students" element={<Students />} />
              <Route path="/recommendations" element={<Recommendations />} />
              <Route path="/analytics" element={<Analytics />} />
            </Routes>
          </main>
        </div>
      </div>
    </Router>
  );
}

function NavLink({ to, icon, label, open }) {
  return (
    <Link to={to} className="flex items-center gap-3 px-4 py-3 rounded-lg hover:bg-blue-700 transition group">
      {icon}
      {open && <span className="text-sm font-medium">{label}</span>}
      {!open && <span className="absolute left-20 bg-gray-900 text-white text-xs px-2 py-1 rounded opacity-0 group-hover:opacity-100 transition">{label}</span>}
    </Link>
  );
}

export default App;
