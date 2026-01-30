import React, { useState, useEffect } from 'react';
import { FiUsers, FiBookOpen, FiTrendingUp, FiActivity } from 'react-icons/fi';
import StatCard from '../components/StatCard';
import RecentActivity from '../components/RecentActivity';

function Dashboard() {
  const [stats, setStats] = useState({
    totalStudents: 50,
    totalCourses: 20,
    recommendations: 342,
    systemHealth: '98%'
  });

  useEffect(() => {
    // Fetch stats from API
    const fetchStats = async () => {
      try {
        const response = await fetch('http://localhost:8000/api/system/metrics');
        const data = await response.json();
        setStats(data);
      } catch (error) {
        console.error('Error fetching stats:', error);
      }
    };
    
    fetchStats();
  }, []);

  return (
    <div className="space-y-8">
      {/* Welcome Section */}
      <div className="bg-gradient-to-r from-blue-600 to-blue-800 text-white rounded-lg p-8">
        <h1 className="text-3xl font-bold mb-2">Welcome to RecoAI Dashboard</h1>
        <p className="text-blue-100">AI-powered personalized learning recommendations system</p>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <StatCard
          icon={<FiUsers size={32} />}
          title="Total Students"
          value={stats.totalStudents}
          color="blue"
        />
        <StatCard
          icon={<FiBookOpen size={32} />}
          title="Total Courses"
          value={stats.totalCourses}
          color="green"
        />
        <StatCard
          icon={<FiTrendingUp size={32} />}
          title="Recommendations"
          value={stats.recommendations}
          color="purple"
        />
        <StatCard
          icon={<FiActivity size={32} />}
          title="System Health"
          value={stats.systemHealth}
          color="orange"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recent Activity */}
        <div className="lg:col-span-2">
          <RecentActivity />
        </div>

        {/* Quick Actions */}
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-4">Quick Actions</h3>
          <div className="space-y-3">
            <button className="w-full bg-blue-600 hover:bg-blue-700 text-white py-2 rounded-lg transition">
              Add New Student
            </button>
            <button className="w-full bg-green-600 hover:bg-green-700 text-white py-2 rounded-lg transition">
              Generate Recommendations
            </button>
            <button className="w-full bg-purple-600 hover:bg-purple-700 text-white py-2 rounded-lg transition">
              View Analytics
            </button>
            <button className="w-full bg-gray-600 hover:bg-gray-700 text-white py-2 rounded-lg transition">
              System Settings
            </button>
          </div>
        </div>
      </div>

      {/* Key Metrics */}
      <div className="bg-white rounded-lg shadow p-6">
        <h3 className="text-lg font-bold text-gray-800 mb-4">System Overview</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="text-center p-4 bg-blue-50 rounded-lg">
            <p className="text-2xl font-bold text-blue-600">87%</p>
            <p className="text-sm text-gray-600">Recommendation Accuracy</p>
          </div>
          <div className="text-center p-4 bg-green-50 rounded-lg">
            <p className="text-2xl font-bold text-green-600">92%</p>
            <p className="text-sm text-gray-600">User Satisfaction</p>
          </div>
          <div className="text-center p-4 bg-purple-50 rounded-lg">
            <p className="text-2xl font-bold text-purple-600">156ms</p>
            <p className="text-sm text-gray-600">Avg Response Time</p>
          </div>
          <div className="text-center p-4 bg-orange-50 rounded-lg">
            <p className="text-2xl font-bold text-orange-600">24/7</p>
            <p className="text-sm text-gray-600">System Uptime</p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default Dashboard;
