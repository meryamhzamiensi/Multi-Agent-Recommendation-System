import React from 'react';
import { BarChart, Bar, LineChart, Line, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

function Analytics() {
  const recommendationData = [
    { month: 'Jan', recommendations: 240, accepted: 200 },
    { month: 'Feb', recommendations: 350, accepted: 290 },
    { month: 'Mar', recommendations: 420, accepted: 380 },
    { month: 'Apr', recommendations: 300, accepted: 250 },
    { month: 'May', recommendations: 480, accepted: 420 },
    { month: 'Jun', recommendations: 560, accepted: 500 },
  ];

  const accuracyData = [
    { name: 'Accurate', value: 87 },
    { name: 'Inaccurate', value: 13 },
  ];

  const categoryData = [
    { category: 'Programming', students: 45 },
    { category: 'Data Science', students: 38 },
    { category: 'Web Dev', students: 32 },
    { category: 'AI/ML', students: 28 },
  ];

  const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444'];

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-bold text-gray-800">Analytics & Insights</h1>

      {/* Key Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-gradient-to-br from-blue-500 to-blue-600 text-white rounded-lg p-6">
          <p className="text-sm opacity-90">Avg Recommendation Score</p>
          <p className="text-3xl font-bold mt-2">87.4%</p>
          <p className="text-xs opacity-75 mt-2">↑ 2.3% from last month</p>
        </div>
        <div className="bg-gradient-to-br from-green-500 to-green-600 text-white rounded-lg p-6">
          <p className="text-sm opacity-90">User Satisfaction</p>
          <p className="text-3xl font-bold mt-2">92%</p>
          <p className="text-xs opacity-75 mt-2">↑ 1.5% from last month</p>
        </div>
        <div className="bg-gradient-to-br from-purple-500 to-purple-600 text-white rounded-lg p-6">
          <p className="text-sm opacity-90">Total Interactions</p>
          <p className="text-3xl font-bold mt-2">2,847</p>
          <p className="text-xs opacity-75 mt-2">↑ 12.3% from last month</p>
        </div>
        <div className="bg-gradient-to-br from-orange-500 to-orange-600 text-white rounded-lg p-6">
          <p className="text-sm opacity-90">Active Students</p>
          <p className="text-3xl font-bold mt-2">234</p>
          <p className="text-xs opacity-75 mt-2">↑ 8.1% from last month</p>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Recommendations Over Time */}
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-4">Recommendations Trend</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={recommendationData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="month" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="recommendations" stroke="#3b82f6" />
              <Line type="monotone" dataKey="accepted" stroke="#10b981" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Accuracy Distribution */}
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-4">Recommendation Accuracy</h3>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie
                data={accuracyData}
                cx="50%"
                cy="50%"
                labelLine={false}
                label={({ name, value }) => `${name}: ${value}%`}
                outerRadius={80}
                fill="#8884d8"
                dataKey="value"
              >
                {COLORS.map((color, index) => (
                  <Cell key={`cell-${index}`} fill={color} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>

        {/* Category Distribution */}
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-4">Students by Course Category</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={categoryData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="category" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="students" fill="#3b82f6" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Top Performing Courses */}
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-4">Top Performing Courses</h3>
          <div className="space-y-3">
            {[
              { name: 'Python Basics', rating: 4.8, students: 245 },
              { name: 'Web Development', rating: 4.6, students: 198 },
              { name: 'Data Science 101', rating: 4.7, students: 176 },
              { name: 'Machine Learning', rating: 4.5, students: 154 },
              { name: 'Cloud Computing', rating: 4.3, students: 121 },
            ].map((course, i) => (
              <div key={i} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                <div>
                  <p className="font-medium text-gray-800">{course.name}</p>
                  <p className="text-xs text-gray-500">{course.students} students</p>
                </div>
                <div className="flex items-center">
                  {[...Array(5)].map((_, star) => (
                    <span key={star} className={star < Math.floor(course.rating) ? 'text-yellow-400' : 'text-gray-300'}>
                      ★
                    </span>
                  ))}
                  <span className="ml-2 font-bold text-gray-700">{course.rating}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export default Analytics;
