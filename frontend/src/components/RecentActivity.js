import React from 'react';

function RecentActivity() {
  const activities = [
    { type: 'recommendation', student: 'John Doe', action: 'Received recommendations for AI course', time: '2 hours ago' },
    { type: 'enrollment', student: 'Jane Smith', action: 'Enrolled in Python Basics', time: '4 hours ago' },
    { type: 'completion', student: 'Mike Johnson', action: 'Completed Web Development course', time: '6 hours ago' },
    { type: 'feedback', student: 'Sarah Williams', action: 'Provided feedback on recommendations', time: '8 hours ago' },
    { type: 'signup', student: 'Alex Brown', action: 'New student registered', time: '1 day ago' },
  ];

  const getActivityColor = (type) => {
    const colors = {
      recommendation: 'bg-blue-100 text-blue-700',
      enrollment: 'bg-green-100 text-green-700',
      completion: 'bg-purple-100 text-purple-700',
      feedback: 'bg-yellow-100 text-yellow-700',
      signup: 'bg-pink-100 text-pink-700'
    };
    return colors[type] || 'bg-gray-100 text-gray-700';
  };

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h3 className="text-lg font-bold text-gray-800 mb-4">Recent Activity</h3>
      <div className="space-y-3">
        {activities.map((activity, i) => (
          <div key={i} className="flex items-start gap-4 p-3 bg-gray-50 rounded-lg hover:bg-gray-100 transition">
            <div className={`w-10 h-10 rounded-full flex items-center justify-center flex-shrink-0 ${getActivityColor(activity.type)} text-sm font-bold`}>
              {activity.type[0].toUpperCase()}
            </div>
            <div className="flex-1">
              <p className="font-medium text-gray-800">{activity.student}</p>
              <p className="text-sm text-gray-600">{activity.action}</p>
            </div>
            <span className="text-xs text-gray-500 whitespace-nowrap">{activity.time}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default RecentActivity;
