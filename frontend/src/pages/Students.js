import React, { useState, useEffect } from 'react';
import { FiSearch, FiPlus, FiEdit2, FiTrash2, FiEye, FiX } from 'react-icons/fi';

function Students() {
  const [students, setStudents] = useState([]);
  const [search, setSearch] = useState('');
  const [selectedStudent, setSelectedStudent] = useState(null);
  const [showModal, setShowModal] = useState(false);
  const [showViewModal, setShowViewModal] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [formData, setFormData] = useState({
    name: '',
    learningStyle: 'visual',
    currentLevel: 1,
    interests: [],
    previousCourses: []
  });

  useEffect(() => {
    fetchStudents();
  }, []);

  const fetchStudents = async () => {
    try {
      const response = await fetch('http://localhost:8000/api/profiles');
      const data = await response.json();
      
      if (response.ok && data.students) {
        setStudents(data.students);
      } else {
        // Fallback mock data
        const mockStudents = [
          { student_id: 'student_1', name: 'John Doe', learning_style: 'visual', current_level: 2, interests: ['Python', 'AI'], previous_courses: ['Intro to Python'] },
          { student_id: 'student_2', name: 'Jane Smith', learning_style: 'auditory', current_level: 3, interests: ['Web Dev'], previous_courses: ['HTML Basics', 'CSS Fundamentals'] },
          { student_id: 'student_3', name: 'Mike Johnson', learning_style: 'kinesthetic', current_level: 1, interests: ['Data Science'], previous_courses: [] },
        ];
        setStudents(mockStudents);
      }
    } catch (error) {
      console.error('Error fetching students:', error);
      const mockStudents = [
        { student_id: 'student_1', name: 'John Doe', learning_style: 'visual', current_level: 2, interests: ['Python', 'AI'], previous_courses: ['Intro to Python'] },
        { student_id: 'student_2', name: 'Jane Smith', learning_style: 'auditory', current_level: 3, interests: ['Web Dev'], previous_courses: ['HTML Basics'] },
        { student_id: 'student_3', name: 'Mike Johnson', learning_style: 'kinesthetic', current_level: 1, interests: ['Data Science'], previous_courses: [] },
      ];
      setStudents(mockStudents);
    }
  };

  const filteredStudents = students.filter(s =>
    s.name.toLowerCase().includes(search.toLowerCase()) ||
    s.student_id.toLowerCase().includes(search.toLowerCase())
  );

  const handleAddStudent = async () => {
    if (!formData.name) {
      alert('Please enter a student name');
      return;
    }
    try {
      const payload = {
        student_id: isEditing ? selectedStudent.student_id : `student_${Date.now()}`,
        name: formData.name,
        learning_style: formData.learningStyle,
        current_level: formData.currentLevel,
        interests: formData.interests.length > 0 ? formData.interests : ['General'],
        previous_courses: formData.previousCourses.length > 0 ? formData.previousCourses : []
      };

      const url = isEditing 
        ? `http://localhost:8000/api/profiles/${selectedStudent.student_id}`
        : 'http://localhost:8000/api/profiles';
      
      const method = isEditing ? 'PUT' : 'POST';

      const response = await fetch(url, {
        method: method,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      const data = await response.json();
      
      if (response.ok) {
        alert(isEditing ? 'Student updated successfully!' : 'Student added successfully!');
        setShowModal(false);
        setIsEditing(false);
        setSelectedStudent(null);
        setFormData({ name: '', learningStyle: 'visual', currentLevel: 1, interests: [], previousCourses: [] });
        fetchStudents();
      } else {
        alert('Error: ' + (data.detail || 'Failed to save student'));
      }
    } catch (error) {
      console.error('Error saving student:', error);
      alert('Connection error - Make sure backend is running on port 8000');
    }
  };

  const handleEditStudent = (student) => {
    setSelectedStudent(student);
    setFormData({
      name: student.name,
      learningStyle: student.learning_style,
      currentLevel: student.current_level,
      interests: student.interests || [],
      previousCourses: student.previous_courses || []
    });
    setIsEditing(true);
    setShowModal(true);
  };

  const handleDeleteStudent = async (studentId) => {
    if (!window.confirm('Are you sure you want to delete this student?')) {
      return;
    }
    
    try {
      const response = await fetch(`http://localhost:8000/api/profiles/${studentId}`, {
        method: 'DELETE'
      });
      
      if (response.ok) {
        alert('Student deleted successfully!');
        fetchStudents();
      } else {
        const data = await response.json();
        alert('Error: ' + (data.detail || 'Failed to delete student'));
      }
    } catch (error) {
      console.error('Error deleting student:', error);
      alert('Connection error - Make sure backend is running on port 8000');
    }
  };

  const handleViewStudent = async (student) => {
    try {
      const response = await fetch(`http://localhost:8000/api/profiles/${student.student_id}`);
      const data = await response.json();
      
      if (response.ok) {
        setSelectedStudent(data);
        setShowViewModal(true);
      } else {
        setSelectedStudent(student);
        setShowViewModal(true);
      }
    } catch (error) {
      console.error('Error fetching student details:', error);
      setSelectedStudent(student);
      setShowViewModal(true);
    }
  };

  const closeModal = () => {
    setShowModal(false);
    setIsEditing(false);
    setSelectedStudent(null);
    setFormData({ name: '', learningStyle: 'visual', currentLevel: 1, interests: [], previousCourses: [] });
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold text-gray-800">Students Management</h1>
        <button
          onClick={() => setShowModal(true)}
          className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-lg transition"
        >
          <FiPlus size={20} /> Add New Student
        </button>
      </div>

      {/* Search Bar */}
      <div className="relative">
        <FiSearch className="absolute left-4 top-3 text-gray-400" size={20} />
        <input
          type="text"
          placeholder="Search by name or ID..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="w-full pl-12 pr-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
      </div>

      {/* Students Table */}
      <div className="bg-white rounded-lg shadow overflow-hidden">
        <table className="w-full">
          <thead className="bg-gray-50 border-b">
            <tr>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Name</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Student ID</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Learning Style</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Level</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Interests</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Previous Courses</th>
              <th className="px-6 py-3 text-left text-sm font-semibold text-gray-700">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {filteredStudents.map((student) => (
              <tr key={student.student_id} className="hover:bg-gray-50 transition">
                <td className="px-6 py-4 font-medium text-gray-800">{student.name}</td>
                <td className="px-6 py-4 text-sm text-gray-600">{student.student_id}</td>
                <td className="px-6 py-4">
                  <span className="px-3 py-1 bg-blue-100 text-blue-700 text-sm rounded-full">
                    {student.learning_style}
                  </span>
                </td>
                <td className="px-6 py-4">
                  <div className="flex items-center">
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div
                        className="bg-blue-600 h-2 rounded-full"
                        style={{ width: `${student.current_level * 20}%` }}
                      ></div>
                    </div>
                    <span className="ml-2 text-sm font-medium">{student.current_level}/5</span>
                  </div>
                </td>
                <td className="px-6 py-4">
                  <div className="flex flex-wrap gap-1">
                    {student.interests && student.interests.length > 0 ? (
                      student.interests.map((interest, i) => (
                        <span key={i} className="px-2 py-1 bg-green-100 text-green-700 text-xs rounded">
                          {interest}
                        </span>
                      ))
                    ) : (
                      <span className="text-gray-400 text-xs">None</span>
                    )}
                  </div>
                </td>
                <td className="px-6 py-4">
                  <div className="flex flex-wrap gap-1">
                    {student.previous_courses && student.previous_courses.length > 0 ? (
                      student.previous_courses.map((course, i) => (
                        <span key={i} className="px-2 py-1 bg-purple-100 text-purple-700 text-xs rounded">
                          {course}
                        </span>
                      ))
                    ) : (
                      <span className="text-gray-400 text-xs">None</span>
                    )}
                  </div>
                </td>
                <td className="px-6 py-4 flex gap-2">
                  <button 
                    onClick={() => handleViewStudent(student)}
                    className="p-2 hover:bg-blue-100 text-blue-600 rounded transition"
                    title="View Details"
                  >
                    <FiEye size={18} />
                  </button>
                  <button 
                    onClick={() => handleEditStudent(student)}
                    className="p-2 hover:bg-yellow-100 text-yellow-600 rounded transition"
                    title="Edit Student"
                  >
                    <FiEdit2 size={18} />
                  </button>
                  <button 
                    onClick={() => handleDeleteStudent(student.student_id)}
                    className="p-2 hover:bg-red-100 text-red-600 rounded transition"
                    title="Delete Student"
                  >
                    <FiTrash2 size={18} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Add/Edit Student Modal */}
      {showModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg p-8 max-w-md w-full">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-2xl font-bold text-gray-800">
                {isEditing ? 'Edit Student' : 'Add New Student'}
              </h2>
              <button onClick={closeModal} className="text-gray-500 hover:text-gray-700">
                <FiX size={24} />
              </button>
            </div>
            
            <div className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Full Name</label>
                <input
                  type="text"
                  value={formData.name}
                  onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                  placeholder="Enter student name"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Learning Style</label>
                <select
                  value={formData.learningStyle}
                  onChange={(e) => setFormData({ ...formData, learningStyle: e.target.value })}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="visual">Visual</option>
                  <option value="auditory">Auditory</option>
                  <option value="kinesthetic">Kinesthetic</option>
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Current Level (1-5)</label>
                <input
                  type="number"
                  min="1"
                  max="5"
                  value={formData.currentLevel}
                  onChange={(e) => setFormData({ ...formData, currentLevel: parseInt(e.target.value) })}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Interests (comma separated)</label>
                <input
                  type="text"
                  value={formData.interests.join(', ')}
                  onChange={(e) => setFormData({ ...formData, interests: e.target.value.split(',').map(i => i.trim()).filter(i => i) })}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                  placeholder="Python, AI, Web Dev"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Previous Courses (comma separated)</label>
                <input
                  type="text"
                  value={formData.previousCourses.join(', ')}
                  onChange={(e) => setFormData({ ...formData, previousCourses: e.target.value.split(',').map(i => i.trim()).filter(i => i) })}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                  placeholder="Intro to Python, Web Basics"
                />
              </div>

              <div className="flex gap-3">
                <button
                  onClick={closeModal}
                  className="flex-1 px-4 py-2 border border-gray-300 text-gray-700 rounded-lg hover:bg-gray-50 transition"
                >
                  Cancel
                </button>
                <button
                  onClick={handleAddStudent}
                  className="flex-1 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition"
                >
                  {isEditing ? 'Update Student' : 'Add Student'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* View Student Modal */}
      {showViewModal && selectedStudent && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg p-8 max-w-2xl w-full max-h-[90vh] overflow-y-auto">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-2xl font-bold text-gray-800">Student Details</h2>
              <button onClick={() => setShowViewModal(false)} className="text-gray-500 hover:text-gray-700">
                <FiX size={24} />
              </button>
            </div>
            
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-500">Name</label>
                  <p className="text-lg font-semibold text-gray-800">{selectedStudent.name}</p>
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-500">Student ID</label>
                  <p className="text-lg font-semibold text-gray-800">{selectedStudent.student_id}</p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-500">Learning Style</label>
                  <span className="inline-block mt-1 px-3 py-1 bg-blue-100 text-blue-700 rounded-full">
                    {selectedStudent.learning_style}
                  </span>
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-500">Current Level</label>
                  <p className="text-lg font-semibold text-gray-800">{selectedStudent.current_level}/5</p>
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-500 mb-2">Interests</label>
                <div className="flex flex-wrap gap-2">
                  {selectedStudent.interests && selectedStudent.interests.length > 0 ? (
                    selectedStudent.interests.map((interest, i) => (
                      <span key={i} className="px-3 py-1 bg-green-100 text-green-700 rounded-full">
                        {interest}
                      </span>
                    ))
                  ) : (
                    <span className="text-gray-400">No interests listed</span>
                  )}
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-500 mb-2">Previous Courses</label>
                <div className="flex flex-wrap gap-2">
                  {selectedStudent.previous_courses && selectedStudent.previous_courses.length > 0 ? (
                    selectedStudent.previous_courses.map((course, i) => (
                      <span key={i} className="px-3 py-1 bg-purple-100 text-purple-700 rounded-full">
                        {course}
                      </span>
                    ))
                  ) : (
                    <span className="text-gray-400">No previous courses</span>
                  )}
                </div>
              </div>

              {selectedStudent.interactions !== undefined && (
                <div className="grid grid-cols-2 gap-4 pt-4 border-t">
                  <div>
                    <label className="block text-sm font-medium text-gray-500">Total Interactions</label>
                    <p className="text-lg font-semibold text-gray-800">{selectedStudent.interactions}</p>
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-500">Courses Taken</label>
                    <p className="text-lg font-semibold text-gray-800">{selectedStudent.courses_taken}</p>
                  </div>
                </div>
              )}

              <button
                onClick={() => setShowViewModal(false)}
                className="w-full mt-4 px-4 py-2 bg-gray-600 text-white rounded-lg hover:bg-gray-700 transition"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default Students;