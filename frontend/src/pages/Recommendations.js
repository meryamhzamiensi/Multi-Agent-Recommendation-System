import React, { useState } from "react";
import {
  FiRefreshCw,
  FiThumbsDown,
  FiInfo,
  FiFileText
} from "react-icons/fi";

function Recommendations() {
  const [studentId, setStudentId] = useState("student_1");
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(null); // course_id being generated
  const [contents, setContents] = useState({}); // store generated content per course

  // -------- Fetch Recommendations --------
  const fetchRecommendations = async () => {
    setLoading(true);
    try {
      const res = await fetch("http://localhost:8000/api/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          student_id: studentId,
          num_recommendations: 5,
          include_explanation: true
        })
      });
      const data = await res.json();
      setRecommendations(data.recommendations || []);
    } catch (err) {
      console.error(err);
      setRecommendations([]);
    }
    setLoading(false);
  };

  // -------- Generate Content --------
  const generateContent = async (courseId) => {
    setGenerating(courseId);
    try {
      const res = await fetch("http://localhost:8000/api/content_generator", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId, course_id: courseId })
      });
      const data = await res.json();
      setContents((prev) => ({ ...prev, [courseId]: data.content }));
    } catch (err) {
      console.error(err);
      setContents((prev) => ({ ...prev, [courseId]: { intro: "Error generating content" } }));
    }
    setGenerating(null);
  };

  // -------- Mark Not Interested --------
  const markNotInterested = async (courseId) => {
    try {
      await fetch("http://localhost:8000/api/not_interested", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId, course_id: courseId })
      });
      setRecommendations((prev) => prev.filter((c) => c.content_id !== courseId));
      setContents((prev) => {
        const copy = { ...prev };
        delete copy[courseId];
        return copy;
      });
    } catch (err) {
      console.error(err);
    }
  };

  const getScoreColor = (score) => {
    if (score >= 0.85) return "bg-green-100 text-green-700";
    if (score >= 0.7) return "bg-yellow-100 text-yellow-700";
    return "bg-red-100 text-red-700";
  };

  return (
    <div className="space-y-6 p-6">
      <h1 className="text-3xl font-bold text-gray-800">Course Recommendations</h1>

      <div className="bg-white rounded-lg shadow p-6">
        <div className="flex gap-4 items-end">
          <div className="flex-1">
            <label className="block text-sm font-medium text-gray-700 mb-2">Student ID</label>
            <input
              type="text"
              value={studentId}
              onChange={(e) => setStudentId(e.target.value)}
              placeholder="Enter student ID"
              className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
          <button
            onClick={fetchRecommendations}
            disabled={loading}
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-6 py-2 rounded-lg transition disabled:opacity-50"
          >
            <FiRefreshCw size={20} /> {loading ? "Loading..." : "Get Recommendations"}
          </button>
        </div>
      </div>

      <div className="space-y-4">
        {recommendations.length === 0 ? (
          <div className="text-center py-12 bg-white rounded-lg shadow">
            <p className="text-gray-500">Click "Get Recommendations" to see personalized courses</p>
          </div>
        ) : (
          recommendations.map((rec) => (
            <div key={rec.content_id} className="bg-white rounded-lg shadow hover:shadow-lg transition overflow-hidden">
              <div className="p-6">
                <div className="flex items-start justify-between mb-4">
                  <div className="flex-1">
                    <div className="flex items-center gap-3 mb-2">
                      <h3 className="text-xl font-bold text-gray-800">{rec.title}</h3>
                      <span className={`px-3 py-1 text-sm font-bold rounded-full ${getScoreColor(rec.score)}`}>
                        {(rec.score * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="text-sm text-gray-500">{rec.content_id}</p>
                  </div>
                </div>

                {rec.explanation && (
                  <div className="bg-blue-50 border-l-4 border-blue-500 p-4 rounded mb-4">
                    <div className="flex items-start gap-3">
                      <FiInfo size={20} className="text-blue-600 mt-1 flex-shrink-0" />
                      <div>
                        <p className="text-sm font-medium text-blue-900">Why this recommendation?</p>
                        <p className="text-sm text-blue-700 mt-1">{rec.explanation.reasoning}</p>
                        <p className="text-xs text-blue-600 mt-1">
                          Confidence: {(rec.explanation.confidence * 100).toFixed(0)}%
                        </p>
                      </div>
                    </div>
                  </div>
                )}

                {contents[rec.content_id] && (
                  <div className="bg-gray-50 p-4 rounded mb-4">
                    <p className="font-bold">Intro:</p>
                    <p>{contents[rec.content_id].intro}</p>

                    <p className="font-bold mt-2">Lessons:</p>
                    <ul className="list-disc pl-5">
                      {contents[rec.content_id].lessons.map((lesson, idx) => (
                        <li key={idx}>
                          <strong>{lesson.title}:</strong> {lesson.content}
                        </li>
                      ))}
                    </ul>

                    <p className="font-bold mt-2">Quiz:</p>
                    <ul className="list-decimal pl-5">
                      {contents[rec.content_id].quiz.map((q, idx) => (
                        <li key={idx}>
                          {q.q} - Choices: {q.choices.join(", ")} - Answer: {q.answer}
                        </li>
                      ))}
                    </ul>

                    <p className="font-bold mt-2">Score:</p>
                    <p>{(contents[rec.content_id].score * 100).toFixed(0)}%</p>

                    <p className="font-bold mt-2">XAI:</p>
                    <p>
                      {contents[rec.content_id].xai.reasoning} (Confidence: {(contents[rec.content_id].xai.confidence*100).toFixed(0)}%)
                    </p>
                  </div>
                )}

                <div className="flex gap-3">
                  <button
                    onClick={() => generateContent(rec.content_id)}
                    disabled={generating === rec.content_id}
                    className="flex-1 flex items-center justify-center gap-2 px-4 py-2 bg-indigo-100 text-indigo-700 hover:bg-indigo-200 rounded-lg transition font-medium"
                  >
                    <FiFileText size={18} /> {generating === rec.content_id ? "Generating..." : "Generate Content"}
                  </button>
                  <button
                    onClick={() => markNotInterested(rec.content_id)}
                    className="flex-1 flex items-center justify-center gap-2 px-4 py-2 bg-gray-100 text-gray-700 hover:bg-gray-200 rounded-lg transition font-medium"
                  >
                    <FiThumbsDown size={18} /> Not Interested
                  </button>
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default Recommendations;
