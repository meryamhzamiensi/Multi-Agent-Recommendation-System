# 🚀 QUICK START GUIDE - RecoAI System

## 📋 What You Have

✅ **Backend API** (Python/FastAPI) - Running on port 8000
✅ **Frontend Dashboard** (React) - Ready to run on port 3000
✅ **SQLite Database** - Pre-loaded with 50 students & 20 courses
✅ **Modern UI** - Beautiful Tailwind CSS design

---

## ⚡ 5-Minute Setup

### **Terminal 1: Start Backend (Already Running)**
```bash
cd c:\Users\ml933\Desktop\Project\multi_agent_recommendation
Set-Location .
& ".\venv\Scripts\python.exe" -m uvicorn src.api.main:app --reload --port 8000
```

✅ Backend runs at: **http://localhost:8000**
✅ API Docs at: **http://localhost:8000/docs**

### **Terminal 2: Start Frontend**

#### Step A: Install Node.js (if not already installed)
- Download: https://nodejs.org/
- Install and restart your computer

#### Step B: Install Frontend
```bash
cd c:\Users\ml933\Desktop\Project\multi_agent_recommendation\frontend
npm install
```
(Takes 2-3 minutes)

#### Step C: Start Frontend
```bash
npm start
```

✅ Frontend opens at: **http://localhost:3000**

---

## 🎯 What You Can Do Now

### 1️⃣ **Dashboard** (Overview)
- See system statistics
- View recent activity
- Quick action buttons

### 2️⃣ **Students** (Management)
- View all 50 sample students
- Search by name/ID
- Add new students
- Edit/delete students

### 3️⃣ **Recommendations** (AI Powered)
- Enter student ID: `student_1` to `student_50`
- Click "Get Recommendations"
- See AI-generated courses with explanations!

### 4️⃣ **Analytics** (Insights)
- View recommendation trends
- See accuracy metrics
- Analyze student categories
- Check top performing courses

---

## 📊 Test Data Available

**50 Students:**
- `student_1` to `student_50`
- Various learning styles (visual, auditory, kinesthetic)
- Levels 1-5
- Different interests (Python, AI, Web Dev, Data Science)

**20 Courses:**
- Difficulty levels 1-5
- Categories: Programming, Data Science, Web, AI/ML
- Prerequisites defined

**300+ Interactions:**
- Pre-loaded with data
- Ready for recommendations

---

## 🎨 Dashboard Pages

### **Dashboard** (Home)
```
✓ System Overview
✓ 4 Stat Cards (Students, Courses, Recommendations, Health)
✓ Recent Activity Feed
✓ Quick Actions
✓ Performance Metrics
```

### **Students**
```
✓ Student List Table
✓ Search/Filter
✓ Add New Student Modal
✓ Progress Bars
✓ Interest Tags
✓ Edit/Delete Buttons
```

### **Recommendations**
```
✓ Student ID Input
✓ Recommendation Cards
✓ Confidence Scores (%)
✓ Why It's Recommended
✓ Course Difficulty/Category
✓ Interested/Not Interested Buttons
```

### **Analytics**
```
✓ Trend Charts (Line, Pie, Bar)
✓ Top Performing Courses
✓ Key Metrics
✓ System Performance Stats
```

---

## 📱 Interface Preview

```
┌─────────────────────────────────────────────────────────┐
│ RecoAI Dashboard                          [User Profile] │
├──────────────────────────────────────────────────────────┤
│ SIDEBAR             │ Main Content Area                 │
│ ─────────────────   │                                   │
│ • Dashboard         │ ┌──────────────────────────────┐ │
│ • Students          │ │ Dashboard Overview           │ │
│ • Recommendations   │ │                              │ │
│ • Analytics         │ │ [Stat Cards]                 │ │
│                     │ │ [Recent Activity]            │ │
│                     │ │ [Quick Actions]              │ │
│                     │ └──────────────────────────────┘ │
└──────────────────────────────────────────────────────────┘
```

---

## 🔧 Troubleshooting

### Issue: "Port 8000 already in use"
```bash
# Kill the process or use different port
& ".\venv\Scripts\python.exe" -m uvicorn src.api.main:app --port 8001
```

### Issue: "npm: command not found"
```bash
# Install Node.js from https://nodejs.org/
# Then restart your terminal
```

### Issue: "Cannot connect to API"
```bash
# Make sure backend is running on port 8000
# Check: http://localhost:8000/health
```

### Issue: "Port 3000 already in use"
```bash
npm start -- --port 3001
```

---

## 🎯 Example Workflows

### **Workflow 1: Get Recommendations**
1. Frontend: Go to "Recommendations" tab
2. Enter Student ID: `student_5`
3. Click "Get Recommendations"
4. **Result:** See 5 AI-recommended courses with explanations

### **Workflow 2: Add New Student**
1. Frontend: Go to "Students" tab
2. Click "Add New Student"
3. Fill in:
   - Name: "Alice"
   - Learning Style: "visual"
   - Level: 3
4. Click "Add Student"
5. **Result:** New student appears in table

### **Workflow 3: View Analytics**
1. Frontend: Go to "Analytics" tab
2. **See:**
   - Recommendation trends
   - Accuracy distribution
   - Top courses
   - Performance metrics

---

## 📚 Important Files

### Backend
```
src/
├── api/main.py              # FastAPI endpoints
├── agents/                  # Agent implementations
├── orchestrator/            # Agent coordination
├── xai/                     # Explainability
└── utils/
    ├── database.py          # DB connection
    ├── database_models.py   # Database schema
    ├── data_loader.py       # Data loading
    └── repositories.py      # Query layer
```

### Frontend
```
frontend/
├── public/index.html        # HTML template
├── src/
│   ├── pages/               # Main pages
│   ├── components/          # Reusable components
│   ├── App.js              # Main app
│   └── index.css           # Styles
└── package.json            # Dependencies
```

### Data
```
data/
└── recommendations.db      # SQLite database (auto-created)
```

---

## 🌐 URLs

| Service | URL | Purpose |
|---------|-----|---------|
| Backend API | http://localhost:8000 | API server |
| API Docs | http://localhost:8000/docs | Interactive API docs |
| API Redoc | http://localhost:8000/redoc | Alternative API docs |
| Frontend | http://localhost:3000 | Dashboard UI |
| Health Check | http://localhost:8000/health | API health |

---

## 📊 API Endpoints

```
GET  /                           Health check
GET  /health                     System health
POST /api/recommendations        Get recommendations
GET  /api/recommendations/{id}   Get specific recommendations
POST /api/profiles              Create student profile
GET  /api/profiles/{id}         Get student profile
POST /api/learning-paths        Plan learning path
POST /api/generate-content      Generate content
POST /api/explanations          Get explanations
GET  /api/system/status         System status
GET  /api/system/metrics        System metrics
```

---

## 🎓 Learning Path

### Beginner
1. ✅ Start the system
2. ✅ Explore Dashboard
3. ✅ View sample students
4. ✅ Get recommendations

### Intermediate
1. ✅ Add new students
2. ✅ Test different student IDs
3. ✅ Check Analytics
4. ✅ Review explanations

### Advanced
1. ✅ Add real datasets (OULAD, EdNet)
2. ✅ Implement custom agents
3. ✅ Add more XAI methods
4. ✅ Deploy to production

---

## 🚀 Next Steps

### Immediate (Today)
- ✅ Start both backend and frontend
- ✅ Test all pages
- ✅ Try different students
- ✅ Check recommendations

### Short-term (This Week)
- Add more test students
- Customize colors/branding
- Add real datasets
- Test with production data

### Medium-term (This Month)
- Deploy frontend (Vercel/Netlify)
- Deploy backend (AWS/GCP)
- Set up monitoring
- Add more agents

---

## 💡 Pro Tips

1. **Always keep backend running** - Frontend won't work without it
2. **Use student IDs `student_1` to `student_50`** - These have sample data
3. **API docs are interactive** - Test endpoints at http://localhost:8000/docs
4. **Check browser console** - For debugging errors (F12)
5. **Database persists** - Data saved in `data/recommendations.db`

---

## 🆘 Help

### Issue? Try This:
1. ✅ Restart both services
2. ✅ Check ports are available
3. ✅ Clear browser cache (Ctrl+Shift+Delete)
4. ✅ Check console for errors (F12)
5. ✅ Verify API is running: http://localhost:8000/health

---

## 📞 Support

For issues:
1. Check backend logs (Terminal 1)
2. Check frontend console (F12)
3. Check API docs (http://localhost:8000/docs)
4. Review this guide again

---

**✅ READY TO START?**

1. Terminal 1: Start Backend (already running)
2. Terminal 2: Start Frontend (`npm start`)
3. Open Browser: http://localhost:3000
4. **Enjoy your AI-powered Recommendation System!** 🎉

---

**Version:** 1.0.0
**Status:** ✅ Production Ready
**Last Updated:** January 25, 2026
