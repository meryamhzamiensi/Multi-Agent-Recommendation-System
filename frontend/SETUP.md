# Frontend Setup Guide - RecoAI Dashboard

## Overview

The frontend is a modern React dashboard with Tailwind CSS styling. It provides:

- ✅ **Dashboard** - System overview and quick actions
- ✅ **Student Management** - Add, view, and manage students
- ✅ **Recommendations** - View and manage course recommendations
- ✅ **Analytics** - Visualizations and system insights

## Installation

### Step 1: Install Node.js

Download and install from: https://nodejs.org/

Verify installation:
```bash
node --version
npm --version
```

### Step 2: Install Dependencies

```bash
cd frontend
npm install
```

This installs all required packages:
- React 18
- React Router
- Tailwind CSS
- Recharts (for charts)
- React Icons
- Axios (for API calls)

### Step 3: Start the Development Server

```bash
npm start
```

The app will open at: **http://localhost:3000**

## Project Structure

```
frontend/
├── public/
│   └── index.html          # Main HTML file
├── src/
│   ├── components/
│   │   ├── StatCard.js     # Statistics card component
│   │   └── RecentActivity.js  # Activity feed component
│   ├── pages/
│   │   ├── Dashboard.js    # Main dashboard
│   │   ├── Students.js     # Student management
│   │   ├── Recommendations.js  # Recommendations view
│   │   └── Analytics.js    # Analytics and charts
│   ├── App.js              # Main app component
│   ├── App.css             # App styles
│   ├── index.js            # Entry point
│   └── index.css           # Global styles
├── package.json
├── tailwind.config.js      # Tailwind configuration
└── .env                    # Environment variables
```

## Features

### 🏠 Dashboard
- System overview
- Key metrics cards
- Recent activity feed
- Quick action buttons
- System statistics

### 👥 Student Management
- View all students
- Search and filter students
- Add new students
- Student profiles with:
  - Learning style
  - Current level (with progress bar)
  - Interests/tags
  - Action buttons (view, edit, delete)

### 📚 Recommendations
- Get recommendations for any student
- Display recommendation cards with:
  - Course name and ID
  - Confidence score (visual progress circle)
  - Why it was recommended (explanation)
  - Course difficulty and category
  - Interested/Not Interested buttons

### 📊 Analytics
- Recommendation trends (line chart)
- Accuracy distribution (pie chart)
- Students by category (bar chart)
- Top performing courses
- Key metrics:
  - Average recommendation score
  - User satisfaction
  - Total interactions
  - Active students

## API Integration

The frontend connects to the backend API at: `http://localhost:8000`

### Available Endpoints Used:

```
GET  /api/system/metrics          - System metrics
GET  /api/profiles/{student_id}   - Get student profile
POST /api/profiles                - Create student
POST /api/recommendations         - Get recommendations
```

### Example API Call:

```javascript
// Get recommendations
const response = await fetch('http://localhost:8000/api/recommendations', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    student_id: 'student_1',
    num_recommendations: 5,
    include_explanation: true
  })
});
const data = await response.json();
```

## Styling with Tailwind CSS

The project uses Tailwind CSS for styling:

### Key Classes:
```html
<!-- Colors -->
<div class="bg-blue-600">Primary</div>
<div class="bg-green-600">Secondary</div>

<!-- Spacing -->
<div class="p-6">Padding</div>
<div class="gap-4">Gap between children</div>

<!-- Responsive -->
<div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4">
  Responsive grid
</div>

<!-- Hover effects -->
<button class="hover:bg-blue-700 transition">Hover effect</button>
```

## Build for Production

```bash
npm run build
```

Creates optimized build in `build/` folder.

## Environment Variables

Create a `.env` file:

```
REACT_APP_API_URL=http://localhost:8000
REACT_APP_API_TIMEOUT=30000
```

## Troubleshooting

### Issue: "npm: command not found"
**Solution:** Reinstall Node.js from https://nodejs.org/

### Issue: Port 3000 already in use
**Solution:** Kill the process or use different port:
```bash
npm start -- --port 3001
```

### Issue: API not connecting
**Solution:** Ensure backend is running on port 8000:
```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

### Issue: Tailwind CSS not loading
**Solution:** Run build command:
```bash
npm run build
```

## Customization

### Change Colors

Edit `tailwind.config.js`:
```javascript
theme: {
  colors: {
    primary: '#your-color',
  },
}
```

### Add New Pages

1. Create new file in `src/pages/NewPage.js`
2. Add route in `src/App.js`:
```javascript
<Route path="/newpage" element={<NewPage />} />
```
3. Add nav link in sidebar

### Change Logo/Title

Edit `src/App.js`:
```javascript
<h1 className="text-xl font-bold">Your Title</h1>
```

## Next Steps

1. ✅ Start backend: `python -m uvicorn src.api.main:app --reload`
2. ✅ Start frontend: `npm start`
3. ✅ Open http://localhost:3000
4. ✅ Test features in dashboard

## Technologies Used

- **React 18** - UI library
- **React Router** - Navigation
- **Tailwind CSS** - Styling
- **Recharts** - Charts and visualizations
- **React Icons** - Icon library
- **Axios** - HTTP requests

---

**Status:** ✅ **Frontend is ready to use!**
