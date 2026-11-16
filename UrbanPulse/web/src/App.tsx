import { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import Overview from './pages/Overview';
import LiveMonitoring from './pages/LiveMonitoring';
import CrowdAnalytics from './pages/CrowdAnalytics';
import AnomalyDetection from './pages/AnomalyDetection';
import IncidentHistory from './pages/IncidentHistory';
import Reports from './pages/Reports';
import Settings from './pages/Settings';
import * as api from './api/client';

export default function App() {
  const [connected, setConnected] = useState(true);
  const [alertCount, setAlertCount] = useState(1);

  useEffect(() => {
    // Check backend health periodically
    const check = () => {
      api.getHealth()
        .then(() => setConnected(true))
        .catch(() => setConnected(false));
    };
    check();
    const timer = setInterval(check, 10000);
    return () => clearInterval(timer);
  }, []);

  return (
    <BrowserRouter>
      <div className="flex w-screen h-screen overflow-hidden bg-bg text-txt font-sans select-none">
        {/* Modern Sidebar */}
        <Sidebar />

        {/* Main Content Area */}
        <div className="flex-1 flex flex-col min-w-0 h-screen overflow-hidden">
          {/* Top Navigation Bar */}
          <TopBar connected={connected} alertCount={alertCount} />

          {/* Dynamic Page Router */}
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-7xl mx-auto">
              <Routes>
                <Route path="/" element={<Overview />} />
                <Route path="/monitoring" element={<LiveMonitoring />} />
                <Route path="/analytics" element={<CrowdAnalytics />} />
                <Route path="/anomaly" element={<AnomalyDetection />} />
                <Route path="/incidents" element={<IncidentHistory />} />
                <Route path="/reports" element={<Reports />} />
                <Route path="/settings" element={<Settings />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </div>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
}
