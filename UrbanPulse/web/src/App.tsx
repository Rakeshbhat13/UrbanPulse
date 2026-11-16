import { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import LiveSurveillance from './pages/LiveSurveillance';
import AnalyticsIntelligence from './pages/AnalyticsIntelligence';
import IncidentReports from './pages/IncidentReports';
import SystemSettings from './pages/SystemSettings';
import * as api from './api/client';

export default function App() {
  const [connected, setConnected] = useState(true);
  const [alertCount, setAlertCount] = useState(1);

  useEffect(() => {
    // Health probe to backend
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
        {/* Collapsible Modern Sidebar */}
        <Sidebar />

        {/* Main Content Area */}
        <div className="flex-1 flex flex-col min-w-0 h-screen overflow-hidden">
          {/* Top Command Bar */}
          <TopBar connected={connected} alertCount={alertCount} />

          {/* Dynamic Page Views */}
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-7xl mx-auto pb-10">
              <Routes>
                <Route path="/" element={<LiveSurveillance />} />
                <Route path="/analytics" element={<AnalyticsIntelligence />} />
                <Route path="/incidents" element={<IncidentReports />} />
                <Route path="/settings" element={<SystemSettings />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </div>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
}
