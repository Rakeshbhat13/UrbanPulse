"""UrbanPulse — Commercial AI Crowd Safety Dashboard Launcher.

Starts the FastAPI neural backend and serves the compiled React dashboard at http://127.0.0.1:8000.
"""

import os
import sys
import webbrowser

if __name__ == "__main__":
    # Ensure working directory is project root
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    sys.path.insert(0, project_dir)
    os.environ.setdefault("KERAS_HOME", os.path.join(project_dir, ".keras"))
    os.makedirs(os.path.join(project_dir, ".keras"), exist_ok=True)

    import uvicorn

    print("=" * 65)
    print("🚨 URBANPULSE — AI CROWD MONITORING & SAFETY COMMAND CENTRE")
    print("=" * 65)
    print("• Theme: Dark AI Command Centre (#0B0F14 / #151C24 / #35D6C0)")
    print("• Engine: YOLO11n · ByteTrack · 10-D Kinematics · LSTM Sequence Classifier")
    print("• Frontend: React 18 · TypeScript · Tailwind CSS · Recharts · Lucide")
    print("• Backend: FastAPI · Uvicorn")
    print("=" * 65)
    print("▶ Access Dashboard: http://127.0.0.1:8000")
    print("▶ OpenAPI Docs:     http://127.0.0.1:8000/docs")
    print("=" * 65)

    try:
        webbrowser.open("http://127.0.0.1:8000")
    except Exception:
        pass

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
