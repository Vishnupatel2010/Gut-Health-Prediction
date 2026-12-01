import os
import sys

# Determine project directory
base_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.join(base_dir, "gut-health-prediction") if not base_dir.endswith("gut-health-prediction") else base_dir

os.chdir(project_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

import uvicorn

if __name__ == "__main__":
    print(f"Starting Gut Health FastAPI backend from: {project_dir}")
    print("Binding to: http://127.0.0.1:8000")
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=False)
