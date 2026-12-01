import os
import sys
import time
import subprocess
import requests
import json
import pandas as pd

def run_e2e_test():
    print("=== STARTING END-TO-END VERIFICATION ===")
    
    # 1. Start uvicorn server as subprocess
    project_root = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction"
    env = os.environ.copy()
    env["PYTHONPATH"] = project_root

    cmd = [
        sys.executable, "-m", "uvicorn", "backend.app.main:app",
        "--host", "127.0.0.1", "--port", "8000"
    ]
    print(f"Starting backend: {' '.join(cmd)}")
    server_process = subprocess.Popen(
        cmd, cwd=project_root, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )

    try:
        # Wait up to 15 seconds for server to be ready
        url = "http://127.0.0.1:8000"
        ready = False
        for attempt in range(15):
            # Check if process exited prematurely
            if server_process.poll() is not None:
                stdout, stderr = server_process.communicate()
                print("Server exited prematurely!")
                print("STDOUT:", stdout)
                print("STDERR:", stderr)
                raise RuntimeError(f"Server crashed on startup: {stderr}")
            try:
                r = requests.get(f"{url}/health", timeout=2)
                if r.status_code == 200:
                    ready = True
                    print(f"Backend is online! (Attempt {attempt+1})")
                    break
            except Exception:
                time.sleep(1)

        if not ready:
            raise RuntimeError("Backend failed to start within timeout.")

        # Test 1: GET /health
        r_health = requests.get(f"{url}/health")
        print("\n[TEST 1] GET /health:")
        print(r_health.json())
        assert r_health.status_code == 200
        assert r_health.json()['status'] == 'online'

        # Test 2: GET /model-info
        r_info = requests.get(f"{url}/model-info")
        print("\n[TEST 2] GET /model-info:")
        info_data = r_info.json()
        print(f"Architecture: {info_data['architecture']}")
        print(f"Input Microbiome Dim: {info_data['input_microbiome_dim']}, Health Dim: {info_data['input_health_dim']}")
        assert r_info.status_code == 200

        # Test 3: GET /sample-options
        r_samples = requests.get(f"{url}/sample-options")
        sample_list = r_samples.json()
        print(f"\n[TEST 3] GET /sample-options: Retreived {len(sample_list)} clinical samples")
        assert len(sample_list) > 0

        # Test 4: POST /predict-sample (Participant 0)
        r_pred_sample = requests.post(f"{url}/predict-sample", json={"index": 0})
        pred_data = r_pred_sample.json()
        print("\n[TEST 4] POST /predict-sample (Participant 0):")
        print(f"Bowel Movement: {pred_data['bowel_movement']['predicted_class']}")
        print(f"BMQ Probabilities: {pred_data['bowel_movement']['probabilities']}")
        print(f"IBS: {pred_data['ibs']['predicted_class']} (Prob: {pred_data['ibs']['probability']})")
        print(f"IBD: {pred_data['ibd']['predicted_class']} (Prob: {pred_data['ibd']['probability']})")
        print(f"Top Contributor: {pred_data['top_microbial_contributors'][0]['feature']} ({pred_data['top_microbial_contributors'][0]['attribution_score']}%)")
        assert r_pred_sample.status_code == 200

        # Test 5: POST /predict (Custom user payload)
        custom_payload = {
            "age": 29.0,
            "sex": "female",
            "bmi": 21.8,
            "cardiovascular_disease": "No",
            "diet_type": "Vegetarian",
            "total_dietary_fiber_g": 32.0,
            "exercise_frequency": "Regularly",
            "water_ml": 1500.0
        }
        r_pred_custom = requests.post(f"{url}/predict", json=custom_payload)
        pred_custom_data = r_pred_custom.json()
        print("\n[TEST 5] POST /predict (Custom Vegetarian Profile):")
        print(f"Bowel Movement: {pred_custom_data['bowel_movement']['predicted_class']}")
        print(f"IBS: {pred_custom_data['ibs']['predicted_class']}")
        print(f"Confidence: {pred_custom_data['model_confidence']}")
        assert r_pred_custom.status_code == 200

        # Test 6: POST /upload-microbiome-csv
        csv_path = os.path.join(project_root, "data", "processed", "genera_abundance.csv")
        with open(csv_path, "rb") as f_csv:
            files = {"file": ("test_genera.csv", f_csv, "text/csv")}
            r_upload = requests.post(f"{url}/upload-microbiome-csv", files=files)
        print("\n[TEST 6] POST /upload-microbiome-csv:")
        print(r_upload.json())
        assert r_upload.status_code == 200
        assert r_upload.json()['coverage_pct'] == 100.0

        print("\n=======================================================")
        print("ALL END-TO-END TESTS PASSED WITH 100% SUCCESS!")
        print("=======================================================")

    finally:
        print("Terminating test backend subprocess...")
        server_process.terminate()
        server_process.wait()
        print("Backend server stopped.")

if __name__ == '__main__':
    run_e2e_test()
