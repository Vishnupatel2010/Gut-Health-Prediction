import os
import sys
import io
import json
import pandas as pd

# Ensure project root is in sys.path so backend imports work regardless of current directory
current_dir = os.path.dirname(os.path.abspath(__file__)) # .../gut-health-prediction/backend/app
backend_dir = os.path.dirname(current_dir) # .../gut-health-prediction/backend
project_root = os.path.dirname(backend_dir) # .../gut-health-prediction
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any, List

from backend.app.schemas import PredictionRequest, PredictionResponse, ModelInfoResponse
from backend.app.model_service import ModelService
from backend.app.report_extractor import MicrobiomeReportExtractor

app = FastAPI(
    title="Gut Health Intelligence API",
    description="Multimodal Hybrid CNN-Transformer Framework for Personalized Gut Health Prediction & Endoscopic Analysis",
    version="1.1.0"
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Model Service & Vision Transformer Report Extractor
model_service = ModelService()
report_extractor = MicrobiomeReportExtractor(project_root)

# Endoscopy dataset path
kvasir_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\hyper-kvasir-segmented-images\segmented-images"
bbox_file = os.path.join(kvasir_dir, "bounding-boxes.json")

kvasir_bboxes = {}
if os.path.exists(bbox_file):
    try:
        with open(bbox_file) as f:
            kvasir_bboxes = json.load(f)
    except Exception as e:
        print(f"Warning: Failed to load bounding boxes: {e}")

class SampleIndexRequest(BaseModel):
    index: int = 0

class EndoscopyAnalysisRequest(BaseModel):
    image_id: str

@app.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "Gut Health Intelligence Backend",
        "device": str(model_service.device),
        "model_loaded": True,
        "endoscopy_available": len(kvasir_bboxes) > 0
    }

@app.get("/model-info", response_model=ModelInfoResponse)
def get_model_info():
    return model_service.get_model_info()

@app.get("/sample-options")
def get_sample_options():
    return model_service.get_sample_options()

@app.post("/predict-sample", response_model=PredictionResponse)
def predict_sample(req: SampleIndexRequest):
    try:
        return model_service.predict_from_test_index(req.index)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
def predict_custom(req: PredictionRequest):
    try:
        return model_service.predict_custom(req)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/upload-microbiome-csv")
async def upload_microbiome_csv(file: UploadFile = File(...)):
    """Uploads and parses a microbiome CSV table containing genus abundance counts."""
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        schema_genera = model_service.schema['microbiome_genera']
        matched_cols = [c for c in df.columns if c in schema_genera]
        
        abundances = {}
        if len(matched_cols) > 0:
            row0 = df.iloc[0]
            for c in matched_cols:
                abundances[c] = float(row0[c])
        
        return {
            "filename": file.filename,
            "rows_detected": len(df),
            "matched_genera_count": len(matched_cols),
            "total_expected_genera": len(schema_genera),
            "coverage_pct": round((len(matched_cols) / len(schema_genera)) * 100, 2),
            "parsed_abundances_sample": abundances
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

# ==========================================
# VISION TRANSFORMER REPORT EXTRACTION
# ==========================================

@app.post("/extract-microbiome-report")
async def extract_microbiome_report(file: UploadFile = File(...)):
    """
    Extracts microbial genus abundances and alpha diversity metrics from uploaded
    laboratory reports (PDF, JPG, JPEG, PNG) using a Vision Transformer
    (LayoutLMv3 with ViT spatial cross-attention + High-Precision OCR).
    """
    try:
        contents = await file.read()
        res = report_extractor.extract_from_bytes(contents, file.filename)
        if not res.get("success", False):
            raise HTTPException(status_code=400, detail=res.get("error", "Extraction failed"))
        return res
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Report extraction failed: {str(e)}")

@app.get("/sample-microbiome-reports")
def get_sample_microbiome_reports():
    """Returns available sample clinical microbiome reports for 1-click test extraction."""
    sample_dir = os.path.join(project_root, "data", "sample_reports")
    samples = [
        {
            "id": "thorne_pdf",
            "title": "Clinical 16S rRNA Sequencing Report (PDF)",
            "filename": "sample_microbiome_report_thorne.pdf",
            "format": "PDF",
            "source": "Clinical Metagenomics Laboratory",
            "description": "Comprehensive microbiome panel with alpha diversity indices and 17 quantified bacterial genera.",
            "available": os.path.exists(os.path.join(sample_dir, "sample_microbiome_report_thorne.pdf"))
        },
        {
            "id": "daytwo_png",
            "title": "Gut Microbial Abundance Scanned Panel (PNG Image)",
            "filename": "sample_microbiome_report_daytwo.png",
            "format": "PNG",
            "source": "DayTwo Metagenomic Health Test",
            "description": "High-resolution scanned laboratory sheet demonstrating Vision Transformer OCR & spatial layout comprehension.",
            "available": os.path.exists(os.path.join(sample_dir, "sample_microbiome_report_daytwo.png"))
        }
    ]
    return samples

@app.get("/sample-microbiome-reports/{report_id}")
def load_sample_microbiome_report(report_id: str):
    """Processes one of the pre-loaded sample reports using the Vision Transformer pipeline."""
    sample_dir = os.path.join(project_root, "data", "sample_reports")
    filename_map = {
        "thorne_pdf": "sample_microbiome_report_thorne.pdf",
        "daytwo_png": "sample_microbiome_report_daytwo.png"
    }
    fname = filename_map.get(report_id)
    if not fname:
        raise HTTPException(status_code=404, detail=f"Sample report '{report_id}' not found")
    
    file_path = os.path.join(sample_dir, fname)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Sample report file not found on disk")
        
    with open(file_path, "rb") as f:
        bytes_data = f.read()
    
    res = report_extractor.extract_from_bytes(bytes_data, fname)
    if not res.get("success", False):
        raise HTTPException(status_code=400, detail=res.get("error", "Extraction failed"))
    return res

@app.get("/sample-report-file/{filename}")
def download_sample_report_file(filename: str):
    """Serves sample report file for download or in-browser preview."""
    sample_dir = os.path.join(project_root, "data", "sample_reports")
    file_path = os.path.join(sample_dir, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    media = "application/pdf" if filename.endswith(".pdf") else "image/png"
    return FileResponse(file_path, media_type=media)

# ==========================================
# ENDOSCOPIC EXTENSION MODULE (HYPERKVASIR)
# ==========================================

@app.get("/endoscopy/samples")
def get_endoscopy_samples(limit: int = 12):
    """Returns metadata for sample endoscopic frames from HyperKvasir."""
    samples = []
    keys = list(kvasir_bboxes.keys())[:limit]
    for k in keys:
        info = kvasir_bboxes[k]
        samples.append({
            "image_id": k,
            "width": info.get("width", 600),
            "height": info.get("height", 500),
            "num_lesions": len(info.get("bbox", [])),
            "lesions": info.get("bbox", [])
        })
    return {
        "total_catalog": len(kvasir_bboxes),
        "samples": samples
    }

@app.get("/endoscopy/image/{image_id}")
def get_endoscopy_image(image_id: str):
    """Serves raw endoscopic frame image."""
    img_path = os.path.join(kvasir_dir, "images", f"{image_id}.jpg")
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(img_path, media_type="image/jpeg")

@app.get("/endoscopy/mask/{image_id}")
def get_endoscopy_mask(image_id: str):
    """Serves segmentation ground truth mask image."""
    mask_path = os.path.join(kvasir_dir, "masks", f"{image_id}.jpg")
    if not os.path.exists(mask_path):
        raise HTTPException(status_code=404, detail="Mask not found")
    return FileResponse(mask_path, media_type="image/jpeg")

@app.post("/endoscopy/analyze")
def analyze_endoscopy(req: EndoscopyAnalysisRequest):
    """Performs lesion boundary evaluation and clinical recommendation."""
    if req.image_id not in kvasir_bboxes:
        raise HTTPException(status_code=404, detail="Image ID not registered in database")
    
    info = kvasir_bboxes[req.image_id]
    h, w = info.get("height", 500), info.get("width", 600)
    bboxes = info.get("bbox", [])
    
    # Calculate total bounding area percentage
    total_area = h * w
    lesion_area = 0
    for b in bboxes:
        bw = max(0, b['xmax'] - b['xmin'])
        bh = max(0, b['ymax'] - b['ymin'])
        lesion_area += bw * bh
    
    area_pct = round((lesion_area / max(total_area, 1)) * 100, 2)
    severity = "High Severity (Large / Multiple Polyps)" if area_pct > 15 or len(bboxes) > 1 else ("Moderate Severity" if area_pct > 5 else "Focal Lesion")

    return {
        "image_id": req.image_id,
        "width": w,
        "height": h,
        "detected_lesions_count": len(bboxes),
        "polyp_area_percentage": area_pct,
        "clinical_severity": severity,
        "bounding_boxes": bboxes,
        "histopathology_risk": "Requires Biopsy / Polypectomy evaluation during colonoscopy",
        "integration_note": "Complementary imaging module to validate structural mucosal alterations alongside microbiome dysbiosis."
    }

if __name__ == '__main__':
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
