import os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from inference_engine import predict_plant_health

# Initialize FastAPI
app = FastAPI(title="Tulsi AI Predictor API", version="1.0")

# Allow CORS so the dashboard can talk to the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API ENDPOINTS ───────────────────────────────────────────

@app.post("/api/predict")
async def predict(
    image: UploadFile = File(...),
    air_temp_c: float = Form(...),
    air_humidity_pct: float = Form(...),
    lux: float = Form(...),
    soil_moisture_pct: float = Form(...),
    soil_temp_c: float = Form(...)
):
    try:
        # Read image bytes
        image_bytes = await image.read()
        
        # Run inference engine
        result = predict_plant_health(
            image_bytes=image_bytes,
            temp=air_temp_c,
            humidity=air_humidity_pct,
            lux=lux,
            moisture=soil_moisture_pct,
            soil_temp=soil_temp_c
        )
        return result
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

# ── STATIC FILES (DASHBOARD) ────────────────────────────────
# We serve the frontend dashboard directly from FastAPI!
dashboard_dir = os.path.join(os.path.dirname(__file__), '..', 'dashboard')
app.mount("/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")

if __name__ == "__main__":
    import uvicorn
    print("\n[STARTING] FastAPI Server running at http://localhost:8000")
    print("[DASHBOARD] Open http://localhost:8000 in your browser\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
