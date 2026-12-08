import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import Optional

from backend.sample_data import generate_samples, SAMPLE_DIR
from backend.algorithms import (
    decode_image,
    discover_objects_in_image,
    run_grabcut,
    process_ecommerce_product,
    process_portrait_bokeh,
    process_medical_cells,
    process_document_scan
)

app = FastAPI(
    title="GraphVision: Real-World Graph Segmentation & Living Things Detection API",
    description="Context-adaptive vision platform detecting people, animals, birds, products & documents.",
    version="2.3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
SAMPLE_CATALOG = generate_samples()

async def get_image_array(file: Optional[UploadFile], sample_id: Optional[str]) -> np.ndarray:
    if file and file.filename:
        content = await file.read()
        return decode_image(content)
    elif sample_id and sample_id in SAMPLE_CATALOG:
        filename = f"{sample_id}.jpg" if sample_id in ["coffee", "cat", "cell", "page", "coins", "astronaut"] else f"{sample_id}.png"
        filepath = os.path.join(SAMPLE_DIR, filename)
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="Sample image not found on disk")
        with open(filepath, "rb") as f:
            return decode_image(f.read())
    else:
        filepath = os.path.join(SAMPLE_DIR, "coffee.jpg")
        with open(filepath, "rb") as f:
            return decode_image(f.read())

@app.get("/api/sample-images")
async def list_sample_images():
    return list(SAMPLE_CATALOG.values())

@app.post("/api/discover-objects")
async def api_discover_objects(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None)
):
    """
    Auto-detects living things (people, animals, birds), products, documents, or cells,
    and returns context-adaptive features for the specific image type.
    """
    img = await get_image_array(file, sample_id)
    res = discover_objects_in_image(img)
    return {
        "status": "success",
        "image_size": [img.shape[1], img.shape[0]],
        "detected_image_type": res["detected_image_type"],
        "type_title": res["type_title"],
        "active_tools": res["active_tools"],
        "total_discovered": res["total_discovered"],
        "scene_summary": res["scene_summary"],
        "annotated_preview": res["annotated_preview"],
        "discovered_objects": res["discovered_objects"],
        "execution_time_sec": res["execution_time_sec"]
    }

@app.post("/api/daily/ecommerce")
async def api_daily_ecommerce(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    bg_mode: str = Form("white"),
    custom_color: str = Form("#ffffff"),
    add_shadow: bool = Form(True),
    rect_x: int = Form(50),
    rect_y: int = Form(50),
    rect_w: int = Form(200),
    rect_h: int = Form(200),
    iterations: int = Form(4)
):
    img = await get_image_array(file, sample_id)
    h, w = img.shape[:2]
    rect = [rect_x, rect_y, rect_w, rect_h]
    if rect_w <= 0 or rect_h <= 0 or rect_x >= w or rect_y >= h:
        rect = [int(w * 0.15), int(h * 0.15), int(w * 0.7), int(h * 0.7)]
    gc_res = run_grabcut(img, rect=rect, iterations=iterations)
    studio_res = process_ecommerce_product(img, mask=gc_res["mask"], bg_mode=bg_mode, custom_color=custom_color, add_shadow=add_shadow)
    return {
        "status": "success",
        "application": "E-Commerce Product Studio",
        "image_size": [w, h],
        "execution_time_sec": studio_res["execution_time_sec"] + gc_res["execution_time_sec"],
        "previews": {
            "studio_result": studio_res["preview"],
            "mask": gc_res["mask_preview"]
        }
    }

@app.post("/api/daily/portrait")
async def api_daily_portrait(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    blur_radius: int = Form(25),
    bg_dim: float = Form(0.95),
    rect_x: int = Form(50),
    rect_y: int = Form(50),
    rect_w: int = Form(200),
    rect_h: int = Form(200),
    iterations: int = Form(4)
):
    img = await get_image_array(file, sample_id)
    h, w = img.shape[:2]
    rect = [rect_x, rect_y, rect_w, rect_h]
    if rect_w <= 0 or rect_h <= 0 or rect_x >= w or rect_y >= h:
        rect = [int(w * 0.10), int(h * 0.10), int(w * 0.8), int(h * 0.8)]
    gc_res = run_grabcut(img, rect=rect, iterations=iterations)
    bokeh_res = process_portrait_bokeh(img, mask=gc_res["mask"], blur_radius=blur_radius, bg_dim=bg_dim)
    return {
        "status": "success",
        "application": "DSLR Portrait Bokeh Mode",
        "image_size": [w, h],
        "execution_time_sec": bokeh_res["execution_time_sec"] + gc_res["execution_time_sec"],
        "previews": {
            "bokeh_result": bokeh_res["preview"],
            "mask": gc_res["mask_preview"]
        }
    }

@app.post("/api/daily/medical-cells")
async def api_daily_medical_cells(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    scale: float = Form(80.0),
    sigma: float = Form(0.7),
    min_size: int = Form(30)
):
    from skimage import segmentation
    img = await get_image_array(file, sample_id)
    labels = segmentation.felzenszwalb(img, scale=scale, sigma=sigma, min_size=min_size)
    cell_res = process_medical_cells(img, labels=labels)
    return {
        "status": "success",
        "application": "Lab & Medical Cell Counter",
        "metrics": {
            "cell_count": cell_res["cell_count"],
            "avg_diameter_px": cell_res["avg_diameter_px"],
            "coverage_density_pct": cell_res["coverage_density_pct"]
        },
        "previews": {"fluorescence": cell_res["preview"]}
    }

@app.post("/api/daily/document-scan")
async def api_daily_document_scan(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None)
):
    img = await get_image_array(file, sample_id)
    scan_res = process_document_scan(img)
    return {
        "status": "success",
        "application": "Smart Document & Receipt Scanner",
        "text_block_count": scan_res["text_block_count"],
        "previews": {
            "clean_scan": scan_res["clean_scan_preview"]
        }
    }

app.mount("/static-samples", StaticFiles(directory=SAMPLE_DIR), name="samples")

@app.get("/")
async def serve_index():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Frontend index.html ready"}

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="frontend")
