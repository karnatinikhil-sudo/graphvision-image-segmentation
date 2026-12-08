import base64
import io
import os
import time
import cv2
import numpy as np
from PIL import Image
from skimage import color, graph, measure, segmentation

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "yolox_nano.onnx"))
_yolox_net = None

def get_yolox_net():
    global _yolox_net
    if _yolox_net is None and os.path.exists(MODEL_PATH):
        try:
            _yolox_net = cv2.dnn.readNetFromONNX(MODEL_PATH)
        except Exception as e:
            print(f"Notice: Failed to load YOLOX ONNX: {e}")
            _yolox_net = None
    return _yolox_net

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

LIVING_CLASSES = {
    "person": ("Person / Human", "Living Person", "user", "living_subject"),
    "cat": ("Cat / Feline", "Living Animal (Pet)", "paw-print", "living_subject"),
    "dog": ("Dog / Canine", "Living Animal (Pet)", "paw-print", "living_subject"),
    "bird": ("Bird / Avian", "Living Bird (Wildlife)", "feather", "living_subject"),
    "horse": ("Horse / Equine", "Living Animal", "paw-print", "living_subject"),
    "sheep": ("Sheep / Livestock", "Living Animal", "paw-print", "living_subject"),
    "cow": ("Cow / Cattle", "Living Animal", "paw-print", "living_subject"),
    "elephant": ("Elephant", "Wildlife Animal", "paw-print", "living_subject"),
    "bear": ("Bear", "Wildlife Animal", "paw-print", "living_subject"),
    "zebra": ("Zebra", "Wildlife Animal", "paw-print", "living_subject"),
    "giraffe": ("Giraffe", "Wildlife Animal", "paw-print", "living_subject"),
}

PRODUCT_CLASSES = {
    "cup": ("Ceramic Cup / Mug", "Tableware", "coffee", "product"),
    "bottle": ("Bottle / Drinkware", "Container", "glass-water", "product"),
    "wine glass": ("Wine Glass", "Tableware", "wine", "product"),
    "bowl": ("Bowl / Dishware", "Tableware", "utensils", "product"),
    "fork": ("Fork / Flatware", "Tableware", "utensils", "product"),
    "knife": ("Knife / Cutlery", "Tableware", "utensils", "product"),
    "spoon": ("Spoon / Flatware", "Tableware", "utensils", "product"),
    "chair": ("Chair / Furniture", "Home & Furniture", "armchair", "product"),
    "couch": ("Couch / Sofa", "Home & Furniture", "sofa", "product"),
    "potted plant": ("Potted Houseplant", "Botanical & Decor", "flower2", "product"),
    "cell phone": ("Smartphone / Device", "Electronics", "smartphone", "product"),
    "laptop": ("Laptop Computer", "Electronics", "laptop", "product"),
    "tv": ("Television / Monitor", "Electronics", "tv", "product"),
    "backpack": ("Backpack / Bag", "Apparel & Accessories", "backpack", "product"),
    "handbag": ("Handbag / Purse", "Apparel & Accessories", "briefcase", "product"),
    "book": ("Book / Publication", "Stationery", "book", "document"),
    "clock": ("Clock / Timepiece", "Home Decor", "clock", "product"),
    "vase": ("Decorative Vase", "Home Decor", "flower", "product"),
    "teddy bear": ("Teddy Bear / Toy", "Toys & Gifts", "gift", "product"),
    "car": ("Automobile / Car", "Vehicles & Transit", "car", "general"),
    "bicycle": ("Bicycle", "Vehicles & Transit", "bike", "general"),
    "motorcycle": ("Motorcycle", "Vehicles & Transit", "bike", "general"),
}

def decode_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)
    max_dim = 800
    h, w = arr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return arr

def encode_image_base64(arr: np.ndarray, format="PNG") -> str:
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/png" if format.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"

def get_color_info(rgb_mean):
    r, g, b = int(rgb_mean[0]), int(rgb_mean[1]), int(rgb_mean[2])
    hex_code = f"#{r:02x}{g:02x}{b:02x}"
    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    
    if v < 40: name = "Charcoal Black"
    elif s < 25 and v > 200: name = "Pure White"
    elif s < 30: name = "Silver / Neutral Gray"
    elif h < 10 or h >= 170: name = "Crimson / Coral Red"
    elif 10 <= h < 25: name = "Amber / Terracotta"
    elif 25 <= h < 38: name = "Warm Mocha / Brown"
    elif 38 <= h < 75: name = "Golden Yellow"
    elif 75 <= h < 135: name = "Emerald Green"
    elif 135 <= h < 165: name = "Cyan / Ice Blue"
    else: name = "Cobalt / Deep Blue"
    return name, hex_code

def run_grabcut(img: np.ndarray, rect: list, iterations: int = 4):
    t0 = time.time()
    h, w = img.shape[:2]
    num_pixels = h * w
    num_vertices = num_pixels + 2
    num_edges = (4 * num_pixels) + (2 * num_pixels)
    
    x, y, rw, rh = rect
    x = max(0, min(int(x), w - 2))
    y = max(0, min(int(y), h - 2))
    rw = max(1, min(int(rw), w - x - 1))
    rh = max(1, min(int(rh), h - y - 1))
    
    cv_rect = (x, y, rw, rh)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    cv2.grabCut(img_bgr, mask, cv_rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    elapsed = time.time() - t0
    
    binary_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    rgba = np.dstack([img, binary_mask])
    segmented_preview = cv2.bitwise_and(img, img, mask=binary_mask)
    
    bbox_img = img.copy()
    cv2.rectangle(bbox_img, (x, y), (x + rw, y + rh), (0, 255, 128), 2)
    cv2.putText(bbox_img, "GrabCut ROI", (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2)
    
    complexity = {
        "time": "O(k · N)",
        "space": "O(N)",
        "vertices_v": num_vertices,
        "edges_e": num_edges
    }
    
    return {
        "mask": binary_mask,
        "foreground_pixels": int(np.sum(binary_mask > 0)),
        "execution_time_sec": round(elapsed, 4),
        "cutout_rgba": encode_image_base64(rgba),
        "segmented_preview": encode_image_base64(segmented_preview),
        "mask_preview": encode_image_base64(binary_mask),
        "bbox_preview": encode_image_base64(bbox_img),
        "rect_used": [x, y, rw, rh],
        "complexity": complexity
    }

def detect_with_yolox(img: np.ndarray, conf_thresh: float = 0.28):
    """Detect people, animals, birds, and real-world objects using YOLOX ONNX."""
    net = get_yolox_net()
    if net is None:
        return []
        
    h, w = img.shape[:2]
    r = min(416.0 / h, 416.0 / w)
    rw, rh = int(w * r), int(h * r)
    resized = cv2.resize(img, (rw, rh))
    padded = np.ones((416, 416, 3), dtype=np.uint8) * 114
    padded[:rh, :rw] = resized
    
    blob = cv2.dnn.blobFromImage(padded, 1.0, (416, 416), (0, 0, 0), swapRB=False)
    net.setInput(blob)
    raw_out = net.forward()
    
    grids = []
    strides = [8, 16, 32]
    for s in strides:
        gh, gw = 416 // s, 416 // s
        yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing='ij')
        grid = np.stack((xv, yv), 2).reshape((-1, 2))
        grids.append((grid, s))
        
    candidates = []
    idx = 0
    for grid, s in grids:
        l = len(grid)
        out = raw_out[0, idx:idx+l]
        reg = out[:, :4]
        cx = (reg[:, 0] + grid[:, 0]) * s
        cy = (reg[:, 1] + grid[:, 1]) * s
        bw = np.exp(reg[:, 2]) * s
        bh = np.exp(reg[:, 3]) * s
        
        scores = out[:, 4:5] * out[:, 5:]
        for i in range(l):
            cid = np.argmax(scores[i])
            sc = float(scores[i, cid])
            if sc > conf_thresh:
                bx = max(0, int((cx[i] - bw[i]/2.0) / r))
                by = max(0, int((cy[i] - bh[i]/2.0) / r))
                bbox_w = min(w - bx, int(bw[i] / r))
                bbox_h = min(h - by, int(bh[i] / r))
                if bbox_w > 15 and bbox_h > 15:
                    candidates.append((cid, sc, [bx, by, bbox_w, bbox_h]))
        idx += l
        
    if not candidates:
        return []
        
    boxes = [c[2] for c in candidates]
    scores = [c[1] for c in candidates]
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, 0.45)
    
    results = []
    for i in indices:
        cid, sc, box = candidates[i]
        cname = COCO_CLASSES[cid]
        results.append({
            "class_name": cname,
            "score": round(sc * 100, 1),
            "bbox": box
        })
    return results

# ============================================================================
# COMPREHENSIVE CONTEXT-AWARE OBJECT DISCOVERY ENGINE
# ============================================================================

def discover_objects_in_image(img: np.ndarray, top_k: int = 12):
    """
    Intelligent Object Discovery & Scene Categorization:
    - Automatically detects people, animals, birds, and living things.
    - Accurately detects products, documents, cells, or scene elements.
    - Determines the overall image category:
      'living_subject', 'product', 'medical_cells', 'document', or 'general'.
    - Returns tailored features so the website adapts specifically to the image!
    """
    t0 = time.time()
    h, w = img.shape[:2]
    total_px = h * w
    
    # 1. First run Neural Detector (YOLOX) for living things and everyday objects
    yolo_dets = detect_with_yolox(img, conf_thresh=0.28)
    
    discovered_objects = []
    scene_categories = []
    
    # Check if neural model found people, animals, birds or products
    for idx, d in enumerate(yolo_dets, 1):
        cname = d["class_name"]
        bx, by, bw, bh = d["bbox"]
        crop = img[by:by+bh, bx:bx+bw]
        if crop.size == 0:
            continue
            
        mean_rgb = np.mean(crop, axis=(0, 1)).astype(int).tolist()
        cname_color, hex_color = get_color_info(mean_rgb)
        
        # Living thing check
        if cname in LIVING_CLASSES:
            label, cat, icon, theme = LIVING_CLASSES[cname]
            scene_categories.append("living_subject")
        elif cname in PRODUCT_CLASSES:
            label, cat, icon, theme = PRODUCT_CLASSES[cname]
            scene_categories.append("product")
        else:
            label = f"{cname.title()} Object"
            cat = "Recognized Object"
            icon = "package"
            theme = "general"
            scene_categories.append("general")
            
        thumb = encode_image_base64(crop)
        area = bw * bh
        area_pct = round((area / total_px) * 100, 1)
        
        discovered_objects.append({
            "id": idx,
            "label": label,
            "category": cat,
            "icon": icon,
            "theme": theme,
            "is_living": cname in LIVING_CLASSES,
            "confidence_score": d["score"],
            "shape_type": "Living Form" if cname in LIVING_CLASSES else "Object Form",
            "bbox": [bx, by, bw, bh],
            "centroid": [int(bx + bw/2), int(by + bh/2)],
            "area_px": area,
            "area_percent": area_pct,
            "color_name": cname_color,
            "hex_color": hex_color,
            "thumbnail": thumb
        })
        
    # 2. If no objects found by neural detector, or for microscopic / document images,
    # use Graph-Based Minimum Spanning Tree segmentation
    if len(discovered_objects) == 0:
        base_scale = max(50, min(150, int(np.sqrt(total_px) * 0.16)))
        min_size = max(20, int(total_px * 0.003))
        labels = segmentation.felzenszwalb(img, scale=base_scale, sigma=0.6, min_size=min_size)
        props = measure.regionprops(labels)
        
        # Test if it's document/text or microscopic cytology
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
        std_val = float(np.std(gray))
        
        is_microscopic = len(props) > 80 and (np.mean(gray) < 60 or np.mean(gray) > 190)
        is_document = std_val < 45 and (np.mean(gray) > 160)
        
        for idx, prop in enumerate(sorted(props, key=lambda p: p.area, reverse=True), 1):
            if prop.area < min_size or prop.area > (total_px * 0.75):
                continue
            minr, minc, maxr, maxc = prop.bbox
            bw = maxc - minc
            bh = maxr - minr
            crop = img[minr:maxr, minc:maxc]
            if crop.size == 0:
                continue
                
            mean_rgb = np.mean(crop, axis=(0, 1)).astype(int).tolist()
            cname_color, hex_color = get_color_info(mean_rgb)
            area = prop.area
            area_pct = round((area / total_px) * 100, 1)
            
            if is_microscopic:
                label = f"Microscopic Cell / Nucleus #{idx}"
                cat = "Microbiology"
                icon = "microscope"
                theme = "medical_cells"
                scene_categories.append("medical_cells")
            elif is_document:
                label = f"Document Text Block #{idx}"
                cat = "Document Text"
                icon = "file-text"
                theme = "document"
                scene_categories.append("document")
            else:
                label = f"Segmented Component #{idx} ({cname_color})"
                cat = "Segmented Item"
                icon = "package"
                theme = "product" if area_pct > 5.0 else "general"
                scene_categories.append(theme)
                
            discovered_objects.append({
                "id": idx,
                "label": label,
                "category": cat,
                "icon": icon,
                "theme": theme,
                "is_living": is_microscopic,
                "confidence_score": min(98.5, round(84.0 + (prop.solidity * 12.0), 1)),
                "shape_type": "Cellular" if is_microscopic else "Segmented Form",
                "bbox": [int(minc), int(minr), int(bw), int(bh)],
                "centroid": [int(prop.centroid[1]), int(prop.centroid[0])],
                "area_px": int(area),
                "area_percent": area_pct,
                "color_name": cname_color,
                "hex_color": hex_color,
                "thumbnail": encode_image_base64(crop)
            })
            if len(discovered_objects) >= top_k:
                break

    # Determine dominant image scene type
    if "living_subject" in scene_categories:
        detected_image_type = "living_subject"
        type_title = "Living Subject Detected (Person / Animal / Bird)"
        active_tools = ["portrait_bokeh", "subject_cutout", "studio_lighting"]
    elif "medical_cells" in scene_categories:
        detected_image_type = "medical_cells"
        type_title = "Microbiology & Cytology Slide Detected"
        active_tools = ["cell_counting", "diameter_distribution", "slide_coverage"]
    elif "document" in scene_categories:
        detected_image_type = "document"
        type_title = "Document / Receipt Page Detected"
        active_tools = ["shadow_removal", "otsu_binarization", "text_extraction"]
    elif "product" in scene_categories:
        detected_image_type = "product"
        type_title = "Product / Commercial Object Detected"
        active_tools = ["amazon_white_backdrop", "contact_shadow", "transparent_png"]
    else:
        detected_image_type = "general"
        type_title = "Multi-Object Scene Detected"
        active_tools = ["object_spotlight", "custom_crop", "graph_cut"]
        
    # Draw high-contrast annotated overlay preview
    annotated = img.copy()
    palette = [
        (0, 230, 120), (255, 60, 60), (30, 140, 255), (250, 170, 0),
        (200, 60, 255), (0, 230, 220), (255, 120, 200), (140, 240, 60)
    ]
    
    for idx, obj in enumerate(discovered_objects, 1):
        x, y, bw, bh = obj["bbox"]
        col = (0, 255, 180) if obj.get("is_living") else palette[(idx - 1) % len(palette)]
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), col, 2)
        
        badge = f"#{obj['id']} {obj['label'].split('/')[0].strip()} ({obj['confidence_score']}%)"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        by = max(th + 5, y - 5)
        cv2.rectangle(annotated, (x, by - th - 4), (x + tw + 6, by + 4), col, -1)
        cv2.putText(annotated, badge, (x + 3, by), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 15, 25), 1, cv2.LINE_AA)
        cv2.circle(annotated, (obj["centroid"][0], obj["centroid"][1]), 3, (255, 255, 255), -1)
        
    elapsed = time.time() - t0
    
    if discovered_objects:
        names = [o["label"].split("/")[0].strip() for o in discovered_objects[:3]]
        summary_str = f"Identified {len(discovered_objects)} objects: {', '.join(names)}"
    else:
        summary_str = "No distinct objects identified."
        
    return {
        "detected_image_type": detected_image_type,
        "type_title": type_title,
        "active_tools": active_tools,
        "total_discovered": len(discovered_objects),
        "scene_summary": summary_str,
        "annotated_preview": encode_image_base64(annotated),
        "discovered_objects": discovered_objects,
        "execution_time_sec": round(elapsed, 4)
    }

# ============================================================================
# REAL-WORLD DAILY WORKFLOWS
# ============================================================================

def process_ecommerce_product(img: np.ndarray, mask: np.ndarray, bg_mode="white", custom_color="#ffffff", add_shadow=True):
    t0 = time.time()
    h, w = img.shape[:2]
    mask_soft = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0
    
    if bg_mode == "transparent":
        rgba = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
        rgba[:, :, 3] = (mask_soft * 255).astype(np.uint8)
        elapsed = time.time() - t0
        return {
            "mode": "transparent",
            "preview": encode_image_base64(rgba),
            "execution_time_sec": round(elapsed, 4),
            "complexity": {"time": "O(k · N)", "space": "O(N)"}
        }
        
    if bg_mode == "gradient":
        y_grad = np.linspace(0.95, 0.70, h, dtype=np.float32)[:, None]
        bg = np.tile((y_grad * 255).astype(np.uint8)[:, :, None], (1, w, 3))
    elif bg_mode == "custom":
        hex_c = custom_color.lstrip("#")
        rgb = tuple(int(hex_c[i:i+2], 16) for i in (0, 2, 4)) if len(hex_c) == 6 else (255, 255, 255)
        bg = np.zeros_like(img)
        bg[:, :] = rgb
    else:
        bg = np.ones_like(img, dtype=np.uint8) * 255
        
    if add_shadow:
        shadow_mask = np.zeros((h, w), dtype=np.uint8)
        shift_y = max(6, int(h * 0.025))
        shadow_mask[shift_y:, :] = mask[:-shift_y, :]
        shadow_soft = cv2.GaussianBlur(shadow_mask, (35, 35), 0).astype(np.float32) / 255.0
        shadow_multiplier = 1.0 - (shadow_soft * 0.38)
        bg = (bg.astype(np.float32) * shadow_multiplier[:, :, None]).astype(np.uint8)
        
    composite = (img.astype(np.float32) * mask_soft[:, :, None] + bg.astype(np.float32) * (1.0 - mask_soft[:, :, None])).astype(np.uint8)
    elapsed = time.time() - t0
    return {
        "mode": bg_mode,
        "preview": encode_image_base64(composite),
        "execution_time_sec": round(elapsed, 4),
        "complexity": {"time": "O(k · N)", "space": "O(N)"}
    }

def process_portrait_bokeh(img: np.ndarray, mask: np.ndarray, blur_radius: int = 25, bg_dim: float = 0.95):
    t0 = time.time()
    h, w = img.shape[:2]
    k = max(3, blur_radius if blur_radius % 2 == 1 else blur_radius + 1)
    blurred_bg = cv2.GaussianBlur(img, (k, k), 0)
    if bg_dim < 1.0:
        blurred_bg = (blurred_bg.astype(np.float32) * bg_dim).astype(np.uint8)
        
    mask_soft = cv2.GaussianBlur(mask, (9, 9), 0).astype(np.float32) / 255.0
    bokeh = (img.astype(np.float32) * mask_soft[:, :, None] + blurred_bg.astype(np.float32) * (1.0 - mask_soft[:, :, None])).astype(np.uint8)
    elapsed = time.time() - t0
    return {
        "blur_radius": blur_radius,
        "preview": encode_image_base64(bokeh),
        "execution_time_sec": round(elapsed, 4),
        "complexity": {"time": "O(k · N)", "space": "O(N)"}
    }

def process_medical_cells(img: np.ndarray, labels: np.ndarray, min_area: int = 25):
    t0 = time.time()
    total_px = img.shape[0] * img.shape[1]
    props = measure.regionprops(labels)
    cells = []
    areas = []
    diams = []
    
    for p in props:
        if p.area < min_area or p.area > total_px * 0.75:
            continue
        d = round(float(p.equivalent_diameter_area), 1)
        areas.append(p.area)
        diams.append(d)
        minr, minc, maxr, maxc = p.bbox
        cells.append({
            "id": int(p.label),
            "area": int(p.area),
            "diameter_px": d,
            "category": "Normal" if p.area < 2000 else "Cluster / Overlap",
            "centroid": [round(float(p.centroid[1]), 1), round(float(p.centroid[0]), 1)],
            "bbox": [int(minc), int(minr), int(maxc - minc), int(maxr - minr)],
            "eccentricity": round(float(p.eccentricity), 2)
        })
        
    avg_diam = round(float(np.mean(diams)), 1) if diams else 0
    avg_area = round(float(np.mean(areas)), 1) if areas else 0
    coverage = round((sum(areas) / total_px) * 100, 2) if total_px else 0
    
    vis = img.copy()
    for c in cells:
        cx, cy = int(c["centroid"][0]), int(c["centroid"][1])
        r = max(4, int(c["diameter_px"] / 2))
        col = (0, 255, 180) if c["category"] == "Normal" else (255, 100, 50)
        cv2.circle(vis, (cx, cy), r, col, 2)
        cv2.circle(vis, (cx, cy), 2, (255, 255, 255), -1)
        
    elapsed = time.time() - t0
    return {
        "cell_count": len(cells),
        "avg_diameter_px": avg_diam,
        "avg_area_px": avg_area,
        "coverage_density_pct": coverage,
        "cells": cells[:50],
        "preview": encode_image_base64(vis),
        "execution_time_sec": round(elapsed, 4),
        "complexity": {"time": "O(N log N)", "space": "O(N)"}
    }

def process_document_scan(img: np.ndarray):
    t0 = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img.copy()
    bg_illum = cv2.GaussianBlur(gray, (51, 51), 0)
    norm = cv2.divide(gray, bg_illum, scale=255)
    _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(255 - thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
    
    text_blocks = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 15 and h > 8 and (w * h) > 100:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (230, 40, 20), 1)
            text_blocks.append({"bbox": [x, y, w, h], "area": w * h})
            
    elapsed = time.time() - t0
    return {
        "text_block_count": len(text_blocks),
        "clean_scan_preview": encode_image_base64(thresh),
        "annotated_blocks_preview": encode_image_base64(annotated),
        "execution_time_sec": round(elapsed, 4),
        "complexity": {"time": "O(N)", "space": "O(N)"}
    }
