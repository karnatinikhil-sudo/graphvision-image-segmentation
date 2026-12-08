import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage import data

SAMPLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_images"))

def generate_samples():
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    # 1. E-Commerce Product: Coffee Cup
    coffee_path = os.path.join(SAMPLE_DIR, "coffee.jpg")
    if not os.path.exists(coffee_path):
        cof = data.coffee()
        cv2.imwrite(coffee_path, cv2.cvtColor(cof, cv2.COLOR_RGB2BGR))

    # 2. Portrait Mode / Pet Bokeh: Cat (Chelsea)
    cat_path = os.path.join(SAMPLE_DIR, "cat.jpg")
    if not os.path.exists(cat_path):
        c = data.chelsea()
        cv2.imwrite(cat_path, cv2.cvtColor(c, cv2.COLOR_RGB2BGR))

    # 3. Medical & Biology: Microscopic Cell
    cell_path = os.path.join(SAMPLE_DIR, "cell.jpg")
    if not os.path.exists(cell_path):
        cl = data.cell()
        cl_rgb = cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB)
        cv2.imwrite(cell_path, cv2.cvtColor(cl_rgb, cv2.COLOR_RGB2BGR))

    # 4. Document / Receipt Scanner: Text Page with shadows
    page_path = os.path.join(SAMPLE_DIR, "page.jpg")
    if not os.path.exists(page_path):
        pg = data.page()
        pg_rgb = cv2.cvtColor(pg, cv2.COLOR_GRAY2RGB)
        cv2.imwrite(page_path, cv2.cvtColor(pg_rgb, cv2.COLOR_RGB2BGR))

    # 5. Coins / Particle Inspection
    coins_path = os.path.join(SAMPLE_DIR, "coins.jpg")
    if not os.path.exists(coins_path):
        coins = data.coins()
        c_rgb = cv2.cvtColor(coins, cv2.COLOR_GRAY2RGB)
        cv2.imwrite(coins_path, cv2.cvtColor(c_rgb, cv2.COLOR_RGB2BGR))

    # 6. Astronaut Portrait
    astronaut_path = os.path.join(SAMPLE_DIR, "astronaut.jpg")
    if not os.path.exists(astronaut_path):
        astro = data.astronaut()
        cv2.imwrite(astronaut_path, cv2.cvtColor(astro, cv2.COLOR_RGB2BGR))

    # 7. Geometric Shapes
    shapes_path = os.path.join(SAMPLE_DIR, "shapes.png")
    if not os.path.exists(shapes_path):
        w, h = 400, 300
        img = Image.new("RGB", (w, h), color=(240, 243, 246))
        draw = ImageDraw.Draw(img)
        draw.ellipse([40, 40, 140, 140], fill=(225, 60, 50), outline=(180, 30, 20), width=3)
        draw.rectangle([180, 50, 340, 130], fill=(40, 120, 230), outline=(20, 80, 180), width=3)
        draw.polygon([(90, 180), (40, 270), (140, 270)], fill=(34, 180, 80), outline=(20, 130, 50))
        draw.rounded_rectangle([200, 170, 320, 270], radius=20, fill=(245, 140, 25), outline=(200, 100, 10), width=3)
        img.save(shapes_path)

    return {
        "coffee": {
            "id": "coffee",
            "name": "E-Commerce: Product Studio",
            "category": "ecommerce",
            "description": "Ceramic cup with spoon. Ideal for 1-click product cutout, white studio background, and realistic drop shadow.",
            "url": "/static-samples/coffee.jpg",
            "default_box": [120, 80, 360, 280]
        },
        "cat": {
            "id": "cat",
            "name": "Portrait Mode: DSLR Bokeh Blur",
            "category": "portrait",
            "description": "Pet portrait with fine fur details. Graph-cut separates foreground cat to simulate DSLR optical depth-of-field.",
            "url": "/static-samples/cat.jpg",
            "default_box": [20, 20, 410, 260]
        },
        "cell": {
            "id": "cell",
            "name": "Lab & Medical: Cell & Particle Counter",
            "category": "medical",
            "description": "Fluorescent microscopy cell. Graph segmentation detects nuclei, cell membranes, and particle metrics.",
            "url": "/static-samples/cell.jpg",
            "default_box": [30, 30, 480, 580]
        },
        "page": {
            "id": "page",
            "name": "Smart Document & Receipt Scanner",
            "category": "document",
            "description": "Printed text page with uneven illumination and phone shadows. Graph segmentation isolates clean text.",
            "url": "/static-samples/page.jpg",
            "default_box": [10, 10, 360, 170]
        },
        "coins": {
            "id": "coins",
            "name": "Quality Control: Component Counting",
            "category": "industrial",
            "description": "Metal components on surface for automated counting, sizing, and defect inspection.",
            "url": "/static-samples/coins.jpg",
            "default_box": [30, 30, 250, 200]
        },
        "astronaut": {
            "id": "astronaut",
            "name": "Complex Multi-Region Partitioning",
            "category": "research",
            "description": "High diversity natural image for Felzenszwalb MST and RAG Normalized Cut analysis.",
            "url": "/static-samples/astronaut.jpg",
            "default_box": [120, 40, 260, 350]
        }
    }

if __name__ == "__main__":
    generate_samples()
    print("Samples generated successfully!")
