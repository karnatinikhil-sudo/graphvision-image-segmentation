# 🌐 GraphVision AI: Living Things Detection & Context-Adaptive Computer Vision

A production computer vision application integrating **Graph-Based Algorithms** with deep **Living Things & Object Detection (people, animals, birds, products)** and a **Context-Adaptive Interface** that tailors its features specifically to the type of image uploaded.

---

## 🌟 Key New Capabilities

### 1. 🐾 Living Things Detection (People, Animals, Birds & Pets)
* **Automatic Detection:** Immediately identifies living beings in the scene:
  * **People & Humans:** `person` (Portrait subjects, faces, figures).
  * **Animals & Pets:** `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`.
  * **Birds & Avians:** `bird` (wildlife, pets).
* **Living Badges & Spotlight:** Displays high-contrast green badges (`Living Thing`, `Living Person`, `Living Animal`) with category icons and individual confidence match scores.

### 2. 🎛️ Context-Adaptive Interface (Features Tailored to the Image)
Rather than cluttering the screen with every tool at once, **the website dynamically adapts its controls to the specific image detected**:
* **When a Person, Animal, or Bird is Detected:**
  * Displays **ONLY** the **Living Subject & Portrait Bokeh Studio**.
  * Gives you: Optical Aperture Defocus (Bokeh Blur Slider), Studio Lighting Pop (Vignette), and Fur/Hair preservation.
  * Hides irrelevant document or cell counting tools completely.
* **When an Inanimate Product is Detected (Cups, Shoes, Watches, Bottles, Electronics):**
  * Displays **ONLY** the **E-Commerce Product Studio**.
  * Gives you: Amazon/Shopify Pure White Backdrop (`#FFFFFF`), Soft Contact Drop Shadow, and Transparent PNG Cutouts.
* **When a Document or Receipt is Detected:**
  * Displays **ONLY** the **Smart Document Scanner** (Phone Camera Shadow Removal & Text Binarization).
* **When Microscopic Cytology is Detected:**
  * Displays **ONLY** the **Microbiology & Cell Counting Suite**.

---

## ⚡ Big-O Time & Space Complexity Matrix

| Algorithm / Module | Graph Formulation | Time Complexity | Auxiliary Space | Key Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Living Things & Neural Detection** | Convolutional Tensor | **$\mathcal{O}(N)$** | **$\mathcal{O}(1)$** | YOLOX 3.6MB neural backbone forward pass in 15–20 ms. |
| **Felzenszwalb-Huttenlocher (MST)** | Grid Graph: $V = N$, $E \approx 4N$ | **$\mathcal{O}(N \log N)$** | **$\mathcal{O}(N)$** | Kruskal's MST edge weight sort + Disjoint Set Union (DSU) with Path Compression $\mathcal{O}(E \cdot \alpha(V))$. |
| **GrabCut / Graph Cut** | Terminal MRF: $V = N+2$, $E \approx 6N$ | **$\mathcal{O}(k \cdot N)$** | **$\mathcal{O}(N)$** | Boykov-Kolmogorov dual search-tree reuse for Min-Cut / Max-Flow; $k \approx 4$ GMM iterations. |
| **Document Scanner Illumination** | Pixel Grid: $H \times W$ | **$\mathcal{O}(N)$** | **$\mathcal{O}(N)$** | Separable Gaussian background division + Otsu 256-bin adaptive histogram thresholding. |

---

## 🏃 Quick Start

Run the start script:
```bash
run.bat
```
Or start manually via terminal:
```bash
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in any browser.
