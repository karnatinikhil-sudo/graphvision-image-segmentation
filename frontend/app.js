// GraphVision Context-Adaptive Client for Living Things & Objects
document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) {
    window.lucide.createIcons();
  }

  // Application State
  const state = {
    detectedImageType: "living_subject",
    sampleId: "cat",
    customFile: null,
    activeView: "annotated",
    imageSize: [600, 400],
    previews: {},
    discoveredObjects: [],
    selectedObjectId: null,
    spotlightObjectId: null,
    sampleCatalog: {},
    ecommerceBg: "white",
    ecommerceShadow: true
  };

  // DOM Elements
  const canvas = document.getElementById("main-canvas");
  const ctx = canvas.getContext("2d");
  const canvasDimInfo = document.getElementById("canvas-dim-info");
  const activeViewLabel = document.getElementById("active-view-label");
  const loader = document.getElementById("loader");
  const currentImgBadge = document.getElementById("current-img-badge");
  const discoveredCardsGrid = document.getElementById("discovered-cards-grid");
  const objectsCountBadge = document.getElementById("objects-count-badge");
  const sceneSummaryText = document.getElementById("scene-summary-text");

  // Adaptive Elements
  const adaptiveCategoryTitle = document.getElementById("adaptive-category-title");
  const adaptiveTypeSubtitle = document.getElementById("adaptive-type-subtitle");
  const adaptiveIconContainer = document.getElementById("adaptive-icon-container");
  const viewResultBtn = document.getElementById("view-result-btn");

  // Adaptive Sections
  const sectionLiving = document.getElementById("section-living");
  const sectionProduct = document.getElementById("section-product");
  const sectionDocument = document.getElementById("section-document");
  const sectionMedical = document.getElementById("section-medical");

  // Slider bindings
  function bindSlider(id, valId, suffix = "") {
    const el = document.getElementById(id);
    const valEl = document.getElementById(valId);
    if (!el || !valEl) return;
    el.addEventListener("input", () => {
      valEl.textContent = `${el.value}${suffix}`;
    });
  }
  bindSlider("portrait-blur", "portrait-blur-val", " px");
  bindSlider("portrait-dim", "portrait-dim-val", "%");

  // E-Commerce Backdrop Buttons
  document.querySelectorAll(".ecommerce-bg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ecommerce-bg-btn").forEach(b => {
        b.className = "ecommerce-bg-btn p-2 rounded-lg border border-slate-800 bg-slate-950 text-slate-400 text-center";
      });
      btn.className = "ecommerce-bg-btn active p-2 rounded-lg border border-emerald-500 bg-emerald-500/10 text-emerald-300 text-center";
      state.ecommerceBg = btn.dataset.bg;
    });
  });

  const shadowCb = document.getElementById("ecom-shadow-cb");
  if (shadowCb) {
    shadowCb.addEventListener("change", (e) => {
      state.ecommerceShadow = e.target.checked;
    });
  }

  // Action Buttons
  document.getElementById("apply-living-btn").addEventListener("click", () => executeWorkflow("living"));
  document.getElementById("apply-product-btn").addEventListener("click", () => executeWorkflow("product"));
  document.getElementById("apply-document-btn").addEventListener("click", () => executeWorkflow("document"));
  document.getElementById("apply-medical-btn").addEventListener("click", () => executeWorkflow("medical"));

  // Load Samples
  async function loadSamples() {
    try {
      const res = await fetch("/api/sample-images");
      const list = await res.json();
      const grid = document.getElementById("sample-preset-grid");
      grid.innerHTML = "";

      list.forEach(item => {
        state.sampleCatalog[item.id] = item;
        const btn = document.createElement("button");
        btn.className = `sample-btn group p-1 rounded-xl border text-left transition-all ${
          item.id === state.sampleId
            ? "border-emerald-500 bg-emerald-500/10 ring-1 ring-emerald-500"
            : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-800/40"
        }`;
        btn.dataset.id = item.id;
        btn.innerHTML = `
          <div class="aspect-video w-full rounded-lg overflow-hidden bg-slate-900 border border-slate-800">
            <img src="${item.url}" alt="${item.name}" class="w-full h-full object-cover group-hover:scale-105 transition-transform">
          </div>
          <span class="block text-[10px] font-semibold text-slate-300 mt-1 truncate px-1">${item.id}</span>
        `;
        btn.addEventListener("click", () => selectSample(item.id));
        grid.appendChild(btn);
      });

      // Default load cat (animal/pet living subject)
      selectSample("cat", true);
    } catch (err) {
      console.error("Failed to load sample images:", err);
    }
  }

  function selectSample(id, triggerRun = true) {
    state.sampleId = id;
    state.customFile = null;
    currentImgBadge.textContent = `${id}.jpg`;

    document.querySelectorAll(".sample-btn").forEach(btn => {
      if (btn.dataset.id === id) {
        btn.className = "sample-btn group p-1 rounded-xl border text-left transition-all border-emerald-500 bg-emerald-500/10 ring-1 ring-emerald-500";
      } else {
        btn.className = "sample-btn group p-1 rounded-xl border text-left transition-all border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-800/40";
      }
    });

    if (triggerRun) {
      runAutoDiscovery();
    }
  }

  // Upload Handlers
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("border-emerald-400", "bg-emerald-500/20");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("border-emerald-400", "bg-emerald-500/20");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("border-emerald-400", "bg-emerald-500/20");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleCustomFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleCustomFile(e.target.files[0]);
    }
  });

  function handleCustomFile(file) {
    state.customFile = file;
    state.sampleId = null;
    currentImgBadge.textContent = file.name;
    document.querySelectorAll(".sample-btn").forEach(btn => {
      btn.className = "sample-btn group p-1 rounded-xl border text-left transition-all border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-800/40";
    });
    runAutoDiscovery();
  }

  // View Switchers
  document.querySelectorAll(".view-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".view-btn").forEach(b => {
        b.classList.remove("active", "bg-emerald-600", "text-white");
        b.classList.add("bg-slate-800", "text-slate-300");
      });
      btn.classList.add("active", "bg-emerald-600", "text-white");
      btn.classList.remove("bg-slate-800", "text-slate-300");

      state.activeView = btn.dataset.view;
      activeViewLabel.textContent = `View: ${btn.textContent.trim()}`;
      redrawCanvas();
    });
  });

  // Automated Object Discovery Pipeline
  async function runAutoDiscovery() {
    loader.classList.remove("hidden");
    const formData = new FormData();

    if (state.customFile) {
      formData.append("file", state.customFile);
    } else if (state.sampleId) {
      formData.append("sample_id", state.sampleId);
    }

    try {
      const res = await fetch("/api/discover-objects", { method: "POST", body: formData });
      const data = await res.json();
      loader.classList.add("hidden");

      if (data.status !== "success") {
        alert("Discovery failed: " + (data.detail || "Server error"));
        return;
      }

      state.imageSize = data.image_size || [600, 400];
      state.detectedImageType = data.detected_image_type || "general";
      canvasDimInfo.textContent = `Dimensions: ${state.imageSize[0]} x ${state.imageSize[1]}`;
      state.discoveredObjects = data.discovered_objects || [];
      state.previews = {
        annotated: data.annotated_preview
      };

      // Set summaries
      objectsCountBadge.textContent = `${data.total_discovered} Found`;
      sceneSummaryText.textContent = data.scene_summary;

      // Adapt the UI: Show ONLY the options for this image type!
      adaptInterfaceToImageType(state.detectedImageType, data.type_title, state.discoveredObjects);

      // Render cards
      renderDiscoveredCards(state.discoveredObjects);

      // Default to annotated view
      state.activeView = "annotated";
      redrawCanvas();

    } catch (err) {
      loader.classList.add("hidden");
      console.error("Auto discovery error:", err);
    }
  }

  // Context-Adaptive UI Switcher: Hides non-applicable tools!
  function adaptInterfaceToImageType(type, title, objects) {
    // Hide all sections first
    sectionLiving.classList.add("hidden");
    sectionProduct.classList.add("hidden");
    sectionDocument.classList.add("hidden");
    sectionMedical.classList.add("hidden");

    let iconName = "package";
    let sub = "Options tailored to detected image";

    if (type === "living_subject") {
      sectionLiving.classList.remove("hidden");
      iconName = "paw-print";
      adaptiveCategoryTitle.textContent = "Living Subject Detected (Person / Animal / Bird)";
      adaptiveTypeSubtitle.textContent = "Showing DSLR Portrait & Lighting options only";
      viewResultBtn.textContent = "Portrait Bokeh Output";
    } else if (type === "product") {
      sectionProduct.classList.remove("hidden");
      iconName = "shopping-bag";
      adaptiveCategoryTitle.textContent = "Product / Commercial Object Detected";
      adaptiveTypeSubtitle.textContent = "Showing Amazon/Shopify studio backdrop options only";
      viewResultBtn.textContent = "Product Studio Output";
    } else if (type === "document") {
      sectionDocument.classList.remove("hidden");
      iconName = "file-text";
      adaptiveCategoryTitle.textContent = "Document / Text Page Detected";
      adaptiveTypeSubtitle.textContent = "Showing shadow removal & text scan options only";
      viewResultBtn.textContent = "Clean Scanned Page";
    } else if (type === "medical_cells") {
      sectionMedical.classList.remove("hidden");
      iconName = "microscope";
      adaptiveCategoryTitle.textContent = "Microbiology Cytology Detected";
      adaptiveTypeSubtitle.textContent = "Showing cell sizing & counting options only";
      viewResultBtn.textContent = "Cytology Sizing Map";
    } else {
      sectionProduct.classList.remove("hidden");
      iconName = "sparkles";
      adaptiveCategoryTitle.textContent = title || "Multi-Object Scene";
      adaptiveTypeSubtitle.textContent = "Context options enabled";
    }

    adaptiveIconContainer.innerHTML = `<i data-lucide="${iconName}" class="w-4 h-4"></i>`;
    if (window.lucide) {
      window.lucide.createIcons();
    }
  }

  // Render Discovered Cards with Living Thing Badges
  function renderDiscoveredCards(objects) {
    discoveredCardsGrid.innerHTML = "";

    if (!objects || objects.length === 0) {
      discoveredCardsGrid.innerHTML = `
        <div class="col-span-full py-8 text-center text-slate-500 text-xs">
          No distinct objects detected.
        </div>
      `;
      return;
    }

    objects.forEach(obj => {
      const card = document.createElement("div");
      const isLiving = obj.is_living;
      
      card.className = `group bg-slate-950 border ${isLiving ? 'border-emerald-500/70 hover:border-emerald-400' : 'border-slate-800 hover:border-slate-700'} rounded-2xl p-3.5 space-y-3 transition-all hover:shadow-xl relative overflow-hidden cursor-pointer`;
      card.dataset.id = obj.id;

      const [x, y, w, h] = obj.bbox;
      const livingBadge = isLiving 
        ? `<span class="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 flex items-center space-x-1">
             <i data-lucide="${obj.icon}" class="w-3 h-3"></i>
             <span>Living Thing</span>
           </span>`
        : `<span class="text-[10px] font-bold px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
             ${obj.category}
           </span>`;

      card.innerHTML = `
        <div class="flex items-center justify-between text-xs">
          <div class="flex items-center space-x-1.5">
            <span class="w-5 h-5 rounded-md ${isLiving ? 'bg-emerald-500/30 text-emerald-300' : 'bg-slate-800 text-slate-300'} font-bold flex items-center justify-center text-[11px] font-mono">
              #${obj.id}
            </span>
            ${livingBadge}
          </div>
          <span class="text-[11px] font-mono text-emerald-400 font-semibold bg-emerald-500/10 px-2 py-0.5 rounded-full border border-emerald-500/20">
            ${obj.confidence_score}% Match
          </span>
        </div>

        <div class="flex items-center space-x-3">
          <div class="w-16 h-16 rounded-xl overflow-hidden bg-slate-900 border border-slate-800 shrink-0 checkerboard flex items-center justify-center shadow-inner group-hover:scale-105 transition-transform">
            <img src="${obj.thumbnail}" alt="${obj.label}" class="max-w-full max-h-full object-contain">
          </div>
          <div class="space-y-1 min-w-0 flex-1">
            <h4 class="text-xs font-bold text-white truncate" title="${obj.label}">
              ${obj.label}
            </h4>
            <div class="text-[11px] text-slate-400 flex items-center space-x-1.5 font-mono">
              <span>${w} &times; ${h} px</span>
              <span class="text-slate-600">&bull;</span>
              <span class="text-emerald-400 font-medium">${obj.area_percent}% scene</span>
            </div>
            <div class="flex items-center space-x-1.5 pt-0.5">
              <span class="w-3 h-3 rounded-full border border-slate-700 shrink-0" style="background-color: ${obj.hex_color}" title="${obj.color_name}"></span>
              <span class="text-[10px] text-slate-400 truncate">${obj.color_name}</span>
            </div>
          </div>
        </div>

        <div class="grid grid-cols-2 gap-2 pt-1 border-t border-slate-800/80 text-[11px]">
          <button class="focus-btn py-1.5 px-2 rounded-lg bg-slate-900 hover:bg-emerald-600 text-slate-300 hover:text-white border border-slate-800 hover:border-emerald-500 transition flex items-center justify-center space-x-1 font-medium">
            <i data-lucide="eye" class="w-3 h-3"></i>
            <span>Spotlight</span>
          </button>
          <button class="download-crop-btn py-1.5 px-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-800 hover:border-slate-700 transition flex items-center justify-center space-x-1 font-medium">
            <i data-lucide="download" class="w-3 h-3"></i>
            <span>Save Crop</span>
          </button>
        </div>
      `;

      card.addEventListener("mouseenter", () => {
        state.spotlightObjectId = obj.id;
        redrawCanvas();
      });
      card.addEventListener("mouseleave", () => {
        state.spotlightObjectId = null;
        redrawCanvas();
      });

      card.querySelector(".download-crop-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        const a = document.createElement("a");
        a.href = obj.thumbnail;
        a.download = `${obj.label.toLowerCase().replace(/[^a-z0-9]/g, "_")}.png`;
        a.click();
      });

      card.addEventListener("click", () => {
        // Switch context specifically to this object!
        state.selectedObjectId = obj.id;
        state.spotlightObjectId = obj.id;
        redrawCanvas();
        if (obj.is_living) {
          sectionLiving.classList.remove("hidden");
          sectionProduct.classList.add("hidden");
        } else {
          sectionProduct.classList.remove("hidden");
          sectionLiving.classList.add("hidden");
        }
      });

      discoveredCardsGrid.appendChild(card);
    });

    if (window.lucide) {
      window.lucide.createIcons();
    }
  }

  // Execute Workflow specifically for active category
  async function executeWorkflow(type) {
    loader.classList.remove("hidden");
    const formData = new FormData();
    if (state.customFile) {
      formData.append("file", state.customFile);
    } else if (state.sampleId) {
      formData.append("sample_id", state.sampleId);
    }

    let url = "";
    if (type === "living") {
      url = "/api/daily/portrait";
      formData.append("blur_radius", document.getElementById("portrait-blur").value);
      formData.append("bg_dim", document.getElementById("portrait-dim").value / 100.0);
      // If an object was selected, use its bbox
      const obj = state.discoveredObjects.find(o => o.id === state.selectedObjectId) || state.discoveredObjects[0];
      if (obj) {
        formData.append("rect_x", obj.bbox[0]);
        formData.append("rect_y", obj.bbox[1]);
        formData.append("rect_w", obj.bbox[2]);
        formData.append("rect_h", obj.bbox[3]);
      }
    } else if (type === "product") {
      url = "/api/daily/ecommerce";
      formData.append("bg_mode", state.ecommerceBg);
      formData.append("add_shadow", state.ecommerceShadow);
      const obj = state.discoveredObjects.find(o => o.id === state.selectedObjectId) || state.discoveredObjects[0];
      if (obj) {
        formData.append("rect_x", obj.bbox[0]);
        formData.append("rect_y", obj.bbox[1]);
        formData.append("rect_w", obj.bbox[2]);
        formData.append("rect_h", obj.bbox[3]);
      }
    } else if (type === "document") {
      url = "/api/daily/document-scan";
    } else if (type === "medical") {
      url = "/api/daily/medical-cells";
    }

    try {
      const res = await fetch(url, { method: "POST", body: formData });
      const data = await res.json();
      loader.classList.add("hidden");

      if (data.status === "success" && data.previews) {
        Object.assign(state.previews, data.previews);
        // Switch to result view
        state.activeView = "result";
        document.querySelectorAll(".view-btn").forEach(b => {
          b.classList.remove("active", "bg-emerald-600", "text-white");
          b.classList.add("bg-slate-800", "text-slate-300");
        });
        viewResultBtn.classList.add("active", "bg-emerald-600", "text-white");
        viewResultBtn.classList.remove("bg-slate-800", "text-slate-300");
        activeViewLabel.textContent = `View: ${viewResultBtn.textContent.trim()}`;
        redrawCanvas();
      }
    } catch (e) {
      loader.classList.add("hidden");
      console.error("Workflow failed:", e);
    }
  }

  // Redraw Canvas
  function redrawCanvas() {
    let src = null;
    const p = state.previews;

    if (state.activeView === "annotated") {
      src = p.annotated;
    } else if (state.activeView === "result") {
      src = p.bokeh_result || p.studio_result || p.clean_scan || p.fluorescence || p.annotated;
    } else if (state.activeView === "mask") {
      src = p.mask || p.cutout_rgba || p.annotated;
    }

    if (!src) return;

    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth || state.imageSize[0];
      canvas.height = img.naturalHeight || state.imageSize[1];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);

      // Spotlight effect
      if (state.spotlightObjectId !== null) {
        highlightSpotlightObject(state.spotlightObjectId);
      }
    };
    img.src = src;
  }

  function highlightSpotlightObject(id) {
    const obj = state.discoveredObjects.find(o => o.id === id);
    if (!obj) return;
    const [x, y, w, h] = obj.bbox;

    ctx.save();
    ctx.strokeStyle = obj.is_living ? "#10b981" : "#38bdf8";
    ctx.lineWidth = 4;
    ctx.strokeRect(x, y, w, h);

    ctx.fillStyle = obj.is_living ? "rgba(16, 185, 129, 0.2)" : "rgba(56, 189, 248, 0.2)";
    ctx.fillRect(x, y, w, h);

    // Label tag
    ctx.fillStyle = "#0f172a";
    const tag = `#${obj.id} ${obj.label}`;
    ctx.font = "bold 13px sans-serif";
    const tw = ctx.measureText(tag).width;
    ctx.fillRect(x, Math.max(0, y - 24), tw + 10, 22);

    ctx.fillStyle = obj.is_living ? "#10b981" : "#38bdf8";
    ctx.fillText(tag, x + 5, Math.max(16, y - 8));
    ctx.restore();
  }

  // Download Image
  document.getElementById("download-mask-btn").addEventListener("click", () => {
    const src = canvas.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = src;
    a.download = `graphvision-${state.detectedImageType}.png`;
    a.click();
  });

  // Export JSON
  document.getElementById("export-json-btn").addEventListener("click", () => {
    const exportData = {
      timestamp: new Date().toISOString(),
      detectedImageType: state.detectedImageType,
      imageSize: state.imageSize,
      totalDiscovered: state.discoveredObjects.length,
      objects: state.discoveredObjects
    };
    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `discovered-objects-${state.detectedImageType}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Theory Modal
  const modal = document.getElementById("theory-modal");
  document.getElementById("open-theory-btn").addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("close-theory-btn").addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("close-theory-btn-2").addEventListener("click", () => modal.classList.add("hidden"));

  // Init
  loadSamples();
});
