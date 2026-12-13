/* GlassBox Clinical ML — Diabetes Risk & Black-Box X-Ray Visualizer */

const state = {
  activeDataset: null,
  modelType: "neural_net",
  hyperparams: {
    neural_net: { hidden_layers: [6, 4], activation: "tanh", learning_rate: 0.02, epochs: 110, l2_reg: 0.45 },
    decision_tree: { max_depth: 4, min_samples_leaf: 10 },
    logistic_regression: { learning_rate: 0.08, epochs: 120, l2_reg: 0.05 },
  },
  trainResult: null,
  inspectResult: null,
  sample: {},
  featX: "Glucose",
  featY: "BMI",
  threshold: 0.5,
  snapshotIdx: null,
  selectedNeuron: { layerIdx: 1, neuronIdx: 0 },
  glassBoxOpen: false,
  popoutMode: false,
  playTimer: null,
  inspectDebounce: null,
};

const el = (id) => document.getElementById(id);

async function init() {
  bindTopControls();
  const res = await fetch("/api/datasets");
  const data = await res.json();
  const ds = data.datasets[0];
  await loadClinicalDataset(ds);
}

function bindTopControls() {
  const toggle = el("blackbox-toggle");
  const setGlassBox = (open) => {
    state.glassBoxOpen = open;
    toggle.checked = open;
    document.body.classList.toggle("mode-glassbox", open);
    document.body.classList.toggle("mode-blackbox", !open);
    el("blackbox-veil").classList.toggle("hidden", open);
    el("glassbox-window").classList.toggle("hidden", !open);
    el("window-mode-btn").classList.toggle("hidden", !open);
    if (!open && state.popoutMode) {
      togglePopout(false);
    }
    if (open && state.inspectResult) {
      renderAllGlassBox();
    }
  };

  toggle.addEventListener("change", (e) => setGlassBox(e.target.checked));
  el("open-blackbox-cta").addEventListener("click", () => setGlassBox(true));
  el("window-mode-btn").addEventListener("click", () => togglePopout(!state.popoutMode));

  // Model selector buttons
  el("model-segmented").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      el("model-segmented").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.modelType = btn.dataset.model;
      state.snapshotIdx = null;
      state.selectedNeuron = { layerIdx: 1, neuronIdx: 0 };
      renderHyperparams();
      await trainAndInspect();
    });
  });

  el("retrain-btn").addEventListener("click", () => {
    state.snapshotIdx = null;
    trainAndInspect();
  });

  // Tabs inside Glass Box window
  el("xray-tabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("xray-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      el(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "boundary" && state.inspectResult) {
        renderBoundaryCanvas();
      }
    });
  });

  // Axis selectors
  el("axis-x-select").addEventListener("change", (e) => {
    state.featX = e.target.value;
    inspectCurrentSample();
  });
  el("axis-y-select").addEventListener("change", (e) => {
    state.featY = e.target.value;
    inspectCurrentSample();
  });

  el("boundary-canvas").addEventListener("click", handleCanvasClick);

  // Epoch scrubber + play
  el("epoch-slider").addEventListener("input", (e) => {
    stopPlay();
    state.snapshotIdx = Number(e.target.value);
    updateEpochBanner();
    scheduleInspect(40);
  });
  el("epoch-play-btn").addEventListener("click", togglePlay);

  // Threshold calibration controls
  const setThreshold = (val) => {
    state.threshold = Number(val);
    el("threshold-slider").value = state.threshold;
    el("threshold-display").textContent = state.threshold.toFixed(2);
    el("threshold-summary").textContent =
      state.threshold <= 0.35
        ? "High-Sensitivity Screening (fewer missed cases)"
        : state.threshold >= 0.65
        ? "High-Precision Confirmation (fewer false alarms)"
        : "Balanced Clinical Operating Point";
    document.querySelectorAll("[data-th]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.th) - state.threshold) < 0.01);
    });
    scheduleInspect(45);
  };

  el("threshold-slider").addEventListener("input", (e) => setThreshold(e.target.value));
  document.querySelectorAll("[data-th]").forEach((btn) => {
    btn.addEventListener("click", () => setThreshold(btn.dataset.th));
  });

  // Apply counterfactual target button
  el("apply-cf-btn").addEventListener("click", () => {
    const cf = state.inspectResult?.counterfactual;
    if (!cf || !cf.target_sample) return;
    state.sample = { ...cf.target_sample };
    renderFeatureControls();
    scheduleInspect(15);
  });
}

function togglePopout(on) {
  state.popoutMode = on;
  el("glassbox-window").classList.toggle("popout", on);
  el("window-mode-btn").textContent = on ? "Dock Window" : "Pop-out Window";
}

async function loadClinicalDataset(ds) {
  stopPlay();
  state.activeDataset = ds;
  state.snapshotIdx = null;

  el("kaggle-badge").textContent = "Kaggle 768 pts";
  el("dataset-title").textContent = ds.name;
  el("dataset-desc").textContent = ds.description;
  el("dataset-stats").innerHTML = `
    <div class="mini-stat"><span>Patients</span><strong>${ds.summary.total_rows}</strong></div>
    <div class="mini-stat"><span>Biomarkers</span><strong>${ds.feature_specs.length}</strong></div>
    <div class="mini-stat"><span>Diabetic %</span><strong>${(ds.summary.positive_rate * 100).toFixed(1)}%</strong></div>
  `;

  el("neg-class-name").textContent = ds.negative_label;
  el("pos-class-name").textContent = ds.positive_label;

  state.sample = { ...ds.presets[0].values };
  state.featX = "Glucose";
  state.featY = "BMI";
  populateAxisPickers(ds.feature_specs);

  renderPresets();
  renderFeatureControls();
  renderHyperparams();
  renderRawPreviewTable();

  await trainAndInspect();
}

function populateAxisPickers(specs) {
  const opts = specs.map((s) => `<option value="${s.name}">${s.label}</option>`).join("");
  el("axis-x-select").innerHTML = opts;
  el("axis-y-select").innerHTML = opts;
  el("axis-x-select").value = state.featX;
  el("axis-y-select").value = state.featY;
}

function renderHyperparams() {
  const box = el("hyperparams-box");
  const hp = state.hyperparams[state.modelType];
  if (state.modelType === "neural_net") {
    const archKey = JSON.stringify(hp.hidden_layers);
    box.innerHTML = `
      <div class="hp-row">
        <span>Hidden Layers</span>
        <select id="hp-arch">
          <option value="[4,3]" ${archKey === "[4,3]" ? "selected" : ""}>4 &rarr; 3</option>
          <option value="[6,4]" ${archKey === "[6,4]" ? "selected" : ""}>6 &rarr; 4</option>
          <option value="[8,5]" ${archKey === "[8,5]" ? "selected" : ""}>8 &rarr; 5</option>
        </select>
      </div>
      <div class="hp-row">
        <span>Activation</span>
        <select id="hp-act">
          <option value="tanh" ${hp.activation === "tanh" ? "selected" : ""}>tanh</option>
          <option value="relu" ${hp.activation === "relu" ? "selected" : ""}>ReLU</option>
          <option value="sigmoid" ${hp.activation === "sigmoid" ? "selected" : ""}>Sigmoid</option>
        </select>
      </div>
      <div class="hp-row">
        <span>Learning Rate</span>
        <input id="hp-lr" type="number" step="0.005" min="0.005" max="0.2" value="${hp.learning_rate}" />
      </div>
      <div class="hp-row">
        <span>Epochs</span>
        <input id="hp-epochs" type="number" step="20" min="40" max="400" value="${hp.epochs}" />
      </div>
    `;
    el("hp-arch").addEventListener("change", (e) => { hp.hidden_layers = JSON.parse(e.target.value); });
    el("hp-act").addEventListener("change", (e) => { hp.activation = e.target.value; });
    el("hp-lr").addEventListener("change", (e) => { hp.learning_rate = Number(e.target.value); });
    el("hp-epochs").addEventListener("change", (e) => { hp.epochs = Number(e.target.value); });
  } else if (state.modelType === "decision_tree") {
    box.innerHTML = `
      <div class="hp-row">
        <span>Max Tree Depth</span>
        <input id="hp-depth" type="number" min="2" max="6" step="1" value="${hp.max_depth}" />
      </div>
      <div class="hp-row">
        <span>Min Samples / Leaf</span>
        <input id="hp-leaf" type="number" min="2" max="30" step="2" value="${hp.min_samples_leaf}" />
      </div>
    `;
    el("hp-depth").addEventListener("change", (e) => { hp.max_depth = Number(e.target.value); });
    el("hp-leaf").addEventListener("change", (e) => { hp.min_samples_leaf = Number(e.target.value); });
  } else {
    box.innerHTML = `
      <div class="hp-row">
        <span>Learning Rate</span>
        <input id="hp-lr" type="number" step="0.01" min="0.01" max="0.5" value="${hp.learning_rate}" />
      </div>
      <div class="hp-row">
        <span>GD Epochs</span>
        <input id="hp-epochs" type="number" step="20" min="40" max="300" value="${hp.epochs}" />
      </div>
      <div class="hp-row">
        <span>L2 Regularization</span>
        <input id="hp-l2" type="number" step="0.01" min="0" max="5" value="${hp.l2_reg}" />
      </div>
    `;
    el("hp-lr").addEventListener("change", (e) => { hp.learning_rate = Number(e.target.value); });
    el("hp-epochs").addEventListener("change", (e) => { hp.epochs = Number(e.target.value); });
    el("hp-l2").addEventListener("change", (e) => { hp.l2_reg = Number(e.target.value); });
  }
}

function renderPresets() {
  const row = el("presets-row");
  row.innerHTML = state.activeDataset.presets
    .map((p, idx) => `<button type="button" class="preset-chip ${idx === 0 ? "active" : ""}" data-idx="${idx}" title="${p.description}">${p.name}</button>`)
    .join("");
  row.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      row.querySelectorAll(".preset-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const preset = state.activeDataset.presets[Number(btn.dataset.idx)];
      state.sample = { ...preset.values };
      renderFeatureControls();
      scheduleInspect(10);
    });
  });
}

function renderFeatureControls() {
  const wrap = el("feature-controls");
  wrap.innerHTML = state.activeDataset.raw_feature_specs
    .map((spec) => {
      const val = state.sample[spec.name];
      const sliderMin = spec.zero_as_missing ? 0 : spec.min_val;
      return `
        <div class="feat-item">
          <div class="feat-top">
            <label for="ctrl-${spec.name}">${spec.label}</label>
            <span class="feat-val" id="val-${spec.name}">${val} ${spec.unit || ""}</span>
          </div>
          <input type="range" id="ctrl-${spec.name}" data-feat="${spec.name}"
            min="${sliderMin}" max="${spec.max_val}" step="${spec.step}" value="${val}" />
        </div>
      `;
    })
    .join("");

  wrap.querySelectorAll("[data-feat]").forEach((input) => {
    const feat = input.dataset.feat;
    const spec = state.activeDataset.raw_feature_specs.find((s) => s.name === feat);
    input.addEventListener("input", () => {
      const v = Number(input.value);
      state.sample[feat] = v;
      el(`val-${feat}`).textContent = `${v} ${spec.unit || ""}`;
      scheduleInspect(55);
    });
  });
}

function renderRawPreviewTable() {
  const rows = state.activeDataset.summary.sample_rows;
  if (!rows || !rows.length) return;
  const cols = Object.keys(rows[0]);
  el("raw-sample-table").innerHTML = `
    <table class="xray-table">
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows.map((r) => `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>
  `;
}

async function trainAndInspect() {
  const btn = el("retrain-btn");
  btn.textContent = "Training on Kaggle Split...";
  btn.disabled = true;

  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: "diabetes",
        model_type: state.modelType,
        hyperparams: state.hyperparams[state.modelType],
        threshold: state.threshold,
      }),
    });
    state.trainResult = await res.json();
    setupEpochBar();
    await inspectCurrentSample();
  } finally {
    btn.textContent = "Train Model on Kaggle Split";
    btn.disabled = false;
  }
}

function setupEpochBar() {
  const snaps = state.trainResult.snapshots || [];
  const bar = el("epoch-bar");
  if (!snaps.length) {
    bar.classList.add("hidden");
    state.snapshotIdx = null;
    return;
  }
  bar.classList.remove("hidden");
  const slider = el("epoch-slider");
  slider.min = 0;
  slider.max = snaps.length - 1;
  if (state.snapshotIdx === null || state.snapshotIdx >= snaps.length) {
    state.snapshotIdx = snaps.length - 1;
  }
  slider.value = state.snapshotIdx;
  updateEpochBanner();
}

function updateEpochBanner() {
  const snaps = state.trainResult.snapshots || [];
  if (!snaps.length || state.snapshotIdx === null) return;
  const s = snaps[state.snapshotIdx];
  el("epoch-val").textContent = s.epoch;
  el("epoch-metrics").textContent = `train loss: ${s.train_loss.toFixed(4)} | test acc: ${(s.test_acc * 100).toFixed(1)}%`;
}

function togglePlay() {
  if (state.playTimer) {
    stopPlay();
    return;
  }
  const snaps = state.trainResult.snapshots || [];
  if (!snaps.length) return;
  if (state.snapshotIdx >= snaps.length - 1) {
    state.snapshotIdx = 0;
  }
  el("epoch-play-btn").textContent = "Pause";
  state.playTimer = setInterval(async () => {
    if (state.snapshotIdx >= snaps.length - 1) {
      stopPlay();
      return;
    }
    state.snapshotIdx += 1;
    el("epoch-slider").value = state.snapshotIdx;
    updateEpochBanner();
    await inspectCurrentSample();
  }, 450);
}

function stopPlay() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  el("epoch-play-btn").textContent = "Play";
}

function scheduleInspect(delay = 50) {
  clearTimeout(state.inspectDebounce);
  state.inspectDebounce = setTimeout(inspectCurrentSample, delay);
}

async function inspectCurrentSample() {
  if (!state.trainResult) return;
  const res = await fetch("/api/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_key: state.trainResult.model_key,
      sample: state.sample,
      feat_x: state.featX,
      feat_y: state.featY,
      snapshot_idx: state.snapshotIdx,
      threshold: state.threshold,
      include_shap: true,
      include_surface: true,
    }),
  });
  state.inspectResult = await res.json();
  updatePredictionHero();
  if (state.glassBoxOpen) {
    renderAllGlassBox();
  }
}

function updatePredictionHero() {
  const pred = state.inspectResult.prediction;
  const ev = state.inspectResult.threshold_evaluation;
  const pct = (pred.probability * 100).toFixed(1);

  el("pred-eyebrow").textContent = `CLINICAL RISK ASSESSMENT (τ = ${pred.threshold.toFixed(2)})`;
  el("pred-label").textContent = pred.label;
  el("prob-percent").textContent = `${pct}%`;
  el("prob-bar-fill").style.width = `${pct}%`;
  el("prob-threshold-mark").style.left = `${(pred.threshold * 100).toFixed(1)}%`;

  const badge = el("pred-badge");
  badge.textContent = pred.risk_band;
  badge.className = `pill ${pred.predicted_class === 1 ? "pos" : "neg"}`;

  el("kpi-acc").textContent = `${(ev.test_acc * 100).toFixed(1)}%`;
  el("kpi-sens").textContent = `${(ev.recall * 100).toFixed(1)}%`;
  el("kpi-auc").textContent = ev.roc_auc.toFixed(3);
}

function renderAllGlassBox() {
  renderModelInternals();
  renderClinicalRecourseAndTwins();
  renderModelComparison();
  renderBoundaryCanvas();
  renderTrainingCurve();
  renderConfusionAndRoc();
  renderShapley();
  renderGlobalImportance();
  renderPreprocessingTable();
}

/* ---------- 1. Model Internals Renderers ---------- */
function renderModelInternals() {
  const container = el("internals-container");
  const mType = state.inspectResult.model_type;
  const internals = state.inspectResult.model_internals;

  if (mType === "neural_net") {
    renderNeuralNetInternals(container, internals);
  } else if (mType === "decision_tree") {
    renderDecisionTreeInternals(container, internals);
  } else {
    renderLogisticInternals(container, internals);
  }
}

function renderNeuralNetInternals(container, trace) {
  container.innerHTML = `
    <div class="subpanel">
      <div class="subpanel-head">
        <div>
          <h3>Neural Network Forward Pass (${trace.activation.toUpperCase()}, Epoch ${trace.epoch})</h3>
          <p class="muted-text">Line color &amp; width = signed weight W<sub>ij</sub>. Click any neuron to inspect its exact dot product &amp; activation.</p>
        </div>
      </div>
      <div id="nn-svg-wrap" class="svg-box"></div>
    </div>
    <div class="subpanel">
      <h3>Neuron Math &amp; Gradient Saliency Inspector</h3>
      <div id="neuron-detail" class="neuron-inspector-card"></div>
      <h4>Backprop Input Saliency (&part;P / &part;x<sub>k</sub>)</h4>
      <div id="nn-saliency-list"></div>
    </div>
  `;

  const layers = trace.layers;
  const W = 700;
  const H = 390;
  const padX = 95;
  const padY = 34;
  const colSpan = (W - 2 * padX) / Math.max(layers.length - 1, 1);

  const coords = layers.map((layer, lIdx) => {
    const n = layer.neurons.length;
    const x = padX + lIdx * colSpan;
    return layer.neurons.map((neu, nIdx) => {
      const y = padY + ((nIdx + 0.5) / n) * (H - 2 * padY);
      return { x, y, neu, lIdx, nIdx };
    });
  });

  let edgesSvg = "";
  for (let l = 1; l < layers.length; l++) {
    for (const dst of coords[l]) {
      for (const inc of dst.neu.incoming) {
        const src = coords[l - 1][inc.from_neuron];
        const mag = Math.min(Math.abs(inc.weight), 3.0);
        const strokeW = (0.6 + mag * 1.3).toFixed(2);
        const color = inc.weight >= 0 ? "#22d3ee" : "#f43f5e";
        const opacity = (0.2 + Math.min(Math.abs(inc.contribution), 1.5) * 0.45).toFixed(2);
        edgesSvg += `<line x1="${src.x}" y1="${src.y}" x2="${dst.x}" y2="${dst.y}" stroke="${color}" stroke-width="${strokeW}" stroke-opacity="${opacity}" />`;
      }
    }
  }

  let nodesSvg = "";
  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    nodesSvg += `<text x="${coords[l][0].x}" y="18" text-anchor="middle" fill="#8ea0bd" font-size="11" font-weight="600">${layer.name}</text>`;
    for (const pt of coords[l]) {
      const a = pt.neu.a;
      const isSelected = state.selectedNeuron.layerIdx === pt.lIdx && state.selectedNeuron.neuronIdx === pt.nIdx;
      const fill = l === 0 ? "#172554" : a >= 0 ? `rgba(16, 185, 129, ${0.25 + Math.min(Math.abs(a), 1) * 0.65})` : `rgba(244, 63, 94, ${0.25 + Math.min(Math.abs(a), 1) * 0.65})`;
      const stroke = isSelected ? "#fde047" : "#475569";
      const sw = isSelected ? 3 : 1.5;
      const r = l === layers.length - 1 ? 24 : 15;
      nodesSvg += `
        <g class="nn-node" data-layer="${pt.lIdx}" data-neuron="${pt.nIdx}" style="cursor:pointer">
          <circle cx="${pt.x}" cy="${pt.y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
          <text x="${pt.x}" y="${pt.y + 3.5}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-family="JetBrains Mono">${a.toFixed(2)}</text>
          ${l === 0 ? `<text x="${pt.x - 20}" y="${pt.y + 3.5}" text-anchor="end" fill="#cbd5e1" font-size="9.5">${pt.neu.label}</text>` : ""}
          ${l === layers.length - 1 ? `<text x="${pt.x + 30}" y="${pt.y + 4}" text-anchor="start" fill="#34d399" font-size="11" font-weight="700">${(a * 100).toFixed(1)}%</text>` : ""}
        </g>
      `;
    }
  }

  el("nn-svg-wrap").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${edgesSvg}${nodesSvg}</svg>`;
  el("nn-svg-wrap").querySelectorAll(".nn-node").forEach((g) => {
    g.addEventListener("click", () => {
      state.selectedNeuron = { layerIdx: Number(g.dataset.layer), neuronIdx: Number(g.dataset.neuron) };
      renderNeuralNetInternals(container, trace);
    });
  });

  const selL = Math.min(state.selectedNeuron.layerIdx, layers.length - 1);
  const selN = Math.min(state.selectedNeuron.neuronIdx, layers[selL].neurons.length - 1);
  const layerObj = layers[selL];
  const neuObj = layerObj.neurons[selN];
  const detailEl = el("neuron-detail");

  if (selL === 0) {
    detailEl.innerHTML = `
      <strong>Input Node: ${neuObj.label}</strong>
      <div class="formula-box">Standardized z = ${neuObj.a.toFixed(4)}</div>
      <p class="muted-text">Backprop sensitivity &part;P/&part;x = <strong class="${neuObj.saliency >= 0 ? "pos-num" : "neg-num"}">${neuObj.saliency >= 0 ? "+" : ""}${neuObj.saliency.toFixed(4)}</strong></p>
    `;
  } else {
    const termsHtml = neuObj.incoming
      .map((t) => {
        const srcName = layers[selL - 1].neurons[t.from_neuron].label;
        return `
          <div class="term-row">
            <span>${srcName}</span>
            <span>${t.weight.toFixed(3)} &times; ${t.prev_activation.toFixed(3)}</span>
            <span class="${t.contribution >= 0 ? "pos-num" : "neg-num"}">${t.contribution >= 0 ? "+" : ""}${t.contribution.toFixed(4)}</span>
          </div>
        `;
      })
      .join("");
    detailEl.innerHTML = `
      <div><strong>${layerObj.name} &mdash; ${neuObj.label}</strong> (${layerObj.activation})</div>
      <div class="formula-box">
        z = &Sigma;(w<sub>i</sub>&middot;a<sub>i</sub>) + b(${neuObj.bias.toFixed(4)}) = <strong>${neuObj.z.toFixed(4)}</strong><br/>
        a = ${layerObj.activation}(${neuObj.z.toFixed(4)}) = <strong>${neuObj.a.toFixed(4)}</strong>
      </div>
      <div class="term-row" style="color:#8ea0bd;font-weight:600">
        <span>From</span><span>w &times; a</span><span>Term</span>
      </div>
      ${termsHtml}
    `;
  }

  const salEntries = Object.entries(trace.input_saliency).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  el("nn-saliency-list").innerHTML = salEntries
    .map(([k, v]) => `
      <div class="term-row">
        <span>${k}</span>
        <span>gradient</span>
        <span class="${v >= 0 ? "pos-num" : "neg-num"}">${v >= 0 ? "+" : ""}${v.toFixed(4)}</span>
      </div>
    `)
    .join("");
}

function renderDecisionTreeInternals(container, treeData) {
  container.innerHTML = `
    <div class="subpanel">
      <div class="subpanel-head">
        <div>
          <h3>CART Decision Tree (Depth ${treeData.max_depth}, ${treeData.n_leaves} Leaves)</h3>
          <p class="muted-text">Glowing cyan path shows exact clinical rules evaluated down to Leaf #${treeData.leaf_id}.</p>
        </div>
      </div>
      <div id="tree-svg-wrap" class="svg-box"></div>
    </div>
    <div class="subpanel">
      <h3>Active Root-to-Leaf Clinical Decision Path</h3>
      <div id="tree-rules-list"></div>
    </div>
  `;

  const nodeMap = new Map(treeData.nodes.map((n) => [n.id, n]));
  const pos = new Map();
  let leafCounter = 0;

  function assignLayout(nodeId, depth) {
    const node = nodeMap.get(nodeId);
    if (node.is_leaf) {
      const x = leafCounter++;
      pos.set(nodeId, { x, y: depth });
      return x;
    }
    const lx = assignLayout(node.left_child, depth + 1);
    const rx = assignLayout(node.right_child, depth + 1);
    const x = (lx + rx) / 2;
    pos.set(nodeId, { x, y: depth });
    return x;
  }
  assignLayout(0, 0);

  const maxX = Math.max(leafCounter - 1, 1);
  const maxY = Math.max(treeData.max_depth, 1);
  const W = Math.max(680, leafCounter * 94);
  const H = 95 + maxY * 82;
  const padX = 58;
  const padY = 44;

  const toPx = (pt) => ({
    cx: padX + (pt.x / maxX) * (W - 2 * padX),
    cy: padY + (pt.y / maxY) * (H - 2 * padY),
  });

  let edgesSvg = "";
  let nodesSvg = "";
  for (const node of treeData.nodes) {
    const p = toPx(pos.get(node.id));
    if (!node.is_leaf) {
      for (const [childId, side] of [[node.left_child, "left"], [node.right_child, "right"]]) {
        const cp = toPx(pos.get(childId));
        const child = nodeMap.get(childId);
        const activeEdge = node.is_active && child.is_active && node.active_direction === side;
        edgesSvg += `<line x1="${p.cx}" y1="${p.cy}" x2="${cp.cx}" y2="${cp.cy}" stroke="${activeEdge ? "#22d3ee" : "#334155"}" stroke-width="${activeEdge ? 3.2 : 1.3}" />`;
      }
    }
  }

  for (const node of treeData.nodes) {
    const p = toPx(pos.get(node.id));
    const fill = node.is_leaf
      ? (node.prob_positive >= 0.5 ? "#064e3b" : "#4c0519")
      : "#111b2e";
    const stroke = node.is_final_leaf ? "#fde047" : node.is_active ? "#22d3ee" : "#334155";
    const sw = node.is_active ? 2.6 : 1.2;
    const boxW = node.is_leaf ? 76 : 102;
    const boxH = 38;
    const title = node.is_leaf
      ? `P=${(node.prob_positive * 100).toFixed(0)}%`
      : node.rule.replace("Plasma Glucose", "Glucose").replace("Glycemic-BMI Load", "Gluc×BMI");
    const sub = node.is_leaf
      ? `n=${node.samples} [${node.counts[0]}/${node.counts[1]}]`
      : `gini=${node.gini.toFixed(2)} n=${node.samples}`;

    nodesSvg += `
      <g>
        <rect x="${p.cx - boxW / 2}" y="${p.cy - boxH / 2}" width="${boxW}" height="${boxH}" rx="7" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
        <text x="${p.cx}" y="${p.cy - 3}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-weight="600">${title.slice(0, 19)}</text>
        <text x="${p.cx}" y="${p.cy + 11}" text-anchor="middle" fill="#94a3b8" font-size="8.5" font-family="JetBrains Mono">${sub}</text>
      </g>
    `;
  }

  el("tree-svg-wrap").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${edgesSvg}${nodesSvg}</svg>`;

  const leafNode = nodeMap.get(treeData.leaf_id);
  el("tree-rules-list").innerHTML =
    treeData.active_rules
      .map((r, idx) => `
        <div class="rule-step">
          <div><strong>Step ${idx + 1}:</strong> <code>${r.rule}</code></div>
          <div class="muted-text">Patient value = <strong>${r.sample_value}</strong> &rarr; <strong>${r.direction}</strong> (Gini: ${r.gini_before})</div>
        </div>
      `)
      .join("") +
    `
      <div class="rule-step" style="border-left-color: #fde047;">
        <div><strong>Leaf #${leafNode.id} Reached:</strong> [${leafNode.counts[0]} Neg, ${leafNode.counts[1]} Pos]</div>
        <div class="muted-text">Leaf Risk Probability = <strong>${(leafNode.prob_positive * 100).toFixed(1)}%</strong></div>
      </div>
    `;
}

function renderLogisticInternals(container, logData) {
  container.innerHTML = `
    <div class="subpanel">
      <div class="subpanel-head">
        <div>
          <h3>Logistic Regression Sigmoid Mapping (Epoch ${logData.epoch})</h3>
          <p class="muted-text">Linear score z = b + &Sigma;(w<sub>i</sub> &middot; x<sub>i</sub>) mapped through &sigma;(z) = 1 / (1 + e<sup>-z</sup>).</p>
        </div>
      </div>
      <div class="formula-box">
        z = ${logData.bias.toFixed(3)} + (&Sigma; w<sub>i</sub>&middot;x<sub>i</sub>) = <strong>${logData.logit.toFixed(4)}</strong> &rarr; P = &sigma;(z) = <strong>${(logData.probability * 100).toFixed(2)}%</strong>
      </div>
      <div id="sigmoid-svg-wrap" class="svg-box"></div>
    </div>
    <div class="subpanel">
      <h3>Exact Log-Odds Contributions (w<sub>i</sub> &middot; z<sub>i</sub>)</h3>
      <div class="term-row" style="color:#8ea0bd;font-weight:600">
        <span>Biomarker</span><span>w &times; z</span><span>Log-Odds</span>
      </div>
      ${logData.terms
        .map((t) => `
          <div class="term-row">
            <span>${t.label}</span>
            <span>${t.weight.toFixed(3)} &times; ${t.scaled_value.toFixed(2)}</span>
            <span class="${t.log_odds_contribution >= 0 ? "pos-num" : "neg-num"}">${t.log_odds_contribution >= 0 ? "+" : ""}${t.log_odds_contribution.toFixed(4)}</span>
          </div>
        `)
        .join("")}
    </div>
  `;

  const W = 560, H = 250, pad = 38;
  const xToPx = (z) => pad + ((Math.max(-6, Math.min(6, z)) + 6) / 12) * (W - 2 * pad);
  const yToPx = (p) => H - pad - p * (H - 2 * pad);

  const pts = logData.sigmoid_curve.map((pt) => `${xToPx(pt.z).toFixed(1)},${yToPx(pt.p).toFixed(1)}`).join(" ");
  const px = xToPx(logData.logit);
  const py = yToPx(logData.probability);

  el("sigmoid-svg-wrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <line x1="${pad}" y1="${yToPx(state.threshold)}" x2="${W - pad}" y2="${yToPx(state.threshold)}" stroke="#f59e0b88" stroke-dasharray="4 4" />
      <line x1="${xToPx(0)}" y1="${pad}" x2="${xToPx(0)}" y2="${H - pad}" stroke="#334155" stroke-dasharray="4 4" />
      <polyline fill="none" stroke="#22d3ee" stroke-width="3" points="${pts}" />
      <line x1="${px}" y1="${H - pad}" x2="${px}" y2="${py}" stroke="#fde047" stroke-dasharray="3 3" />
      <circle cx="${px}" cy="${py}" r="7" fill="#fde047" stroke="#080b12" stroke-width="2" />
      <text x="${px + 10}" y="${Math.max(pad + 12, py - 8)}" fill="#fde047" font-size="11" font-family="JetBrains Mono">z=${logData.logit.toFixed(2)}, p=${(logData.probability * 100).toFixed(1)}%</text>
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#8ea0bd" font-size="11">Logit z ([-6, +6])</text>
    </svg>
  `;
}

/* ---------- 2. Clinical Recourse, Nearest Twins & Model Comparison ---------- */
function renderClinicalRecourseAndTwins() {
  const cf = state.inspectResult.counterfactual;
  const applyBtn = el("apply-cf-btn");
  const box = el("counterfactual-box");

  if (cf) {
    applyBtn.classList.toggle("hidden", cf.changes.length === 0);
    const isReduce = cf.mode === "reduce_risk";
    const headline = isReduce
      ? (cf.found_flip ? "Actionable Risk-Reduction Target Found" : "Maximum Achievable Risk Reduction")
      : (cf.found_flip ? "Metabolic Tipping Point Warning" : "Strong Healthy Safety Margin");

    const changesHtml = cf.changes.length
      ? cf.changes
          .map((c) => `
            <div class="cf-change-row ${isReduce ? "" : "warning"}">
              <div>
                <strong>${c.label}</strong>
                <div class="muted-text">${c.from_val} ${c.unit} &rarr; <strong>${c.to_val} ${c.unit}</strong></div>
              </div>
              <span class="${c.delta <= 0 ? "pos-num" : "neg-num"}" style="font-family:var(--font-mono);font-weight:700">
                ${c.delta > 0 ? "+" : ""}${c.delta} ${c.unit}
              </span>
            </div>
          `)
          .join("")
      : `<p class="muted-text">No single realistic shift flips the threshold.</p>`;

    box.innerHTML = `
      <div class="cf-banner">
        <span>${headline}</span>
        <span>${(cf.original_prob * 100).toFixed(1)}% &rarr; <strong style="color:#22d3ee">${(cf.target_prob * 100).toFixed(1)}%</strong></span>
      </div>
      ${changesHtml}
    `;
  }

  const twins = state.inspectResult.clinical_twins || [];
  el("twins-box").innerHTML = twins
    .map((t) => `
      <div class="twin-card">
        <div class="twin-head">
          <strong>Kaggle Patient #${t.train_index} &bull; ${t.similarity_pct}% Match</strong>
          <span class="pill ${t.actual_outcome === 1 ? "pos" : "neg"}">${t.outcome_label}</span>
        </div>
        <div class="twin-vitals">
          <span>Glucose: <strong>${t.vitals.Glucose}</strong></span>
          <span>BMI: <strong>${t.vitals.BMI}</strong></span>
          <span>Insulin: <strong>${t.vitals.Insulin}</strong></span>
          <span>HOMA-IR: <strong>${t.vitals.HOMA_IR_Proxy}</strong></span>
          <span>Age: <strong>${t.vitals.Age}</strong></span>
        </div>
      </div>
    `)
    .join("");
}

function renderModelComparison() {
  const rows = state.trainResult.model_comparison || [];
  el("comparison-table").innerHTML = `
    <table class="xray-table">
      <thead>
        <tr>
          <th>Algorithm</th>
          <th>Test Accuracy</th>
          <th>ROC-AUC</th>
          <th>Sensitivity (Recall)</th>
          <th>Specificity</th>
          <th>F1 Score</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map((r) => `
            <tr style="${r.model_type === state.modelType ? "background:#0e2138;" : ""}">
              <td style="font-family:var(--font-sans);font-weight:600">
                ${r.name} ${r.model_type === state.modelType ? `<span class="engineered-pill">Active</span>` : ""}
              </td>
              <td>${(r.test_acc * 100).toFixed(1)}%</td>
              <td>${r.roc_auc.toFixed(3)}</td>
              <td>${(r.sensitivity * 100).toFixed(1)}%</td>
              <td>${(r.specificity * 100).toFixed(1)}%</td>
              <td>${r.f1.toFixed(3)}</td>
            </tr>
          `)
          .join("")}
      </tbody>
    </table>
  `;
}

/* ---------- 3. 2D Decision Boundary Canvas ---------- */
function renderBoundaryCanvas() {
  const surf = state.inspectResult.decision_surface;
  if (!surf) return;
  const canvas = el("boundary-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pad = { l: 52, r: 16, t: 16, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  ctx.clearRect(0, 0, W, H);

  const grid = surf.prob_grid;
  const rows = grid.length;
  const cols = grid[0].length;
  const cellW = plotW / cols;
  const cellH = plotH / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const p = grid[rows - 1 - r][c];
      ctx.fillStyle = probToColor(p, state.threshold);
      ctx.fillRect(pad.l + c * cellW, pad.t + r * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }

  const [xMin, xMax] = surf.x_range;
  const [yMin, yMax] = surf.y_range;
  const mapX = (val) => pad.l + ((val - xMin) / (xMax - xMin)) * plotW;
  const mapY = (val) => pad.t + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  for (const pt of surf.points) {
    const px = mapX(pt.x);
    const py = mapY(pt.y);
    ctx.beginPath();
    ctx.arc(px, py, 3.6, 0, Math.PI * 2);
    ctx.fillStyle = pt.y_true === 1 ? "#34d399" : "#fb7185";
    ctx.fill();
    ctx.lineWidth = pt.correct ? 1 : 2;
    ctx.strokeStyle = pt.correct ? "#080b12" : "#f59e0b";
    ctx.stroke();
  }

  const prx = mapX(surf.probe.x);
  const pry = mapY(surf.probe.y);
  ctx.strokeStyle = "#fde04788";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(prx, pad.t);
  ctx.lineTo(prx, pad.t + plotH);
  ctx.moveTo(pad.l, pry);
  ctx.lineTo(pad.l + plotW, pry);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.arc(prx, pry, 7.5, 0, Math.PI * 2);
  ctx.fillStyle = "#fde047";
  ctx.fill();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#080b12";
  ctx.stroke();

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${surf.label_x} (${xMin.toFixed(1)} to ${xMax.toFixed(1)})`, pad.l + plotW / 2, H - 10);

  ctx.save();
  ctx.translate(14, pad.t + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(`${surf.label_y} (${yMin.toFixed(1)} to ${yMax.toFixed(1)})`, 0, 0);
  ctx.restore();
}

function probToColor(p, threshold) {
  if (p < threshold) {
    const t = p / Math.max(threshold, 0.05);
    const r = Math.round(15 + (30 - 15) * t);
    const g = Math.round(85 + (41 - 85) * t);
    const b = Math.round(110 + (59 - 110) * t);
    return `rgb(${r},${g},${b})`;
  }
  const t = (p - threshold) / Math.max(1 - threshold, 0.05);
  const r = Math.round(30 + (159 - 30) * t);
  const g = Math.round(41 + (18 - 41) * t);
  const b = Math.round(59 + (57 - 59) * t);
  return `rgb(${r},${g},${b})`;
}

function handleCanvasClick(event) {
  const surf = state.inspectResult?.decision_surface;
  if (!surf) return;
  const canvas = el("boundary-canvas");
  const rect = canvas.getBoundingClientRect();
  const cx = (event.clientX - rect.left) * (canvas.width / rect.width);
  const cy = (event.clientY - rect.top) * (canvas.height / rect.height);

  const pad = { l: 52, r: 16, t: 16, b: 36 };
  const plotW = canvas.width - pad.l - pad.r;
  const plotH = canvas.height - pad.t - pad.b;

  const nx = Math.max(0, Math.min(1, (cx - pad.l) / plotW));
  const ny = Math.max(0, Math.min(1, 1 - (cy - pad.t) / plotH));

  const [xMin, xMax] = surf.x_range;
  const [yMin, yMax] = surf.y_range;
  applySampleValueFromPlot(surf.feat_x, xMin + nx * (xMax - xMin));
  applySampleValueFromPlot(surf.feat_y, yMin + ny * (yMax - yMin));
  renderFeatureControls();
  scheduleInspect(20);
}

function applySampleValueFromPlot(featName, rawVal) {
  const spec = state.activeDataset.raw_feature_specs.find((s) => s.name === featName);
  if (!spec) return; // Derived biomarkers update automatically from raw inputs
  const clamped = Math.max(spec.min_val, Math.min(spec.max_val, rawVal));
  const stepped = Math.round(clamped / spec.step) * spec.step;
  state.sample[featName] = Number(stepped.toFixed(2));
}

/* ---------- 4. Training Curve, Confusion Matrix, ROC ---------- */
function renderTrainingCurve() {
  const hist = state.trainResult.history || [];
  if (!hist.length) return;
  const isTree = state.modelType === "decision_tree";
  el("curve-title").textContent = isTree ? "Tree Depth vs Error & Accuracy" : "Training Loss & Accuracy";
  el("curve-subtitle").textContent = isTree
    ? "Notice train vs test accuracy as tree depth increases"
    : "Optimization trajectory across gradient descent epochs";

  const W = 480, H = 200, pad = 32;
  const maxEp = Math.max(...hist.map((h) => h.epoch), 1);
  const maxLoss = Math.max(...hist.map((h) => Math.max(h.train_loss, h.test_loss)), 0.8);

  const px = (ep) => pad + (ep / maxEp) * (W - 2 * pad);
  const pyLoss = (v) => H - pad - (v / maxLoss) * (H - 2 * pad);
  const pyAcc = (v) => H - pad - v * (H - 2 * pad);

  const trLossPts = hist.map((h) => `${px(h.epoch).toFixed(1)},${pyLoss(h.train_loss).toFixed(1)}`).join(" ");
  const teAccPts = hist.map((h) => `${px(h.epoch).toFixed(1)},${pyAcc(h.test_acc).toFixed(1)}`).join(" ");

  let cursorLine = "";
  const snaps = state.trainResult.snapshots || [];
  if (snaps.length && state.snapshotIdx !== null) {
    const curEp = snaps[state.snapshotIdx].epoch;
    cursorLine = `<line x1="${px(curEp)}" y1="${pad}" x2="${px(curEp)}" y2="${H - pad}" stroke="#fde047" stroke-width="1.5" stroke-dasharray="3 3" />`;
  }

  el("training-curve-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <polyline fill="none" stroke="#f43f5e" stroke-width="2.2" points="${trLossPts}" />
      <polyline fill="none" stroke="#10b981" stroke-width="2.2" points="${teAccPts}" />
      ${cursorLine}
      <text x="${pad}" y="16" fill="#f43f5e" font-size="11">Train Loss</text>
      <text x="${pad + 80}" y="16" fill="#10b981" font-size="11">Test Accuracy</text>
      <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="#8ea0bd" font-size="10">${isTree ? "Max Depth" : "Epoch"}</text>
    </svg>
  `;
}

function renderConfusionAndRoc() {
  const ev = state.inspectResult.threshold_evaluation;
  const [[tn, fp], [fn, tp]] = ev.confusion_matrix;
  el("confusion-matrix").innerHTML = `
    <div class="cm-cell"><span>True Neg (Spec ${(ev.specificity * 100).toFixed(0)}%)</span><strong>${tn}</strong></div>
    <div class="cm-cell"><span>False Pos</span><strong style="color:#fb7185">${fp}</strong></div>
    <div class="cm-cell"><span>False Neg</span><strong style="color:#fb7185">${fn}</strong></div>
    <div class="cm-cell"><span>True Pos (Sens ${(ev.recall * 100).toFixed(0)}%)</span><strong style="color:#34d399">${tp}</strong></div>
  `;

  const W = 220, H = 140, pad = 20;
  const pts = ev.roc_curve
    .map((p) => `${(pad + p.fpr * (W - 2 * pad)).toFixed(1)},${(H - pad - p.tpr * (H - 2 * pad)).toFixed(1)}`)
    .join(" ");

  const opFpr = fp + tn > 0 ? fp / (fp + tn) : 0;
  const opTpr = tp + fn > 0 ? tp / (tp + fn) : 0;
  const ox = pad + opFpr * (W - 2 * pad);
  const oy = H - pad - opTpr * (H - 2 * pad);

  el("roc-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${pad}" stroke="#334155" stroke-dasharray="3 3" />
      <polyline fill="none" stroke="#22d3ee" stroke-width="2.2" points="${pts}" />
      <circle cx="${ox}" cy="${oy}" r="5" fill="#fde047" stroke="#080b12" stroke-width="1.5" />
      <text x="${W - pad}" y="${H - 6}" text-anchor="end" fill="#8ea0bd" font-size="10">AUC = ${ev.roc_auc.toFixed(3)} (&tau;=${ev.threshold.toFixed(2)})</text>
    </svg>
  `;
}

/* ---------- 5. Shapley Waterfall & Global Importance ---------- */
function renderShapley() {
  const shap = state.inspectResult.shapley;
  if (!shap) return;
  el("shapley-summary").innerHTML = `
    <span>Base E[f(X)]: <strong>${(shap.base_value * 100).toFixed(1)}%</strong></span>
    <span>&rarr;</span>
    <span>f(x) Risk: <strong style="color:#22d3ee">${(shap.predicted_value * 100).toFixed(1)}%</strong></span>
  `;

  const maxAbs = Math.max(...shap.contributions.map((c) => c.abs_shap), 0.05);
  el("shapley-waterfall").innerHTML = shap.contributions
    .map((c) => {
      const pctWidth = Math.min(48, (c.abs_shap / maxAbs) * 48);
      const isPos = c.shap_value >= 0;
      const left = isPos ? 50 : 50 - pctWidth;
      const bg = isPos ? "#f43f5e" : "#10b981"; // For diabetes: +risk is red, -risk is green!
      const sign = isPos ? "+" : "";
      return `
        <div class="wf-row">
          <span>${c.label}</span>
          <div class="wf-track">
            <div class="wf-center"></div>
            <div class="wf-bar" style="left:${left}%;width:${pctWidth}%;background:${bg}"></div>
          </div>
          <span class="${isPos ? "neg-num" : "pos-num"}" style="font-family:var(--font-mono);text-align:right">
            ${sign}${(c.shap_value * 100).toFixed(1)}%
          </span>
        </div>
      `;
    })
    .join("");
}

function renderGlobalImportance() {
  const items = state.trainResult.global_importance || [];
  const maxImp = Math.max(...items.map((i) => i.importance), 0.02);
  el("global-importance-box").innerHTML = items
    .map((item) => {
      const w = (item.importance / maxImp) * 100;
      return `
        <div class="imp-row">
          <span>${item.label}</span>
          <div class="imp-track"><div class="imp-bar" style="width:${w}%"></div></div>
          <span style="font-family:var(--font-mono);text-align:right">${(item.importance * 100).toFixed(1)}%</span>
        </div>
      `;
    })
    .join("");
}

/* ---------- 6. Preprocessing & Engineered Biomarkers X-Ray ---------- */
function renderPreprocessingTable() {
  const rows = state.inspectResult.preprocessing_trace || [];
  el("preprocessing-table").innerHTML = `
    <table class="xray-table">
      <thead>
        <tr>
          <th>Biomarker</th>
          <th>Stage</th>
          <th>Raw Input / Formula</th>
          <th>Cleaned Value</th>
          <th>Train &mu; / &sigma;</th>
          <th>Model Input (z)</th>
          <th>Clinical Reference</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map((r) => `
            <tr>
              <td style="font-family:var(--font-sans);font-weight:600">${r.label}</td>
              <td>${r.stage === "Engineered Clinical Index" ? `<span class="engineered-pill">Engineered</span>` : "Measured"}</td>
              <td>${r.raw_value === null ? "null" : r.raw_value}</td>
              <td>${r.imputed_value}${r.was_imputed ? `<span class="imputed-pill" title="${r.imputed_reason}">imputed</span>` : ""}</td>
              <td>${r.mean} / ${r.std}</td>
              <td class="${r.scaled_value >= 0 ? "neg-num" : "pos-num"}">${r.scaled_value >= 0 ? "+" : ""}${r.scaled_value}</td>
              <td style="font-family:var(--font-sans);color:var(--muted)">${r.clinical_ref}</td>
            </tr>
          `)
          .join("")}
      </tbody>
    </table>
  `;
}

init();
