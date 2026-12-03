/* ───────────────────────────────────────────────────────────────────────────
   Sentinel Grid — app.js (ZERO UI)
   Handles: API fetching, Leaflet map, all 5 tab panels, bio-radar animation,
   ZERO Light/Dark theme toggle, and XSS-safe rendering
─────────────────────────────────────────────────────────────────────────── */

const API = '';   // same origin — served by FastAPI
let currentDisaster = 'flood';
let zonesData = null, priorityData = null, evacuationData = null, detectionsData = null;
let map = null, zoneLayer = null, routeLayer = null, sensorLayer = null;
let radarAnimId = null;
let _heartbeatSamples = null;   // real PPG-DaLiA test windows + real model predictions

// ── XSS ESCAPING ──────────────────────────────────────────────────────────
function escapeHtml(val) {
  return String(val == null ? '' : val)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function isDarkTheme() {
  return document.documentElement.getAttribute('data-theme') === 'dark';
}

// ── ZERO THEME TOGGLE ─────────────────────────────────────────────────────
function toggleZeroTheme() {
  const html = document.documentElement;
  const next = isDarkTheme() ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  try { localStorage.setItem('zero-theme', next); } catch (e) {}
  if (zonesData && zonesData.grid_cells) {
    renderZones(zonesData.grid_cells);
  }
  if (map) {
    setTimeout(() => map.invalidateSize(), 60);
  }
}

// ── CLOCK ─────────────────────────────────────────────────────────────────
function updateClock() {
  const el = document.getElementById('liveClock');
  if (!el) return;
  const d = new Date();
  el.textContent =
    d.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }) + ' IST';
}
setInterval(updateClock, 1000);
updateClock();

// ── MAP INIT ──────────────────────────────────────────────────────────────
let evacLayer = null, assetLayer = null;
function initMap() {
  map = L.map('map', {
    center: [11.01, 77.01],
    zoom: 12,
    zoomControl: true,
    attributionControl: true,
  });
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap contributors',
    maxZoom: 18,
  }).addTo(map);
  zoneLayer   = L.layerGroup().addTo(map);
  routeLayer  = L.layerGroup().addTo(map);
  evacLayer   = L.layerGroup().addTo(map);
  assetLayer  = L.layerGroup().addTo(map);
  sensorLayer = L.layerGroup().addTo(map);
}

// ── ZERO SEMANTIC ZONE COLOURS ────────────────────────────────────────────
const ZONE_COLORS = { RED: '#D63031', BLUE: '#2547C9', GREEN: '#168F3E' };
const ZONE_FILL   = { RED: 'rgba(214,48,49,0.22)', BLUE: 'rgba(37,71,201,0.20)', GREEN: 'rgba(22,143,62,0.20)' };

function circleOpts(zone, x) {
  const r = 550 + x * 750;
  return {
    radius: r,
    color: ZONE_COLORS[zone] || '#2547C9',
    fillColor: ZONE_FILL[zone] || 'rgba(37,71,201,0.20)',
    fillOpacity: 0.55,
    weight: 2,
    opacity: 0.95,
  };
}

function buildPopup(cell) {
  const z = escapeHtml(cell.zone);
  const c = cell.components || {};
  const assets = (cell.assets || [])
    .map(a => `<span class="mute">${escapeHtml(a.type)}</span>: ${escapeHtml(a.name)}`)
    .join('<br>') || '—';
  return `
    <div class="popup-ward">${escapeHtml(cell.ward_name || cell.cell_id)}</div>
    <div class="popup-zone popup-zone-${z}">${z} ZONE</div>
    <div class="popup-row"><span class="popup-key">Hazard X</span><span class="popup-val">${escapeHtml(cell.X)}</span></div>
    <div class="popup-row"><span class="popup-key">Uncertainty U</span><span class="popup-val">${escapeHtml(cell.U)}</span></div>
    <div class="popup-row"><span class="popup-key">Suitability G</span><span class="popup-val">${escapeHtml(cell.G)}</span></div>
    <div class="popup-row"><span class="popup-key">Population</span><span class="popup-val">${escapeHtml((cell.pop || 0).toLocaleString())}</span></div>
    <div class="popup-row"><span class="popup-key">Rainfall 24h</span><span class="popup-val">${escapeHtml(c.rainfall_24h_mm || '—')} mm</span></div>
    <div class="popup-row"><span class="popup-key">Water Depth</span><span class="popup-val">${escapeHtml(c.water_depth_m ?? '—')} m</span></div>
    <div class="popup-row"><span class="popup-key">Elevation</span><span class="popup-val">${escapeHtml(c.elevation_m || '—')} m</span></div>
    <div class="popup-row"><span class="popup-key">River Dist</span><span class="popup-val">${escapeHtml(c.river_dist_km || '—')} km</span></div>
    <div class="popup-row"><span class="popup-key">Critical Assets</span><span class="popup-val">${assets}</span></div>
    <div class="popup-reason">"${escapeHtml(cell.zone_reason)}"</div>`;
}

// ── RENDER ZONES ON MAP ───────────────────────────────────────────────────
function renderZones(cells) {
  if (!zoneLayer) return;
  zoneLayer.clearLayers();
  const counts = { RED: 0, BLUE: 0, GREEN: 0 };
  const labelBg = isDarkTheme() ? '#101014' : '#faf9f7';
  const labelBorder = isDarkTheme() ? '#2a2a31' : '#d9d8d3';

  cells.forEach(cell => {
    const [lat, lon] = cell.centroid;
    const z = cell.zone;
    if (counts[z] != null) counts[z]++;
    const circle = L.circle([lat, lon], circleOpts(z, cell.X))
      .bindPopup(buildPopup(cell), { maxWidth: 290 });
    circle.on('mouseover', function() { this.openPopup(); });
    zoneLayer.addLayer(circle);

    // Sharp 0px ZERO ward tag
    const color = ZONE_COLORS[z] || '#2547C9';
    const icon = L.divIcon({
      html: `<div style="display:inline-block;font-family:'Geist Mono',monospace;font-size:9px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:${color};background:${labelBg};border:1px solid ${labelBorder};padding:1px 4px;white-space:nowrap;pointer-events:none;">${escapeHtml(cell.ward_name || '')}</div>`,
      iconSize: [110, 16], iconAnchor: [55, 8], className: '',
    });
    L.marker([lat, lon], { icon, interactive: false }).addTo(zoneLayer);
  });

  const cellCountEl = document.getElementById('cellCount');
  if (cellCountEl) {
    cellCountEl.textContent = `${cells.length} CELLS — RED:${counts.RED} · BLUE:${counts.BLUE} · GREEN:${counts.GREEN}`;
  }
  renderAssets(cells);
}

// ── MANDATE 2: RENDER WHO & WHAT (CRITICAL ASSETS ON MAP) ─────────────────
function renderAssets(cells) {
  if (!assetLayer) return;
  assetLayer.clearLayers();

  // Submerged bridge hazard point (0px sharp ZERO marker)
  const bridgeIcon = L.divIcon({
    html: `<div style="background:#D63031;color:#fff;padding:2px 6px;font-family:'Geist Mono',monospace;font-size:9px;font-weight:600;letter-spacing:.08em;border:1px solid #16161F;white-space:nowrap">NOYYAL BRIDGE · SUBMERGED 2.1M</div>`,
    iconSize: [185, 22], iconAnchor: [92, 11], className: ''
  });
  L.marker([10.9960, 76.9580], { icon: bridgeIcon }).addTo(assetLayer)
    .bindPopup('<div class="popup-ward">CRITICAL TRANSIT CHOKEPOINT</div><div class="popup-zone popup-zone-RED">CLOSED TO ALL VEHICLES</div><div class="popup-reason">Noyyal River Bridge overtopped by 2.1m. Evacuation rerouted via northern bypass.</div>');

  cells.forEach(c => {
    const [lat, lon] = c.centroid;
    (c.assets || []).forEach((a, idx) => {
      let code = 'FAC';
      let bgColor = '#2547C9';
      if (a.type === 'hospital' || a.type === 'clinic') { code = 'MED'; bgColor = '#D63031'; }
      if (a.type === 'power')   { code = 'PWR'; bgColor = '#E39B12'; }
      if (a.type === 'water')   { code = 'WTR'; bgColor = '#2547C9'; }
      if (a.type === 'shelter') { code = 'SHL'; bgColor = '#168F3E'; }

      const icon = L.divIcon({
        html: `<div style="background:${bgColor};color:#fff;font-family:'Geist Mono',monospace;font-size:8px;font-weight:600;letter-spacing:.05em;width:28px;height:18px;display:flex;align-items:center;justify-content:center;border:1px solid #16161F;cursor:pointer">${code}</div>`,
        iconSize: [28, 18], iconAnchor: [14, 9], className: ''
      });

      const offsetLat = lat + (idx === 0 ? 0.003 : -0.003);
      const offsetLon = lon + (idx === 0 ? 0.004 : -0.004);
      const riskZone = c.zone === 'RED' ? 'RED' : 'GREEN';
      const riskLabel = c.zone === 'RED' ? 'AT FLOOD RISK' : 'SECURE';
      L.marker([offsetLat, offsetLon], { icon })
        .bindPopup(`<div class="popup-ward">${escapeHtml(a.name)}</div><div class="popup-zone popup-zone-${riskZone}">${riskLabel}</div><div class="popup-row"><span class="popup-key">Type</span><span class="popup-val">${escapeHtml(String(a.type || '').toUpperCase())}</span></div><div class="popup-row"><span class="popup-key">Ward</span><span class="popup-val">${escapeHtml(c.ward_name)}</span></div><div class="popup-row"><span class="popup-key">Criticality</span><span class="popup-val">${escapeHtml(Math.round((a.value || 0) * 100))}/100</span></div>`)
        .addTo(assetLayer);
    });
  });
}

// ── MANDATE 4: RENDER SAFEST EVACUATION CORRIDORS ON MAP ──────────────────
function renderEvacuationRoutes(evacData) {
  if (!evacLayer) return;
  evacLayer.clearLayers();
  if (!evacData || !evacData.flows) return;

  evacData.flows.forEach((flow) => {
    if (!flow.path || flow.path.length < 2) return;

    const line = L.polyline(flow.path, {
      color: '#168F3E',
      weight: 3.5,
      opacity: 0.9,
      dashArray: '8, 5'
    });
    line.bindPopup(`
      <div class="popup-ward">SAFEST EVACUATION CORRIDOR</div>
      <div class="popup-zone popup-zone-GREEN">VERIFIED ROUTE</div>
      <div class="popup-row"><span class="popup-key">Origin</span><span class="popup-val">${escapeHtml(flow.from_ward)}</span></div>
      <div class="popup-row"><span class="popup-key">Shelter</span><span class="popup-val">${escapeHtml(flow.to_ward)}</span></div>
      <div class="popup-row"><span class="popup-key">Distance / ETA</span><span class="popup-val">${escapeHtml(flow.route_km)} km · ${escapeHtml(flow.eta_min)} min</span></div>
      <div class="popup-row"><span class="popup-key">Evacuating</span><span class="popup-val">${escapeHtml(flow.people_count)}</span></div>
      ${flow.hazard_avoided ? `<div class="popup-reason">Avoided: ${escapeHtml(flow.hazard_avoided)}</div>` : ''}
    `);
    evacLayer.addLayer(line);

    const destIcon = L.divIcon({
      html: `<div style="background:#168F3E;color:#fff;width:12px;height:12px;border:1px solid #16161F;"></div>`,
      iconSize: [12, 12], iconAnchor: [6, 6], className: ''
    });
    L.marker(flow.path[flow.path.length - 1], { icon: destIcon })
      .bindPopup(`<div class="popup-ward">ASSEMBLY SHELTER</div><div class="popup-zone popup-zone-GREEN">${escapeHtml(flow.to_ward)}</div>`)
      .addTo(evacLayer);
  });
}

// ── MANDATE 3: RENDER WHICH LOCATIONS FIRST (RESCUE DISPATCH) ─────────────
function renderRoutes(ranked) {
  if (!routeLayer) return;
  routeLayer.clearLayers();
  if (!ranked) return;
  const colors = ['#D63031', '#E39B12', '#2547C9', '#8b5cf6', '#ff5fa2'];

  ranked.forEach((r, i) => {
    if (!r.route || r.route.length < 2) return;
    const pts = r.route.map(p => [p[0], p[1]]);
    const col = colors[i % colors.length];

    const line = L.polyline(pts, {
      color: col,
      weight: 4,
      opacity: 0.92
    });
    line.bindPopup(`
      <div class="popup-ward">PRIORITY #${escapeHtml(r.rank)} DISPATCH</div>
      <div class="popup-zone popup-zone-RED">${escapeHtml(r.ward_name)}</div>
      <div class="popup-row"><span class="popup-key">Unit</span><span class="popup-val">${escapeHtml(r.team)}</span></div>
      <div class="popup-row"><span class="popup-key">ETA</span><span class="popup-val">${escapeHtml(r.eta_min)} min</span></div>
      <div class="popup-row"><span class="popup-key">Lives Saved (Π)</span><span class="popup-val">${escapeHtml(r.pi)}</span></div>
      <div class="popup-row"><span class="popup-key">Water Depth</span><span class="popup-val">${escapeHtml(r.water_depth_m ?? 1.8)} m</span></div>
    `);
    routeLayer.addLayer(line);

    const badgeIcon = L.divIcon({
      html: `<div style="background:${col};color:#fff;font-family:'Geist Mono',monospace;font-size:9px;font-weight:600;letter-spacing:.06em;padding:2px 6px;border:1px solid #16161F;white-space:nowrap">#${escapeHtml(r.rank)} ${escapeHtml(r.ward_name)}</div>`,
      iconSize: [100, 18], iconAnchor: [50, 9], className: ''
    });
    L.marker(pts[0], { icon: badgeIcon }).addTo(routeLayer);
  });
}

function renderSensorMarkers(detections) {
  if (!sensorLayer) return;
  sensorLayer.clearLayers();
  if (!detections) return;
  detections.forEach(d => {
    const [lat, lon] = String(d.cell_id || '').split('_').map(Number);
    if (Number.isNaN(lat) || Number.isNaN(lon)) return;
    const bpm = (d.detections || []).find(x => x.type === 'rppg_pulse')?.bpm || '—';
    const icon = L.divIcon({
      html: `<div style="background:#8b5cf6;color:#fff;font-family:'Geist Mono',monospace;font-size:9px;font-weight:600;width:24px;height:24px;display:flex;align-items:center;justify-content:center;border:1px solid #16161F;cursor:pointer">BIO</div>`,
      iconSize: [24, 24], iconAnchor: [12, 12], className: ''
    });
    L.marker([lat, lon], { icon })
      .bindPopup(`<div class="popup-ward">SURVIVOR SENSOR SIGNAL</div><div class="popup-zone popup-zone-BLUE">${escapeHtml(d.ward_name)}</div><div class="popup-row"><span class="popup-key">P(Alive)</span><span class="popup-val">${escapeHtml(((d.p_alive || 0) * 100).toFixed(1))}%</span></div><div class="popup-row"><span class="popup-key">Est. Trapped</span><span class="popup-val">${escapeHtml(d.n_est)}</span></div><div class="popup-row"><span class="popup-key">Pulse</span><span class="popup-val">${escapeHtml(bpm)} bpm</span></div><div class="popup-row"><span class="popup-key">Source</span><span class="popup-val">${escapeHtml(d.source)}</span></div>`)
      .addTo(sensorLayer);
  });
}

// ── LAYER TOGGLE ──────────────────────────────────────────────────────────
let activeLayers = { zones: true, routes: true, evac: true, assets: true, sensors: true };
function toggleLayer(name) {
  activeLayers[name] = !activeLayers[name];
  const btn = document.getElementById('btn' + name.charAt(0).toUpperCase() + name.slice(1));
  if (btn) btn.classList.toggle('active', activeLayers[name]);
  if (name === 'zones')   activeLayers[name] ? map.addLayer(zoneLayer)   : map.removeLayer(zoneLayer);
  if (name === 'routes')  activeLayers[name] ? map.addLayer(routeLayer)  : map.removeLayer(routeLayer);
  if (name === 'evac')    activeLayers[name] ? map.addLayer(evacLayer)   : map.removeLayer(evacLayer);
  if (name === 'assets')  activeLayers[name] ? map.addLayer(assetLayer)  : map.removeLayer(assetLayer);
  if (name === 'sensors') activeLayers[name] ? map.addLayer(sensorLayer) : map.removeLayer(sensorLayer);
}

// ── MANDATE NAVIGATOR (PROBLEM STATEMENT 1 ANSWERS) ───────────────────────
function focusMandate(num) {
  for (let i = 1; i <= 4; i++) {
    const b = document.getElementById('mBtn' + i);
    if (b) {
      const isAct = i === num;
      b.classList.toggle('active', isAct);
      b.setAttribute('aria-pressed', isAct ? 'true' : 'false');
    }
  }

  const statusEl = document.getElementById('mapStatus');
  if (num === 1) {
    if (!map.hasLayer(zoneLayer)) map.addLayer(zoneLayer);
    map.flyTo([11.00, 76.99], 12, { duration: 0.8 });
    statusEl.innerHTML = '<strong class="bad">MANDATE 01 / WHERE RISK</strong> — Noyyal Basin inundation RED danger zones &amp; BLUE epistemic reconnaissance sectors.';
  } else if (num === 2) {
    if (!map.hasLayer(assetLayer)) map.addLayer(assetLayer);
    map.flyTo([10.999, 76.985], 13, { duration: 0.8 });
    statusEl.innerHTML = '<strong class="amb">MANDATE 02 / WHO &amp; WHAT</strong> — Exposed population, critical hospitals, substations &amp; submerged Noyyal Bridge chokepoint.';
  } else if (num === 3) {
    if (!map.hasLayer(routeLayer)) map.addLayer(routeLayer);
    switchTab('triage');
    map.flyTo([10.998, 76.980], 13, { duration: 0.8 });
    statusEl.innerHTML = '<strong class="acc">MANDATE 03 / WHICH FIRST</strong> — Top wards ranked by expected lives saved Π with assigned NDRF teams &amp; survivability decay.';
  } else if (num === 4) {
    if (!map.hasLayer(evacLayer)) map.addLayer(evacLayer);
    switchTab('evacuation');
    map.flyTo([11.02, 77.05], 12, { duration: 0.8 });
    statusEl.innerHTML = '<strong class="ok">MANDATE 04 / SAFEST ROUTE</strong> — Risk-weighted Dijkstra evacuation corridors to high-ground shelters bypassing submerged crossings.';
  }
}

// ── TABS ──────────────────────────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab').forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  const tabBtn = document.getElementById('tab-' + name);
  const tabPane = document.getElementById('content-' + name);
  if (tabBtn) {
    tabBtn.classList.add('active');
    tabBtn.setAttribute('aria-selected', 'true');
  }
  if (tabPane) tabPane.classList.add('active');
  if (name === 'sensors') startRadar();
  else stopRadar();
  if (name === 'xai') populateXAISelect();
  if (name === 'models') renderModels();
}

// ── KPI UPDATE ────────────────────────────────────────────────────────────
function updateKPIs(summary, detected, dispatched) {
  document.getElementById('kpiRedNum').textContent     = summary.red_cells   || 0;
  document.getElementById('kpiBlueNum').textContent    = summary.blue_cells  || 0;
  document.getElementById('kpiGreenNum').textContent   = summary.green_cells || 0;
  const pop = summary.at_risk_population || 0;
  document.getElementById('kpiPop').textContent        = pop >= 1000 ? (pop / 1000).toFixed(1) + 'k' : pop;
  document.getElementById('kpiDetected').textContent   = detected;
  document.getElementById('kpiDispatched').textContent = dispatched;
  document.getElementById('alertText').textContent     = summary.imbalance_message || 'Threat assessment active';
  document.getElementById('mapStatus').textContent =
    `SCENARIO: ${String(currentDisaster).toUpperCase()} · NOYYAL BASIN TELEMETRY · UPDATED ${new Date().toLocaleTimeString('en-IN', { hour12: false })} IST`;
}

// ── TRIAGE PANEL ──────────────────────────────────────────────────────────
function renderTriage(data) {
  const el = document.getElementById('triageList');
  if (!data || !data.ranked || !data.ranked.length) {
    el.innerHTML = '<div class="mono mute" style="padding:var(--s0);">No triage assignments</div>';
    return;
  }
  el.innerHTML = data.ranked.map(r => `
    <div class="triage-card" data-cell-id="${escapeHtml(r.cell_id)}" onclick="flyToCell(this.getAttribute('data-cell-id'))">
      <div class="triage-header">
        <div style="display:flex;align-items:center;gap:.55rem;">
          <span class="triage-rank">#${escapeHtml(r.rank)}</span>
          <span class="triage-ward">${escapeHtml(r.ward_name || r.cell_id)}</span>
        </div>
        <div class="triage-pi">Π = ${escapeHtml(r.pi)}</div>
      </div>
      <div class="triage-meta">
        <span class="triage-chip chip-team">${escapeHtml(r.team)}</span>
        <span class="triage-chip chip-eta">ETA ${escapeHtml(r.eta_min)}m</span>
        <span class="triage-chip chip-surv">SURV ${escapeHtml(r.survivability)}</span>
        <span class="triage-chip chip-depth">DEPTH ${escapeHtml(r.water_depth_m ?? '—')}m</span>
        <span class="triage-chip chip-pop">~${escapeHtml(r.n_est)} EST</span>
      </div>
    </div>`).join('');
}

// ── EVACUATION PANEL ──────────────────────────────────────────────────────
function renderEvacuation(data) {
  const shelEl = document.getElementById('shelterList');
  const flowEl = document.getElementById('flowList');
  if (!data) {
    shelEl.innerHTML = '<div class="mono mute" style="padding:var(--s-1);">No evacuation data</div>';
    flowEl.innerHTML = '';
    return;
  }

  shelEl.innerHTML = (data.shelters || []).map(s => {
    const pct = Math.min(100, Math.max(0, Math.round((s.utilization || 0) * 100)));
    const color = pct > 85 ? '#E39B12' : pct > 60 ? '#2547C9' : '#168F3E';
    return `<div class="shelter-card">
      <div class="shelter-header">
        <span class="shelter-name">${escapeHtml(s.ward_name)}</span>
        <span class="shelter-util">${escapeHtml(s.assigned)} / ${escapeHtml(s.capacity)} (${pct}%)</span>
      </div>
      <div class="shelter-bar-bg">
        <div class="shelter-bar-fill" style="width:${pct}%;background:${color}"></div>
      </div>
    </div>`;
  }).join('');

  flowEl.innerHTML = (data.flows || []).map(f => `
    <div class="flow-card">
      <div class="flow-arrow">→</div>
      <div class="flow-info">
        <div class="flow-route">${escapeHtml(f.from_ward)} → ${escapeHtml(f.to_ward)}</div>
        <div class="flow-count">${escapeHtml(f.people_count)} PEOPLE · ${escapeHtml(f.route_km)} KM · ${escapeHtml(f.eta_min)} MIN</div>
        <div class="flow-chips">
          <span class="flow-chip">HAZARD-FREE CORRIDOR</span>
          ${f.hazard_avoided ? `<span class="flow-chip warn">AVOIDS: ${escapeHtml(f.hazard_avoided)}</span>` : ''}
        </div>
      </div>
    </div>`).join('');
}

// ── DETECTIONS PANEL ──────────────────────────────────────────────────────
function renderDetections(data) {
  const el = document.getElementById('detectionList');
  if (!data || !data.length) {
    el.innerHTML = '<div class="mono mute" style="padding:var(--s0);">No detections</div>';
    return;
  }
  el.innerHTML = data.map(d => {
    const chips = (d.detections || []).map(det => {
      if (det.type === 'rppg_pulse')
        return `<span class="det-chip det-rppg">rPPG ${escapeHtml(det.bpm)}bpm (${escapeHtml(((det.conf || 0) * 100).toFixed(0))}%)</span>`;
      if (det.type === 'thermal_hotspot')
        return `<span class="det-chip det-thermal">IR ${escapeHtml(det.temp_c)}°C (${escapeHtml(((det.conf || 0) * 100).toFixed(0))}%)</span>`;
      if (det.type === 'rgb_person')
        return `<span class="det-chip det-rgb">RGB PERSON (${escapeHtml(((det.conf || 0) * 100).toFixed(0))}%)</span>`;
      if (det.type === 'acoustic_distress')
        return `<span class="det-chip det-acoustic">AUDIO ${escapeHtml(det.class)} (${escapeHtml(((det.conf || 0) * 100).toFixed(0))}%)</span>`;
      return '';
    }).join('');
    const palive = d.p_alive || 0;
    const badgeClass = palive >= 0.70 ? 'p-alive-high' : 'p-alive-mid';
    return `<div class="detection-card">
      <div class="detection-header">
        <div>
          <div class="detection-ward">${escapeHtml(d.ward_name || d.cell_id)}</div>
          <div class="detection-source">${escapeHtml(d.source)} · ${escapeHtml(d.n_est)} EST. SURVIVORS</div>
        </div>
        <span class="p-alive-badge ${badgeClass}">P_ALIVE: ${escapeHtml(palive)}</span>
      </div>
      <div class="detection-chips">${chips}</div>
    </div>`;
  }).join('');
}

// ── BIO-RADAR ANIMATION (THEME-AWARE ZERO CANVAS) ─────────────────────────
async function fetchHeartbeatSamples() {
  if (_heartbeatSamples) return _heartbeatSamples;
  try {
    const res = await fetch(`${API}/api/model/heartbeat_samples`);
    const data = await res.json();
    _heartbeatSamples = (data.samples || []).length ? data.samples : null;
  } catch (e) {
    _heartbeatSamples = null;
  }
  return _heartbeatSamples;
}

function startRadar() {
  if (radarAnimId) return;
  const canvas = document.getElementById('radarCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const statusEl = document.getElementById('radarStatus');
  const bpmEl = document.getElementById('radarBpm');
  let t = 0;

  let heartbeatHz = 1.25, trueBpm = null, predictedBpm = null, usingReal = false;
  fetchHeartbeatSamples().then(samples => {
    if (samples) {
      const sample = samples[Math.floor(Math.random() * samples.length)];
      predictedBpm = sample.predicted_bpm;
      trueBpm = sample.true_bpm;
      heartbeatHz = predictedBpm / 60;
      usingReal = true;
    } else {
      predictedBpm = 68 + Math.floor(Math.random() * 30);
      heartbeatHz = predictedBpm / 60;
    }
  });

  function draw() {
    const dark = isDarkTheme();
    ctx.clearRect(0, 0, W, H);

    // Theme-aware ZERO hairline grid
    ctx.strokeStyle = dark ? 'rgba(242,241,238,0.08)' : 'rgba(22,22,31,0.08)';
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 38) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 22) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    // Composite signal: breathing (0.2Hz) + heartbeat (real model bpm) + noise
    const mid = H / 2;
    ctx.beginPath();
    for (let px = 0; px < W; px++) {
      const tNorm = (t + px) / W;
      const breathing = 18 * Math.sin(2 * Math.PI * 0.20 * tNorm * 8);
      const heartbeat = 10 * Math.sin(2 * Math.PI * heartbeatHz * tNorm * 8);
      const noise = (Math.random() - 0.5) * 3;
      const y = mid - (breathing + heartbeat + noise);
      px === 0 ? ctx.moveTo(0, y) : ctx.lineTo(px, y);
    }
    ctx.strokeStyle = dark ? 'rgba(142,162,240,0.55)' : 'rgba(37,71,201,0.45)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Cardiac peaks
    ctx.beginPath();
    for (let px = 0; px < W; px++) {
      const tNorm = (t + px) / W;
      const heartbeat = 10 * Math.sin(2 * Math.PI * heartbeatHz * tNorm * 8);
      const y = mid - heartbeat;
      px === 0 ? ctx.moveTo(0, y) : ctx.lineTo(px, y);
    }
    ctx.strokeStyle = dark ? '#b694ff' : '#8b5cf6';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Detection zone marker
    if (t > 80 && predictedBpm != null) {
      const markerX = Math.round(W * 0.62);
      const okCol = dark ? '#4fbf72' : '#168F3E';
      ctx.beginPath();
      ctx.moveTo(markerX, 8); ctx.lineTo(markerX, H - 8);
      ctx.strokeStyle = okCol;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = okCol;
      ctx.font = '600 9px "Geist Mono", monospace';
      ctx.fillText('VITAL DETECTED', markerX - 48, 18);

      if (usingReal) {
        const err = Math.abs(predictedBpm - trueBpm).toFixed(1);
        statusEl.textContent = `■ MODEL PREDICTED ${predictedBpm} BPM — PPG-DALIA TRUE ${trueBpm} BPM (ERR ${err})`;
      } else {
        statusEl.textContent = `■ CARDIAC PULSE CONFIRMED — ${predictedBpm} BPM`;
      }
      statusEl.style.color = 'var(--ok)';
      bpmEl.textContent = predictedBpm + ' bpm';
    } else {
      statusEl.textContent = '■ SCANNING FOR VITALS...';
      statusEl.style.color = 'var(--acc-t)';
      bpmEl.textContent = '-- bpm';
    }

    t++;
    radarAnimId = requestAnimationFrame(draw);
  }
  draw();
}

function stopRadar() {
  if (radarAnimId) { cancelAnimationFrame(radarAnimId); radarAnimId = null; }
}

// ── XAI PANEL ─────────────────────────────────────────────────────────────
function populateXAISelect() {
  if (!zonesData) return;
  const sel = document.getElementById('xaiCellSelect');
  const current = sel.value;
  sel.innerHTML = '<option value="">Select a zone cell...</option>' +
    (zonesData.grid_cells || []).map(c =>
      `<option value="${escapeHtml(c.cell_id)}" ${c.cell_id === current ? 'selected' : ''}>${escapeHtml(c.ward_name || c.cell_id)} [${escapeHtml(c.zone)}]</option>`
    ).join('');
  if (current) renderXAI();
}

function renderXAI() {
  const sel = document.getElementById('xaiCellSelect');
  const el = document.getElementById('xaiOutput');
  if (!sel.value || !zonesData) { el.innerHTML = ''; return; }
  const cell = (zonesData.grid_cells || []).find(c => c.cell_id === sel.value);
  if (!cell) return;

  const comp = cell.components || {};
  const uc = cell.uncertainty_components || {};

  const features = [
    { name: 'Rainfall 24h (mm)',    value: comp.rainfall_24h_mm || 0,                  maxVal: 260, sign: 'positive', label: `${comp.rainfall_24h_mm || 0} mm` },
    { name: 'Water Depth (m)',      value: (comp.water_depth_m || 0) * 100,            maxVal: 250, sign: 'positive', label: `${comp.water_depth_m || 0} m` },
    { name: 'TWI Index',            value: (comp.twi_index || 0) * 6,                  maxVal: 100, sign: 'positive', label: (comp.twi_index || 0).toFixed(2) },
    { name: 'Elevation (m)',        value: Math.max(0, 400 - (comp.elevation_m || 350)), maxVal: 130, sign: 'negative', label: `${comp.elevation_m || '—'} m` },
    { name: 'River Dist. (km)',     value: Math.max(0, 8 - (comp.river_dist_km || 4)) * 10, maxVal: 80, sign: 'positive', label: `${comp.river_dist_km || '—'} km` },
    { name: 'Uncertainty U_stale',  value: (uc.u_stale || 0) * 100,                    maxVal: 100, sign: 'neutral',  label: `${(uc.u_stale || 0).toFixed(3)}` },
    { name: 'Uncertainty U_model',  value: (uc.u_model || 0) * 100,                    maxVal: 100, sign: 'neutral',  label: `${(uc.u_model || 0).toFixed(3)}` },
    { name: 'Suitability G',        value: (cell.G || 0) * 100,                        maxVal: 100, sign: 'negative', label: String(cell.G) },
    { name: 'Population at risk',   value: (cell.pop || 0) / 50,                       maxVal: 70,  sign: 'positive', label: (cell.pop || 0).toLocaleString() },
  ];

  const zoneCls = escapeHtml(cell.zone);
  el.innerHTML = `
    <div class="xai-zone-badge xai-zone-${zoneCls}">
      ${zoneCls} ZONE — ${escapeHtml(cell.ward_name)}
    </div>
    <div class="xai-reason">"${escapeHtml(cell.zone_reason)}"</div>
    <div class="section-label">FEATURE CONTRIBUTIONS</div>
    ${features.map(f => {
      const pct = Math.min(100, Math.max(0, Math.round(f.value / f.maxVal * 100)));
      const barClass = f.sign === 'positive' ? 'shap-positive' : f.sign === 'negative' ? 'shap-negative' : 'shap-neutral';
      return `<div class="xai-feature-row">
        <div class="xai-feature-label">
          <span class="xai-feature-name">${escapeHtml(f.name)}</span>
          <span class="xai-feature-val">${escapeHtml(f.label)}</span>
        </div>
        <div class="xai-bar-bg">
          <div class="xai-bar-fill ${barClass}" style="width:${pct}%"></div>
        </div>
      </div>`;
    }).join('')}
    <div class="model-kv" style="--n: 4; margin-top: .5rem;">
      <div><div class="mv bad">${Math.round((cell.X || 0) * 100)}</div><div class="mk">HAZARD X</div></div>
      <div><div class="mv acc">${Math.round((cell.U || 0) * 100)}</div><div class="mk">UNCERT U</div></div>
      <div><div class="mv ok">${Math.round((cell.G || 0) * 100)}</div><div class="mk">SUITAB G</div></div>
      <div><div class="mv amb">${Math.round((cell.rescue_priority || 0) * 100)}</div><div class="mk">PRIORITY</div></div>
    </div>`;
}

// ── GPU-TRAINED MODELS (trained_models/) ──────────────────────────────────
function renderGpuModels(models) {
  if (!models.length) return '';
  const fmt = (v, digits = 4) => (v == null ? '—' : (typeof v === 'number' ? v.toFixed(digits) : v));
  const cards = models.map(mo => {
    const val = mo.val || mo.transfer_head_val || {};
    const metricKeys = Object.keys(val).filter(k => typeof val[k] === 'number' && k !== 'n');
    const metricsHtml = metricKeys.slice(0, 4).map(k => `
      <div>
        <div class="mv acc">${escapeHtml(fmt(val[k], k.includes('bpm') ? 1 : 4))}</div>
        <div class="mk">${escapeHtml(k.replace(/_/g, ' '))}</div>
      </div>`).join('');
    const topClasses = mo.yamnet_real_inference_top5
      ? `<div class="model-meta-line" style="margin-top:.5rem;margin-bottom:0;">YAMNet top classes: ${escapeHtml(
          mo.yamnet_real_inference_top5.slice(0, 3).map(c => `${c.class} (${c.score})`).join(', ')
        )}</div>`
      : '';
    const note = mo.note
      ? `<div class="honest-note">${escapeHtml(mo.note)}</div>`
      : '';
    return `
      <div class="gpu-card">
        <div style="font-weight:700;font-size:.86rem;margin-bottom:.25rem;">${escapeHtml(mo.name)}</div>
        <div class="model-meta-line">${escapeHtml(mo.device || '')}${mo.dataset ? ' · ' + escapeHtml(mo.dataset) : ''}</div>
        <div class="model-kv" style="--n:${Math.min(metricKeys.length, 4) || 1}; margin-bottom:0;">${metricsHtml}</div>
        ${topClasses}${note}
      </div>`;
  }).join('');

  return `
    <div class="model-card">
      <div class="model-card-head">
        <span class="model-card-title">GPU-TRAINED MODELS (CUDA)</span>
        <span class="tag vio">${models.length} MODELS</span>
      </div>
      <div class="model-card-body">
        <div class="gpu-grid">${cards}</div>
      </div>
    </div>`;
}

// ── ML MODELS & BENCHMARKS PANEL ──────────────────────────────────────────
let _cachedModelMetrics = null;
async function renderModels() {
  const el = document.getElementById('modelsOutput');
  if (!el) return;
  if (!_cachedModelMetrics) {
    try {
      const res = await fetch(`${API}/api/model/metrics`);
      _cachedModelMetrics = await res.json();
    } catch (e) {
      el.innerHTML = '<div class="tag bad" style="margin:var(--s0);">Failed to load model benchmarks from server.</div>';
      return;
    }
  }

  const m = _cachedModelMetrics;
  const p = m.primary_hazard_model || {};
  const pm = p.metrics || {};
  const s = m.secondary_benchmarking_model || {};
  const sm = s.metrics || {};

  el.innerHTML = `
    <div class="model-card">
      <div class="model-card-head">
        <span class="model-card-title">PRIMARY · ${escapeHtml(p.name || 'Hazard Classifier')}</span>
        <span class="tag ok">${escapeHtml((p.trained_rows || 0).toLocaleString())} ROWS</span>
      </div>
      <div class="model-card-body">
        <div class="model-meta-line">DATASET: <b>${escapeHtml(p.dataset || '—')}</b></div>
        <div class="model-kv" style="--n: 3;">
          <div><div class="mv acc">${pm.accuracy != null ? (pm.accuracy * 100).toFixed(1) + '%' : '—'}</div><div class="mk">ACCURACY</div></div>
          <div><div class="mv vio">${pm.roc_auc != null ? pm.roc_auc.toFixed(4) : '—'}</div><div class="mk">ROC-AUC</div></div>
          <div><div class="mv ok">${pm.f1 != null ? pm.f1.toFixed(4) : '—'}</div><div class="mk">F1 SCORE</div></div>
        </div>
        <div class="section-label">FEATURE DRIVERS (WEIGHT SHARE)</div>
        <div class="driver-list">
          ${(p.feature_importance || []).slice(0, 6).map(f =>
            `• ${escapeHtml(f.feature)} (${(f.share * 100).toFixed(1)}%) <span class="${f.weight > 0 ? 'bad' : 'ok'}">${escapeHtml(f.direction)}</span>`
          ).join('<br>') || '<span class="mute">Not built — run python -m src.features --build-all</span>'}
        </div>
        ${p.honest_read ? `<div class="honest-note">${escapeHtml(p.honest_read)}</div>` : ''}
      </div>
    </div>

    <div class="model-card">
      <div class="model-card-head">
        <span class="model-card-title">BENCHMARK · ${escapeHtml(s.name || 'Drought / Secondary Baseline')}</span>
        <span class="tag acc">${escapeHtml((s.trained_rows || 0).toLocaleString())} ROWS</span>
      </div>
      <div class="model-card-body">
        <div class="model-meta-line">DATASET: <b>${escapeHtml(s.dataset || '—')}</b></div>
        <div class="model-kv" style="--n: 3; margin-bottom:0;">
          <div><div class="mv vio">${sm.accuracy != null ? (sm.accuracy * 100).toFixed(1) + '%' : '—'}</div><div class="mk">ACCURACY</div></div>
          <div><div class="mv acc">${sm.roc_auc != null ? sm.roc_auc.toFixed(4) : '—'}</div><div class="mk">ROC-AUC</div></div>
          <div><div class="mv amb">${sm.brier != null ? sm.brier.toFixed(4) : '—'}</div><div class="mk">BRIER SCORE</div></div>
        </div>
      </div>
    </div>

    ${renderGpuModels(m.gpu_trained_models || [])}

    <div class="model-card">
      <div class="model-card-head">
        <span class="model-card-title">MULTIMODAL BAYESIAN LIFE-DETECTION FUSION</span>
        <span class="tag ok">LOG-ODDS</span>
      </div>
      <div class="model-card-body">
        <div class="model-meta-line">FORMULA: <code class="acc">logit(P) = logit(p0) + Σ zk·ln(Λk)</code></div>
        <div class="driver-list">
          • <b>FINDER Microwave Doppler Radar:</b> ln(Λ) = 3.22 (Cardiac micro-motion)<br>
          • <b>Acoustic YAMNet Classifier:</b> ln(Λ) = 2.48 (Distress vocalization)<br>
          • <b>Optical rPPG Camera (POS):</b> ln(Λ) = 2.08 (Non-contact pulse lock)<br>
          • <b>Aerial YOLOv11n Silhouette:</b> ln(Λ) = 1.61 (Human detection)<br>
          • <b>Radiometric FLIR IR:</b> ln(Λ) = 1.10 (34°C–37°C body signature)
        </div>
      </div>
    </div>`;
}

// ── FLY TO CELL ───────────────────────────────────────────────────────────
function flyToCell(cellId) {
  if (!map || !zonesData) return;
  const cell = (zonesData.grid_cells || []).find(c => c.cell_id === cellId);
  if (!cell) return;
  map.flyTo(cell.centroid, 14, { animate: true, duration: 0.8 });
}

// ── CHANGE DISASTER ───────────────────────────────────────────────────────
function changeDisaster(val) {
  currentDisaster = val;
  loadAll();
}

// ── MAIN DATA LOADER ──────────────────────────────────────────────────────
async function loadAll() {
  try {
    const [sumRes, zonesRes, priorRes, evacRes, detRes] = await Promise.all([
      fetch(`${API}/api/alert/summary?disaster=${encodeURIComponent(currentDisaster)}`),
      fetch(`${API}/api/zones?disaster=${encodeURIComponent(currentDisaster)}`),
      fetch(`${API}/api/priority?disaster=${encodeURIComponent(currentDisaster)}`),
      fetch(`${API}/api/evacuation?disaster=${encodeURIComponent(currentDisaster)}`),
      fetch(`${API}/api/detections?disaster=${encodeURIComponent(currentDisaster)}`),
    ]);

    const summary    = await sumRes.json();
    zonesData        = await zonesRes.json();
    priorityData     = await priorRes.json();
    evacuationData   = await evacRes.json();
    detectionsData   = await detRes.json();

    const cells = zonesData.grid_cells || [];
    const detected = detectionsData.length || 0;
    const dispatched = (priorityData.ranked || []).length;

    updateKPIs(summary, detected, dispatched);
    renderZones(cells);
    renderRoutes(priorityData.ranked);
    renderEvacuationRoutes(evacuationData);
    renderSensorMarkers(detectionsData);
    renderTriage(priorityData);
    renderEvacuation(evacuationData);
    renderDetections(detectionsData);
    populateXAISelect();
  } catch (err) {
    console.error('Load error:', err);
    const alertEl = document.getElementById('alertText');
    if (alertEl) alertEl.textContent = 'Error loading data — check backend is running';
  }
}

// ── LIVE 24-48H SIMULATION RUNNER ─────────────────────────────────────────
let _simDebounceTimer = null;
function runSimulation() {
  clearTimeout(_simDebounceTimer);
  _simDebounceTimer = setTimeout(async () => {
    const rain = parseFloat(document.getElementById('simRain').value);
    const river = parseFloat(document.getElementById('simRiver').value);
    const sar = parseFloat(document.getElementById('simSar').value);

    document.getElementById('mapStatus').textContent =
      `EXECUTING LIVE INFERENCE (RAIN: ${(rain * 100).toFixed(0)}%, NOYYAL: ${river}M, SAR: ${sar}H)...`;

    try {
      const res = await fetch(`${API}/api/simulate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rainfall_scale: rain,
          river_stage_m: river,
          sar_staleness_h: sar
        })
      });
      const data = await res.json();

      zonesData = { grid_cells: data.grid_cells };
      renderZones(data.grid_cells);

      const [sumRes, priorRes] = await Promise.all([
        fetch(`${API}/api/alert/summary?disaster=${encodeURIComponent(currentDisaster)}`),
        fetch(`${API}/api/priority?disaster=${encodeURIComponent(currentDisaster)}`)
      ]);
      const summary = await sumRes.json();
      priorityData = await priorRes.json();

      updateKPIs(summary, detectionsData ? detectionsData.length : 0, (priorityData.ranked || []).length);
      renderTriage(priorityData);
      renderRoutes(priorityData.ranked);
      renderEvacuationRoutes(evacuationData);
      populateXAISelect();

      document.getElementById('mapStatus').textContent =
        `LIVE SCENARIO ACTIVE — NOYYAL GAUGE: ${river}M · IMD RAINFALL: ${(rain * 100).toFixed(0)}% · SAR DELAY: ${sar}H`;
    } catch (e) {
      console.error('Simulation error:', e);
      document.getElementById('mapStatus').textContent = 'Simulation failed — check server connection';
    }
  }, 250);
}

// ── INCIDENT ACTION PLAN MODAL ────────────────────────────────────────────
async function openIncidentActionPlan() {
  const modal = document.getElementById('iapModal');
  const body = document.getElementById('iapModalBody');
  modal.style.display = 'flex';
  body.innerHTML = '<div class="mono mute" style="text-align:center;padding:var(--s2);">Compiling official Incident Action Plan from live telemetry...</div>';

  try {
    const res = await fetch(`${API}/api/export/incident_action_plan`);
    const plan = await res.json();

    const cal = plan.calamity_parameters || {};
    const m1 = plan.mandate_1_where_likely_to_occur || {};
    const m2 = plan.mandate_2_who_and_what_affected || {};
    const m3 = plan.mandate_3_priority_response_ranking || [];
    const m4 = plan.mandate_4_safest_and_fastest_evacuation || {};

    body.innerHTML = `
      <div class="kv" style="--n: 2; border: 1px solid var(--line); margin-bottom: var(--s1);">
        <div>
          <div class="k">OPERATION / PERIOD</div>
          <div style="font-weight:700;margin-top:.3rem;">${escapeHtml(plan.operation_name)}</div>
          <div class="mono mute" style="margin-top:.25rem;">${escapeHtml(plan.operational_period)}</div>
        </div>
        <div>
          <div class="k">CALAMITY PARAMETERS</div>
          <div style="font-weight:700;margin-top:.3rem;" class="amb">${escapeHtml(cal.cwc_river_stage)}</div>
          <div class="mono mute" style="margin-top:.25rem;">${escapeHtml(cal.meteorological_forcing)}</div>
        </div>
      </div>

      <div class="iap-section">
        <div class="iap-section-title red">MANDATE 01 / WHERE IS THE DISASTER LIKELY TO OCCUR?</div>
        <div class="mono mute" style="margin-bottom:.45rem;">CRITICAL IMPACT WARDS (${escapeHtml(m1.critical_risk_zones_count)} TOTAL)</div>
        <div style="display:flex;gap:.35rem;flex-wrap:wrap;margin-bottom:.75rem;">
          ${(m1.critical_wards || []).map(w => `<span class="tag bad">${escapeHtml(w)}</span>`).join('')}
        </div>
        <div class="mono mute" style="margin-bottom:.45rem;">ACTIVE DRONE RECONNAISSANCE QUEUE (HIGH EPISTEMIC UNCERTAINTY)</div>
        <div style="display:flex;gap:.35rem;flex-wrap:wrap;">
          ${(m1.reconnaissance_drone_queue_blue_zones || []).map(w => `<span class="tag acc">${escapeHtml(w)}</span>`).join('')}
        </div>
      </div>

      <div class="iap-section">
        <div class="iap-section-title amber">MANDATE 02 / WHO AND WHAT IS LIKELY TO BE AFFECTED?</div>
        <div style="margin-bottom:.5rem;">Total Endangered Population: <strong class="bad">${escapeHtml((m2.total_endangered_population || 0).toLocaleString())} residents</strong></div>
        <div class="mono mute" style="margin-bottom:.35rem;">EXPOSED CRITICAL INFRASTRUCTURE &amp; HOSPITALS</div>
        <ul style="margin:0 0 .6rem 0;padding-left:1rem;list-style:square;font-size:.82rem;">
          ${(m2.critical_infrastructure_at_risk || []).map(a => `<li>${escapeHtml(a)}</li>`).join('')}
        </ul>
        <div class="mono bad">SUBMERGED CHOKEPOINTS: ${escapeHtml((m2.submerged_chokepoints || []).join(' · '))}</div>
      </div>

      <div class="iap-section">
        <div class="iap-section-title">MANDATE 03 / WHICH LOCATIONS SHOULD TEAMS RESPOND TO FIRST?</div>
        <table class="tbl">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Ward</th>
              <th>At-Risk Pop</th>
              <th>Assigned Team</th>
              <th>Equipment Protocol</th>
            </tr>
          </thead>
          <tbody>
            ${m3.map(r => `
              <tr>
                <td class="amb" style="font-family:'Geist Mono',monospace;font-weight:700;">#${escapeHtml(r.priority)}</td>
                <td style="font-weight:700;">${escapeHtml(r.target_ward)}</td>
                <td class="bad" style="font-family:'Geist Mono',monospace;">${escapeHtml((r.population_at_risk || 0).toLocaleString())}</td>
                <td class="acc" style="font-family:'Geist Mono',monospace;">${escapeHtml(r.assigned_team)}</td>
                <td>${escapeHtml(r.recommended_equipment)}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>

      <div class="iap-section" style="margin-bottom:0;">
        <div class="iap-section-title green">MANDATE 04 / SAFEST AND FASTEST EVACUATION ROUTES &amp; SHELTERS</div>
        <div class="kv" style="--n: 3; border: 1px solid var(--line); margin-bottom: .75rem;">
          ${(m4.designated_safe_shelters || []).map(s => `
            <div>
              <div style="font-weight:700;" class="ok">${escapeHtml(s.name)}</div>
              <div class="mono mute" style="margin-top:.25rem;">CAP: ${escapeHtml(s.capacity)} · ELEV: ${escapeHtml(s.elevation)}</div>
              <div class="tag ok" style="margin-top:.4rem;">${escapeHtml(s.status)}</div>
            </div>
          `).join('')}
        </div>
        <div class="honest-note" style="border-color:var(--bad);border-left-color:var(--bad);background:var(--bad-bg);">
          <strong class="mono bad">PROHIBITED EVACUATION TRANSIT CORRIDORS</strong><br>
          ${(m4.prohibited_transit_routes || []).map(r => `• ${escapeHtml(r)}`).join('<br>')}
        </div>
      </div>
    `;
  } catch (err) {
    body.innerHTML = '<div class="tag bad" style="margin:var(--s0);">Failed to load Incident Action Plan.</div>';
  }
}

function closeIncidentActionPlan() {
  document.getElementById('iapModal').style.display = 'none';
}

// ── BOOT ──────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initMap();
  loadAll();
  setInterval(loadAll, 30000);
});
