(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const data = JSON.parse(byId("survey-data").textContent);
  const map = L.map("map", {preferCanvas: true, zoomSnap: 0.5, minZoom: 3, maxZoom: 21});
  const latLng = ([lon, lat]) => [lat, lon];
  const attribute = '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a>';
  map.attributionControl.setPrefix(false);
  map.attributionControl.addAttribution(attribute);
  L.control.scale({position: "bottomright", imperial: false}).addTo(map);

  const context = (kind) => data.context.features.filter((feature) => feature.properties.kind === kind);
  const mainRoad = (feature) => feature.properties.priority >= 6;
  const roadWidth = (feature) => mainRoad(feature) ? 9 : 3.5;
  const street = L.layerGroup([
    L.geoJSON(context("green"), {style: {color: "#a7d2bc", weight: 1, fillColor: "#c2e3cd", fillOpacity: 0.8}}),
    L.geoJSON(context("water"), {style: {color: "#85c7db", weight: 1, fillColor: "#a4daeb", fillOpacity: 0.8}}),
    L.geoJSON(context("waterway"), {style: {color: "#82c6dc", weight: 2}}),
    L.geoJSON(context("building"), {style: {color: "#cdd5d7", weight: 0.6, fillColor: "#dde4e6", fillOpacity: 0.7}}),
    L.geoJSON(context("road"), {style: (f) => ({color: mainRoad(f) ? "#cebfa7" : "#d6dce0", weight: roadWidth(f) + 1.6})}),
    L.geoJSON(context("road"), {style: (f) => ({color: mainRoad(f) ? "#ffe5af" : "#fff", weight: roadWidth(f)})}),
  ]).addTo(map);
  const streetLabels = L.layerGroup().addTo(map);
  const labelCandidates = [
    ...context("locality"),
    ...context("landmark").filter((f) => f.geometry.type === "Point"),
    ...context("road").filter((f) => f.properties.name && f.geometry.type === "LineString"),
    ...data.places.map((place) => ({
      geometry: {type: "Point", coordinates: place.coordinates},
      properties: {kind: "locality", name: place.name, priority: 6},
    })),
  ].sort((a, b) => b.properties.priority - a.properties.priority);

  const node = (tag, value) => {
    const el = document.createElement(tag);
    if (value !== undefined) el.textContent = value;
    return el;
  };
  function updateStreetLabels() {
    streetLabels.clearLayers();
    if (!map.hasLayer(streetLabels)) return;
    const placed = [];
    const names = new Set();
    const bounds = map.getBounds();
    const viewport = L.bounds(map.containerPointToLayerPoint([0,0]), map.containerPointToLayerPoint(map.getSize()));
    for (const feature of labelCandidates) {
      const {kind, name, priority} = feature.properties;
      if (!name || names.has(name) || (kind === "road" && priority < 6 && map.getZoom() < 15.5)) continue;
      const path = feature.geometry.coordinates;
      let location = latLng(kind === "road" ? path[Math.floor(path.length / 2)] : path);
      if (kind === "road") {
        // Long highways can cross the viewport with their midpoint far outside it.
        for (let i = 1; i < path.length; i++) {
          const segment = L.LineUtil.clipSegment(map.latLngToLayerPoint(latLng(path[i-1])),
            map.latLngToLayerPoint(latLng(path[i])), viewport);
          if (segment) {
            location = map.layerPointToLatLng(segment[0].add(segment[1]).divideBy(2));
            break;
          }
        }
      }
      if (!bounds.contains(location)) continue;
      const pixel = map.latLngToContainerPoint(location);
      if (kind === "road") {
        pixel.y += pixel.y > map.getSize().y / 2 ? -24 : 24;
        pixel.x = Math.min(map.getSize().x - 90, Math.max(90, pixel.x));
        location = map.containerPointToLatLng(pixel);
      }
      const extent = Math.max(48, name.length * 7);
      if (placed.some((other) => Math.abs(pixel.x - other.x) < (extent + other.width) / 2 + 10
          && Math.abs(pixel.y - other.y) < 24)) continue;
      const text = node("span", name);
      const icon = L.divIcon({className: kind === "locality" ? "map-label locality" : "map-label",
        html: text, iconSize: [extent, 16], iconAnchor: [extent / 2, 8]});
      L.marker(location, {icon, interactive: false, keyboard: false}).addTo(streetLabels);
      placed.push({x: pixel.x, y: pixel.y, width: extent});
      names.add(name);
      if (placed.length >= 26) break;
    }
  }

  const satelliteButton = byId("satellite");
  satelliteButton.hidden = !data.satellite;
  const satellite = data.satellite
    ? L.tileLayer(data.satellite, {attribution: "Locally configured satellite imagery", maxNativeZoom: 18, maxZoom: 21})
    : null;
  function setBasemap(useSatellite) {
    if (useSatellite && !satellite) return;
    byId("street").setAttribute("aria-pressed", String(!useSatellite));
    satelliteButton.setAttribute("aria-pressed", String(useSatellite));
    if (useSatellite) {
      street.remove();
      streetLabels.remove();
      satellite.addTo(map);
    } else {
      if (satellite) satellite.remove();
      street.addTo(map);
      streetLabels.addTo(map);
      updateStreetLabels();
    }
  }
  byId("street").addEventListener("click", () => setBasemap(false));
  satelliteButton.addEventListener("click", () => setBasemap(true));
  if (satellite) satellite.on("tileerror", () => {
    setBasemap(false);
    byId("route-info").textContent = "Satellite tiles unavailable; showing streets.";
  });

  function formatTime(seconds) {
    const whole = Math.floor(seconds);
    return [Math.floor(whole / 60), whole % 60].map((part) => String(part).padStart(2, "0")).join(":");
  }
  function pointOnLeg(feature, fraction) {
    const coordinates = feature.geometry.coordinates;
    const distances = feature.properties.cumulative;
    const distance = distances[distances.length - 1] * Math.max(0, Math.min(1, fraction));
    const end = distances.findIndex((value, i) => i > 0 && value >= distance);
    if (end < 0) return {coordinate: coordinates[coordinates.length - 1], index: coordinates.length - 1};
    const span = distances[end] - distances[end - 1];
    const ratio = span ? (distance - distances[end - 1]) / span : 0;
    const a = coordinates[end - 1], b = coordinates[end];
    return {coordinate: [a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio], index: end};
  }
  const match = L.layerGroup([
    L.geoJSON(data.matched, {style: {color: "#fff", opacity: 0.98, weight: 10, lineCap: "round", lineJoin: "round"}}),
    L.geoJSON(data.matched, {style: {color: "#0064d2", opacity: 1, weight: 6, lineCap: "round", lineJoin: "round"}}),
  ]).addTo(map);
  data.matched.features.forEach((feature, index) => {
    if (index % 2 !== 0 || feature.properties.distance < 18) return;
    const point = pointOnLeg(feature, 0.56);
    const coordinates = feature.geometry.coordinates;
    const a = coordinates[point.index - 1], b = coordinates[point.index];
    const angle = Math.atan2(a[1] - b[1], (b[0] - a[0]) * Math.cos(point.coordinate[1] * Math.PI / 180)) * 180 / Math.PI;
    const arrow = node("span", "›");
    arrow.style.display = "block";
    arrow.style.transform = `rotate(${angle}deg)`;
    const icon = L.divIcon({className: "route-arrow", html: arrow, iconSize: [15, 15], iconAnchor: [7, 7]});
    L.marker(latLng(point.coordinate), {icon, interactive: false, keyboard: false}).addTo(match);
  });
  const raw = L.geoJSON(data.raw, {
    filter: (f) => f.geometry.type === "LineString" || f.properties.flagged,
    style: {color: "#b23b42", weight: 3, opacity: 0.9, dashArray: "5 6"},
    pointToLayer: (f, location) => L.circleMarker(location, {radius: 4, color: "#b23b42"})
      .bindTooltip(node("span", `Flagged GPS fix · ${formatTime(f.properties.time)}`)),
  });
  const rawControl = byId("raw-toggle");
  const matchedControl = byId("matched-toggle");
  const hasMatch = data.matched.features.length > 0 || data.stationary.length > 0;
  const gpsLegs = data.raw.features.filter(f => f.geometry.type === "LineString");
  const missing = gpsLegs.filter(({properties: p}) =>
    !data.matched.features.some(({properties: m}) => m.start <= p.start && m.end >= p.end)
    && !data.stationary.some(([s,e]) => s <= p.start && e >= p.end));
  const playable = hasMatch || gpsLegs.length > 0;
  if (missing.length) {
    L.geoJSON(missing, {style: {color:"#1667bd",weight:5,dashArray:"8 6"}}).addTo(map);
    byId("route-info").textContent = "Dashed blue · GPS estimate";
  }
  if (!hasMatch) {
    matchedControl.parentElement.hidden = true;
    rawControl.parentElement.hidden = true;
  }
  if (!playable) byId("route-info").textContent = "Playback requires two reliable GPS fixes within 45 seconds.";
  rawControl.addEventListener("change", () => rawControl.checked ? raw.addTo(map) : raw.remove());
  matchedControl.addEventListener("change", () => matchedControl.checked ? match.addTo(map) : match.remove());

  function endpoint(item, title, color) {
    const tag = node("div");
    tag.className = "endpoint";
    tag.style.setProperty("--endpoint-color", color);
    tag.append(node("b", title), node("i"));
    const icon = L.divIcon({className: "", html: tag, iconSize: [54, 35], iconAnchor: [27, 31]});
    const coordinates = item.coordinates.map((value) => value.toFixed(5));
    L.marker(latLng(item.coordinates), {icon, title}).bindTooltip(
      node("span", [item.place && `Near ${item.place}`, `${coordinates[1]}°, ${coordinates[0]}°`].filter(Boolean).join(" · ")),
    ).addTo(map);
  }
  endpoint(data.start, "START", "#177443");
  endpoint(data.finish, "END", "#b32e41");
  const bounds = L.latLngBounds(data.raw.features
    .filter((feature) => feature.geometry.type === "Point" && !feature.properties.flagged)
    .map((feature) => latLng(feature.geometry.coordinates)));
  data.matched.features.forEach((feature) => feature.geometry.coordinates.forEach((coordinate) => bounds.extend(latLng(coordinate))));
  function fitRoute() {
    if (bounds.isValid()) map.fitBounds(bounds.pad(0.12), {paddingTopLeft: [20, 26], paddingBottomRight: [20, 30], maxZoom: 17, animate: false});
    else map.setView(latLng(data.start.coordinates), 16);
  }
  map.on("moveend zoomend", updateStreetLabels);
  fitRoute();
  byId("reset").addEventListener("click", fitRoute);
  byId("fullscreen").addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await byId("survey").requestFullscreen();
    } catch {
      byId("route-info").textContent = "Fullscreen is unavailable in this browser view.";
    }
  });
  document.addEventListener("fullscreenchange", () => {
    byId("fullscreen").textContent = document.fullscreenElement ? "Exit fullscreen" : "Fullscreen";
    map.invalidateSize();
    fitRoute();
  });

  const categories = new Map(data.categories.map((category) => [category.name, category]));
  const filters = new Map();
  const cluster = L.markerClusterGroup({
    maxClusterRadius: 36,
    iconCreateFunction(group) {
      const text = node("div", group.getChildCount());
      text.className = "cluster";
      return L.divIcon({html: text, className: "", iconSize: [31, 31]});
    },
  }).addTo(map);
  function assetPosition(feature) {
    const [longitude, latitude] = feature.geometry.coordinates;
    const {side, heading} = feature.properties;
    if (!heading || side === "unknown") return [latitude, longitude];
    const sideOffset = (side === "left" ? -1 : 1) * 11 / 111320;
    return [latitude - sideOffset * heading[0], longitude + sideOffset * heading[1] / Math.cos(latitude * Math.PI / 180)];
  }
  function assetMarker(feature) {
    const category = categories.get(feature.properties.category);
    const pin = node("div");
    pin.className = "pin";
    pin.style.setProperty("--pin-color", category.color);
    const iconImage = node("img");
    iconImage.src = category.icon;
    iconImage.alt = "";
    pin.append(iconImage);
    const icon = L.divIcon({className: "", html: pin, iconSize: [26, 31], iconAnchor: [13, 25]});
    return L.marker(assetPosition(feature), {icon, title: feature.properties.id})
      .on("click", () => selectAsset(feature));
  }
  const assets = data.assets.features.map((feature) => ({feature, marker: assetMarker(feature)}));
  for (const category of categories.values()) {
    const categoryAssets = assets.filter(({feature}) => feature.properties.category === category.name);
    const control = node("input");
    control.type = "checkbox";
    control.checked = true;
    control.setAttribute("aria-label", category.name);
    control.disabled = categoryAssets.length === 0;
    const label = node("label");
    const icon = node("img");
    icon.src = category.icon;
    icon.alt = "";
    label.append(control, icon, node("span", `${category.name} (${categoryAssets.length})`));
    byId("categories").append(label);
    filters.set(category.name, control);
    control.addEventListener("change", rebuildAssetLayer);
  }

  function rebuildAssetLayer() {
    cluster.clearLayers();
    cluster.addLayers(assets.filter(({feature}) => filters.get(feature.properties.category).checked).map(({marker}) => marker));
    searchAssets();
  }
  function searchAssets() {
    const input = byId("asset-search").value.trim().toLowerCase();
    byId("search-results").replaceChildren();
    if (!input) return;
    const matching = assets.filter(({feature: {properties: p}}) =>
      filters.get(p.category).checked && `${p.id} ${p.category}`.toLowerCase().includes(input));
    for (const {feature, marker} of matching.slice(0, 12)) {
      const result = node("button", `${feature.properties.id} · ${feature.properties.category}`);
      result.type = "button";
      result.addEventListener("click", () => {
        selectAsset(feature);
        cluster.zoomToShowLayer(marker, () => marker.setZIndexOffset(500));
      });
      byId("search-results").append(result);
    }
    if (matching.length === 0) byId("search-results").append(node("p", "No matching assets in the selected layers."));
  }
  byId("asset-search").addEventListener("input", searchAssets);

  function selectAsset(feature) {
    const asset = byId("asset");
    const p = feature.properties, [lon, lat] = feature.geometry.coordinates;
    const panel = node("div");
    panel.className = "selected";
    if (p.evidence) {
      const image = node("img");
      image.src = p.evidence;
      image.alt = `Dashcam evidence for ${p.id}`;
      panel.append(image);
    }
    const text = node("div");
    const method = p.method + (p.side === "unknown" ? "" : ` · ${p.side} of travel`);
    text.append(node("strong", `${p.id} · ${p.category}`),
      node("p", `${Math.round(p.confidence * 100)}% confidence · Time ${formatTime(p.time)}`),
      node("p", `${lat.toFixed(5)}°, ${lon.toFixed(5)}°`), node("p", method));
    if (p.evidence) text.append(node("p", `Evidence frame ${formatTime(p.evidenceTime)}`));
    const seek = node("button", video ? "View video frame" : "Seek to asset");
    seek.type = "button";
    seek.addEventListener("click", () => {
      pause();
      changeTime(video ? p.evidenceTime : p.time);
      if (video) video.currentTime = p.evidenceTime;
    });
    text.append(seek);
    panel.append(text);
    asset.replaceChildren(node("h2", "Selected asset"), panel);
  }

  let video = null;
  try { video = window.parent.document.querySelector("video"); } catch { /* Isolated embeds can play the map alone. */ }
  const sync = byId("sync");
  byId("sync-label").hidden = !video;
  const seek = byId("seek");
  seek.max = data.duration;
  const follow = byId("follow");
  const play = byId("play");
  play.disabled = !playable;
  seek.disabled = !playable;
  const vehicle = L.marker([0, 0], {interactive: false, zIndexOffset: 1000,
    icon: L.divIcon({className: "", html: '<div class="vehicle"></div>', iconSize: [16, 16], iconAnchor: [8, 8]})});
  const orderedLegs = data.matched.features.slice().sort((a, b) => a.properties.start - b.properties.start);
  let positionTime = 0, frame = 0, playing = false, lastTick = 0;

  function lastAtOrBefore(items, time, value) {
    let low = 0, high = items.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (value(items[middle]) <= time) low = middle + 1;
      else high = middle;
    }
    return items[low - 1];
  }
  function renderTime() {
    seek.value = positionTime;
    byId("time").textContent = `${formatTime(positionTime)} / ${formatTime(data.duration)}`;
    const speed = lastAtOrBefore(data.speeds, positionTime, (sample) => sample[0]);
    byId("vehicle-speed").textContent = speed && positionTime - speed[0] <= 6 ? `${speed[1]} km/h` : "— km/h";
    const leg = lastAtOrBefore(orderedLegs, positionTime, (item) => item.properties.start);
    const stationary = lastAtOrBefore(data.stationary, positionTime, (item) => item[0]);
    let coordinate = null;
    if (leg && positionTime <= leg.properties.end) {
      const {start, end} = leg.properties;
      coordinate = pointOnLeg(leg, (positionTime - start) / Math.max(0.0001, end - start)).coordinate;
    } else if (stationary && positionTime <= stationary[1]) {
      coordinate = stationary[2];
    }
    if (!coordinate) {
      const gps = lastAtOrBefore(gpsLegs, positionTime, f => f.properties.start);
      if (gps && positionTime <= gps.properties.end) {
        const {start, end} = gps.properties;
        coordinate = pointOnLeg(gps, (positionTime-start)/(end-start)).coordinate;
      }
    }
    if (!coordinate) {
      if (playable) byId("route-info").textContent = "No reliable GPS at this timestamp";
      vehicle.remove();
      return;
    }
    byId("route-info").textContent = missing.length ? "Dashed blue · GPS estimate" : "";
    vehicle.setLatLng(latLng(coordinate));
    if (!map.hasLayer(vehicle)) vehicle.addTo(map);
    vehicle.getElement().querySelector(".vehicle").classList.toggle("moving", playing);
    if (follow.checked) map.panInside(vehicle.getLatLng(), {padding: [70, 55], animate: false});
  }
  function changeTime(value) {
    positionTime = Math.max(0, Math.min(data.duration, value));
    if (sync.checked && video && Math.abs(video.currentTime - positionTime) > 0.08) video.currentTime = positionTime;
    renderTime();
  }
  function pause() {
    cancelAnimationFrame(frame);
    if (sync.checked && video) video.pause();
    playing = false;
    play.textContent = "Play";
    renderTime();
  }
  function tick(now) {
    const rate = Number(byId("rate").value);
    if (sync.checked && video && !video.paused) positionTime = Math.min(video.currentTime, data.duration);
    else positionTime = Math.min(positionTime + (now - lastTick) * rate / 1000, data.duration);
    lastTick = now;
    renderTime();
    if (positionTime >= data.duration) pause();
    else if (playing) frame = requestAnimationFrame(tick);
  }
  play.addEventListener("click", () => {
    if (playing) {
      pause();
      return;
    }
    const firstFix = Math.min(gpsLegs[0]?.properties.start ?? Infinity,
      orderedLegs[0]?.properties.start ?? Infinity, data.stationary[0]?.[0] ?? Infinity);
    if (positionTime >= data.duration || positionTime < firstFix) changeTime(firstFix);
    playing = true;
    play.textContent = "Pause";
    lastTick = performance.now();
    if (sync.checked && video) {
      video.currentTime = positionTime;
      video.playbackRate = Number(byId("rate").value);
      video.play().catch(() => { sync.checked = false; });
    }
    frame = requestAnimationFrame(tick);
  });
  seek.addEventListener("input", () => changeTime(Number(seek.value)));
  byId("rate").addEventListener("change", () => {
    if (sync.checked && video) video.playbackRate = Number(byId("rate").value);
  });
  if (video) {
    sync.addEventListener("change", () => {
      pause();
      if (sync.checked) changeTime(video.currentTime);
    });
    video.addEventListener("timeupdate", () => {
      if (sync.checked && !playing) {
        positionTime = Math.min(data.duration, video.currentTime);
        renderTime();
      }
    });
  }
  rebuildAssetLayer();
  renderTime();
})();
