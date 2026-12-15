import errno
import hmac
import json
import queue
import math
import os
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml
from PIL import Image
from sim.f110_sim.envs.web_renderer_ws import WebRendererSocketHub
from utilities.map_scale import scale_map_metadata
from utilities.state_utilities import POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX


def _is_client_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, BrokenPipeError):
        return True
    if isinstance(exc, ConnectionResetError):
        return True
    if isinstance(exc, OSError) and exc.errno in (errno.EPIPE, errno.ECONNRESET):
        return True
    return False


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """HTTP server that ignores client disconnects during response writes."""

    def handle_error(self, request, client_address):
        if _is_client_disconnect(sys.exc_info()[1]):
            return
        super().handle_error(request, client_address)


HTML_PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>F1TENTH Web Renderer</title>
  <style>
    html, body { margin: 0; height: 100%; background: #091f56; color: #fff; font-family: sans-serif; }
    #root { display: grid; grid-template-rows: 72px 1fr; height: 100%; }
    #topbar { display: flex; align-items: center; gap: 16px; padding: 0 12px; background: #0d2f7b; }
    #status { font-size: 14px; opacity: 0.95; white-space: pre-line; }
    #controls { display: flex; align-items: center; gap: 14px; margin-left: auto; font-size: 13px; }
    #controls label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }
    #controls { flex-wrap: wrap; }
    #toggle-follow {
      border: 1px solid rgba(255, 255, 255, 0.45);
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.08);
      color: #fff;
      padding: 6px 10px;
      font-size: 13px;
      cursor: pointer;
      user-select: none;
      white-space: nowrap;
    }
    #toggle-follow.active { background: #ac61b9; border-color: #d9b3e8; }
    canvas {
      width: 100%; height: 100%; display: block; background: #092057;
      touch-action: none;
      -webkit-user-select: none;
      user-select: none;
    }
    #plot-panel {
      position: fixed;
      right: 14px;
      bottom: 14px;
      width: 540px;
      height: 360px;
      min-width: 420px;
      min-height: 280px;
      max-width: 92vw;
      max-height: 85vh;
      resize: both;
      overflow: hidden;
      border: 1px solid rgba(255, 255, 255, 0.35);
      border-radius: 8px;
      background: rgba(4, 12, 38, 0.88);
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
      pointer-events: auto;
      display: none;
    }
    #plot-canvas { width: 100%; height: 100%; display: block; border-radius: 8px; }
  </style>
</head>
<body>
  <div id="root">
    <div id="topbar">
      <strong>F1TENTH Web Renderer</strong>
      <span id="status">Connecting...</span>
      <div id="controls">
        <button id="toggle-follow" type="button" class="active" aria-pressed="true">Following car</button>
        <label><input id="toggle-map" type="checkbox" checked />Show Map</label>
        <label><input id="toggle-history" type="checkbox" />Show position history</label>
        <label><input id="toggle-track-borders" type="checkbox" checked />Show track borders</label>
        <label><input id="toggle-car-info" type="checkbox" />Show car state info</label>
        <label><input id="toggle-control-plots" type="checkbox" />Show control plots</label>
      </div>
    </div>
    <canvas id="view"></canvas>
  </div>
  <div id="plot-panel">
    <canvas id="plot-canvas"></canvas>
  </div>
  <script>
    const canvas = document.getElementById("view");
    const ctx = canvas.getContext("2d");
    const plotPanelEl = document.getElementById("plot-panel");
    const plotCanvas = document.getElementById("plot-canvas");
    const plotCtx = plotCanvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const toggleMapEl = document.getElementById("toggle-map");
    const toggleHistoryEl = document.getElementById("toggle-history");
    const toggleTrackBordersEl = document.getElementById("toggle-track-borders");
    const toggleCarInfoEl = document.getElementById("toggle-car-info");
    const toggleControlPlotsEl = document.getElementById("toggle-control-plots");
    let mapMeta = null;
    let mapImg = null;
    let latest = null;
    let latestSimulationTime = 0.0;
    let latestSimAtPoll = 0.0;
    let latestPollWallTimeS = 0.0;
    let prevPollSimTime = null;
    let prevPollWallTimeS = null;
    let simTimeRate = 1.0; // simulated seconds per wall second
    let observedFetchIntervalS = 0.1;
    let lastFetchCompleteWallS = null;
    let lastFrameId = 0;
    let staticOverlay = {};
    let frameBuffer = [];
    let playbackSimTime = null;
    let lastDrawWallTimeS = null;
    let cameraFollowEgo = true;
    let cameraCenter = null;
    const BUFFER_WINDOW_S = 2.5;
    const TARGET_BUFFER_DELAY_S = 0.5;
    const MIN_BUFFER_DELAY_S = 0.35;
    const HISTORY_POLL_MS = 100;
    const REQUEST_OVERLAP_FRAMES = 12;
    const MAX_INFLIGHT_FETCHES = 2;
    let inflightFetches = 0;
    let clientSessionId = null;
    let zoom = 60.0; // pixels per meter
    let carLengthM = 0.58;
    let carWidthM = 0.31;
    let opponentCarLengthM = carLengthM;
    let opponentCarWidthM = carWidthM;
    const ZOOM_MIN = 15.0;
    const ZOOM_MAX = 300.0;
    const ZOOM_FACTOR = 1.15;
    let isDragging = false;
    let dragLastX = 0.0;
    let dragLastY = 0.0;
    let dragMovedPx = 0.0;
    let isPinching = false;
    let pinchStartDist = 0.0;
    let pinchStartZoom = 60.0;
    const DOUBLE_TAP_MS = 350;
    const DOUBLE_TAP_DIST_PX = 28;
    let lastTapTime = 0.0;
    let lastTapX = 0.0;
    let lastTapY = 0.0;
    const viewerId = `viewer-${Date.now()}-${Math.floor(Math.random() * 1e9)}`;
    let showMap = true;
    let showPositionHistory = false;
    let showTrackBorders = true;
    let showCarStateInfo = false;
    let showControlPlots = false;
    let browserPositionHistory = [];
    let browserHistoryLastFrameId = 0;
    const MAX_BROWSER_HISTORY_POINTS = 20000;
    const CONTROL_PLOT_WINDOW_S = 10.0;
    const CONTROL_PLOT_MAX_SAMPLES = 900;
    const CONTROL_ANGULAR_KEY = "0: angular_control";
    const CONTROL_TRANSLATIONAL_KEY = "1: translational_control";
    const CONTROL_PLOT_COLORS = {
      angular: "rgb(255, 179, 71)",
      translational: "rgb(118, 215, 196)"
    };
    let controlPlotSeries = {};
    let controlPlotKeys = [CONTROL_ANGULAR_KEY, CONTROL_TRANSLATIONAL_KEY];

    function resizeCanvas() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      resizePlotCanvas();
    }

    function resizePlotCanvas() {
      const dpr = window.devicePixelRatio || 1;
      const rect = plotCanvas.getBoundingClientRect();
      plotCanvas.width = Math.max(1, Math.floor(rect.width * dpr));
      plotCanvas.height = Math.max(1, Math.floor(rect.height * dpr));
      plotCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function worldToScreen(x, y, cx, cy) {
      const w = canvas.getBoundingClientRect().width;
      const h = canvas.getBoundingClientRect().height;
      const sx = (x - cx) * zoom + 0.5 * w;
      const sy = h - ((y - cy) * zoom + 0.5 * h);
      return [sx, sy];
    }

    function screenToWorld(sx, sy, cx, cy) {
      const w = canvas.getBoundingClientRect().width;
      const h = canvas.getBoundingClientRect().height;
      const x = cx + (sx - 0.5 * w) / zoom;
      const y = cy + (0.5 * h - sy) / zoom;
      return [x, y];
    }

    function applyZoomAtScreen(factor, sx, sy) {
      if (cameraCenter === null && latest?.poses?.length > 0) {
        const ego = latest.poses[latest.ego_idx || 0];
        cameraCenter = [ego[0], ego[1]];
      }
      if (cameraCenter === null) {
        zoom = clamp(zoom * factor, ZOOM_MIN, ZOOM_MAX);
        return;
      }
      const cx = cameraCenter[0];
      const cy = cameraCenter[1];
      const [wx0, wy0] = screenToWorld(sx, sy, cx, cy);
      const newZoom = clamp(zoom * factor, ZOOM_MIN, ZOOM_MAX);
      if (Math.abs(newZoom - zoom) < 1e-6) return;
      zoom = newZoom;
      const [wx1, wy1] = screenToWorld(sx, sy, cx, cy);
      cameraCenter = [cx + wx0 - wx1, cy + wy0 - wy1];
    }

    function toggleCameraFollow() {
      cameraFollowEgo = !cameraFollowEgo;
      updateFollowButton();
    }

    function updateFollowButton() {
      const btn = document.getElementById("toggle-follow");
      if (!btn) return;
      btn.classList.toggle("active", cameraFollowEgo);
      btn.textContent = cameraFollowEgo ? "Following car" : "Free view";
      btn.setAttribute("aria-pressed", cameraFollowEgo ? "true" : "false");
      btn.title = cameraFollowEgo
        ? "Unlock view (double-tap track)"
        : "Lock view to car (double-tap track)";
    }

    function touchDistance(t0, t1) {
      const dx = t1.clientX - t0.clientX;
      const dy = t1.clientY - t0.clientY;
      return Math.hypot(dx, dy);
    }

    function handleDoubleTap(clientX, clientY) {
      const now = performance.now();
      const dt = now - lastTapTime;
      const dist = Math.hypot(clientX - lastTapX, clientY - lastTapY);
      if (dt > 0 && dt < DOUBLE_TAP_MS && dist < DOUBLE_TAP_DIST_PX) {
        toggleCameraFollow();
        lastTapTime = 0;
        return true;
      }
      lastTapTime = now;
      lastTapX = clientX;
      lastTapY = clientY;
      return false;
    }

    function clamp(v, lo, hi) {
      return Math.max(lo, Math.min(hi, v));
    }

    function rgb(color, fallback) {
      if (Array.isArray(color) && color.length >= 3) {
        return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
      }
      return fallback;
    }

    function parseNumeric(value) {
      if (typeof value === "number" && Number.isFinite(value)) return value;
      if (typeof value === "string") {
        const parsed = Number.parseFloat(value);
        if (Number.isFinite(parsed)) return parsed;
      }
      return null;
    }

    function normalizeLabelName(key) {
      const lowered = String(key || "").trim().toLowerCase();
      const withoutPrefix = lowered.replace(/^\\d+\\s*:\\s*/, "");
      return withoutPrefix;
    }

    function resolveControlKey(labels, preferredKey, containsText) {
      if (!labels || typeof labels !== "object") return null;
      if (parseNumeric(labels[preferredKey]) !== null) return preferredKey;
      for (const key of Object.keys(labels)) {
        if (parseNumeric(labels[key]) === null) continue;
        const norm = normalizeLabelName(key);
        if (norm.includes(containsText)) return key;
      }
      return null;
    }

    function updateControlPlotSeries(frame) {
      if (!frame) return;
      const labels = frame.web_overlay?.label_dict || {};
      const timeS = Number(frame.simulation_time || 0.0);
      const angularKey = resolveControlKey(labels, CONTROL_ANGULAR_KEY, "angular_control");
      const translationalKey = resolveControlKey(labels, CONTROL_TRANSLATIONAL_KEY, "translational_control");
      const nextKeys = [angularKey, translationalKey].filter((k) => !!k);
      if (nextKeys.length === 0) return;

      if (controlPlotKeys.join("|") !== nextKeys.join("|")) controlPlotSeries = {};
      controlPlotKeys = nextKeys;
      for (const key of controlPlotKeys) {
        const val = parseNumeric(labels[key]);
        if (val === null) continue;
        if (!Array.isArray(controlPlotSeries[key])) controlPlotSeries[key] = [];
        controlPlotSeries[key].push([timeS, val]);
        if (controlPlotSeries[key].length > CONTROL_PLOT_MAX_SAMPLES) {
          controlPlotSeries[key].splice(0, controlPlotSeries[key].length - CONTROL_PLOT_MAX_SAMPLES);
        }
      }
      const minTime = Math.max(0.0, timeS - CONTROL_PLOT_WINDOW_S);
      for (const key of controlPlotKeys) {
        const series = controlPlotSeries[key];
        if (!Array.isArray(series) || series.length === 0) continue;
        let cutIdx = 0;
        while (cutIdx < series.length - 1 && series[cutIdx][0] < minTime) {
          cutIdx += 1;
        }
        if (cutIdx > 0) series.splice(0, cutIdx);
      }
    }

    function drawControlPlots(frame) {
      const rect = plotCanvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      plotCtx.clearRect(0, 0, w, h);
      plotCtx.fillStyle = "rgba(4, 12, 38, 0.95)";
      plotCtx.fillRect(0, 0, w, h);
      if (!frame || controlPlotKeys.length === 0) {
        plotCtx.fillStyle = "rgba(255, 255, 255, 0.7)";
        plotCtx.font = "12px sans-serif";
        plotCtx.fillText("Waiting for angular/translational control data...", 14, 22);
        return;
      }

      const padLeft = 54;
      const padRight = 14;
      const padTop = 14;
      const padBottom = 26;
      const plotW = Math.max(1, w - padLeft - padRight);
      const plotH = Math.max(1, h - padTop - padBottom);
      const nowT = Number(frame.simulation_time || 0.0);
      const minT = Math.max(0.0, nowT - CONTROL_PLOT_WINDOW_S);
      const subplotGap = 12;
      const subplotCount = Math.max(1, controlPlotKeys.length);
      const subplotH = (plotH - subplotGap * (subplotCount - 1)) / subplotCount;

      function drawSubplot(key, index, color, title) {
        const y0 = padTop + index * (subplotH + subplotGap);
        const y1 = y0 + subplotH;
        const series = controlPlotSeries[key] || [];
        let yMin = Infinity;
        let yMax = -Infinity;
        for (const [t, v] of series) {
          if (t < minT) continue;
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
        if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
          yMin = -1.0;
          yMax = 1.0;
        }
        const span = Math.max(1e-3, yMax - yMin);
        const yPad = 0.14 * span;
        const plotMin = yMin - yPad;
        const plotMax = yMax + yPad;
        const plotSpan = Math.max(1e-3, plotMax - plotMin);

        plotCtx.strokeStyle = "rgba(255, 255, 255, 0.22)";
        plotCtx.lineWidth = 1;
        for (let j = 0; j <= 3; j++) {
          const gy = y0 + (j / 3) * subplotH;
          plotCtx.beginPath();
          plotCtx.moveTo(padLeft, gy);
          plotCtx.lineTo(padLeft + plotW, gy);
          plotCtx.stroke();
        }
        plotCtx.beginPath();
        plotCtx.moveTo(padLeft, y0);
        plotCtx.lineTo(padLeft, y1);
        plotCtx.lineTo(padLeft + plotW, y1);
        plotCtx.stroke();

        plotCtx.strokeStyle = color;
        plotCtx.lineWidth = 1.7;
        let drew = false;
        plotCtx.beginPath();
        for (const [t, v] of series) {
          if (t < minT) continue;
          const tx = (t - minT) / CONTROL_PLOT_WINDOW_S;
          const ty = (v - plotMin) / plotSpan;
          const x = padLeft + tx * plotW;
          const y = y0 + (1.0 - ty) * subplotH;
          if (!drew) {
            plotCtx.moveTo(x, y);
            drew = true;
          } else {
            plotCtx.lineTo(x, y);
          }
        }
        if (drew) plotCtx.stroke();

        plotCtx.fillStyle = "rgba(255, 255, 255, 0.78)";
        plotCtx.font = "11px sans-serif";
        plotCtx.fillText(plotMax.toFixed(3), 4, y0 + 10);
        plotCtx.fillText(plotMin.toFixed(3), 4, y1 - 2);
        plotCtx.fillStyle = color;
        plotCtx.fillText(title, padLeft + 6, y0 + 12);
      }

      const angularKey = controlPlotKeys.find((k) => normalizeLabelName(k).includes("angular_control"));
      const translationalKey = controlPlotKeys.find((k) => normalizeLabelName(k).includes("translational_control"));

      if (angularKey) {
        drawSubplot(angularKey, 0, CONTROL_PLOT_COLORS.angular, "angular_control");
      }
      if (translationalKey) {
        drawSubplot(
          translationalKey,
          angularKey ? 1 : 0,
          CONTROL_PLOT_COLORS.translational,
          "translational_control"
        );
      }

      plotCtx.fillStyle = "rgba(255, 255, 255, 0.78)";
      plotCtx.font = "11px sans-serif";
      plotCtx.fillText(`${minT.toFixed(1)}s`, padLeft, h - 8);
      plotCtx.fillText(`${nowT.toFixed(1)}s`, padLeft + plotW - 30, h - 8);
    }

    function lerp(a, b, t) {
      return a + (b - a) * t;
    }

    function angleLerp(a, b, t) {
      let d = b - a;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      return a + d * t;
    }

    function angleDelta(a, b) {
      let d = b - a;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      return d;
    }

    function interpolateState(a, b, t) {
      const overlaySource = t < 0.5 ? (a.web_overlay || {}) : (b.web_overlay || {});
      const poses = [];
      const n = Math.min(a.poses?.length || 0, b.poses?.length || 0);
      for (let i = 0; i < n; i++) {
        const pa = a.poses[i];
        const pb = b.poses[i];
        poses.push([
          lerp(pa[0], pb[0], t),
          lerp(pa[1], pb[1], t),
          angleLerp(pa[2], pb[2], t),
        ]);
      }
      return {
        ego_idx: b.ego_idx ?? a.ego_idx ?? 0,
        simulation_time: lerp(a.simulation_time || 0.0, b.simulation_time || 0.0, t),
        poses: poses,
        web_overlay: overlaySource,
      };
    }

    function extrapolateState(prev, last, targetTime) {
      if (!prev || !last) return last;
      const dt = Math.max(1e-6, last.simulation_time - prev.simulation_time);
      const extra = Math.max(0.0, targetTime - last.simulation_time);
      // Short extrapolation only; beyond this we prefer holding last sample.
      const extraClamped = Math.min(extra, 0.15);

      const poses = [];
      const n = Math.min(prev.poses?.length || 0, last.poses?.length || 0);
      for (let i = 0; i < n; i++) {
        const p0 = prev.poses[i];
        const p1 = last.poses[i];
        const vx = (p1[0] - p0[0]) / dt;
        const vy = (p1[1] - p0[1]) / dt;
        const w = angleDelta(p0[2], p1[2]) / dt;
        poses.push([
          p1[0] + vx * extraClamped,
          p1[1] + vy * extraClamped,
          p1[2] + w * extraClamped,
        ]);
      }
      return {
        ego_idx: last.ego_idx ?? 0,
        simulation_time: last.simulation_time + extraClamped,
        poses: poses,
        web_overlay: last.web_overlay || {},
      };
    }

    function stateForRender() {
      if (frameBuffer.length === 0) return null;
      if (frameBuffer.length === 1) return frameBuffer[0];

      const nowS = performance.now() / 1000.0;
      const oldestT = frameBuffer[0].simulation_time;
      const newestT = frameBuffer[frameBuffer.length - 1].simulation_time;

      if (playbackSimTime === null) {
        playbackSimTime = newestT - TARGET_BUFFER_DELAY_S;
        if (playbackSimTime < oldestT) playbackSimTime = oldestT;
        lastDrawWallTimeS = nowS;
      } else {
        const dtWall = Math.max(0.0, Math.min(0.1, nowS - (lastDrawWallTimeS ?? nowS)));
        lastDrawWallTimeS = nowS;

        // Keep horizon near target; gentle PLL-like correction.
        const currentHorizon = newestT - playbackSimTime;
        const horizonError = currentHorizon - TARGET_BUFFER_DELAY_S;
        const correction = Math.max(-0.08, Math.min(0.08, 0.04 * horizonError));
        const playbackRate = Math.max(0.2, simTimeRate * (1.0 + correction));

        if (currentHorizon > MIN_BUFFER_DELAY_S) {
          playbackSimTime += dtWall * playbackRate;
        }

        // Never run playback backward; keep inside available buffer.
        playbackSimTime = Math.max(playbackSimTime, oldestT);
        playbackSimTime = Math.min(playbackSimTime, newestT + 0.1);
      }
      const target = playbackSimTime;
      if (target <= frameBuffer[0].simulation_time) return frameBuffer[0];

      for (let i = 1; i < frameBuffer.length; i++) {
        const a = frameBuffer[i - 1];
        const b = frameBuffer[i];
        if (target <= b.simulation_time) {
          const dt = Math.max(1e-6, b.simulation_time - a.simulation_time);
          const t = Math.max(0.0, Math.min(1.0, (target - a.simulation_time) / dt));
          return interpolateState(a, b, t);
        }
      }
      const last = frameBuffer[frameBuffer.length - 1];
      const prev = frameBuffer.length > 1 ? frameBuffer[frameBuffer.length - 2] : null;
      return extrapolateState(prev, last, target);
    }

    function drawPoints(points, color, radius, cx, cy) {
      if (!Array.isArray(points)) return;
      ctx.fillStyle = color;
      for (const p of points) {
        if (!Array.isArray(p) || p.length < 2) continue;
        const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    function drawSinglePoint(pointList, color, radius, cx, cy) {
      if (!Array.isArray(pointList) || pointList.length === 0) return;
      const p = pointList[0];
      if (!Array.isArray(p) || p.length < 2) return;
      const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    function drawLine(points, color, lineWidth, cx, cy) {
      if (!Array.isArray(points) || points.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      points.forEach((p, idx) => {
        if (!Array.isArray(p) || p.length < 2) return;
        const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }

    function drawTrajectories(trajectories, color, radius, cx, cy) {
      if (!Array.isArray(trajectories)) return;
      ctx.fillStyle = color;
      for (const traj of trajectories) {
        if (!Array.isArray(traj)) continue;
        for (const p of traj) {
          if (!Array.isArray(p) || p.length < 2) continue;
          const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
          ctx.beginPath();
          ctx.arc(sx, sy, radius, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    async function loadUiConfig() {
      try {
        const r = await fetch("/ui-config", { cache: "no-store" });
        if (!r.ok) return;
        const cfg = await r.json();
        if (Number.isFinite(cfg.car_length)) carLengthM = cfg.car_length;
        if (Number.isFinite(cfg.car_width)) carWidthM = cfg.car_width;
        if (Number.isFinite(cfg.opponent_car_length)) opponentCarLengthM = cfg.opponent_car_length;
        if (Number.isFinite(cfg.opponent_car_width)) opponentCarWidthM = cfg.opponent_car_width;
      } catch (e) {
        // Keep defaults when ui-config is unavailable.
      }
    }

    async function loadMap() {
      try {
        const r = await fetch("/map");
        mapMeta = await r.json();
        mapImg = new Image();
        mapImg.src = "/map-image";
      } catch (e) {
        console.error(e);
      }
    }

    async function loadStaticOverlay() {
      try {
        const r = await fetch("/overlay-static");
        staticOverlay = await r.json();
      } catch (e) {
        // Keep last static overlay on errors.
      }
    }

    async function fetchStateHistoryTick() {
      if (inflightFetches >= MAX_INFLIGHT_FETCHES) {
        return;
      }
      inflightFetches += 1;
      try {
        const since = Math.max(0, lastFrameId - REQUEST_OVERLAP_FRAMES);
        const r = await fetch(`/state-history?since=${since}`);
        const payload = await r.json();
        const history = Array.isArray(payload.history) ? payload.history : [];
        const serverSessionId = payload.session_id || null;
        const incomingLatestFrameId = Number(payload.latest_frame_id || 0);
        if (serverSessionId !== null && clientSessionId !== null && serverSessionId !== clientSessionId) {
          // New backend instance detected: reset client-side state and continue seamlessly.
          frameBuffer = [];
          latest = null;
          latestSimulationTime = 0.0;
          latestSimAtPoll = 0.0;
          latestPollWallTimeS = 0.0;
          prevPollSimTime = null;
          prevPollWallTimeS = null;
          simTimeRate = 1.0;
          observedFetchIntervalS = 0.1;
          lastFetchCompleteWallS = null;
          lastFrameId = 0;
          playbackSimTime = null;
          lastDrawWallTimeS = null;
          browserPositionHistory = [];
          browserHistoryLastFrameId = 0;
          clientSessionId = serverSessionId;
          loadMap();
          loadStaticOverlay();
          statusEl.textContent = "Detected new experiment backend. Reconnected.";
        }
        if (clientSessionId === null && serverSessionId !== null) {
          clientSessionId = serverSessionId;
        }
        appendHistorySamples(history);
        // Ignore stale response snapshots that are older than what we already processed.
        if (incomingLatestFrameId + REQUEST_OVERLAP_FRAMES < lastFrameId) {
          return;
        }
        const newLatestSimulationTime = Number(payload.latest_simulation_time || 0.0);
        const nowWall = performance.now() / 1000.0;
        if (prevPollSimTime !== null && prevPollWallTimeS !== null) {
          const dSim = newLatestSimulationTime - prevPollSimTime;
          const dWall = Math.max(1e-6, nowWall - prevPollWallTimeS);
          const instRate = Math.max(0.1, Math.min(50.0, dSim / dWall));
          // Smooth estimate to avoid jitter in playback speed.
          simTimeRate = 0.8 * simTimeRate + 0.2 * instRate;
        }
        prevPollSimTime = newLatestSimulationTime;
        prevPollWallTimeS = nowWall;
        latestSimulationTime = newLatestSimulationTime;
        lastFrameId = Math.max(lastFrameId, incomingLatestFrameId);
        latestSimAtPoll = latestSimulationTime;
        latestPollWallTimeS = nowWall;

        const cutoff = latestSimulationTime - BUFFER_WINDOW_S;
        const mergedByFrameId = new Map();
        for (const s of [...frameBuffer, ...history]) {
          if (!s || !Number.isFinite(s.simulation_time) || !Number.isFinite(s.frame_id)) continue;
          if (s.simulation_time < cutoff) continue;
          const fid = Number(s.frame_id);
          const existing = mergedByFrameId.get(fid);
          if (!existing || s.simulation_time >= existing.simulation_time) {
            mergedByFrameId.set(fid, s);
          }
        }

        const merged = Array.from(mergedByFrameId.values()).sort((a, b) => {
          const ta = Number(a.simulation_time);
          const tb = Number(b.simulation_time);
          if (Math.abs(ta - tb) > 1e-9) return ta - tb;
          return Number(a.frame_id) - Number(b.frame_id);
        });

        // Ensure monotonic simulation_time in buffer (drop regressions).
        const monotonic = [];
        let lastT = -Infinity;
        for (const s of merged) {
          const t = Number(s.simulation_time);
          if (t + 1e-9 >= lastT) {
            monotonic.push(s);
            lastT = t;
          }
        }
        frameBuffer = monotonic;
        latest = frameBuffer.length > 0 ? frameBuffer[frameBuffer.length - 1] : null;

        const labels = latest?.web_overlay?.label_dict || {};
        const labelText = showCarStateInfo && Object.keys(labels).length > 0
          ? " | " + Object.entries(labels).map(([k, v]) => `${k}: ${v}`).join(" | ")
          : "";
        const camMode = cameraFollowEgo ? "follow-car" : "free";
        statusEl.textContent = `Sim time: ${(latestSimulationTime || 0).toFixed(2)} s | zoom: ${zoom.toFixed(1)}${labelText}`;
      } catch (e) {
        statusEl.textContent = "Waiting for simulation state...";
      } finally {
        const now = performance.now() / 1000.0;
        if (lastFetchCompleteWallS !== null) {
          const interval = Math.max(0.01, now - lastFetchCompleteWallS);
          observedFetchIntervalS = 0.8 * observedFetchIntervalS + 0.2 * interval;
        }
        lastFetchCompleteWallS = now;
        inflightFetches = Math.max(0, inflightFetches - 1);
      }
    }

    function startHistoryPolling() {
      fetchStateHistoryTick();
      setInterval(fetchStateHistoryTick, HISTORY_POLL_MS);
    }

    function draw() {
      const w = canvas.getBoundingClientRect().width;
      const h = canvas.getBoundingClientRect().height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#092057";
      ctx.fillRect(0, 0, w, h);

      const frame = stateForRender();
      if (frame) {
        updateControlPlotSeries(frame);
      }
      if (frame && frame.poses && frame.poses.length > 0) {
        const ego = frame.poses[frame.ego_idx || 0];
        if (cameraFollowEgo || cameraCenter === null) {
          cameraCenter = [ego[0], ego[1]];
        }
        const cx = cameraCenter[0];
        const cy = cameraCenter[1];
        const overlay = Object.assign({}, staticOverlay || {}, frame.web_overlay || {});
        const colors = overlay.colors || {};

        if (showMap && mapMeta && mapImg && mapImg.complete) {
          const mapWm = mapMeta.width * mapMeta.resolution;
          const mapHm = mapMeta.height * mapMeta.resolution;
          const [sx, syTop] = worldToScreen(mapMeta.origin[0], mapMeta.origin[1] + mapHm, cx, cy);
          const drawW = mapWm * zoom;
          const drawH = mapHm * zoom;
          ctx.globalAlpha = 0.85;
          ctx.drawImage(mapImg, sx, syTop, drawW, drawH);
          ctx.globalAlpha = 1.0;
        }

        // Base/static overlays first
        const globalWaypoints = overlay.global_waypoints || overlay.waypoints_global || overlay.waypoints;
        drawPoints(globalWaypoints, rgb(colors.waypoints, "rgb(64, 190, 255)"), 2.0, cx, cy);
        drawPoints(overlay.waypoints_alternative, "rgb(170,170,170)", 1.5, cx, cy);
        drawPoints(overlay.next_waypoints_alternative, rgb(colors.next_waypoints_alternative, "rgb(127,0,127)"), 2.0, cx, cy);
        drawPoints(overlay.next_waypoints, rgb(colors.next_waypoints, "rgb(0,127,0)"), 2.2, cx, cy);
        drawLine(overlay.next_waypoints_polynomial, rgb(colors.next_waypoints_polynomial, "rgb(255,200,0)"), 2.8, cx, cy);
        drawPoints(overlay.lidar_border_points, rgb(colors.lidar, "rgb(255,0,255)"), 2.6, cx, cy);
        if (showTrackBorders) {
          const borderColor = rgb(colors.track_border, "rgb(255,0,0)");
          if (Array.isArray(overlay.track_border_lines) && overlay.track_border_lines.length > 0) {
            for (const borderLine of overlay.track_border_lines) {
              drawLine(borderLine, borderColor, 1.6, cx, cy);
            }
          } else {
            // Fallback for older payloads that only provide flattened points.
            drawPoints(overlay.track_border_points, borderColor, 1.8, cx, cy);
          }
        }
        drawPoints(overlay.obstacles, rgb(colors.obstacles, "rgb(255,0,0)"), 2.0, cx, cy);

        // Histories
        if (showPositionHistory) {
          drawTrajectories(browserPositionHistory, "rgba(70,160,255,0.55)", 1.8, cx, cy);
          drawPoints(overlay.past_car_states_alternative, rgb(colors.history_alt, "rgb(255,255,0)"), 2.0, cx, cy);
          drawPoints(overlay.past_car_states_gt, rgb(colors.history_gt, "rgb(0,128,255)"), 2.0, cx, cy);
          drawPoints(overlay.past_car_states_prior, rgb(colors.history_prior, "rgb(255,255,255)"), 2.0, cx, cy);
          drawPoints(overlay.past_car_states_prior_full, rgb(colors.history_prior_full, "rgb(0,255,255)"), 2.0, cx, cy);
        }

        // MPC overlays
        drawTrajectories(overlay.rollout_trajectory, rgb(colors.mppi, "rgb(250,25,30)"), 1.3, cx, cy);
        drawTrajectories(overlay.optimal_trajectory, rgb(colors.optimal, "rgb(255,165,0)"), 1.5, cx, cy);

        // Gap / target
        drawSinglePoint(overlay.largest_gap_middle_point, rgb(colors.gap, "rgb(0,255,0)"), 5.0, cx, cy);
        drawSinglePoint(overlay.target_point, rgb(colors.target, "rgb(255,204,0)"), 7.0, cx, cy);

        // Steering arrow and emergency slowdown lines
        if (overlay.steering_arrow && overlay.steering_arrow.start && overlay.steering_arrow.end) {
          drawLine([overlay.steering_arrow.start, overlay.steering_arrow.end], "rgb(0,204,0)", 2.0, cx, cy);
        }
        if (overlay.emergency_slowdown) {
          const s = overlay.emergency_slowdown;
          const factor = Math.max(0, Math.min(1, s.speed_reduction_factor ?? 1.0));
          const red = Math.floor((1 - factor) * 255);
          const green = Math.floor(factor * 255);
          const dynamicColor = `rgb(${red}, ${green}, 0)`;
          drawLine(s.left_line, dynamicColor, 2.0, cx, cy);
          drawLine(s.right_line, dynamicColor, 2.0, cx, cy);
          drawLine(s.stop_line, "rgb(255,0,0)", 2.0, cx, cy);
          if (Array.isArray(s.display_position) && s.display_position.length > 0 && factor < 1.0) {
            const p = s.display_position[0];
            const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
            ctx.fillStyle = dynamicColor;
            ctx.font = "12px sans-serif";
            ctx.fillText(factor.toFixed(2), sx, sy);
          }
        }

        if (Number.isFinite(frame.car_length)) carLengthM = frame.car_length;
        if (Number.isFinite(frame.car_width)) carWidthM = frame.car_width;
        if (Number.isFinite(frame.opponent_car_length)) opponentCarLengthM = frame.opponent_car_length;
        if (Number.isFinite(frame.opponent_car_width)) opponentCarWidthM = frame.opponent_car_width;
        frame.poses.forEach((p, i) => {
          const [sx, sy] = worldToScreen(p[0], p[1], cx, cy);
          const heading = p[2];
          const isEgo = i === (frame.ego_idx || 0);
          const carLen = (isEgo ? carLengthM : opponentCarLengthM) * zoom;
          const carWid = (isEgo ? carWidthM : opponentCarWidthM) * zoom;
          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(-heading);
          ctx.fillStyle = i === (frame.ego_idx || 0) ? "#ac61b9" : "#63345e";
          ctx.fillRect(-carLen / 2, -carWid / 2, carLen, carWid);
          ctx.restore();
        });
      }
      if (showControlPlots) {
        drawControlPlots(frame);
      }
      requestAnimationFrame(draw);
    }

    function startDrag(clientX, clientY) {
      isDragging = true;
      dragLastX = clientX;
      dragLastY = clientY;
      dragMovedPx = 0.0;
      cameraFollowEgo = false;
      updateFollowButton();
      if (cameraCenter === null && latest?.poses?.length > 0) {
        const ego = latest.poses[latest.ego_idx || 0];
        cameraCenter = [ego[0], ego[1]];
      }
    }

    function updateDrag(clientX, clientY) {
      if (!isDragging || cameraCenter === null) return;
      const dxPx = clientX - dragLastX;
      const dyPx = clientY - dragLastY;
      dragMovedPx += Math.hypot(dxPx, dyPx);
      dragLastX = clientX;
      dragLastY = clientY;
      cameraCenter = [
        cameraCenter[0] - dxPx / zoom,
        cameraCenter[1] + dyPx / zoom,
      ];
    }

    function stopDrag() {
      isDragging = false;
    }

    function ensureHistoryCapacity(carCount) {
      while (browserPositionHistory.length < carCount) {
        browserPositionHistory.push([]);
      }
    }

    function appendHistorySamples(samples) {
      if (!Array.isArray(samples)) return;
      for (const s of samples) {
        if (!s || !Array.isArray(s.poses)) continue;
        const fid = Number(s.frame_id || 0);
        if (fid <= browserHistoryLastFrameId) continue;
        ensureHistoryCapacity(s.poses.length);
        for (let i = 0; i < s.poses.length; i++) {
          const p = s.poses[i];
          if (!Array.isArray(p) || p.length < 2) continue;
          const track = browserPositionHistory[i];
          track.push([Number(p[0]), Number(p[1])]);
          if (track.length > MAX_BROWSER_HISTORY_POINTS) {
            track.splice(0, track.length - MAX_BROWSER_HISTORY_POINTS);
          }
        }
        browserHistoryLastFrameId = fid;
      }
    }

    async function sendViewerHeartbeat() {
      try {
        await fetch(`/viewer-heartbeat?viewer_id=${encodeURIComponent(viewerId)}`, { cache: "no-store" });
      } catch (e) {
        // Ignore transient heartbeat errors; polling loop will retry.
      }
    }

    window.addEventListener("resize", resizeCanvas);
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" || e.code === "KeyF") {
        e.preventDefault();
        toggleCameraFollow();
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? ZOOM_FACTOR : (1.0 / ZOOM_FACTOR);
      zoom = clamp(zoom * factor, ZOOM_MIN, ZOOM_MAX);
    }, { passive: false });
    canvas.addEventListener("dblclick", (e) => {
      e.preventDefault();
      toggleCameraFollow();
    });
    canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      startDrag(e.clientX, e.clientY);
    });
    window.addEventListener("mousemove", (e) => {
      updateDrag(e.clientX, e.clientY);
    });
    window.addEventListener("mouseup", () => {
      stopDrag();
    });
    canvas.addEventListener("mouseleave", () => {
      stopDrag();
    });
    canvas.addEventListener("touchstart", (e) => {
      if (e.touches.length >= 2) {
        e.preventDefault();
        isPinching = true;
        isDragging = false;
        pinchStartDist = touchDistance(e.touches[0], e.touches[1]);
        pinchStartZoom = zoom;
        cameraFollowEgo = false;
        updateFollowButton();
        if (cameraCenter === null && latest?.poses?.length > 0) {
          const ego = latest.poses[latest.ego_idx || 0];
          cameraCenter = [ego[0], ego[1]];
        }
        return;
      }
      if (e.touches.length === 1) {
        e.preventDefault();
        const t = e.touches[0];
        startDrag(t.clientX, t.clientY);
      }
    }, { passive: false });
    canvas.addEventListener("touchmove", (e) => {
      if (e.touches.length >= 2 && isPinching) {
        e.preventDefault();
        const dist = touchDistance(e.touches[0], e.touches[1]);
        if (pinchStartDist < 1e-3) return;
        const rect = canvas.getBoundingClientRect();
        const midSx = (e.touches[0].clientX + e.touches[1].clientX) * 0.5 - rect.left;
        const midSy = (e.touches[0].clientY + e.touches[1].clientY) * 0.5 - rect.top;
        const targetZoom = clamp(pinchStartZoom * (dist / pinchStartDist), ZOOM_MIN, ZOOM_MAX);
        const factor = targetZoom / zoom;
        if (Math.abs(factor - 1.0) > 1e-6) {
          applyZoomAtScreen(factor, midSx, midSy);
        }
        return;
      }
      if (e.touches.length === 1 && isDragging && !isPinching) {
        e.preventDefault();
        const t = e.touches[0];
        updateDrag(t.clientX, t.clientY);
      }
    }, { passive: false });
    canvas.addEventListener("touchend", (e) => {
      if (e.touches.length > 0) {
        if (e.touches.length < 2) isPinching = false;
        return;
      }
      const wasPinching = isPinching;
      isPinching = false;
      if (!wasPinching && dragMovedPx < 12.0 && e.changedTouches.length >= 1) {
        const t = e.changedTouches[0];
        handleDoubleTap(t.clientX, t.clientY);
      }
      stopDrag();
    }, { passive: false });
    canvas.addEventListener("touchcancel", () => {
      stopDrag();
      isPinching = false;
    }, { passive: false });
    document.getElementById("toggle-follow").addEventListener("click", () => {
      toggleCameraFollow();
    });
    toggleMapEl.addEventListener("change", () => {
      showMap = !!toggleMapEl.checked;
    });
    toggleHistoryEl.addEventListener("change", () => {
      showPositionHistory = !!toggleHistoryEl.checked;
    });
    toggleTrackBordersEl.addEventListener("change", () => {
      showTrackBorders = !!toggleTrackBordersEl.checked;
    });
    toggleCarInfoEl.addEventListener("change", () => {
      showCarStateInfo = !!toggleCarInfoEl.checked;
    });
    toggleControlPlotsEl.addEventListener("change", () => {
      showControlPlots = !!toggleControlPlotsEl.checked;
      plotPanelEl.style.display = showControlPlots ? "block" : "none";
      if (showControlPlots) resizePlotCanvas();
    });
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => {
        if (showControlPlots) resizePlotCanvas();
      });
      ro.observe(plotPanelEl);
    }
    sendViewerHeartbeat();
    setInterval(sendViewerHeartbeat, 2000);
    updateFollowButton();
    resizeCanvas();
    loadUiConfig();
    loadMap();
    loadStaticOverlay();
    startHistoryPolling();
    requestAnimationFrame(draw);
  </script>
</body>
</html>
"""

# Opponent live plot (utilities/opponent_live_plot.py): reloads the picture every 2 s.
OPPONENT_PLOT_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Opponent plot</title>
<style>
  :root { color-scheme: light dark; }
  body { margin: 0; padding: 12px 16px; font: 14px system-ui, sans-serif; background: #fff; color: #222; }
  @media (prefers-color-scheme: dark) { body { background: #111; color: #ddd; } img { background: #fff; } }
  img { display: block; width: 100%; max-width: 1100px; height: auto; border-radius: 4px; }
  #info { margin: 0 0 8px; opacity: 0.75; }
</style></head>
<body>
<p id="info">Waiting for the first update (enable with --OPPONENT_LIVE_PLOT True)...</p>
<img id="plot" alt="Opponent lookup table: observed history, estimate and uncertainty">
<script>
  const img = document.getElementById("plot"), info = document.getElementById("info");
  function load() {
    const next = new Image();
    next.onload = () => { img.src = next.src; info.textContent = "Updated " + new Date().toLocaleTimeString() + " (refreshes every 2 s)"; };
    next.onerror = () => { info.textContent = "No plot yet: the simulation needs --OPPONENT_LIVE_PLOT True and a sighting of the opponent."; };
    next.src = "/opponent-plot.png?t=" + Date.now();
  }
  load(); setInterval(load, 2000);
</script>
</body></html>
"""

WEB_RENDERER_DIR = Path(__file__).resolve().parent / "WebRenderer"
WEB_RENDERER_HTML_PATH = WEB_RENDERER_DIR / "index.html"


class WebEnvRenderer:
    """
    HTTP-based renderer backend for browser visualization.

    Runtime data flow:
    - simulator calls `render(render_obs)` at control cadence
    - backend stores compact state/history in-memory
    - browser client receives live frames via WebSocket push (preferred)
    - HTTP endpoints remain for map/config/replay fallback

    The browser client source-of-truth is `sim/f110_sim/envs/WebRenderer/index.html`.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        actor_id: int = 0,
        auto_open_browser: bool = True,
        recording_csv_path: Optional[str] = None,
        recording_playback_speed: float = 1.0,
    ):
        self.host = host
        self.port = port
        self.actor_id = int(actor_id)
        self.auto_open_browser = bool(auto_open_browser)
        self._auto_open_done = False
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "ego_idx": 0,
            "simulation_time": 0.0,
            "poses": [],
        }
        self._session_id = f"{int(time.time() * 1000)}-{os.getpid()}"
        self._recording_csv_path = recording_csv_path
        self._recording_playback_speed = float(recording_playback_speed)
        # Full frame archive for browser replay/scrubbing (standalone CSV viewer).
        self._replay_recording_enabled = bool(recording_csv_path)
        self._state_history = []
        self._state_history_max = 24000
        self._live_history_max_s = 10.0
        self._history_chunk_size = 200
        self._replay_archive_preloaded = False
        self._replay_total_time = 0.0
        self._publish_rate_hz = 50.0
        self._last_published_sim_time: Optional[float] = None
        self._last_publish_wall_time_s: Optional[float] = None
        self._last_full_overlay_sim_time: Optional[float] = None
        self._sim_time_rate = 1.0
        self._control_dt, self._control_hz, self._max_sim_frequency = self._read_control_timing()
        self._frame_id = 0
        # Simulation remote control (browser -> sim). Disabled until the simulation that owns this
        # renderer calls enable_sim_controls(); the standalone CSV replay viewer never does.
        self._sim_commands: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=64)
        self._sim_controls_enabled = False
        self._opponent_plot_path: Optional[str] = None  # see set_opponent_plot_path
        self._sim_control_token: Optional[str] = None
        self._sim_status: Dict[str, Any] = {}
        self._static_overlay: Dict[str, Any] = {}
        self._static_overlay_keys = {
            "waypoints",
            "waypoints_alternative",
            "colors",
        }
        self._static_max_points = {
            "waypoints": 4000,
            "waypoints_alternative": 4000,
        }
        lidar_pts, max_rollouts, max_rollout_pts, overlay_hz, live_delay_s, buffer_window_s = (
            self._read_web_render_smoothness_settings()
        )
        self._overlay_hz = float(overlay_hz)
        self._live_delay_s = float(live_delay_s)
        self._buffer_window_s = float(buffer_window_s)
        self._live_history_max_s = max(10.0, self._buffer_window_s + 2.0)
        self._dynamic_max_points = {
            "lidar_border_points": int(lidar_pts),
            "next_waypoints": 80,
            "next_waypoints_polynomial": 80,
            "next_waypoints_alternative": 80,
            "past_car_states_alternative": 180,
            "past_car_states_gt": 180,
            "past_car_states_prior": 180,
            "past_car_states_prior_full": 220,
            "obstacles": 120,
            "virtual_opponents": 8,
            "detected_opponents": 32,
        }
        self._max_rollout_trajectories = int(max_rollouts)
        self._max_rollout_points_per_trajectory = int(max_rollout_pts)
        self._max_optimal_trajectories = 2
        self._max_optimal_points_per_trajectory = 64
        self._float_precision_digits = 3
        self._map_meta: Dict[str, Any] = {
            "resolution": 1.0,
            "origin": [0.0, 0.0],
            "width": 0,
            "height": 0,
        }
        self._map_image_path: Optional[str] = None
        self._viewer_last_seen: Dict[str, float] = {}
        self._last_client_poll_s = 0.0
        self._viewer_timeout_s = 6.0
        self._auto_open_cooldown_s = 12.0
        self._last_auto_open_attempt_s = 0.0
        self._auto_open_startup_grace_s = 5.0
        self._created_at_s = time.time()
        self._ui_config = self._build_ui_config(
            replay_recording_enabled=self._replay_recording_enabled,
            replay_default_speed=self._recording_playback_speed,
        )
        if self._replay_recording_enabled:
            self._preload_recording_archive_from_csv()
            self._ui_config["replay_total_time"] = float(self._replay_total_time)
            self._ui_config["replay_archive_preloaded"] = bool(self._replay_archive_preloaded)
            try:
                from utilities.recording_replay import load_recording_laptimes

                self._ui_config["replay_lap_times"] = load_recording_laptimes(
                    self._recording_csv_path
                )
            except Exception:
                self._ui_config["replay_lap_times"] = []

        renderer = self
        requested_port = int(self.port)

        class Handler(BaseHTTPRequestHandler):
            def _write_body(self, body: bytes) -> bool:
                try:
                    self.wfile.write(body)
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    return False
                except OSError as exc:
                    if exc.errno in (errno.EPIPE, errno.ECONNRESET):
                        return False
                    raise

            def _send_json(self, payload: Dict[str, Any], status: int = 200):
                encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except OSError as exc:
                    if exc.errno in (errno.EPIPE, errno.ECONNRESET):
                        return
                    raise
                self._write_body(encoded)

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)

                if path == "/" or path == "/index.html":
                    renderer._note_client_activity()
                    body = renderer._load_html_page().encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self._write_body(body)
                    return

                if path == "/state":
                    renderer._note_client_activity()
                    with renderer._lock:
                        payload = dict(renderer._state)
                        payload["session_id"] = renderer._session_id
                        payload["replay_recording_enabled"] = renderer._replay_recording_enabled
                    self._send_json(payload)
                    return

                if path == "/replay-archive":
                    renderer._note_client_activity()
                    with renderer._lock:
                        payload = {
                            "history": list(renderer._state_history),
                            "latest_simulation_time": float(
                                renderer._state.get("simulation_time", renderer._replay_total_time)
                            ),
                            "latest_frame_id": int(renderer._state.get("frame_id", 0)),
                            "replay_total_time": float(renderer._replay_total_time),
                            "archive_preloaded": bool(renderer._replay_archive_preloaded),
                            "session_id": renderer._session_id,
                            "replay_recording_enabled": renderer._replay_recording_enabled,
                        }
                    self._send_json(payload)
                    return

                if path == "/state-history":
                    renderer._note_client_activity()
                    since_raw = query.get("since", ["0"])[0]
                    try:
                        since_id = int(since_raw)
                    except ValueError:
                        since_id = 0
                    with renderer._lock:
                        if renderer._replay_recording_enabled:
                            history = [
                                s
                                for s in renderer._state_history
                                if int(s.get("frame_id", 0)) > since_id
                            ]
                            chunk_size = max(renderer._history_chunk_size, 2000)
                            if len(history) > chunk_size:
                                history = history[-chunk_size :]
                        else:
                            history = [
                                s
                                for s in renderer._state_history
                                if int(s.get("frame_id", 0)) > since_id
                            ]
                            chunk_size = max(renderer._history_chunk_size, 500)
                            if len(history) > chunk_size:
                                history = history[-chunk_size:]
                            if not history:
                                state = dict(renderer._state)
                                frame_id = int(state.get("frame_id", 0))
                                history = [state] if frame_id > since_id else []
                        payload = {
                            "history": history,
                            "latest_simulation_time": float(renderer._state.get("simulation_time", 0.0)),
                            "latest_frame_id": int(renderer._state.get("frame_id", 0)),
                            "session_id": renderer._session_id,
                            "replay_recording_enabled": renderer._replay_recording_enabled,
                        }
                        payload.update(renderer._sim_timing_payload())
                    self._send_json(payload)
                    return

                if path == "/overlay-static":
                    with renderer._lock:
                        payload = dict(renderer._static_overlay)
                        payload["session_id"] = renderer._session_id
                    self._send_json(payload)
                    return

                if path == "/ui-config":
                    self._send_json(dict(renderer._ui_config))
                    return

                if path == "/map":
                    with renderer._lock:
                        payload = dict(renderer._map_meta)
                    self._send_json(payload)
                    return

                if path == "/map-image":
                    with renderer._lock:
                        path = renderer._map_image_path
                    if path is None or (not os.path.exists(path)):
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    with open(path, "rb") as f:
                        body = f.read()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self._write_body(body)
                    return

                if path == "/opponent-plot":
                    body = OPPONENT_PLOT_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self._write_body(body)
                    return

                if path == "/opponent-plot.png":
                    with renderer._lock:
                        plot_path = renderer._opponent_plot_path
                    try:
                        with open(plot_path, "rb") as f:
                            body = f.read()
                    except (TypeError, OSError):
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self._write_body(body)
                    return

                if path == "/sim-status":
                    with renderer._lock:
                        payload = dict(renderer._sim_status)
                    payload["controls_enabled"] = renderer._sim_controls_enabled
                    payload["token_required"] = renderer._sim_control_token is not None
                    self._send_json(payload)
                    return

                if path == "/viewer-heartbeat":
                    viewer_id = query.get("viewer_id", [""])[0].strip()
                    now = time.time()
                    with renderer._lock:
                        if viewer_id:
                            renderer._viewer_last_seen[viewer_id] = now
                        renderer._prune_inactive_viewers_locked(now)
                        payload = {
                            "ok": True,
                            "active_viewers": len(renderer._viewer_last_seen),
                            "session_id": renderer._session_id,
                        }
                    self._send_json(payload)
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def do_POST(self):
                path = urlparse(self.path).path
                if path != "/command":
                    self._send_json({"ok": False, "error": "not found"}, status=404)
                    return
                if not renderer._sim_controls_enabled:
                    self._send_json({"ok": False, "error": "simulation controls disabled"}, status=403)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > 4096:
                    self._send_json({"ok": False, "error": "bad request size"}, status=400)
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    self._send_json({"ok": False, "error": "invalid json"}, status=400)
                    return
                if not isinstance(body, dict):
                    self._send_json({"ok": False, "error": "invalid payload"}, status=400)
                    return
                token = renderer._sim_control_token
                if token is not None and not hmac.compare_digest(str(body.get("token", "")), token):
                    self._send_json({"ok": False, "error": "invalid token"}, status=401)
                    return
                cmd = str(body.get("cmd", ""))
                if cmd not in renderer.SIM_COMMANDS:
                    self._send_json({"ok": False, "error": f"unknown command {cmd!r}"}, status=400)
                    return
                if cmd == "speed" and body.get("value") not in (None, "max", "unlimited"):
                    try:
                        factor = float(body.get("value"))
                    except (TypeError, ValueError):
                        factor = float("nan")
                    if not (0.05 <= factor <= 50.0):
                        self._send_json({"ok": False, "error": "speed must be 0.05..50 or 'max'"}, status=400)
                        return
                try:
                    renderer._sim_commands.put_nowait({"cmd": cmd, "value": body.get("value")})
                except queue.Full:
                    self._send_json({"ok": False, "error": "command queue full"}, status=503)
                    return
                self._send_json({"ok": True, "cmd": cmd})

            def log_message(self, format: str, *args):
                return

        self._server = self._create_server_with_fallback(Handler)
        # If fallback happened, expose the effective port consistently.
        self.port = int(self._server.server_address[1])
        self._ui_config["web_render_port"] = requested_port
        self._ui_config["web_render_bind_port"] = self.port
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()
        ws_port_requested = int(self.port) + 1
        self._ws_hub: Optional[WebRendererSocketHub] = WebRendererSocketHub(
            host=self.host,
            port=ws_port_requested,
            hello_builder=self._build_ws_hello_payload,
        )
        if self._ws_hub.start():
            self._ui_config["web_render_ws_port"] = int(self._ws_hub.port)
            self._ui_config["web_render_ws_bind_port"] = int(self._ws_hub.port)
        else:
            self._ws_hub = None
            self._ui_config["web_render_ws_port"] = ws_port_requested
        browser_url = self._browser_url()
        ws_url = self._websocket_url()
        print(
            f"Web renderer (actor {self.actor_id}) listening on {browser_url} "
            f"(bind {self.host}:{self.port}), WebSocket {ws_url}"
        )
        if self.auto_open_browser:
            threading.Thread(target=self._autolaunch_on_startup_once, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Simulation remote control
    # ------------------------------------------------------------------ #
    SIM_COMMANDS = frozenset({
        "pause", "resume", "toggle_pause", "step", "restart", "speed", "reset_opponent_table", "stop",
    })

    def enable_sim_controls(self, token: Optional[str] = None) -> None:
        """Allow browsers to send SIM_COMMANDS (called by the simulation that owns this renderer)."""
        self._sim_control_token = str(token) if token else None
        self._sim_controls_enabled = True

    def pop_sim_commands(self) -> list:
        """Drain pending browser commands (thread-safe; called from the simulation loop)."""
        out = []
        while True:
            try:
                out.append(self._sim_commands.get_nowait())
            except queue.Empty:
                return out

    def set_opponent_plot_path(self, path: Optional[str]) -> None:
        """Picture of the opponent live plot, served at /opponent-plot(.png)."""
        with self._lock:
            self._opponent_plot_path = path

    def set_sim_status(self, status: Dict[str, Any]) -> None:
        with self._lock:
            self._sim_status = dict(status)

    def set_max_sim_frequency(self, max_hz: Optional[float]) -> None:
        """Keep the frame-pacing estimate in sync when the sim speed is changed at runtime."""
        self._max_sim_frequency = None if max_hz is None else float(max_hz)

    def _prune_inactive_viewers_locked(self, now_s: Optional[float] = None):
        now_s = time.time() if now_s is None else now_s
        stale_ids = [
            vid
            for vid, last_seen in self._viewer_last_seen.items()
            if (now_s - float(last_seen)) > self._viewer_timeout_s
        ]
        for vid in stale_ids:
            self._viewer_last_seen.pop(vid, None)

    def _create_server_with_fallback(self, handler_cls):
        """
        Bind HTTP server, falling back to nearby ports if requested port is busy.

        This avoids hard failure when a stale renderer process still occupies
        the default port.
        """
        max_tries = 25
        requested_port = int(self.port)
        host = str(self.host)
        for attempt in range(max_tries):
            candidate_port = requested_port + attempt
            try:
                if attempt > 0:
                    print(
                        f"Web renderer: trying fallback port {candidate_port} "
                        f"(requested {requested_port} in use)."
                    )
                return _QuietThreadingHTTPServer((host, candidate_port), handler_cls)
            except OSError as exc:
                if exc.errno != 98:
                    raise
                if attempt == (max_tries - 1):
                    raise OSError(
                        f"Could not bind web renderer on {host}:{requested_port} "
                        f"or the next {max_tries - 1} ports."
                    ) from exc
        # Defensive fallback: loop always returns or raises above.
        raise RuntimeError("Unexpected server bind loop termination.")

    def _note_client_activity(self, now_s: Optional[float] = None) -> None:
        now_s = time.time() if now_s is None else now_s
        with self._lock:
            self._last_client_poll_s = now_s

    def has_active_viewer(self, now_s: Optional[float] = None) -> bool:
        """True when a browser client recently polled or sent a heartbeat."""
        return self._has_active_viewer(now_s)

    def _has_active_viewer(self, now_s: Optional[float] = None) -> bool:
        now_s = time.time() if now_s is None else now_s
        if self._ws_hub is not None and self._ws_hub.has_clients():
            return True
        with self._lock:
            self._prune_inactive_viewers_locked(now_s)
            if len(self._viewer_last_seen) > 0:
                return True
            return (now_s - float(self._last_client_poll_s)) <= self._viewer_timeout_s

    def _websocket_url(self) -> str:
        host = str(self.host).strip()
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        ws_port = int(self._ui_config.get("web_render_ws_bind_port") or (int(self.port) + 1))
        return f"ws://{host}:{ws_port}"

    def _build_ws_hello_payload(self) -> Dict[str, Any]:
        with self._lock:
            payload: Dict[str, Any] = {
                "type": "hello",
                "session_id": self._session_id,
                "replay_recording_enabled": self._replay_recording_enabled,
                "latest_frame_id": int(self._state.get("frame_id", 0)),
                "latest_simulation_time": float(self._state.get("simulation_time", 0.0)),
            }
            payload.update(self._sim_timing_payload())
            if int(self._state.get("frame_id", 0)) > 0:
                payload["frame"] = self._compact_ws_frame(self._state)
        return payload

    def _car_body_payload(self) -> Dict[str, float]:
        car_length = float(self._ui_config.get("car_length", 0.58))
        car_width = float(self._ui_config.get("car_width", 0.31))
        return {
            "car_length": car_length,
            "car_width": car_width,
            "opponent_car_length": float(self._ui_config.get("opponent_car_length", car_length)),
            "opponent_car_width": float(self._ui_config.get("opponent_car_width", car_width)),
        }

    def _compact_ws_frame(self, state: Dict[str, Any]) -> Dict[str, Any]:
        frame = {
            "frame_id": int(state.get("frame_id", 0)),
            "ego_idx": int(state.get("ego_idx", 0)),
            "simulation_time": float(state.get("simulation_time", 0.0)),
            "poses": state.get("poses", []),
            "web_overlay": state.get("web_overlay", {}),
        }
        frame.update(self._car_body_payload())
        return frame

    def _broadcast_ws_frame(self) -> None:
        hub = self._ws_hub
        if hub is None or not hub.has_clients():
            return
        with self._lock:
            if int(self._state.get("frame_id", 0)) <= 0:
                return
            payload: Dict[str, Any] = {
                "type": "frame",
                "session_id": self._session_id,
                "replay_recording_enabled": self._replay_recording_enabled,
                "latest_frame_id": int(self._state.get("frame_id", 0)),
                "latest_simulation_time": float(self._state.get("simulation_time", 0.0)),
                "frame": self._compact_ws_frame(self._state),
            }
            payload.update(self._sim_timing_payload())
        hub.broadcast_json(payload)

    def _browser_url(self) -> str:
        """URL for local browser tabs (bind-all addresses map to localhost)."""
        host = str(self.host).strip()
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        return f"http://{host}:{self.port}"

    def _maybe_autolaunch_browser(self):
        if self._auto_open_done or not self.auto_open_browser:
            return
        now_s = time.time()
        if (now_s - self._created_at_s) < self._auto_open_startup_grace_s:
            return
        if self._has_active_viewer(now_s):
            return
        with self._lock:
            if (now_s - self._last_auto_open_attempt_s) < self._auto_open_cooldown_s:
                return
            self._last_auto_open_attempt_s = now_s
        try:
            webbrowser.open(self._browser_url(), new=1, autoraise=False)
            self._auto_open_done = True
        except Exception:
            # Auto-open is best-effort and should never break simulation.
            pass

    def _autolaunch_on_startup_once(self):
        """
        Attempt browser auto-open once per renderer instance (per simulation process).

        Each actor/sim gets its own tab on startup; no global lock across processes.
        """
        if self._auto_open_done or not self.auto_open_browser:
            return
        time.sleep(max(0.0, self._auto_open_startup_grace_s))
        self._maybe_autolaunch_browser()
        self._auto_open_done = True

    def _preload_recording_archive_from_csv(self) -> None:
        """Build the full scrubbable archive from the CSV before the sim loop starts."""
        try:
            csv_path = self._recording_csv_path
            if not csv_path or not os.path.isfile(csv_path):
                return

            import pandas as pd

            from utilities.recording_replay import (
                load_virtual_opponent_replay_poses,
                next_waypoints_from_recording_row,
            )

            df = pd.read_csv(csv_path, comment="#")
            required = ("time", "pose_x", "pose_y", "pose_theta")
            missing = [col for col in required if col not in df.columns]
            if missing:
                print(f"Web renderer: recording missing columns for replay archive: {missing}")
                return

            vo_poses = load_virtual_opponent_replay_poses(csv_path)
            opponent_size = self._ui_config.get("virtual_opponent_size")

            frames = []
            for i, (_, row) in enumerate(df.iterrows()):
                sim_time = float(row["time"])
                ego_pose = [
                    float(row["pose_x"]),
                    float(row["pose_y"]),
                    WebEnvRenderer._wrap_angle_rad(float(row["pose_theta"])),
                ]
                overlay: Dict[str, Any] = {}
                if vo_poses is not None and i < len(vo_poses):
                    vo_list = []
                    for slot_idx in range(vo_poses.shape[1]):
                        slot_pose = vo_poses[i, slot_idx]
                        if not np.isfinite(slot_pose[0]):
                            continue
                        vo_list.append(
                            [
                                float(slot_pose[0]),
                                float(slot_pose[1]),
                                WebEnvRenderer._wrap_angle_rad(float(slot_pose[2])),
                            ]
                        )
                    if vo_list:
                        overlay["virtual_opponents"] = vo_list
                        if opponent_size:
                            overlay["virtual_opponent_size"] = opponent_size

                next_waypoints = next_waypoints_from_recording_row(row)
                if next_waypoints is not None:
                    overlay["next_waypoints"] = next_waypoints.tolist()

                frames.append(
                    {
                        "frame_id": i + 1,
                        "ego_idx": 0,
                        "simulation_time": round(sim_time, self._float_precision_digits),
                        "poses": self._round_floats([ego_pose], self._float_precision_digits),
                        "web_overlay": overlay,
                        **self._car_body_payload(),
                    }
                )

            if not frames:
                return

            self._state_history = frames[-self._state_history_max :]
            self._frame_id = int(self._state_history[0]["frame_id"])
            self._state = dict(self._state_history[0])
            self._replay_total_time = float(self._state_history[-1]["simulation_time"])
            self._replay_archive_preloaded = True
            self._last_published_sim_time = None
            print(
                f"Web renderer: preloaded {len(self._state_history)} replay frames "
                f"({self._replay_total_time:.2f}s) from {csv_path}"
            )
        except Exception as exc:
            print(f"Web renderer: replay archive preload skipped: {exc}")

    @staticmethod
    def _read_control_timing():
        control_dt = 0.04
        max_sim_frequency = None
        try:
            from utilities.Settings import Settings

            control_dt = float(getattr(Settings, "TIMESTEP_CONTROL", control_dt))
            raw_max = getattr(Settings, "MAX_SIM_FREQUENCY", None)
            if raw_max is not None:
                max_sim_frequency = float(raw_max)
        except Exception:
            pass
        control_hz = 1.0 / max(control_dt, 1e-6)
        return control_dt, control_hz, max_sim_frequency

    @staticmethod
    def _read_web_render_smoothness_settings():
        lidar_pts = 220
        max_rollouts = 6
        max_rollout_pts = 24
        overlay_hz = 0.0
        live_delay_s = 0.06
        buffer_window_s = 1.5
        try:
            from utilities.Settings import Settings

            lidar_pts = int(getattr(Settings, "WEB_RENDER_LIDAR_POINTS", lidar_pts))
            max_rollouts = int(getattr(Settings, "WEB_RENDER_MAX_ROLLOUTS", max_rollouts))
            max_rollout_pts = int(getattr(Settings, "WEB_RENDER_MAX_ROLLOUT_POINTS", max_rollout_pts))
            overlay_hz = float(getattr(Settings, "WEB_RENDER_OVERLAY_HZ", overlay_hz))
            live_delay_s = float(getattr(Settings, "WEB_RENDER_LIVE_DELAY_S", live_delay_s))
            buffer_window_s = float(getattr(Settings, "WEB_RENDER_BUFFER_WINDOW_S", buffer_window_s))
        except Exception:
            pass
        return (
            max(32, lidar_pts),
            max(1, max_rollouts),
            max(4, max_rollout_pts),
            max(0.0, overlay_hz),  # 0 => publish full overlay every frame
            max(0.0, live_delay_s),
            max(0.5, buffer_window_s),
        )

    def _expected_sim_time_rate(self) -> float:
        effective_hz = float(self._control_hz)
        if self._max_sim_frequency is not None:
            effective_hz = min(effective_hz, float(self._max_sim_frequency))
        return effective_hz * float(self._control_dt)

    def _note_publish_timing(self, simulation_time: float) -> None:
        now_s = time.time()
        if (
            self._last_publish_wall_time_s is not None
            and self._last_published_sim_time is not None
        ):
            d_wall = max(1e-6, now_s - self._last_publish_wall_time_s)
            d_sim = simulation_time - float(self._last_published_sim_time)
            if d_sim >= 0.0:
                inst = max(0.05, min(10.0, d_sim / d_wall))
                self._sim_time_rate = 0.88 * self._sim_time_rate + 0.12 * inst
        self._last_publish_wall_time_s = now_s

    def _sim_timing_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "sim_step_dt": round(float(self._control_dt), 6),
            "control_hz": round(float(self._control_hz), 3),
            "publish_rate_hz": round(float(self._publish_rate_hz), 3),
            "sim_time_rate": round(float(self._sim_time_rate), 4),
            "expected_sim_time_rate": round(self._expected_sim_time_rate(), 4),
        }
        if self._max_sim_frequency is not None:
            payload["max_sim_frequency"] = round(float(self._max_sim_frequency), 3)
        return payload

    @staticmethod
    def _build_ui_config(
        replay_recording_enabled: bool = False,
        replay_default_speed: float = 1.0,
    ) -> Dict[str, Any]:
        car_length = 0.58
        car_width = 0.31
        opponent_car_length = car_length
        opponent_car_width = car_width
        control_dt, control_hz, max_sim_frequency = WebEnvRenderer._read_control_timing()
        effective_hz = control_hz
        if max_sim_frequency is not None:
            effective_hz = min(control_hz, max_sim_frequency)
        expected_sim_time_rate = effective_hz * control_dt
        try:
            from utilities.Settings import Settings
            from utilities.car_files.vehicle_parameters import (
                VehicleParameters,
                car_parameter_file_for_agent,
            )

            controller = str(getattr(Settings, "CONTROLLER", "") or "")
            metrics_enabled = bool(getattr(Settings, "LEARNER_METRICS_HTTP_ENABLED", True))
            metrics_port = int(
                getattr(Settings, "TRAINING_PLOT_PORT", None)
                or getattr(Settings, "LEARNER_METRICS_HTTP_PORT", 8070)
            )
            open_default = bool(getattr(Settings, "SAC_METRICS_PANEL_OPEN_DEFAULT", False))
            car_params = VehicleParameters(car_parameter_file_for_agent(True))
            car_length = float(car_params.length)
            car_width = float(car_params.width)
            opponent_car_params = VehicleParameters(car_parameter_file_for_agent(False))
            opponent_car_length = float(opponent_car_params.length)
            opponent_car_width = float(opponent_car_params.width)
        except Exception:
            controller = ""
            metrics_enabled = False
            metrics_port = 8070
            open_default = False

        show_sac_metrics = controller == "sac_agent" and metrics_enabled
        draw_polynomial_raceline = True
        live_delay_s = 0.06
        buffer_window_s = 1.5
        camera_auto_follow = False
        try:
            draw_polynomial_raceline = bool(getattr(Settings, "WEB_RENDER_DRAW_POLYNOMIAL", True))
            live_delay_s = float(getattr(Settings, "WEB_RENDER_LIVE_DELAY_S", live_delay_s))
            buffer_window_s = float(getattr(Settings, "WEB_RENDER_BUFFER_WINDOW_S", buffer_window_s))
            camera_auto_follow = bool(getattr(Settings, "CAMERA_AUTO_FOLLOW", False))
        except Exception:
            pass
        opponent_length, opponent_width = 0.58, 0.31
        try:
            from utilities.virtual_opponents import get_virtual_opponent_dimensions

            opponent_length, opponent_width = get_virtual_opponent_dimensions()
        except Exception:
            pass
        replay_total_time = 0.0
        replay_archive_preloaded = False

        return {
            "controller": controller,
            "show_sac_metrics": show_sac_metrics,
            "metrics_port": metrics_port,
            "metrics_panel_open_default": open_default and show_sac_metrics,
            "draw_polynomial_raceline": draw_polynomial_raceline,
            "car_length": car_length,
            "car_width": car_width,
            "opponent_car_length": opponent_car_length,
            "opponent_car_width": opponent_car_width,
            "virtual_opponent_size": [opponent_width, opponent_length],
            "replay_recording_enabled": replay_recording_enabled,
            "replay_total_time": replay_total_time,
            "replay_archive_preloaded": replay_archive_preloaded,
            "replay_default_speed": replay_default_speed,
            "sim_step_dt": round(control_dt, 6),
            "control_hz": round(control_hz, 3),
            "expected_sim_time_rate": round(expected_sim_time_rate, 4),
            "publish_rate_hz": 50.0,
            "live_target_delay_s": round(live_delay_s, 3),
            "live_buffer_window_s": round(buffer_window_s, 3),
            "camera_auto_follow": camera_auto_follow,
            "web_render_ws_port": None,
            **(
                {"max_sim_frequency": round(max_sim_frequency, 3)}
                if max_sim_frequency is not None
                else {}
            ),
        }

    def _load_html_page(self) -> str:
        # Prefer external client file so frontend iteration does not require
        # touching Python code. Keep string fallback for resilience.
        if WEB_RENDERER_HTML_PATH.exists():
            return WEB_RENDERER_HTML_PATH.read_text(encoding="utf-8")
        return HTML_PAGE

    def update_map(self, map_path: str, map_ext: str):
        yaml_path = map_path + ".yaml"
        img_path = map_path + map_ext
        with open(yaml_path, "r", encoding="utf-8") as f:
            metadata = scale_map_metadata(yaml.safe_load(f))
        img = np.array(Image.open(img_path).transpose(Image.FLIP_TOP_BOTTOM))
        with self._lock:
            self._map_meta = {
                "resolution": float(metadata["resolution"]),
                "origin": [float(metadata["origin"][0]), float(metadata["origin"][1])],
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
            }
            self._map_image_path = img_path

    @staticmethod
    def _downsample_points(points: Any, max_points: int):
        if not isinstance(points, list):
            return points
        n = len(points)
        if n <= max_points or max_points <= 0:
            return points
        stride = max(1, int(np.ceil(n / max_points)))
        return points[::stride]

    @staticmethod
    def _round_floats(obj: Any, digits: int):
        if isinstance(obj, (float, np.floating)):
            value = float(obj)
            if not np.isfinite(value):
                return 0.0
            return round(value, digits)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, list):
            return [WebEnvRenderer._round_floats(v, digits) for v in obj]
        if isinstance(obj, dict):
            return {k: WebEnvRenderer._round_floats(v, digits) for k, v in obj.items()}
        return obj

    def _downsample_trajectories(self, trajectories: Any, max_traj: int, max_points: int):
        if not isinstance(trajectories, list):
            return trajectories
        if len(trajectories) > max_traj:
            step = max(1, int(np.ceil(len(trajectories) / max_traj)))
            trajectories = trajectories[::step]
        trimmed = []
        for traj in trajectories:
            if isinstance(traj, list):
                trimmed.append(self._downsample_points(traj, max_points))
            else:
                trimmed.append(traj)
        return trimmed

    def _compress_dynamic_overlay(self, overlay: Dict[str, Any]) -> Dict[str, Any]:
        for key, max_pts in self._dynamic_max_points.items():
            if key in overlay:
                overlay[key] = self._downsample_points(overlay[key], max_pts)

        if "rollout_trajectory" in overlay:
            overlay["rollout_trajectory"] = self._downsample_trajectories(
                overlay["rollout_trajectory"],
                self._max_rollout_trajectories,
                self._max_rollout_points_per_trajectory,
            )
        if "optimal_trajectory" in overlay:
            overlay["optimal_trajectory"] = self._downsample_trajectories(
                overlay["optimal_trajectory"],
                self._max_optimal_trajectories,
                self._max_optimal_points_per_trajectory,
            )
        # Track borders follow the next waypoints, so they are per-frame data. The polylines
        # carry the same points as track_border_points: send the points only as a fallback.
        if overlay.get("track_border_lines"):
            overlay.pop("track_border_points", None)
        elif "track_border_points" in overlay:
            overlay["track_border_points"] = self._downsample_points(overlay["track_border_points"], 6000)
        if "track_border_lines" in overlay:
            lines = overlay.get("track_border_lines")
            if isinstance(lines, list):
                overlay["track_border_lines"] = [
                    self._downsample_points(line, 400)
                    for line in lines
                    if isinstance(line, list)
                ]

        layers = overlay.get("layers")
        if isinstance(layers, dict) and layers:
            compressed_layers = {}
            for name, spec in layers.items():
                if not isinstance(spec, dict):
                    continue
                kind = spec.get("kind")
                data = spec.get("data")
                style = dict(spec.get("style") or {})
                max_pts = int(style.get("max_points", 400))
                if kind == "points":
                    data = self._downsample_points(data, max_pts)
                elif kind == "poses":
                    data = self._downsample_points(data, max(8, min(max_pts, 64)))
                elif kind == "trajectories":
                    data = self._downsample_trajectories(
                        data,
                        int(style.get("max_trajectories", self._max_rollout_trajectories)),
                        int(style.get("max_points_per_trajectory", self._max_rollout_points_per_trajectory)),
                    )
                elif kind == "polyline":
                    if (
                        isinstance(data, list)
                        and data
                        and isinstance(data[0], list)
                        and data[0]
                        and isinstance(data[0][0], (list, tuple))
                    ):
                        data = [
                            self._downsample_points(line, max_pts)
                            for line in data
                            if isinstance(line, list)
                        ]
                    else:
                        data = self._downsample_points(data, max_pts)
                compressed_layers[str(name)] = {
                    "kind": kind,
                    "data": data,
                    "lifetime": spec.get("lifetime", "dynamic"),
                    "color": spec.get("color"),
                    "style": style,
                }
            overlay["layers"] = compressed_layers

        # Label text can become large; keep reward/control telemetry when truncating.
        labels = overlay.get("label_dict")
        if isinstance(labels, dict) and len(labels) > 32:
            priority = []
            other = []
            for key in labels.keys():
                lowered = str(key).strip().lower()
                if (
                    lowered.startswith("reward:")
                    or lowered.startswith("imu:")
                    or "control" in lowered
                ):
                    priority.append(key)
                else:
                    other.append(key)
            keep = priority + other
            keep = keep[:32]
            overlay["label_dict"] = {k: labels[k] for k in keep}

        return self._round_floats(overlay, self._float_precision_digits)

    @staticmethod
    def _wrap_angle_rad(angle: float) -> float:
        return float(math.atan2(math.sin(angle), math.cos(angle)))

    def render(self, render_obs: Dict[str, Any]):
        if not self._has_active_viewer():
            return

        car_states = render_obs.get("car_states")
        poses = []
        if car_states is not None:
            for state in car_states:
                x = float(state[POSE_X_IDX])
                y = float(state[POSE_Y_IDX])
                theta = self._wrap_angle_rad(float(state[POSE_THETA_IDX]))
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(theta)):
                    continue
                poses.append([x, y, theta])
        else:
            poses_x = render_obs.get("poses_x", [])
            poses_y = render_obs.get("poses_y", [])
            poses_theta = render_obs.get("poses_theta", [])
            for x, y, theta in zip(poses_x, poses_y, poses_theta):
                poses.append([float(x), float(y), self._wrap_angle_rad(float(theta))])

        overlay = dict(render_obs.get("web_overlay", {}) or {})
        static_overlay = {}
        for key in list(overlay.keys()):
            if key in self._static_overlay_keys:
                static_overlay[key] = overlay.pop(key)
        for key, max_pts in self._static_max_points.items():
            if key in static_overlay:
                static_overlay[key] = self._downsample_points(static_overlay[key], max_pts)
        overlay = self._compress_dynamic_overlay(overlay)

        simulation_time = float(render_obs.get("simulation_time", 0.0))
        labels = overlay.get("label_dict") if isinstance(overlay.get("label_dict"), dict) else {}
        force_publish = bool(overlay.get("force_plot_publish", False))
        try:
            step_total_reward = float(labels.get("reward: total", 0.0))
        except (TypeError, ValueError):
            step_total_reward = 0.0
        terminal_step = force_publish or step_total_reward <= -3.0

        # Pose-priority streaming: publish car poses every tick; optionally throttle dense
        # overlays (WEB_RENDER_OVERLAY_HZ). 0 Hz means full overlay every frame (pygame-like).
        publish_full_overlay = True
        if not terminal_step and self._overlay_hz > 0.0:
            min_overlay_dt = 1.0 / self._overlay_hz
            if (
                self._last_full_overlay_sim_time is not None
                and (simulation_time - float(self._last_full_overlay_sim_time)) < min_overlay_dt
                and (simulation_time - float(self._last_full_overlay_sim_time)) >= 0.0
            ):
                publish_full_overlay = False
        if not publish_full_overlay:
            light = {
                "force_plot_publish": force_publish,
                "overlay_full": False,
            }
            if isinstance(labels, dict) and labels:
                light["label_dict"] = labels
            for key in ("virtual_opponents", "detected_opponents", "virtual_opponent_size", "colors"):
                if key in overlay:
                    light[key] = overlay[key]
            overlay = light
        else:
            overlay["overlay_full"] = True

        with self._lock:
            if static_overlay:
                self._static_overlay = static_overlay

            # force_publish: re-send an unchanged frame (paused sim) so newly opened pages show it.
            if (
                not terminal_step
                and not bool(render_obs.get("force_publish", False))
                and self._last_published_sim_time is not None
                and not (self._replay_recording_enabled and self._replay_archive_preloaded)
            ):
                min_dt = 1.0 / self._publish_rate_hz
                d_sim = simulation_time - float(self._last_published_sim_time)
                # Episode reset rewinds simulation_time — never throttle those frames away.
                if d_sim >= 0.0 and d_sim < min_dt:
                    return
            self._note_publish_timing(simulation_time)
            self._last_published_sim_time = simulation_time
            if publish_full_overlay:
                self._last_full_overlay_sim_time = simulation_time
            self._frame_id += 1
            self._state = {
                "frame_id": self._frame_id,
                "ego_idx": int(render_obs.get("ego_idx", 0)),
                "simulation_time": round(simulation_time, self._float_precision_digits),
                "poses": self._round_floats(poses, self._float_precision_digits),
                "web_overlay": overlay,
                **self._car_body_payload(),
            }
            self._state.update(self._sim_timing_payload())
            if self._replay_archive_preloaded:
                pass
            elif self._replay_recording_enabled:
                self._state_history.append(self._state)
                if len(self._state_history) > self._state_history_max:
                    self._state_history = self._state_history[-self._state_history_max :]
            else:
                self._state_history.append(self._state)
                live_max = max(50, int(self._publish_rate_hz * self._live_history_max_s))
                if len(self._state_history) > live_max:
                    self._state_history = self._state_history[-live_max:]
        self._broadcast_ws_frame()

    def close(self):
        if self._ws_hub is not None:
            self._ws_hub.close()
            self._ws_hub = None
        self._server.shutdown()
        self._server.server_close()
