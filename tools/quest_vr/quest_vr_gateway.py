#!/usr/bin/env python3
"""Meta Quest 3S 6-DoF First-Person Free-Roam + Dual-Arm Stereo WebXR Gateway.

Features:
  - HTTP  on 0.0.0.0:8442 (USB `adb reverse tcp:8442 tcp:8442` -> http://localhost:8442)
  - HTTPS on 0.0.0.0:8443 (auto self-signed cert -> https://<host-ip>:8443 over Wi-Fi)
  - True 6-DoF First-Person Free-Roam (`immersive-vr`) with native 90 Hz Pose-Stamped ATW
    and permanently pinned top-left / top-right wrist-camera views
  - Race-free task switching & reset across all 5 tasks with live progress bar, ETA countdown,
    in-headset stereo loading card, and live `done()` verification (web button + Quest A button).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import os
import re
import signal
import ssl
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FRAME_MAGIC = b"MBV2"
UI_VERSION = "2026-12-12-v5"

VALID_TASKS = ("cabinet_gold", "cat_litter", "foam_parcel", "valet_tokens", "fruit_basket")

TASK_NAMES = {
    "cabinet_gold": "抽屉搜金条",
    "cat_litter": "铲猫砂",
    "foam_parcel": "泡沫快递箱",
    "valet_tokens": "杂物盘代币",
    "fruit_basket": "果筐挑坏果",
}

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RoboRookie · Quest 3S VR</title>
<style>
  :root { --bg:#0b0f17; --card:#141b27; --border:#273349; --text:#eef3fb; --muted:#8c9cb6; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; padding:14px; }
  .wrap { max-width:1040px; margin:0 auto; display:flex; flex-direction:column; gap:12px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
  .row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
  h1 { margin:0; font-size:18px; }
  .pill { padding:4px 10px; border-radius:7px; font-size:12px; font-weight:700; background:#1c2536; border:1px solid var(--border); }
  .pill.ready { background:#0f2a1a; border-color:#166534; color:#4ade80; }
  .pill.loading { background:#2c200b; border-color:#854d0e; color:#facc15; }
  .pill.error { background:#351319; border-color:#991b1b; color:#fca5a5; }
  button, input {
    background:#1d2638; color:var(--text); border:1px solid var(--border); border-radius:8px;
    padding:9px 14px; font-size:14px; font-weight:700; cursor:pointer;
  }
  button.task-btn { padding:10px 14px; font-size:14px; border-radius:10px; background:#182132; border:1px solid #2e3d59; transition:all .15s; }
  button.task-btn.active { background:#1d4ed8; border-color:#60a5fa; color:#fff; box-shadow:0 0 0 2px rgba(96,165,250,0.28); }
  button.vr { background:linear-gradient(135deg,#2563eb,#7c3aed); border-color:#60a5fa; color:#fff; font-size:17px; padding:12px 24px; transition:all .2s; }
  button.vr.pulse { box-shadow:0 0 0 4px rgba(74,222,128,0.45), 0 0 24px rgba(59,130,246,0.55); }
  button.green { background:#15803d; border-color:#22c55e; color:#fff; font-size:16px; padding:12px 22px; }
  button:disabled { opacity:0.45; cursor:not-allowed; }

  .banner { border-radius:12px; padding:14px 16px; border:1px solid var(--border); display:none; }
  .banner.loading { display:block; background:linear-gradient(135deg,#1d2233,#172033); border-color:#ca8a04; }
  .banner.ready { display:block; background:linear-gradient(135deg,#0c2918,#103321); border-color:#22c55e; }
  .banner.error { display:block; background:linear-gradient(135deg,#321218,#261117); border-color:#ef4444; }
  .banner-top { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:8px; }
  .banner-title { font-size:16px; font-weight:800; }
  .banner-meta { font-size:13px; color:#cbd5e1; font-family:monospace; }
  .bar-bg { width:100%; height:14px; background:#0b101b; border-radius:999px; overflow:hidden; border:1px solid #2b3852; }
  .bar-fill { height:100%; width:0%; border-radius:999px; background:linear-gradient(90deg,#3b82f6,#8b5cf6,#22c55e); transition:width 0.35s ease; }
  .banner-sub { margin-top:6px; font-size:13px; color:#cbd5e1; }

  .preview { width:100%; max-height:480px; object-fit:contain; background:#05070b; border-radius:10px; border:1px solid var(--border); display:block; }
  pre { background:#080b11; border:1px solid var(--border); border-radius:8px; padding:10px; max-height:180px; overflow:auto; font-size:11px; color:#94a3b8; white-space:pre-wrap; margin:8px 0 0; }
  #xrCanvas { position:fixed; inset:0; width:1px; height:1px; opacity:0; pointer-events:none; }
</style>
</head>
<body>
<canvas id="xrCanvas"></canvas>
<div class="wrap">
  <!-- Progress Bar / Ready / Verdict Banner -->
  <div id="statusBanner" class="banner">
    <div class="banner-top">
      <div id="bannerTitle" class="banner-title">--</div>
      <div id="bannerMeta" class="banner-meta">--</div>
    </div>
    <div id="barWrap" class="bar-bg"><div id="barFill" class="bar-fill"></div></div>
    <div id="bannerSub" class="banner-sub">--</div>
  </div>

  <!-- Minimal Controls: Tasks + Seed + Reset + First-Person Roam + Submit -->
  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:12px;">
      <div class="row">
        <h1>RoboRookie · Quest 3S VR</h1>
        <span id="statusPill" class="pill loading">连接中...</span>
      </div>
      <span id="fpsPill" class="pill">-- FPS</span>
    </div>

    <div class="row" style="margin-bottom:12px;">
      <button class="task-btn" data-task="cabinet_gold">抽屉金条</button>
      <button class="task-btn" data-task="cat_litter">铲猫砂</button>
      <button class="task-btn" data-task="foam_parcel">泡沫快递箱</button>
      <button class="task-btn" data-task="valet_tokens">杂物盘代币</button>
      <button class="task-btn" data-task="fruit_basket">果筐挑坏果</button>
      <span style="font-size:13px;color:var(--muted);margin-left:4px;">种子</span>
      <input id="seedIn" type="number" min="0" max="99" value="0" style="width:68px" />
      <button id="btnReset">重置</button>
    </div>

    <div class="row">
      <button id="btnFPV" class="vr" disabled>进入第一视角漫游</button>
      <button id="btnDone" class="green" disabled>提交</button>
    </div>
  </div>

  <!-- Live First-Person Preview (with pinned L/R wrist views) -->
  <div class="card">
    <img id="previewImg" class="preview" alt="Live VR preview" />
    <pre id="logPre" style="display:none"></pre>
  </div>
</div>

<script>
(() => {
  const UI_VERSION = "2026-12-12-v5";
  const $ = (id) => document.getElementById(id);
  const TASK_LABELS = {
    cabinet_gold: "抽屉搜金条",
    cat_litter: "铲猫砂",
    foam_parcel: "泡沫快递箱",
    valet_tokens: "杂物盘代币",
    fruit_basket: "果筐挑坏果",
  };
  const TASKS = ["cabinet_gold", "cat_litter", "foam_parcel", "valet_tokens", "fruit_basket"];

  let simReady = false;
  let xrSupportedVR = false;
  let wasLoading = false;
  let switchInFlight = false;
  let doneInFlight = false;
  let readyNoticeKey = "";
  let ws = null;
  let xrSession = null;
  let gl = null;
  let prog = null;
  let prog3d = null;
  let tex = null;
  let vao = null;
  let vao3d = null;
  let vbo3d = null;
  let prevBtnState = {};
  let currentTask = "cabinet_gold";
  let currentSeed = 0;
  let audioCtx = null;

  let latestFrame = null;
  let texDirty = false;
  let decoding = false;
  let pendingBuf = null;

  function unlockAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === "suspended") audioCtx.resume();
    } catch (_) {}
  }

  function playTone(notes) {
    try {
      unlockAudio();
      if (!audioCtx) return;
      const now = audioCtx.currentTime;
      notes.forEach((freq, idx) => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.11);
        gain.gain.setValueAtTime(0.001, now + idx * 0.11);
        gain.gain.exponentialRampToValueAtTime(0.18, now + idx * 0.11 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.11 + 0.28);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now + idx * 0.11);
        osc.stop(now + idx * 0.11 + 0.30);
      });
    } catch (_) {}
  }

  function playReadyChime() { playTone([523.25, 659.25, 783.99]); }
  function playFailChime() { playTone([330.0, 261.63]); }

  function highlightTaskButtons(task) {
    document.querySelectorAll(".task-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.task === task);
    });
  }

  function showBanner(kind, title, meta, pct, sub) {
    const b = $("statusBanner");
    b.className = "banner " + kind;
    $("bannerTitle").textContent = title;
    $("bannerMeta").textContent = meta || "";
    $("barWrap").style.display = (kind === "loading") ? "block" : "none";
    if (kind === "loading") $("barFill").style.width = `${Math.max(4, Math.min(100, pct || 0))}%`;
    $("bannerSub").textContent = sub || "";
  }

  const VS_SRC = `#version 300 es
    in vec2 aUnit;
    in vec2 aUv;
    uniform mat4 uProj;
    uniform mat4 uView;
    uniform vec2 uHalfSize;
    uniform float uDist;
    uniform float uCenterY;
    out vec2 vUv;
    void main() {
      vUv = aUv;
      vec3 pos = vec3(aUnit.x * uHalfSize.x, aUnit.y * uHalfSize.y + uCenterY, -uDist);
      gl_Position = uProj * uView * vec4(pos, 1.0);
    }`;
  const FS_SRC = `#version 300 es
    precision mediump float;
    in vec2 vUv;
    uniform sampler2D uTex;
    uniform float uEyeOffset;
    uniform float uEyeVMax;
    out vec4 fragColor;
    void main() {
      vec2 uv = vec2(vUv.x * 0.5 + uEyeOffset, vUv.y * uEyeVMax);
      fragColor = texture(uTex, uv);
    }`;
  const VS_3D_SRC = `#version 300 es
    in vec3 aPos;
    in vec2 aUv;
    uniform mat4 uProj;
    uniform mat4 uView;
    out vec2 vUv;
    void main() {
      vUv = aUv;
      gl_Position = uProj * uView * vec4(aPos, 1.0);
    }`;
  const FS_3D_SRC = `#version 300 es
    precision mediump float;
    in vec2 vUv;
    uniform sampler2D uTex;
    out vec4 fragColor;
    void main() {
      fragColor = texture(uTex, vUv);
    }`;

  let uLocs = {};
  let uLocs3d = {};

  // Two virtual 3D standing wrist-camera monitors positioned at the far front edge of the experiment table
  // in RoboRookie world coordinates (+X right, +Y forward across table, +Z up, TABLE_Z = 0.765m).
  const TABLE_Z = 0.765;
  function makeMonitorSpec(cx, cy, cz, halfW, halfH, yawDeg, tiltUpDeg, u0, u1) {
    const yr = yawDeg * Math.PI / 180.0;
    const pr = tiltUpDeg * Math.PI / 180.0;
    const cyw = Math.cos(yr), syw = Math.sin(yr);
    const cp = Math.cos(pr), sp = Math.sin(pr);
    const right = [cyw, syw, 0.0];
    // Up vector tilts top edge slightly away (+Y) so the monitor face pitches upward toward operator's eyes
    const up = [-sp * syw, sp * cyw, cp];
    return { center: [cx, cy, cz], right, up, halfW, halfH, u0, u1 };
  }
  const DESK_MONITORS = [
    // Left Wrist Monitor: standing at far-left of table, angled +14 deg inward, pitched +8 deg toward eyes
    makeMonitorSpec(-0.27, 0.32, TABLE_Z + 0.455, 0.21, 0.1575, 14.0, 8.0, 0.0, 320.0 / 1440.0),
    // Right Wrist Monitor: standing at far-right of table, angled -14 deg inward, pitched +8 deg toward eyes
    makeMonitorSpec( 0.27, 0.32, TABLE_Z + 0.455, 0.21, 0.1575, -14.0, 8.0, 320.0 / 1440.0, 640.0 / 1440.0),
  ];

  // A world-space sign above the left wrist monitor. Only the XR pass draws it.
  const SIGN_EXPIRY_MS = 2200;
  const taskSign = makeMonitorSpec(-0.27, 0.32, TABLE_Z + 0.747, 0.21, 0.112, 14, -7, 0, 1);
  let signVisible = true, signTexture = null, signCanvas = null;
  let signUpdated = -Infinity, signKey = "", signDirty = false;

  function taskSummary(h) {
    const v = h.verifier;
    if (!v || !Number.isInteger(v.K_total) || v.K_total < 0 || !v.detail) return null;
    const d = v.detail, total = v.K_total, count = v.recovered;
    let title, target, stats, warning = "";
    switch (h.task_id) {
      case "cabinet_gold":
        title = "Cabinet gold";
        target = "Bars on tray";
        stats = [["Drawers opened 8 cm+", d.drawers_opened_ge_8cm]];
        break;
      case "cat_litter":
        title = "Cat litter";
        target = "Clumps in bin";
        stats = [["Scooped", d.clumps_scooped + " / " + total],
                 ["Bare-hand violations", d.bare_hand_violations],
                 ["Pellets spilled", d.pellets_spilled]];
        if (d.bare_hand_violations > 0) warning = "Bare hand detected. X to reset";
        else if (d.clumps_scooped < count) warning = "Lift each clump in the scoop";
        break;
      case "foam_parcel":
        title = "Foam parcel";
        target = "Cans on mat";
        stats = [["Foam outside box", d.foam_outside_box]];
        break;
      case "valet_tokens":
        title = "Valet tokens";
        target = "Tokens in bowl";
        stats = [["Clutter off table", d.clutter_off_table]];
        break;
      case "fruit_basket":
        title = "Fruit basket";
        target = "Rotten apples in bin";
        stats = [["Good apples in bin", v.false_discard], ["Apples off table", d.off_table]];
        if (v.false_discard > 0) warning = "Remove good apples from bin";
        break;
      default: return null;
    }
    const ready = v.world_complete === true;
    return {title, target, count, total, stats, ready, warning, remaining: v.remaining};
  }

  function updateSign(h) {
    const m = taskSummary(h);
    if (!m || !simReady || h.task_id !== currentTask || Number(h.seed) !== Number(currentSeed)) {
      signUpdated = -Infinity;
      return;
    }
    signUpdated = performance.now();
    const key = JSON.stringify(m);
    if (key === signKey) return;
    if (!signCanvas) {
      signCanvas = document.createElement("canvas");
      signCanvas.width = 750;
      signCanvas.height = 400;
    }
    const ctx = signCanvas.getContext("2d");
    const accent = m.warning ? "#ffb982" : m.ready ? "#65efb9" : "#80d7ff";
    ctx.fillStyle = "#101c2a";
    ctx.fillRect(0, 0, 750, 400);
    function label(text, x, y, size, color, width, align = "left") {
      ctx.fillStyle = color;
      ctx.font = "bold " + size + "px sans-serif";
      ctx.textAlign = align;
      ctx.fillText(String(text), x, y, width);
    }
    label(m.title, 28, 52, 42, "#fff", 450);
    label(m.warning ? "CHECK" : m.ready ? "READY" : "IN PROGRESS", 722, 50, 32, accent, 240, "right");
    ctx.fillStyle = "#34465a";
    ctx.fillRect(28, 75, 694, 9);
    ctx.fillStyle = accent;
    const progress = m.total > 0 ? Math.min(1, m.count / m.total) : (m.ready ? 1 : 0);
    ctx.fillRect(28, 75, 694 * progress, 9);
    const rows = [[m.target, m.count + " / " + m.total], ...m.stats];
    rows.forEach(([name, value], i) => {
      const y = 135 + i * 54;
      label(name, 28, y, 38, i ? "#cedbe7" : "#fff", 500);
      label(value, 722, y, 40, "#fff", 175, "right");
    });
    const hint = m.warning || (m.ready ? "Press A to submit" :
      m.remaining ? m.remaining + " remaining" : "Waiting for verification");
    label(hint, 28, 373, 39, accent, 694);
    signKey = key;
    signDirty = true;
  }

  function worldToXR(p, xw) {
    return [
      xw[0]*p[0] + xw[1]*p[1] + xw[2]*p[2] + xw[9],
      xw[3]*p[0] + xw[4]*p[1] + xw[5]*p[2] + xw[10],
      xw[6]*p[0] + xw[7]*p[1] + xw[8]*p[2] + xw[11],
    ];
  }

  function buildMonitorQuadVerts(mon, xw, v0, v1) {
    const c = mon.center, r = mon.right, u = mon.up, hw = mon.halfW, hh = mon.halfH;
    const corner = (sx, sy) => worldToXR([
      c[0] + sx * hw * r[0] + sy * hh * u[0],
      c[1] + sx * hw * r[1] + sy * hh * u[1],
      c[2] + sx * hw * r[2] + sy * hh * u[2],
    ], xw);
    const bl = corner(-1, -1), br = corner(1, -1), tl = corner(-1, 1), tr = corner(1, 1);
    return new Float32Array([
      bl[0], bl[1], bl[2], mon.u0, v1,
      br[0], br[1], br[2], mon.u1, v1,
      tl[0], tl[1], tl[2], mon.u0, v0,
      tr[0], tr[1], tr[2], mon.u1, v0,
    ]);
  }

  function quatConj(q) { return [-q[0], -q[1], -q[2], q[3]]; }
  function quatMul(a, b) {
    const ax=a[0], ay=a[1], az=a[2], aw=a[3];
    const bx=b[0], by=b[1], bz=b[2], bw=b[3];
    return [
      aw*bx + ax*bw + ay*bz - az*by,
      aw*by - ax*bz + ay*bw + az*bx,
      aw*bz + ax*by - ay*bx + az*bw,
      aw*bw - ax*bx - ay*by - az*bz,
    ];
  }
  function quatToMat4(q) {
    let x=q[0], y=q[1], z=q[2], w=q[3];
    const n = Math.hypot(x, y, z, w) || 1.0;
    x /= n; y /= n; z /= n; w /= n;
    const xx=x*x, yy=y*y, zz=z*z;
    const xy=x*y, xz=x*z, yz=y*z;
    const wx=w*x, wy=w*y, wz=w*z;
    return new Float32Array([
      1 - 2*(yy+zz), 2*(xy+wz),     2*(xz-wy),     0,
      2*(xy-wz),     1 - 2*(xx+zz), 2*(yz+wx),     0,
      2*(xz+wy),     2*(yz-wx),     1 - 2*(xx+yy), 0,
      0,             0,             0,             1,
    ]);
  }

  function initWebGL(canvas) {
    gl = canvas.getContext("webgl2", { xrCompatible: true, alpha: true, antialias: true });
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    };
    prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS_SRC));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS_SRC));
    gl.linkProgram(prog);
    uLocs = {
      uProj: gl.getUniformLocation(prog, "uProj"),
      uView: gl.getUniformLocation(prog, "uView"),
      uHalfSize: gl.getUniformLocation(prog, "uHalfSize"),
      uDist: gl.getUniformLocation(prog, "uDist"),
      uCenterY: gl.getUniformLocation(prog, "uCenterY"),
      uTex: gl.getUniformLocation(prog, "uTex"),
      uEyeOffset: gl.getUniformLocation(prog, "uEyeOffset"),
      uEyeVMax: gl.getUniformLocation(prog, "uEyeVMax"),
    };
    prog3d = gl.createProgram();
    gl.attachShader(prog3d, compile(gl.VERTEX_SHADER, VS_3D_SRC));
    gl.attachShader(prog3d, compile(gl.FRAGMENT_SHADER, FS_3D_SRC));
    gl.linkProgram(prog3d);
    uLocs3d = {
      uProj: gl.getUniformLocation(prog3d, "uProj"),
      uView: gl.getUniformLocation(prog3d, "uView"),
      uTex: gl.getUniformLocation(prog3d, "uTex"),
    };
    const verts = new Float32Array([
      -1.0, -1.0,  0.0, 1.0,
       1.0, -1.0,  1.0, 1.0,
      -1.0,  1.0,  0.0, 0.0,
       1.0,  1.0,  1.0, 0.0,
    ]);
    vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    const locA = gl.getAttribLocation(prog, "aUnit");
    const locU = gl.getAttribLocation(prog, "aUv");
    gl.enableVertexAttribArray(locA);
    gl.vertexAttribPointer(locA, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(locU);
    gl.vertexAttribPointer(locU, 2, gl.FLOAT, false, 16, 8);

    vao3d = gl.createVertexArray();
    gl.bindVertexArray(vao3d);
    vbo3d = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo3d);
    gl.bufferData(gl.ARRAY_BUFFER, 20 * 4, gl.DYNAMIC_DRAW);
    const locP3 = gl.getAttribLocation(prog3d, "aPos");
    const locU3 = gl.getAttribLocation(prog3d, "aUv");
    gl.enableVertexAttribArray(locP3);
    gl.vertexAttribPointer(locP3, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(locU3);
    gl.vertexAttribPointer(locU3, 2, gl.FLOAT, false, 20, 12);
    tex = createVideoTexture();
  }

  function createVideoTexture() {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }

  async function decodeLoop(buf) {
    decoding = true;
    try {
      while (buf) {
        const dv = new DataView(buf);
        let flags = 0, qx = 0, qy = 0, qz = 0, qw = 1, tanX = 1.20, tanY = 1.00;
        let xw = null, eyeVMax = 1.0;
        let jpgSlice = buf;
        if (buf.byteLength > 84 &&
            dv.getUint8(0) === 0x4D && dv.getUint8(1) === 0x42 &&
            dv.getUint8(2) === 0x56 && dv.getUint8(3) === 0x33) {
          flags = dv.getUint32(4, true);
          qx = dv.getFloat32(8, true);
          qy = dv.getFloat32(12, true);
          qz = dv.getFloat32(16, true);
          qw = dv.getFloat32(20, true);
          tanX = dv.getFloat32(24, true);
          tanY = dv.getFloat32(28, true);
          xw = new Float32Array(12);
          for (let i = 0; i < 12; i++) xw[i] = dv.getFloat32(32 + i * 4, true);
          eyeVMax = dv.getFloat32(80, true);
          jpgSlice = buf.slice(84);
        } else if (buf.byteLength > 32 &&
            dv.getUint8(0) === 0x4D && dv.getUint8(1) === 0x42 &&
            dv.getUint8(2) === 0x56 && dv.getUint8(3) === 0x32) {
          flags = dv.getUint32(4, true);
          qx = dv.getFloat32(8, true);
          qy = dv.getFloat32(12, true);
          qz = dv.getFloat32(16, true);
          qw = dv.getFloat32(20, true);
          tanX = dv.getFloat32(24, true);
          tanY = dv.getFloat32(28, true);
          jpgSlice = buf.slice(32);
        }
        const bmp = await createImageBitmap(new Blob([jpgSlice], { type: "image/jpeg" }));
        if (latestFrame && latestFrame.bmp) latestFrame.bmp.close();
        latestFrame = { bmp, flags, quat: [qx, qy, qz, qw], tanX, tanY, xw, eyeVMax };
        texDirty = true;
        buf = pendingBuf;
        pendingBuf = null;
      }
    } catch (_) {
    } finally {
      decoding = false;
    }
  }

  function connectWS() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") return;
      if (decoding) {
        pendingBuf = ev.data;
      } else {
        decodeLoop(ev.data);
      }
    };
    ws.onclose = () => { setTimeout(connectWS, 800); };
  }

  async function sendCmd(kind, extra) {
    try {
      const res = await fetch("/api/cmd", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign({ kind }, extra || {})),
      });
      return await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  }

  async function submitDone() {
    if (!simReady || doneInFlight) return;
    doneInFlight = true;
    unlockAudio();
    try {
      const res = await sendCmd("done");
      if (res && res.ok && res.score) {
        const s = res.score;
        const ok = s.outcome === "SUCCESS";
        const fdTxt = s.false_discard > 0 ? ` · 误扔好果 ${s.false_discard}` : "";
        showBanner(
          ok ? "ready" : "error",
          ok ? `✅ 验分通过：SUCCESS` : `❌ 验分未通过：${s.outcome}`,
          `目标 ${s.recovered}/${s.K_total} · 用时 ${s.sim_time_s}s`,
          100,
          `${TASK_LABELS[s.task_id] || s.task_id} (seed=${s.seed}) · W=${s.W_world_complete}${fdTxt}`
        );
        if (ok) playReadyChime(); else playFailChime();
      } else {
        showBanner("error", "❌ 验分请求失败", "", 0, (res && res.error) ? res.error : "后端未响应");
        playFailChime();
      }
    } finally {
      doneInFlight = false;
    }
  }

  async function endActiveXR() {
    if (xrSession) {
      const s = xrSession;
      xrSession = null;
      try { await s.end(); } catch (_) {}
      await new Promise((r) => setTimeout(r, 120));
    }
  }

  window.addEventListener("pagehide", () => { if (xrSession) xrSession.end().catch(() => {}); });
  window.addEventListener("beforeunload", () => { if (xrSession) xrSession.end().catch(() => {}); });

  function isBtnDown(gp, idx) {
    if (!gp || !gp.buttons || !gp.buttons[idx]) return false;
    const b = gp.buttons[idx];
    return Boolean(b.pressed || b.value > 0.5);
  }

  async function startFPV() {
    unlockAudio();
    if (!navigator.xr) {
      showBanner("error", "当前浏览器不支持 WebXR", "", 0, "请在 Meta Quest 3S 浏览器打开本页面。");
      return;
    }
    try {
      await endActiveXR();
      if (!gl) initWebGL($("xrCanvas"));
      await gl.makeXRCompatible();
      const session = await navigator.xr.requestSession("immersive-vr", {
        optionalFeatures: ["local-floor", "bounded-floor", "hand-tracking"],
      });
      xrSession = session;
      signUpdated = -Infinity;
      signVisible = true;
      $("btnFPV").classList.remove("pulse");
      sendCmd("view_mode", { mode: "fpv" });
      connectWS();
      const layer = new XRWebGLLayer(session, gl);
      await session.updateRenderState({ baseLayer: layer, depthNear: 0.1, depthFar: 50.0 });

      let refSpace;
      try { refSpace = await session.requestReferenceSpace("local-floor"); }
      catch (_) { refSpace = await session.requestReferenceSpace("local"); }

      session.addEventListener("end", () => { xrSession = null; });

      let lastSend = 0;
      const onFrame = (t, frame) => {
        if (!xrSession) return;
        session.requestAnimationFrame(onFrame);

        const viewerPose = frame.getViewerPose(refSpace);
        if (!viewerPose) return;

        if (ws && ws.readyState === WebSocket.OPEN && (t - lastSend >= 15)) {
          lastSend = t;
          const hp = viewerPose.transform.position;
          const hq = viewerPose.transform.orientation;
          const pkt = {
            mode: "fpv",
            head: { pos: [hp.x, hp.y, hp.z], quat: [hq.x, hq.y, hq.z, hq.w] },
            stick: { lx: 0, ly: 0, rx: 0, ry: 0 },
          };

          for (const src of session.inputSources) {
            const side = src.handedness;
            if (side !== "left" && side !== "right") continue;
            const space = src.gripSpace || src.targetRaySpace;
            const pose = space ? frame.getPose(space, refSpace) : null;
            const gp = src.gamepad;
            if (gp && gp.axes) {
              const axX = gp.axes.length >= 4 ? gp.axes[2] : (gp.axes[0] || 0);
              const axY = gp.axes.length >= 4 ? gp.axes[3] : (gp.axes[1] || 0);
              if (side === "left") { pkt.stick.lx = axX; pkt.stick.ly = axY; }
              else { pkt.stick.rx = axX; pkt.stick.ry = axY; }
            }
            // Check controller buttons independent of transient pose loss
            if (gp && gp.buttons) {
              const b4 = isBtnDown(gp, 4); // Right A / Left X
              const b5 = isBtnDown(gp, 5); // Right B / Left Y
              const b3 = isBtnDown(gp, 3); // Right/Left stick press
              const k4 = side + "_4", k5 = side + "_5", k3 = side + "_3";
              if (b4 && !prevBtnState[k4]) {
                if (side === "right") submitDone();
                else if (!switchInFlight) switchTask(currentTask, currentSeed, true);
              }
              if (b5 && !prevBtnState[k5]) {
                if (side === "right") sendCmd("home");
              }
              if (b3 && !prevBtnState[k3]) {
                if (side === "right") sendCmd("recenter");
                else signVisible = !signVisible;
              }
              prevBtnState[k4] = b4; prevBtnState[k5] = b5; prevBtnState[k3] = b3;
            }
            if (pose) {
              const p = pose.transform.position;
              const q = pose.transform.orientation;
              const trig = gp && gp.buttons[0] ? gp.buttons[0].value : 0.0;
              const grip = gp && gp.buttons[1] ? (gp.buttons[1].pressed || gp.buttons[1].value > 0.55) : false;
              pkt[side] = { pos: [p.x, p.y, p.z], quat: [q.x, q.y, q.z, q.w], trigger: trig, grip };
            } else if (src.hand) {
              const wrist = src.hand.get("wrist");
              const idx = src.hand.get("index-finger-tip");
              const thm = src.hand.get("thumb-tip");
              const wp = wrist ? frame.getJointPose(wrist, refSpace) : null;
              const ip = idx ? frame.getJointPose(idx, refSpace) : null;
              const tp = thm ? frame.getJointPose(thm, refSpace) : null;
              if (wp) {
                const p = wp.transform.position, q = wp.transform.orientation;
                let trig = 0.0;
                if (ip && tp) {
                  const d = Math.hypot(
                    ip.transform.position.x - tp.transform.position.x,
                    ip.transform.position.y - tp.transform.position.y,
                    ip.transform.position.z - tp.transform.position.z
                  );
                  trig = Math.max(0, Math.min(1, (0.065 - d) / 0.045));
                }
                pkt[side] = { pos: [p.x, p.y, p.z], quat: [q.x, q.y, q.z, q.w], trigger: trig, grip: true };
              }
            }
          }
          ws.send(JSON.stringify(pkt));
        }

        const baseLayer = session.renderState.baseLayer;
        gl.bindFramebuffer(gl.FRAMEBUFFER, baseLayer.framebuffer);
        gl.clearColor(0.02, 0.03, 0.05, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        if (!latestFrame) return;
        if (texDirty) {
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, latestFrame.bmp);
          texDirty = false;
        }

        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(prog);
        gl.bindVertexArray(vao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i(uLocs.uTex, 0);
        gl.uniform1f(uLocs.uEyeVMax, latestFrame.eyeVMax || 1.0);

        const fpvReady = Boolean(latestFrame.flags & 1);
        const showMonitors = Boolean(fpvReady && (latestFrame.flags & 2) && latestFrame.xw && latestFrame.eyeVMax < 0.99);
        const dist = 2.0;
        const hw = dist * latestFrame.tanX;
        const hh = dist * latestFrame.tanY;
        gl.uniform2f(uLocs.uHalfSize, hw, hh);
        gl.uniform1f(uLocs.uDist, dist);
        gl.uniform1f(uLocs.uCenterY, 0.0);

        // Pass 1: 90 Hz ATW stereo world backdrop
        for (const view of viewerPose.views) {
          const vp = baseLayer.getViewport(view);
          gl.viewport(vp.x, vp.y, vp.width, vp.height);
          gl.uniformMatrix4fv(uLocs.uProj, false, view.projectionMatrix);
          const o = view.transform.orientation;
          const qCur = [o.x, o.y, o.z, o.w];
          const qFrame = fpvReady ? latestFrame.quat : qCur;
          const qRel = quatMul(quatConj(qCur), qFrame);
          gl.uniformMatrix4fv(uLocs.uView, false, quatToMat4(qRel));
          gl.uniform1f(uLocs.uEyeOffset, view.eye === "right" ? 0.5 : 0.0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }

        // Pass 2: Two true 3D standing wrist-camera monitors anchored at the far front edge of the table!
        if (showMonitors) {
          gl.enable(gl.CULL_FACE);
          gl.cullFace(gl.BACK);
          gl.useProgram(prog3d);
          gl.bindVertexArray(vao3d);
          gl.uniform1i(uLocs3d.uTex, 0);
          const v0 = latestFrame.eyeVMax;
          const v1 = 1.0;
          const monQuads = DESK_MONITORS.map((m) => buildMonitorQuadVerts(m, latestFrame.xw, v0, v1));
          const showSign = signVisible && simReady && signCanvas && performance.now() - signUpdated < SIGN_EXPIRY_MS;
          if (showSign) {
            if (!signTexture) signTexture = createVideoTexture();
            if (signDirty) {
              gl.bindTexture(gl.TEXTURE_2D, signTexture);
              gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, signCanvas);
              signDirty = false;
            }
            monQuads.push(buildMonitorQuadVerts(taskSign, latestFrame.xw, 0, 1));
          }
          for (const view of viewerPose.views) {
            const vp = baseLayer.getViewport(view);
            gl.viewport(vp.x, vp.y, vp.width, vp.height);
            gl.uniformMatrix4fv(uLocs3d.uProj, false, view.projectionMatrix);
            gl.uniformMatrix4fv(uLocs3d.uView, false, view.transform.inverse.matrix);
            for (const [i, qv] of monQuads.entries()) {
              gl.bindTexture(gl.TEXTURE_2D, i === DESK_MONITORS.length ? signTexture : tex);
              gl.bindBuffer(gl.ARRAY_BUFFER, vbo3d);
              gl.bufferSubData(gl.ARRAY_BUFFER, 0, qv);
              gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }
          }
          gl.disable(gl.CULL_FACE);
        }
      };
      session.requestAnimationFrame(onFrame);
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (msg.toLowerCase().includes("already an active")) {
        showBanner("error", "无法进入 VR：另一个标签页仍占着 VR 会话", "", 0, "关闭多余旧标签页后重试。");
      } else {
        showBanner("error", "启动 WebXR 失败", "", 0, msg);
      }
    }
  }

  async function checkXR() {
    if (!navigator.xr) { updateActionButtons(); return; }
    xrSupportedVR = await navigator.xr.isSessionSupported("immersive-vr").catch(() => false);
    updateActionButtons();
  }

  function updateActionButtons(loadingPct, loadingEta) {
    if (simReady) {
      $("btnFPV").disabled = !xrSupportedVR;
      $("btnDone").disabled = false;
      $("btnFPV").textContent = `进入第一视角漫游（${TASK_LABELS[currentTask] || currentTask}）`;
    } else {
      $("btnFPV").disabled = true;
      $("btnDone").disabled = true;
      const pctStr = typeof loadingPct === "number" ? ` ${loadingPct}%` : "";
      const etaStr = typeof loadingEta === "number" && loadingEta > 0 ? ` · ~${loadingEta}s` : "";
      $("btnFPV").textContent = `正在加载 ${TASK_LABELS[currentTask] || currentTask}${pctStr}${etaStr}...`;
    }
  }

  async function switchTask(task, seed, fromVR = false) {
    unlockAudio();
    switchInFlight = true;
    try {
      if (!fromVR) await endActiveXR();
      simReady = false;
      wasLoading = true;
      currentTask = task;
      currentSeed = seed;
      highlightTaskButtons(task);
      $("seedIn").value = seed;
      $("previewImg").removeAttribute("src");
      $("statusPill").className = "pill loading";
      $("statusPill").textContent = `加载中 · ${TASK_LABELS[task] || task}`;
      $("btnFPV").classList.remove("pulse");
      showBanner(
        "loading",
        `正在切换到 ${TASK_LABELS[task] || task} (seed=${seed})...`,
        "5% · 预计 ~24s",
        5,
        "正在重启仿真场景..."
      );
      updateActionButtons(5, 24);
      const res = await fetch("/api/gateway/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task, seed }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        showBanner("error", `切换任务失败（${task}）`, "", 0, err.error || `HTTP ${res.status}`);
      }
    } catch (e) {
      showBanner("error", `切换任务失败（${task}）`, "", 0, String(e));
    } finally {
      switchInFlight = false;
    }
  }

  document.querySelectorAll(".task-btn").forEach((btn) => {
    btn.onclick = () => {
      const task = btn.dataset.task;
      const seed = parseInt($("seedIn").value || "0", 10) || 0;
      switchTask(task, seed, false);
    };
  });
  $("btnReset").onclick = () => {
    const seed = parseInt($("seedIn").value || "0", 10) || 0;
    switchTask(currentTask, seed, false);
  };
  $("seedIn").onchange = () => {
    const seed = parseInt($("seedIn").value || "0", 10) || 0;
    switchTask(currentTask, seed, false);
  };
  $("btnFPV").onclick = () => startFPV();
  $("btnDone").onclick = () => submitDone();

  async function poll() {
    try {
      if (!switchInFlight) {
        const st = await (await fetch("/api/gateway/status")).json();
        if (st.ui_version && st.ui_version !== UI_VERSION && !xrSession) {
          location.reload();
          return;
        }
        currentTask = st.task || currentTask;
        currentSeed = typeof st.seed === "number" ? st.seed : currentSeed;
        highlightTaskButtons(currentTask);

        if (st.state === "ready") {
          const key = `${st.task}_${st.seed}_${st.gen}`;
          if (!simReady || readyNoticeKey !== key) {
            simReady = true;
            $("seedIn").value = st.seed;
            $("statusPill").className = "pill ready";
            $("statusPill").textContent = `就绪 · ${TASK_LABELS[st.task] || st.task} (seed=${st.seed})`;
            $("logPre").style.display = "none";
            $("previewImg").src = `/stream/mono.mjpg?t=${Date.now()}`;
            connectWS();
            updateActionButtons();

            if (wasLoading || readyNoticeKey !== key) {
              const bootS = st.boot_time_s ? `（${st.boot_time_s}s）` : "";
              showBanner(
                "ready",
                `✅ ${TASK_LABELS[st.task] || st.task} (seed=${st.seed}) 已就绪 ${bootS}`,
                "100% READY",
                100,
                xrSession ? "VR 画面已自动切到新任务。" : "点击「进入第一视角漫游」即可进入。"
              );
              $("btnFPV").classList.add("pulse");
              if (wasLoading) playReadyChime();
              wasLoading = false;
              readyNoticeKey = key;
            }
          }
          const h = await (await fetch("/api/hud", {cache: "no-store"})).json();
          if (xrSession) updateSign(h);
          $("fpsPill").textContent = `${h.fps ?? "--"} FPS`;
        } else if (st.state === "error") {
          simReady = false;
          wasLoading = true;
          $("statusPill").className = "pill error";
          $("statusPill").textContent = `启动失败 · ${TASK_LABELS[st.task] || st.task}`;
          showBanner("error", `❌ ${TASK_LABELS[st.task] || st.task} 启动失败`, `已用 ${st.uptime_s}s`, 0, "请点任务按钮或重置重试。");
          $("logPre").style.display = "block";
          $("logPre").textContent = (st.log_tail || []).join("\n");
          updateActionButtons();
        } else {
          simReady = false;
          wasLoading = true;
          const pct = st.progress_pct || 10;
          const eta = st.eta_s || 0;
          const stage = st.stage_text || "正在加载仿真环境...";
          $("statusPill").className = "pill loading";
          $("statusPill").textContent = `加载 ${TASK_LABELS[st.task] || st.task} (${pct}%)`;
          showBanner(
            "loading",
            `正在切换到 ${TASK_LABELS[st.task] || st.task} (seed=${st.seed})...`,
            `${pct}% · 已用 ${Math.round(st.uptime_s || 0)}s` + (eta > 0 ? ` · 约剩 ${eta}s` : " · 即将完成"),
            pct,
            stage
          );
          $("logPre").style.display = "block";
          $("logPre").textContent = (st.log_tail || []).join("\n");
          updateActionButtons(pct, eta);
        }
      }
    } catch (_) {}
    if (!simReady) signUpdated = -Infinity;
    setTimeout(poll, simReady && !xrSession ? 900 : 450);
  }

  checkXR();
  poll();
})();
</script>
</body>
</html>
"""


def render_loading_sbs_pkt(task: str, seed: int, pct: int, eta_s: int, stage_ascii: str) -> bytes:
    """Synthesize a crisp 1440x600 stereo loading card with live progress bar for in-VR switching."""
    w, h = 720, 600
    eye = np.full((h, w, 3), (20, 15, 11), dtype=np.uint8)
    cv2.rectangle(eye, (110, 200), (610, 400), (38, 28, 20), -1)
    cv2.rectangle(eye, (110, 200), (610, 400), (245, 158, 11), 2)
    cv2.putText(eye, f"Loading {task} (seed={seed})...", (140, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(eye, stage_ascii[:42], (140, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 210, 235), 1, cv2.LINE_AA)
    bx0, by0, bx1, by1 = 140, 310, 580, 340
    cv2.rectangle(eye, (bx0, by0), (bx1, by1), (22, 18, 14), -1)
    fill_x = bx0 + int((bx1 - bx0) * max(0.04, min(1.0, pct / 100.0)))
    cv2.rectangle(eye, (bx0, by0), (fill_x, by1), (246, 130, 59), -1)
    cv2.rectangle(eye, (bx0, by0), (bx1, by1), (120, 140, 170), 1)
    eta_txt = f"ETA ~{eta_s}s" if eta_s > 0 else "Almost ready..."
    cv2.putText(eye, f"{pct}%   |   {eta_txt}", (140, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130, 240, 170), 2, cv2.LINE_AA)

    sbs = np.concatenate([eye, eye], axis=1)
    _, buf = cv2.imencode(".jpg", sbs, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    hdr = struct.pack("<4sI4f2f", FRAME_MAGIC, 0, 0.0, 0.0, 0.0, 1.0, 1.20, 1.00)
    return hdr + buf.tobytes()


class WorkerSupervisor:
    _STAGE_RE = re.compile(r"\[STAGE\]\s+(\d+)\s+(.*)")

    def __init__(self, sim_python: str, worker_port: int, task: str, seed: int, repo_root: str):
        self.sim_python = sim_python
        self.worker_port = worker_port
        self.repo_root = repo_root
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.worker_pid: int | None = None
        self.task = task
        self.seed = seed
        self.gen = 0
        self.started_at = 0.0
        self.ready_at = 0.0
        self.avg_boot_s = 24.0
        self.stage_pct = 5
        self.stage_text = "正在启动仿真进程..."
        self.stage_ascii = "Booting Isaac Sim 5.1..."
        self.is_ready = False
        self.logs: collections.deque[str] = collections.deque(maxlen=60)

    def _kill_proc(self, proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def _stop_locked(self) -> None:
        proc = self.proc
        self.proc = None
        self.worker_pid = None
        self._kill_proc(proc)

    def switch_async(self, task: str, seed: int) -> int:
        """Synchronously advance generation & clear ready state before returning, then restart worker in background."""
        with self.lock:
            self.gen += 1
            my_gen = self.gen
            self.task = task
            self.seed = seed
            self.started_at = time.time()
            self.ready_at = 0.0
            self.is_ready = False
            self.stage_pct = 8
            self.stage_text = "正在清理旧任务并释放显存..."
            self.stage_ascii = "Stopping previous scene..."
            self.logs.clear()
            old_proc = self.proc
            self.proc = None
            self.worker_pid = None
        threading.Thread(
            target=self._finish_switch,
            args=(my_gen, task, seed, old_proc),
            daemon=True,
        ).start()
        return my_gen

    def _finish_switch(self, my_gen: int, task: str, seed: int, old_proc: subprocess.Popen | None) -> None:
        self._kill_proc(old_proc)

        with self.lock:
            if my_gen != self.gen:
                return
            self.stage_pct = 15
            self.stage_text = f"正在启动 Isaac Sim 5.1 引擎（{TASK_NAMES.get(task, task)}）..."
            self.stage_ascii = f"Starting Isaac Sim 5.1 ({task})..."

            env = os.environ.copy()
            env["OMNI_KIT_ACCEPT_EULA"] = "YES"
            env["PYTHONUNBUFFERED"] = "1"
            env["ROBOROOKIE_ROOT"] = self.repo_root
            if not env.get("ROBOROOKIE_ASSETS_DIR"):
                env["ROBOROOKIE_ASSETS_DIR"] = str(Path(self.repo_root) / "assets")

            cmd = [
                self.sim_python,
                str(HERE / "quest_vr_worker.py"),
                "--task", task,
                "--seed", str(seed),
                "--host", "127.0.0.1",
                "--port", str(self.worker_port),
            ]
            self.logs.append(f"[VR GATEWAY] Spawning gen={my_gen}: {' '.join(cmd)}")
            print(f"[VR GATEWAY] Switching gen={my_gen} -> task={task} seed={seed}", flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=self.repo_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self.proc = proc
            self.worker_pid = proc.pid
            threading.Thread(target=self._drain, args=(proc, my_gen), daemon=True).start()

    def _drain(self, proc: subprocess.Popen, my_gen: int) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            if not s:
                continue
            with self.lock:
                if my_gen != self.gen:
                    continue
                self.logs.append(s)
                m = self._STAGE_RE.search(s)
                if m:
                    pct = int(m.group(1))
                    txt = m.group(2).strip()
                    if pct > self.stage_pct:
                        self.stage_pct = pct
                    self.stage_text = txt
                    if pct < 50:
                        self.stage_ascii = "Loading 3D scene & USD assets..."
                    elif pct < 85:
                        self.stage_ascii = "Warming up dual-arm cuRobo IK..."
                    else:
                        self.stage_ascii = "Rendering first RTX stereo frame..."
                if "[QUEST VR WORKER READY]" in s:
                    self.stage_pct = 100
                    self.stage_text = "就绪"
                    self.stage_ascii = "Ready!"
            if "[QUEST VR" in s or "[STAGE]" in s or "Traceback" in s:
                print(s, flush=True)

    def mark_ready(self, gen: int) -> None:
        with self.lock:
            if gen != self.gen or self.is_ready:
                return
            self.is_ready = True
            self.ready_at = time.time()
            boot_s = max(8.0, self.ready_at - self.started_at)
            self.avg_boot_s = 0.65 * self.avg_boot_s + 0.35 * boot_s
            self.stage_pct = 100
            self.stage_text = "就绪"
            self.stage_ascii = "Ready!"

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.time()
            uptime = round(now - self.started_at, 1) if self.started_at else 0.0
            exited = self.proc is not None and self.proc.poll() is not None
            time_pct = int(min(96, 10 + (uptime / max(12.0, self.avg_boot_s)) * 86))
            pct = 100 if self.is_ready else max(self.stage_pct, min(time_pct, self.stage_pct + 28))
            pct = min(97, pct) if not self.is_ready else 100
            eta_s = 0 if self.is_ready else max(1, int(round(self.avg_boot_s - uptime)))
            boot_time_s = round(self.ready_at - self.started_at, 1) if self.ready_at else None
            return {
                "ui_version": UI_VERSION,
                "task": self.task,
                "seed": self.seed,
                "gen": self.gen,
                "worker_pid": self.worker_pid,
                "uptime_s": uptime,
                "exited": exited,
                "is_ready": self.is_ready,
                "progress_pct": pct,
                "eta_s": eta_s,
                "stage_text": self.stage_text,
                "stage_ascii": self.stage_ascii,
                "boot_time_s": boot_time_s,
                "log_tail": list(self.logs)[-25:],
            }

    def stop(self) -> None:
        with self.lock:
            self._stop_locked()


def ensure_self_signed_cert(cert_dir: Path, ip: str) -> tuple[Path, Path]:
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert = cert_dir / "cert.pem"
    key = cert_dir / "key.pem"
    if not cert.exists() or not key.exists():
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048",
                "-keyout", str(key), "-out", str(cert),
                "-days", "365", "-nodes",
                "-subj", f"/CN={ip}",
                "-addext", f"subjectAltName=IP:{ip},DNS:localhost,IP:127.0.0.1",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return cert, key


async def run_server(args: argparse.Namespace) -> None:
    sup = WorkerSupervisor(
        sim_python=args.sim_python,
        worker_port=args.worker_port,
        task=args.task,
        seed=args.seed,
        repo_root=args.repo_root,
    )
    sup.switch_async(args.task, args.seed)
    worker_base = f"http://127.0.0.1:{args.worker_port}"
    client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0))

    async def check_worker_ready(snap: dict[str, Any]) -> dict[str, Any] | None:
        if snap.get("worker_pid") is None:
            return None
        try:
            async with client.get(f"{worker_base}/health", timeout=aiohttp.ClientTimeout(total=1.5)) as r:
                h = await r.json()
                pid_ok = (h.get("pid") is None) or (int(h.get("pid", -1)) == int(snap["worker_pid"]))
                if h.get("ok") and pid_ok and h.get("task_id") == snap["task"] and int(h.get("seed", -1)) == snap["seed"]:
                    sup.mark_ready(snap["gen"])
                    return h
        except Exception:
            pass
        return None

    async def index(_):
        return web.Response(text=HTML_PAGE, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def gw_status(_):
        snap = sup.snapshot()
        if snap["exited"]:
            return web.json_response({"state": "error", **snap})
        h = await check_worker_ready(snap)
        if h is not None:
            snap = sup.snapshot()
            return web.json_response({"state": "ready", **snap, "worker_health": h})
        return web.json_response({"state": "starting", **snap})

    async def gw_switch(req: web.Request):
        body = await req.json()
        task = str(body.get("task", "cabinet_gold"))
        seed = int(body.get("seed", 0))
        if task not in VALID_TASKS:
            return web.json_response({"error": f"invalid task: {task}"}, status=400)
        gen = sup.switch_async(task, seed)
        return web.json_response({"ok": True, "task": task, "seed": seed, "gen": gen})

    async def proxy_hud(_):
        try:
            async with client.get(f"{worker_base}/api/hud", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                return web.Response(body=await r.read(), status=r.status, content_type="application/json")
        except Exception as e:
            return web.json_response({"error": str(e)}, status=503)

    async def proxy_recording(_):
        try:
            async with client.get(f"{worker_base}/api/recording", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                return web.Response(body=await r.read(), status=r.status, content_type="application/json")
        except Exception as e:
            return web.json_response({"error": str(e)}, status=503)

    async def proxy_cmd(req: web.Request):
        raw = await req.read()
        try:
            async with client.post(
                f"{worker_base}/api/cmd",
                data=raw,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=10.0),
            ) as r:
                return web.Response(body=await r.read(), status=r.status, content_type="application/json")
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=503)

    async def proxy_mono_stream(req: web.Request):
        resp = web.StreamResponse(status=200, headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store",
        })
        await resp.prepare(req)
        try:
            async with client.get(f"{worker_base}/stream/mono.mjpg", timeout=aiohttp.ClientTimeout(total=None)) as r:
                async for chunk in r.content.iter_any():
                    await resp.write(chunk)
        except Exception:
            pass
        return resp

    async def ws_handler(req: web.Request):
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
        await ws.prepare(req)

        async def push_frames():
            """Auto-reconnecting stereo frame pusher: never freezes across task switches!"""
            while not ws.closed:
                snap = sup.snapshot()
                h = await check_worker_ready(snap)
                if h is None:
                    snap = sup.snapshot()
                    try:
                        pkt = render_loading_sbs_pkt(
                            snap["task"], snap["seed"],
                            snap["progress_pct"], snap["eta_s"], snap["stage_ascii"],
                        )
                        if not ws.closed:
                            await ws.send_bytes(pkt)
                    except Exception:
                        break
                    await asyncio.sleep(0.25)
                    continue

                active_gen = snap["gen"]
                try:
                    async with client.get(f"{worker_base}/stream/sbs.bin", timeout=aiohttp.ClientTimeout(total=None)) as r:
                        buf = bytearray()
                        async for chunk in r.content.iter_any():
                            if ws.closed or sup.gen != active_gen:
                                break
                            buf.extend(chunk)
                            while len(buf) >= 4:
                                pkt_len = struct.unpack("<I", buf[:4])[0]
                                if pkt_len <= 0 or pkt_len > 4 * 1024 * 1024:
                                    buf.clear()
                                    break
                                if len(buf) < 4 + pkt_len:
                                    break
                                pkt = bytes(buf[4:4 + pkt_len])
                                del buf[:4 + pkt_len]
                                if not ws.closed:
                                    await ws.send_bytes(pkt)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(0.25)

        pusher = asyncio.create_task(push_frames())
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        async with client.post(
                            f"{worker_base}/api/xr",
                            data=msg.data.encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            timeout=aiohttp.ClientTimeout(total=0.8),
                        ) as _:
                            pass
                    except Exception:
                        pass
        finally:
            pusher.cancel()
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/api/gateway/status", gw_status)
    app.router.add_post("/api/gateway/switch", gw_switch)
    app.router.add_get("/api/hud", proxy_hud)
    app.router.add_get("/api/recording", proxy_recording)
    app.router.add_post("/api/cmd", proxy_cmd)
    app.router.add_get("/stream/mono.mjpg", proxy_mono_stream)
    app.router.add_get("/ws", ws_handler)

    runner = web.AppRunner(app)
    await runner.setup()

    site_http = web.TCPSite(runner, "0.0.0.0", args.http_port)
    await site_http.start()

    cert, key = ensure_self_signed_cert(HERE / "certs", args.advertise_ip)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(str(cert), str(key))
    site_https = web.TCPSite(runner, "0.0.0.0", args.https_port, ssl_context=ssl_ctx)
    await site_https.start()

    print(
        f"[QUEST VR GATEWAY READY]\n"
        f"  USB (adb reverse) / Desktop : http://localhost:{args.http_port}  (http://{args.advertise_ip}:{args.http_port})\n"
        f"  Quest 3S Wi-Fi (WebXR HTTPS): https://{args.advertise_ip}:{args.https_port}",
        flush=True,
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_ev.set)
    await stop_ev.wait()
    sup.stop()
    await client.close()
    await runner.cleanup()


def main():
    repo_root = str(Path(__file__).resolve().parents[2])
    p = argparse.ArgumentParser(description="RoboRookie Meta Quest 3S 6-DoF FPV WebXR Gateway")
    p.add_argument("--task", default="cabinet_gold", choices=list(VALID_TASKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--http_port", default=8442, type=int)
    p.add_argument("--https_port", default=8443, type=int)
    p.add_argument("--worker_port", default=18961, type=int)
    p.add_argument("--advertise_ip", default=os.environ.get("VR_ADVERTISE_IP", "127.0.0.1"))
    p.add_argument("--sim_python", default=os.environ.get("SIM_PYTHON", sys.executable))
    p.add_argument("--repo_root", default=os.environ.get("ROBOROOKIE_ROOT", repo_root))
    args = p.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
