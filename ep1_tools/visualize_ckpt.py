#!/usr/bin/env python
"""Render val frames of ep1 r1 (BEVDet det + FlashOCC occ) into a single HTML.

The page is a self-contained, offline replay viewer (dark theme): six camera
views with projected 3D boxes (solid = prediction, white dashed = GT), a BEV
detection panel (+/-25.6 m), occupancy prediction/GT top-down panels, a class
legend, frame playback and a score-threshold slider.

Everything (images, boxes, calibration, occupancy maps) is embedded into one
HTML file; no server or internet connection is needed to open it.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import os.path as osp
import time
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

CAM_NAMES = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
CAM_LABELS = ['左前', '正前', '右前', '左后', '正后', '右后']
DET_CLASSES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
               'barrier', 'motorcycle', 'bicycle', 'pedestrian',
               'traffic_cone']
DET_CN = ['汽车', '卡车', '工程车', '公交', '挂车', '护栏',
          '摩托车', '自行车', '行人', '锥桶']
DET_COLORS = ['#4fc3f7', '#ffb74d', '#b8e986', '#66d9b0', '#ff8fab',
              '#b8a8e8', '#d68cff', '#ffd166', '#ffe066', '#ff6b57']
OCC_CLASSES = ['others', 'barrier', 'bicycle', 'bus', 'car',
               'construction_vehicle', 'motorcycle', 'pedestrian',
               'traffic_cone', 'trailer', 'truck', 'driveable_surface',
               'other_flat', 'sidewalk', 'terrain', 'manmade',
               'vegetation', 'free']
OCC_COLORS = [
    [70, 80, 98],     # 0 others
    [112, 112, 170],  # 1 barrier
    [120, 180, 255],  # 2 bicycle
    [255, 238, 80],   # 3 bus
    [60, 190, 255],   # 4 car
    [255, 128, 64],   # 5 construction_vehicle
    [255, 72, 200],   # 6 motorcycle
    [255, 206, 92],   # 7 pedestrian
    [255, 82, 82],    # 8 traffic_cone
    [255, 150, 220],  # 9 trailer
    [108, 128, 255],  # 10 truck
    [150, 88, 196],   # 11 driveable_surface (purple like reference)
    [128, 132, 140],  # 12 other_flat
    [236, 122, 190],  # 13 sidewalk (pink)
    [176, 96, 150],   # 14 terrain
    [244, 244, 244],  # 15 manmade
    [56, 198, 112],   # 16 vegetation
    [0, 0, 0],        # 17 free (transparent / background)
]

BOX_EDGES = [(0, 1), (3, 2), (4, 5), (7, 6), (0, 3), (3, 7), (7, 4), (4, 0),
             (1, 2), (2, 6), (6, 5), (5, 1)]
BEV_CORNER_IDX = [0, 3, 7, 4]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='configs/ep1/r1.py',
                        help='config path (default: configs/ep1/r1.py)')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/r1.pth',
                        help='checkpoint path (default: ckpt/r1.pth)')
    parser.add_argument('out_html', nargs='?', default=None,
                        help='output html '
                             '(default: val/<checkpoint name>/visualize_<name>.html, '
                             'e.g. val/r1/visualize_r1.html)')
    parser.add_argument('--scenes', nargs='*', default=None,
                        help='scene names (e.g. scene-0095 scene-0103); '
                             'default: scene-0095 and scene-0103 if present')
    parser.add_argument('--threshold', type=float, default=0.30)
    parser.add_argument('--image-width', type=int, default=416,
                        help='width of embedded camera JPEGs (16:9)')
    parser.add_argument('--jpeg-quality', type=int, default=58)
    parser.add_argument('--max-frames-per-scene', type=int, default=0)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--fps', type=int, default=2)
    return parser.parse_args()


def occ_topdown(label, mask):
    """Highest non-free voxel per (x, y) column inside camera-visible mask.

    label, mask: uint8/bool arrays of shape (X, Y, Z) = (128, 128, 16).
    Returns uint8 (X, Y); 17 means no non-free visible voxel.
    """
    valid = mask & (label != 17)
    any_valid = valid.any(axis=2)
    z_rev = np.argmax(valid[:, :, ::-1], axis=2)
    z = (label.shape[2] - 1) - z_rev
    x_idx, y_idx = np.meshgrid(np.arange(label.shape[0]),
                               np.arange(label.shape[1]), indexing='ij')
    top = label[x_idx, y_idx, z]
    return np.where(any_valid, top, np.uint8(17)).astype(np.uint8)


def b64_img(img, width, height, quality):
    buf = io.BytesIO()
    img.convert('RGB').resize((width, height), Image.BILINEAR).save(
        buf, format='JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def enc_map(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode()


def get_gt_occ(info, crop=128):
    data = np.load(osp.join(info['occ_path'], 'labels.npz'))
    sem = data['semantics']
    mask = data['mask_camera'].astype(bool)
    h, w = sem.shape[:2]
    top, left = (h - crop) // 2, (w - crop) // 2
    sl = (slice(top, top + crop), slice(left, left + crop))
    return sem[sl], mask[sl]


def scene_name_of(info):
    return info['occ_path'].split('/')[-2]


def html_template():
    return r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%%</title>
<style>
:root{
  --bg:#091120; --bg2:#0c1628; --panel:#101c30; --panel2:#0c1626;
  --line:#1f2f48; --line2:#2a3d5c; --text:#dbe7f7; --muted:#8aa0be;
  --accent:#2dd4bf; --accent2:#18b79f; --chip:#18273e; --red:#ff6b57;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--text);
  font-family:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  font-size:13px;line-height:1.45}
body{padding:10px 12px 8px;min-height:100vh}
#app{max-width:1900px;margin:0 auto;display:flex;flex-direction:column;gap:8px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding:2px 2px}
.title-wrap{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;background:var(--chip);
  color:var(--accent);font-weight:700;font-size:12px;letter-spacing:.3px}
h1{font-size:19px;margin:0;font-weight:700;letter-spacing:.2px}
.sub{color:var(--muted);font-size:12px}
.header-right{display:flex;align-items:center;gap:10px;color:var(--muted);font-size:12px;flex-wrap:wrap}
.stat{color:#cfe0f5}
.pill{padding:1px 9px;border:1px solid var(--line2);border-radius:10px;color:var(--muted);font-size:11px}
.controls{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;gap:6px}
.controls .row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.spacer{flex:1 1 20px}
select,input[type=number]{background:var(--panel2);color:var(--text);border:1px solid var(--line2);
  border-radius:5px;padding:3px 6px;font-size:12px;outline:none}
select:focus,input:focus{border-color:var(--accent)}
button{background:var(--chip);color:var(--text);border:1px solid var(--line2);border-radius:5px;
  padding:4px 11px;font-size:12px;cursor:pointer;transition:background .12s,border-color .12s}
button:hover{border-color:var(--accent);background:#1d3050}
button.accent{background:var(--accent2);border-color:var(--accent);color:#04231f;font-weight:700;min-width:56px}
button.accent:hover{background:var(--accent)}
.frame-label{color:var(--muted);display:inline-flex;align-items:center;gap:5px}
.frame-label input{width:58px;text-align:center;font-variant-numeric:tabular-nums}
.ctl{display:inline-flex;align-items:center;gap:6px;color:var(--muted);white-space:nowrap}
.ctl.chk input{accent-color:var(--accent);width:14px;height:14px;margin:0}
input[type=range]{accent-color:var(--accent);cursor:pointer}
#thr{width:120px}
#thr-val{width:32px;color:var(--text);font-variant-numeric:tabular-nums}
#timeline{width:100%;height:16px;margin:0}
.subrow{font-size:11px;color:var(--muted);margin-top:-4px;display:flex;justify-content:space-between}
main{display:grid;grid-template-columns:minmax(0,1.62fr) minmax(320px,1fr);gap:10px;min-height:0}
.left{display:flex;flex-direction:column;gap:8px;min-width:0}
.cams{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.cam{position:relative;background:#050a12;border:1px solid var(--line);border-radius:6px;overflow:hidden;
  aspect-ratio:16/9;cursor:zoom-in}
.cam img{display:block;width:100%;height:100%;object-fit:fill;user-select:none}
.cam canvas{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.cam .cam-tag{position:absolute;left:6px;top:5px;background:rgba(6,12,22,.72);border:1px solid rgba(80,110,150,.45);
  border-radius:4px;padding:1px 6px;font-size:11px;color:#dbe7f7;pointer-events:none}
.bottom{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(180px,.8fr);gap:8px}
.occ-panels{display:grid;grid-template-columns:1fr 1fr;gap:8px;min-width:0}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:7px;position:relative;overflow:hidden}
.panel-title{position:absolute;left:9px;top:7px;font-size:12px;color:#dbe7f7;font-weight:600;z-index:2;
  text-shadow:0 1px 2px rgba(0,0,0,.8);pointer-events:none}
.panel-title span{color:var(--muted);font-weight:400;margin-left:4px}
.panel.occ{aspect-ratio:1/1;background:#0a1322}
.panel.occ canvas{display:block;width:100%;height:100%}
.panel.occ.hidden{display:none}
.legend{padding:10px 12px;display:flex;flex-direction:column;gap:8px;min-width:0}
.legend-title{font-size:12px;font-weight:600;color:#dbe7f7}
.legend-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;font-size:12px}
.legend-item{display:flex;align-items:center;gap:7px;color:#c8d8ee;white-space:nowrap}
.sw{width:10px;height:10px;border-radius:2px;border:1.5px solid currentColor;background:rgba(255,255,255,.04);flex:0 0 auto}
.legend-notes{margin-top:auto;color:var(--muted);font-size:11.5px;display:flex;flex-direction:column;gap:5px;line-height:1.5}
.dash-sample{display:inline-block;width:22px;height:0;border-top:1.5px dashed #ffffff;vertical-align:middle;margin-right:6px}
.bev-panel{display:flex;flex-direction:column;min-height:420px;padding:0}
#bev{display:block;width:100%;height:100%;min-height:420px;flex:1 1 auto;cursor:crosshair}
.bev-foot{position:absolute;right:9px;bottom:7px;color:var(--muted);font-size:11px;display:flex;gap:12px;pointer-events:none}
.bev-front{position:absolute;left:50%;top:8px;transform:translateX(-50%);color:var(--muted);font-size:11px;pointer-events:none}
.bev-back{position:absolute;left:50%;bottom:8px;transform:translateX(-50%);color:var(--muted);font-size:11px;pointer-events:none}
footer{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;color:#7389a8;font-size:11px;padding:0 2px 2px}
footer .hash{font-family:ui-monospace,Consolas,monospace;color:#5f7594}
#lightbox{position:fixed;inset:0;background:rgba(3,7,14,.86);display:flex;align-items:center;justify-content:center;
  z-index:50;padding:18px;cursor:zoom-out}
#lightbox.hidden{display:none}
#lightbox canvas{max-width:96vw;max-height:92vh;border:1px solid var(--line2);border-radius:8px;background:#050a12;
  box-shadow:0 18px 60px rgba(0,0,0,.55);width:auto;height:auto}
@media (max-width:1180px){main{grid-template-columns:1fr}.bev-panel{min-height:520px}}
@media (max-width:760px){.cams{grid-template-columns:repeat(2,minmax(0,1fr))}
  .bottom{grid-template-columns:1fr}.occ-panels{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="title-wrap">
      <span class="badge">%%BADGE%%</span>
      <h1>%%TITLE%%</h1>
      <span class="sub" id="subtitle">%%SUBTITLE%%</span>
    </div>
    <div class="header-right">
      <span class="stat" id="stat-top">推理 -- ms · 预测 -- · 真值 --</span>
      <span class="pill">离线 HTML 回放</span>
    </div>
  </header>

  <div class="controls">
    <div class="row">
      <select id="scene-select" title="场景"></select>
      <button id="btn-prev" title="上一帧 (←)">上一帧</button>
      <button id="btn-play" class="accent" title="播放/暂停 (空格)">播放</button>
      <button id="btn-next" title="下一帧 (→)">下一帧</button>
      <span class="frame-label">帧号 <input id="frame-input" type="number" min="1" step="1" value="1"> / <span id="frame-total">0</span></span>
      <span class="spacer"></span>
      <label class="ctl">显示阈值 <input id="thr" type="range" min="0" max="1" step="0.01" value="%%THRESHOLD%%"><span id="thr-val">%%THRESHOLD_TXT%%</span></label>
      <label class="ctl chk"><input type="checkbox" id="chk-occ-gt" checked><span>占用真值</span></label>
      <label class="ctl chk"><input type="checkbox" id="chk-cam-gt" checked><span>相机真值</span></label>
      <select id="fps-select" title="播放帧率">
        <option value="1">1 帧/秒</option>
        <option value="2">2 帧/秒</option>
        <option value="4">4 帧/秒</option>
        <option value="8">8 帧/秒</option>
      </select>
    </div>
    <div class="row"><input id="timeline" type="range" min="0" max="0" step="1" value="0"></div>
    <div class="subrow"><span id="scene-pos">场景内 - / -</span><span id="scene-name-label"></span></div>
  </div>

  <main>
    <section class="left">
      <div class="cams" id="cams"></div>
      <div class="bottom">
        <div class="occ-panels">
          <div class="panel occ" id="occ-pred-panel">
            <div class="panel-title">占用预测 <span>±25.6 m</span></div>
            <canvas id="occ-pred" width="256" height="256"></canvas>
          </div>
          <div class="panel occ" id="occ-gt-panel">
            <div class="panel-title">占用真值 <span>±25.6 m</span></div>
            <canvas id="occ-gt" width="256" height="256"></canvas>
          </div>
        </div>
        <div class="panel legend">
          <div class="legend-title">检测类别</div>
          <div class="legend-grid" id="legend-det"></div>
          <div class="legend-notes">
            <div><span class="dash-sample"></span>白色虚线为真值</div>
            <div>占用图显示相机可见区域内最高的非空体素</div>
          </div>
        </div>
      </div>
    </section>
    <section class="panel bev-panel">
      <div class="panel-title">鸟瞰检测 <span>±25.6 m</span></div>
      <div class="bev-front">前 ▲</div>
      <div class="bev-back">后</div>
      <canvas id="bev"></canvas>
      <div class="bev-foot"><span>网格 10 m</span></div>
    </section>
  </main>

  <footer>
    <span>点击画面放大　← → 切换　空格 播放或暂停　阈值仅影响显示</span>
    <span class="hash" id="build-id"></span>
  </footer>
</div>

<div id="lightbox" class="hidden"><canvas id="lightbox-canvas"></canvas></div>

<script id="data" type="application/json">%%DATA%%</script>
<script>
(function(){
'use strict';
const DATA = JSON.parse(document.getElementById('data').textContent);
const META = DATA.meta;
const EDGES = %%EDGES%%;
const BEV_IDX = %%BEV_IDX%%;
const OCC_COLORS = META.occ_colors;
const DET_COLORS = META.det_colors;

const scenes = DATA.scenes;
const flat = [];
scenes.forEach((sc, si) => sc.frames.forEach((fr, fi) => {
  fr._scene = si; fr._sidx = fi; flat.push(fr);
}));
let scenePrefix = [0];
scenes.forEach(sc => scenePrefix.push(scenePrefix[scenePrefix.length-1] + sc.frames.length));
let cur = 0;
let threshold = META.threshold;
let showOccGt = true;
let showCamGt = true;
let playing = false;
let playTimer = null;
let fps = META.fps;
let camCanvases = [];
let occPreview = document.createElement('canvas');

function b64ToU8(s){
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function hexToRgb(h){
  if (h[0] === '#') h = h.slice(1);
  return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
}
const DET_RGB = DET_COLORS.map(hexToRgb);

function setupStaticUI(){
  document.getElementById('frame-total').textContent = flat.length;
  document.getElementById('timeline').max = Math.max(flat.length - 1, 0);
  const sel = document.getElementById('scene-select');
  scenes.forEach((sc, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = sc.name + '（' + sc.frames.length + ' 帧）';
    sel.appendChild(o);
  });
  const fpsSel = document.getElementById('fps-select');
  fpsSel.value = String(fps);
  const legend = document.getElementById('legend-det');
  META.classes_cn.forEach((cn, i) => {
    const d = document.createElement('div');
    d.className = 'legend-item';
    d.innerHTML = '<span class="sw" style="color:' + DET_COLORS[i] + ';background:' +
      DET_COLORS[i] + '22"></span><span>' + cn + '</span>';
    legend.appendChild(d);
  });
  const cams = document.getElementById('cams');
  camCanvases = [];
  META.cam_labels.forEach((lab, k) => {
    const wrap = document.createElement('div');
    wrap.className = 'cam';
    wrap.dataset.k = k;
    const img = document.createElement('img');
    img.id = 'cam-img-' + k;
    img.alt = lab;
    const cv = document.createElement('canvas');
    cv.id = 'cam-cv-' + k;
    const tag = document.createElement('div');
    tag.className = 'cam-tag';
    tag.textContent = lab;
    wrap.appendChild(img); wrap.appendChild(cv); wrap.appendChild(tag);
    wrap.addEventListener('click', () => openLightbox(k));
    cams.appendChild(wrap);
    camCanvases.push(cv);
  });
  document.getElementById('build-id').textContent = META.build;
}

function projectCam(p, cam){
  // p_ego -> camera coords: R^T * (p - t)
  const R = cam.R, t = cam.t;
  const dx = p[0] - t[0], dy = p[1] - t[1], dz = p[2] - t[2];
  const xc = R[0][0]*dx + R[1][0]*dy + R[2][0]*dz;
  const yc = R[0][1]*dx + R[1][1]*dy + R[2][1]*dz;
  const zc = R[0][2]*dx + R[1][2]*dy + R[2][2]*dz;
  return [xc, yc, zc];
}
function camToPixel(pc, cam, scale){
  const K = cam.K;
  return [(K[0][0]*pc[0]/pc[2] + K[0][2])*scale,
          (K[1][1]*pc[1]/pc[2] + K[1][2])*scale];
}
function drawWireBox(ctx, corners, cam, W, H, color, dashed, lw){
  const scale = W / cam.w;
  const near = 0.15;
  const pcs = corners.map(c => projectCam(c, cam));
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.lineJoin = 'round';
  ctx.setLineDash(dashed ? [5, 4] : []);
  for (const e of EDGES){
    let a = pcs[e[0]], b = pcs[e[1]];
    const za = a[2], zb = b[2];
    if (za <= near && zb <= near) continue;
    if (za <= near || zb <= near){
      const t = (near - za) / (zb - za);
      const m = [a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t, near];
      if (za <= near) a = m; else b = m;
    }
    const pa = camToPixel(a, cam, scale);
    const pb = camToPixel(b, cam, scale);
    // skip far out-of-frame lines to reduce clutter? keep full edges clipped by canvas
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }
  ctx.restore();
}

function drawCameraView(cv, frame, k, dispW, dispH, thr, camGt, forLightbox){
  const dpr = forLightbox ? 1 : Math.min(window.devicePixelRatio || 1, 2);
  if (!forLightbox){
    if (cv.width !== Math.round(dispW*dpr) || cv.height !== Math.round(dispH*dpr)){
      cv.width = Math.round(dispW*dpr); cv.height = Math.round(dispH*dpr);
    }
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(1,0,0,1,0,0);
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.scale(forLightbox ? 1 : dpr, forLightbox ? 1 : dpr);
  const lw = Math.max(1.6, dispW / 260);
  const cam = frame.cam[k];
  if (camGt){
    for (const g of frame.gts) drawWireBox(ctx, g.c, cam, dispW, dispH, '#ffffff', true, lw);
  }
  for (const p of frame.preds){
    if (p.s < thr) continue;
    drawWireBox(ctx, p.c, cam, dispW, dispH, DET_COLORS[p.k], false, lw);
  }
}

function drawOccMap(canvas, b64){
  const arr = b64ToU8(b64);
  const N = 128;
  occPreview.width = N; occPreview.height = N;
  const pctx = occPreview.getContext('2d');
  const img = pctx.createImageData(N, N);
  const bg = [10, 19, 34];
  const d = img.data;
  for (let r = 0; r < N; r++){
    for (let c = 0; c < N; c++){
      const v = arr[(N-1-r)*N + (N-1-c)];
      let col = OCC_COLORS[v] || bg;
      if (v === 17) col = bg;
      const o = (r*N + c)*4;
      d[o] = col[0]; d[o+1] = col[1]; d[o+2] = col[2]; d[o+3] = 255;
    }
  }
  pctx.putImageData(img, 0, 0);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(1,0,0,1,0,0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(occPreview, 0, 0, canvas.width, canvas.height);
}

function drawBev(){
  const cv = document.getElementById('bev');
  const rect = cv.getBoundingClientRect();
  const cssW = Math.max(rect.width, 280);
  const cssH = Math.max(rect.height, 280);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(cssW*dpr) || cv.height !== Math.round(cssH*dpr)){
    cv.width = Math.round(cssW*dpr); cv.height = Math.round(cssH*dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,cssW,cssH);
  const frame = flat[cur];
  const padL = 44, padR = 16, padT = 34, padB = 26;
  const plot = Math.min(cssW - padL - padR, cssH - padT - padB);
  const cx = padL + (cssW - padL - padR)/2;
  const cy = padT + (cssH - padT - padB)/2;
  const R = META.range;
  const ppm = (plot/2) / R;
  const toXY = (x, y) => [cx - y*ppm, cy - x*ppm];
  // plot box
  ctx.fillStyle = '#0b1526';
  ctx.fillRect(cx - R*ppm, cy - R*ppm, 2*R*ppm, 2*R*ppm);
  ctx.strokeStyle = '#233553';
  ctx.lineWidth = 1;
  ctx.strokeRect(cx - R*ppm + .5, cy - R*ppm + .5, 2*R*ppm, 2*R*ppm);
  // grid every 10 m
  ctx.save();
  ctx.strokeStyle = '#1a2a42';
  ctx.fillStyle = '#7f95b4';
  ctx.font = '11px ui-monospace,Consolas,monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = -20; v <= 20; v += 10){
    const px = cx - v*ppm;
    const py = cy - v*ppm;
    ctx.beginPath(); ctx.moveTo(px, cy - R*ppm); ctx.lineTo(px, cy + R*ppm); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R*ppm, py); ctx.lineTo(cx + R*ppm, py); ctx.stroke();
    // vertical axis (x forward) labels on the left
    ctx.fillText(v === 0 ? '0' : (v + ' m'), cx - R*ppm - 6, py);
  }
  ctx.restore();
  // clip all BEV boxes to the plot area (GT boxes may lie outside +/-25.6 m)
  ctx.save();
  ctx.beginPath();
  ctx.rect(cx - R*ppm, cy - R*ppm, 2*R*ppm, 2*R*ppm);
  ctx.clip();
  // GT boxes (white dashed)
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = 'rgba(255,255,255,.92)';
  ctx.lineWidth = 1.5;
  for (const g of frame.gts){
    const poly = BEV_IDX.map(i => toXY(g.c[i][0], g.c[i][1]));
    ctx.beginPath();
    poly.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.closePath(); ctx.stroke();
  }
  ctx.restore();
  // prediction boxes
  for (const p of frame.preds){
    if (p.s < threshold) continue;
    const poly = BEV_IDX.map(i => toXY(p.c[i][0], p.c[i][1]));
    const col = DET_COLORS[p.k];
    ctx.save();
    ctx.strokeStyle = col;
    ctx.fillStyle = col + '22';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    poly.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]));
    ctx.closePath(); ctx.fill(); ctx.stroke();
    // heading tick: bottom face centroid -> front edge midpoint
    const c4 = p.c[4], c7 = p.c[7];
    const fmid = toXY((c4[0]+c7[0])/2, (c4[1]+c7[1])/2);
    const b0 = p.c[0], b3 = p.c[3], b7 = p.c[7], b4 = p.c[4];
    const cen = toXY((b0[0]+b3[0]+b7[0]+b4[0])/4, (b0[1]+b3[1]+b7[1]+b4[1])/4);
    ctx.beginPath(); ctx.moveTo(cen[0], cen[1]); ctx.lineTo(fmid[0], fmid[1]); ctx.stroke();
    ctx.restore();
  }
  // ego triangle
  const ego = 8.5;
  ctx.save();
  ctx.fillStyle = '#2dd4bf';
  ctx.strokeStyle = '#dffcf7';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(cx, cy - ego*1.25);
  ctx.lineTo(cx - ego*0.85, cy + ego*0.85);
  ctx.lineTo(cx + ego*0.85, cy + ego*0.85);
  ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.restore();
  ctx.restore();  // end plot clip
}

let lastFrameShown = -1;
function render(force){
  const frame = flat[cur];
  if (!frame) return;
  if (cur !== lastFrameShown || force){
    for (let k = 0; k < 6; k++){
      const img = document.getElementById('cam-img-' + k);
      if (img.getAttribute('src') !== frame.imgs[k]) img.src = frame.imgs[k];
    }
    drawOccMap(document.getElementById('occ-pred'), frame.occ_pred);
    drawOccMap(document.getElementById('occ-gt'), frame.occ_gt);
    lastFrameShown = cur;
  }
  // camera overlays (redraw on threshold/gt changes)
  const firstCam = document.getElementById('cam-cv-0');
  const dispW = firstCam.clientWidth || 448;
  const dispH = firstCam.clientHeight || 252;
  for (let k = 0; k < 6; k++){
    drawCameraView(camCanvases[k], frame, k, dispW, dispH, threshold, showCamGt, false);
  }
  drawBev();
  let nPred = 0;
  for (const p of frame.preds) if (p.s >= threshold) nPred++;
  const nGt = frame.gts.length;
  document.getElementById('stat-top').textContent =
    '推理 ' + frame.ms.toFixed(1) + ' ms · 预测 ' + nPred + ' · 真值 ' + nGt;
  document.getElementById('frame-input').value = cur + 1;
  document.getElementById('timeline').value = cur;
  const si = frame._scene, fi = frame._sidx;
  document.getElementById('scene-select').value = si;
  document.getElementById('scene-pos').textContent =
    '场景内 ' + (fi + 1) + ' / ' + scenes[si].frames.length;
  document.getElementById('scene-name-label').textContent =
    scenes[si].name + ' · ' + frame.token.slice(0, 8);
  document.getElementById('chk-occ-gt').checked = showOccGt;
  document.getElementById('occ-gt-panel').classList.toggle('hidden', !showOccGt);
  document.getElementById('thr-val').textContent = threshold.toFixed(2);
}

function setFrame(i){
  const n = flat.length;
  cur = ((i % n) + n) % n;
  render(false);
}
function gotoScene(si){
  cur = Math.min(scenePrefix[si], flat.length - 1);
  render(false);
}
function togglePlay(){
  playing = !playing;
  const btn = document.getElementById('btn-play');
  btn.textContent = playing ? '暂停' : '播放';
  if (playing){
    if (playTimer) clearInterval(playTimer);
    playTimer = setInterval(() => setFrame(cur + 1), Math.round(1000 / fps));
  } else if (playTimer){
    clearInterval(playTimer); playTimer = null;
  }
}

let lightboxCam = 0;
function drawLightbox(){
  const frame = flat[cur];
  if (!frame) return;
  const lb = document.getElementById('lightbox');
  const cv = document.getElementById('lightbox-canvas');
  const maxW = Math.min(window.innerWidth * 0.94, 1280);
  const W = Math.round(maxW), H = Math.round(W * 9 / 16);
  cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  const img = new Image();
  img.onload = () => {
    ctx.drawImage(img, 0, 0, W, H);
    drawCameraView(cv, frame, lightboxCam, W, H, threshold, showCamGt, true);
  };
  img.src = frame.imgs[lightboxCam];
}
function openLightbox(k){
  lightboxCam = k;
  document.getElementById('lightbox').classList.remove('hidden');
  drawLightbox();
}
function closeLightbox(){ document.getElementById('lightbox').classList.add('hidden'); }

function bindEvents(){
  document.getElementById('timeline').addEventListener('input', e => setFrame(+e.target.value));
  document.getElementById('scene-select').addEventListener('change', e => gotoScene(+e.target.value));
  document.getElementById('btn-prev').addEventListener('click', () => setFrame(cur - 1));
  document.getElementById('btn-next').addEventListener('click', () => setFrame(cur + 1));
  document.getElementById('btn-play').addEventListener('click', togglePlay);
  document.getElementById('frame-input').addEventListener('change', e => {
    const v = parseInt(e.target.value, 10);
    if (!isNaN(v)) setFrame(v - 1);
  });
  document.getElementById('thr').addEventListener('input', e => {
    threshold = +e.target.value;
    document.getElementById('thr-val').textContent = threshold.toFixed(2);
    render(true);
    if (!document.getElementById('lightbox').classList.contains('hidden')) drawLightbox();
  });
  document.getElementById('chk-occ-gt').addEventListener('change', e => {
    showOccGt = e.target.checked;
    document.getElementById('occ-gt-panel').classList.toggle('hidden', !showOccGt);
  });
  document.getElementById('chk-cam-gt').addEventListener('change', e => {
    showCamGt = e.target.checked;
    render(true);
    if (!document.getElementById('lightbox').classList.contains('hidden')) drawLightbox();
  });
  document.getElementById('fps-select').addEventListener('change', e => {
    fps = +e.target.value;
    if (playing) { togglePlay(); togglePlay(); }
  });
  window.addEventListener('keydown', e => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea') {
      if (e.key === 'Escape') closeLightbox();
      return;
    }
    if (e.key === 'ArrowLeft'){ e.preventDefault(); setFrame(cur - 1); }
    else if (e.key === 'ArrowRight'){ e.preventDefault(); setFrame(cur + 1); }
    else if (e.key === ' '){ e.preventDefault(); togglePlay(); }
    else if (e.key === 'Escape'){ closeLightbox(); }
  });
  document.getElementById('lightbox').addEventListener('click', closeLightbox);
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { render(true); if (!document.getElementById('lightbox').classList.contains('hidden')) drawLightbox(); }, 120);
  });
  window.addEventListener('load', () => render(true));
}

setupStaticUI();
bindEvents();
render(true);
})();
</script>
</body>
</html>
'''


def main():
    args = parse_args()
    t_start = time.time()
    torch.set_grad_enabled(False)

    ckpt_sha = hashlib.sha256(open(args.checkpoint, 'rb').read()).hexdigest()[:32]
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.eval()
    device = torch.device('cuda:%d' % args.gpu_id if torch.cuda.is_available()
                          else 'cpu')
    model.to(device)

    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    infos = dataset.data_infos

    scene_to_indices = OrderedDict()
    for i, info in enumerate(infos):
        scene_to_indices.setdefault(scene_name_of(info), []).append(i)

    if args.scenes:
        scenes = args.scenes
    else:
        scenes = [s for s in ['scene-0095', 'scene-0103'] if s in scene_to_indices]
        if not scenes:
            scenes = list(scene_to_indices.keys())[:2]
    for s in scenes:
        if s not in scene_to_indices:
            raise SystemExit('scene %s not found in val split (%d scenes)'
                             % (s, len(scene_to_indices)))

    vis_w = int(args.image_width)
    vis_h = int(round(vis_w * 9.0 / 16.0))

    # warm up the model once so per-frame timing is steady-state
    warm_idx = scene_to_indices[scenes[0]][0]
    def forward_frame(idx):
        d = dataset[idx]
        inp = d['img_inputs'][0]
        tensors = [x.unsqueeze(0).float().to(device) for x in inp]
        img_metas = [d['img_metas'][0].data]
        torch.cuda.synchronize() if device.type == 'cuda' else None
        t0 = time.perf_counter()
        feats, _, _ = model.extract_feat(
            None, img=tensors, img_metas=img_metas)
        outs = model.pts_bbox_head(feats)
        bboxes, scores, labels = model.pts_bbox_head.get_bboxes(
            outs, img_metas, rescale=True)[0]
        occ_pred = model.occ_head(feats[0]).argmax(-1)[0].cpu().numpy().astype(np.uint8)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        ms = (time.perf_counter() - t0) * 1000.0
        return (bboxes, scores, labels, occ_pred, ms)

    # warmup
    forward_frame(warm_idx)

    out_scenes = []
    total_frames = 0
    for sc_name in scenes:
        indices = scene_to_indices[sc_name]
        if args.max_frames_per_scene > 0:
            indices = indices[:args.max_frames_per_scene]
        frames = []
        for order, idx in enumerate(indices):
            info = infos[idx]
            bboxes, scores, labels, occ_pred, ms = forward_frame(idx)
            pcorners = bboxes.corners.cpu().numpy().astype(np.float64)
            pscores = scores.detach().cpu().numpy().astype(np.float64)
            plabels = labels.detach().cpu().numpy().astype(np.int64)

            ali = info['ann_infos']
            gt_t = np.asarray(ali[0], dtype=np.float32).copy()
            gt_l = np.asarray(ali[1], dtype=np.int64)
            if gt_t.size:
                gt_t[:, 2] = gt_t[:, 2] - 0.5 * gt_t[:, 5]  # center -> bottom
                gt_boxes = LiDARInstance3DBoxes(
                    torch.from_numpy(gt_t), box_dim=9)
                gcorners = gt_boxes.corners.cpu().numpy().astype(np.float64)
            else:
                gcorners = np.zeros((0, 8, 3), np.float64)

            # camera images + calibration
            imgs = []
            cams = []
            for cam_name in CAM_NAMES:
                cam = info['cams'][cam_name]
                pil = Image.open(cam['data_path'])
                orig_w, orig_h = pil.size
                imgs.append(b64_img(pil, vis_w, vis_h, args.jpeg_quality))
                qw, qx, qy, qz = cam['sensor2ego_rotation']
                R = Quaternion(qw, qx, qy, qz).rotation_matrix
                cams.append(dict(
                    R=[[round(float(v), 6) for v in row] for row in R],
                    t=[round(float(v), 5) for v in cam['sensor2ego_translation']],
                    K=[[round(float(v), 3) for v in row] for row in cam['cam_intrinsic']],
                    w=int(orig_w), h=int(orig_h)))

            # occupancy GT (center crop 128) and camera-visible top-down maps
            sem_gt, mask_cam = get_gt_occ(info, 128)
            occ_gt_td = occ_topdown(sem_gt, mask_cam)
            occ_pred_td = occ_topdown(occ_pred, mask_cam)

            frames.append(OrderedDict(
                token=info['token'],
                idx=int(idx),
                ms=round(float(ms), 2),
                imgs=imgs,
                cam=cams,
                preds=[OrderedDict(
                    c=[[round(float(v), 3) for v in pt] for pt in pcorners[b]],
                    s=round(float(pscores[b]), 3), k=int(plabels[b]))
                    for b in range(len(pscores))],
                gts=[OrderedDict(
                    c=[[round(float(v), 3) for v in pt] for pt in gcorners[b]],
                    k=int(gt_l[b]))
                    for b in range(len(gcorners))],
                occ_pred=enc_map(occ_pred_td),
                occ_gt=enc_map(occ_gt_td),
            ))
            if order == 0 or (order + 1) % 10 == 0 or order + 1 == len(indices):
                print('[%s] %d/%d frames (%.1fs elapsed)' % (
                    sc_name, order + 1, len(indices), time.time() - t_start),
                    flush=True)
        total_frames += len(frames)
        out_scenes.append(OrderedDict(name=sc_name, frames=frames))

    meta = OrderedDict(
        classes=DET_CLASSES, classes_cn=DET_CN, det_colors=DET_COLORS,
        occ_classes=OCC_CLASSES, occ_colors=OCC_COLORS,
        cam_labels=CAM_LABELS,
        range=25.6, grid=10.0, voxel=0.4,
        threshold=args.threshold, fps=args.fps,
        build='r1-' + ckpt_sha,
        checkpoint=osp.abspath(args.checkpoint),
        config=osp.abspath(args.config),
        frames_total=total_frames,
    )
    payload = OrderedDict(meta=meta, scenes=out_scenes)
    data_json = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))

    html = html_template()
    html = html.replace('%%TITLE%%', 'BEVDet + FlashOCC 单帧联合模型回放')
    html = html.replace('%%BADGE%%', 'ep1 · r1')
    html = html.replace('%%SUBTITLE%%',
                        'BEVDet 检测 + FlashOCC 占用 · epoch_1_ema · PyTorch FP32')
    html = html.replace('%%THRESHOLD%%', '%.2f' % args.threshold)
    html = html.replace('%%THRESHOLD_TXT%%', '%.2f' % args.threshold)
    html = html.replace('%%EDGES%%', json.dumps(BOX_EDGES))
    html = html.replace('%%BEV_IDX%%', json.dumps(BEV_CORNER_IDX))
    html = html.replace('%%DATA%%', data_json)

    out_path = args.out_html
    if out_path is None:
        name = osp.splitext(osp.basename(args.checkpoint))[0]
        out_path = osp.join('val', name, 'visualize_%s.html' % name)
    out_path = osp.abspath(out_path)
    os.makedirs(osp.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print('Wrote %s (%.2f MB, %d frames, %.1fs)' % (
        out_path, os.path.getsize(out_path) / 1024.0 / 1024.0,
        total_frames, time.time() - t_start))


if __name__ == '__main__':
    main()
