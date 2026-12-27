"""The single page served by ``wtl web``: HTML, CSS and JavaScript with no external assets.

The page is a plain string (no f-string), so braces in CSS and JavaScript need no
escaping. :func:`render_page` only fills the three ``__NAME__`` placeholders.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

_LOGO_FALLBACK = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="256" height="256">'
    '<circle cx="32" cy="32" r="26" fill="#FFAEC9"/><circle cx="32" cy="32" r="7" fill="#6E1437"/></svg>'
)


def _load_logo() -> str:
    """The logo ships inside the wheel; a source checkout reads it from ``assets/``."""
    here = Path(__file__).resolve()
    for path in (here.with_name("sakura-logo.svg"), here.parents[2] / "assets" / "sakura-logo.svg"):
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            continue
    return _LOGO_FALLBACK


def render_page(options: dict[str, Any]) -> str:
    logo = _load_logo()
    favicon = base64.b64encode(logo.encode("utf-8")).decode("ascii")
    # "<" is escaped so that no model name can close the script element.
    data = json.dumps(options, ensure_ascii=False).replace("<", "\\u003c")
    return (
        _PAGE.replace("__LOGO__", logo.replace('width="256" height="256"', 'width="128" height="128"'))
        .replace("__FAVICON__", favicon)
        .replace("__OPTIONS__", data)
    )


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>What The LLM</title>
<link rel="icon" href="data:image/svg+xml;base64,__FAVICON__">
<style>
:root {
  color-scheme: dark;
  --bg: #1c1c1e; --surface: #2a2a2c; --control: #39393c; --control-hi: #48484c;
  --line: rgba(255,255,255,.08); --text: #f5f5f7; --dim: #9d9da4;
  --pink: #ff7fa8; --pink-soft: #ffaec9; --plum: #45091f;
  --pink-fill: linear-gradient(180deg, #ffc9dc 0%, #ffa3c1 48%, #ff7fa8 100%);
  --ok: #30d158; --warn: #ff9f0a; --cool: #64d2ff; --bad: #ff6961;
  --ease: cubic-bezier(.32, .72, 0, 1);
}
* { box-sizing: border-box; }
html { scrollbar-gutter: stable; }
body {
  margin: 0; background: var(--bg); color: var(--text); line-height: 1.45; font-size: 15px;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", "Segoe UI", Roboto, system-ui, sans-serif;
  -webkit-font-smoothing: antialiased; -webkit-tap-highlight-color: transparent;
}
[hidden] { display: none !important; }
button, input, select { font: inherit; color: inherit; }
button { cursor: pointer; border: 0; background: none; padding: 0; }
:focus-visible { outline: 2px solid var(--pink-soft); outline-offset: 2px; }
.wrap, .top, .navbar { max-width: 760px; margin: 0 auto; }
.wrap { padding: 0 18px 80px; }
.link { color: var(--pink-soft); text-decoration: underline; text-underline-offset: 2px; }

/* Header and tab bar */
.top { position: relative; display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; row-gap: 8px; padding: 12px 18px 2px; }
.brand { grid-column: 2; position: relative; display: flex; align-items: center; justify-content: center; width: min(340px, 100%); height: 118px; }
.brand::before { content: ""; position: absolute; inset: -16px -30px; background: radial-gradient(closest-side, rgba(255,127,168,.17), transparent); pointer-events: none; }
.top .chip { grid-column: 3; justify-self: end; position: relative; }

/* A few petals drifting across the header; the far ones are smaller and soft */
.petals { position: absolute; inset: 0; overflow: hidden; pointer-events: none;
  -webkit-mask-image: linear-gradient(#000 70%, transparent); mask-image: linear-gradient(#000 70%, transparent); }
.petals i { position: absolute; left: var(--x); top: var(--y); width: var(--s); height: var(--s); opacity: var(--o); filter: blur(var(--b, 0px)); animation: fall var(--t) linear var(--w) infinite; }
.petals i::before { content: ""; display: block; width: 100%; height: 100%; background: #ffa3c1;
  -webkit-mask: var(--petal) center / contain no-repeat; mask: var(--petal) center / contain no-repeat; }
.petals { --petal: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Cpath d='M50 96C20 76 4 46 20 22C30 7 44 8 50 24C56 8 70 7 80 22C96 46 80 76 50 96Z'/%3E%3C/svg%3E"); }
@keyframes fall {
  from { translate: 0 calc(-28px - var(--y)); rotate: var(--r); }
  50% { translate: 22px calc(72px - var(--y)); }
  to { translate: -8px calc(172px - var(--y)); rotate: calc(var(--r) + 240deg); }
}

/* The blossom writes the title, then settles behind it and keeps swaying */
.brand { cursor: pointer; }
.bloom { position: absolute; left: 14px; top: -6px; opacity: .26; transform: rotate(-14deg); pointer-events: none; }
.bloom svg { display: block; animation: sway 7s ease-in-out infinite alternate; }
@keyframes sway { from { transform: rotate(-9deg) scale(.97); } to { transform: rotate(11deg) scale(1.04); } }

/* The wordmark is written by the script under the header */
.wordmark { position: relative; width: 272px; height: 52px; fill: none; stroke: url(#wordmarkFill); stroke-width: 7; stroke-linecap: round; stroke-linejoin: round; }
.wordmark path { stroke-dasharray: 1; }
.chip { background: var(--control); border-radius: 99px; padding: 5px 12px; font-size: .8rem; color: var(--pink-soft); }
.navbar { position: sticky; top: 0; z-index: 10; display: flex; justify-content: center; padding: 10px 18px; }

/* Segmented control: the thumb glides under the selected item */
.seg {
  position: relative; display: inline-flex; max-width: 100%; padding: 3px; gap: 2px;
  background: var(--control); border-radius: 99px; overflow-x: auto; scrollbar-width: none;
}
.seg::-webkit-scrollbar { display: none; }
.seg .thumb {
  position: absolute; top: 3px; bottom: 3px; left: 0; border-radius: 99px; pointer-events: none;
  background: #63636a; box-shadow: 0 1px 4px rgba(0,0,0,.28); opacity: 0;
}
.seg.ready .thumb { transition: transform .48s var(--ease), width .48s var(--ease), opacity .2s; }
.seg button {
  position: relative; z-index: 1; flex: 0 0 auto; height: 30px; padding: 0 15px; border-radius: 99px;
  font-size: .86rem; font-weight: 550; white-space: nowrap; transition: color .3s;
}
.seg.main { background: rgba(57,57,60,.82); backdrop-filter: blur(22px) saturate(1.6); -webkit-backdrop-filter: blur(22px) saturate(1.6); box-shadow: 0 6px 24px rgba(0,0,0,.28); }
.seg.main button { height: 34px; padding: 0 19px; font-size: .9rem; }
.seg.main .thumb { background: var(--pink-fill); box-shadow: inset 0 1px 0 rgba(255,255,255,.55), 0 2px 10px rgba(255,127,168,.34); }
.seg.main button[aria-selected="true"] { color: var(--plum); font-weight: 650; }

/* Buttons and fields */
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 8px; height: 42px; min-width: 132px; padding: 0 24px;
  border-radius: 99px; background: var(--control); font-weight: 600; font-size: .92rem;
  transition: transform .18s var(--ease), background .2s, filter .2s;
}
.btn:hover { background: var(--control-hi); }
.btn:active { transform: scale(.96); }
.btn.primary { background: var(--pink-fill); color: var(--plum); box-shadow: inset 0 1px 0 rgba(255,255,255,.55); }
.btn.primary:hover { filter: brightness(1.06); }
.btn.small { height: 30px; min-width: 0; padding: 0 14px; font-size: .8rem; }
.btn:disabled { opacity: .5; cursor: default; }
.actions { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; margin-top: 22px; }
input[type="text"], input[type="search"], input[type="number"], select {
  width: 100%; height: 40px; padding: 0 17px; background: var(--control); border: 0; border-radius: 99px; font-size: .92rem;
  transition: background .2s;
}
input:hover, select:hover { background: var(--control-hi); }
input::placeholder { color: var(--dim); }
select {
  appearance: none; -webkit-appearance: none; padding-right: 36px; cursor: pointer; text-overflow: ellipsis;
  background-image: linear-gradient(45deg, transparent 50%, var(--text) 50%), linear-gradient(135deg, var(--text) 50%, transparent 50%);
  background-position: right 19px center, right 14px center; background-size: 5px 5px; background-repeat: no-repeat;
}
option { background: var(--surface); }
input[type="range"] { accent-color: var(--pink); width: 180px; max-width: 100%; }
.switch { appearance: none; -webkit-appearance: none; flex: 0 0 auto; width: 48px; height: 29px; border-radius: 99px; background: var(--control-hi); position: relative; cursor: pointer; margin: 0; transition: background .3s var(--ease); }
.switch::after { content: ""; position: absolute; top: 2px; left: 2px; width: 25px; height: 25px; border-radius: 50%; background: #fff; box-shadow: 0 2px 5px rgba(0,0,0,.3); transition: transform .35s var(--ease); }
.switch:checked { background: var(--pink); }
.switch:checked::after { transform: translateX(19px); }

/* Grouped lists */
h2 { font-size: 1.06rem; font-weight: 650; letter-spacing: -.01em; margin: 34px 4px 10px; }
.list { background: var(--surface); border-radius: 18px; overflow: hidden; }
.row { position: relative; display: flex; align-items: center; justify-content: space-between; gap: 16px; width: 100%; min-height: 52px; padding: 11px 18px; text-align: left; }
.row + .row::before { content: ""; position: absolute; top: 0; left: 18px; right: 0; border-top: 1px solid var(--line); }
button.row { transition: background .18s; }
button.row:hover { background: rgba(255,255,255,.045); }
button.row:focus-visible { outline-offset: -3px; }
button.row.on { background: rgba(255,127,168,.11); }
.row .grow { flex: 1; min-width: 0; }
.row .title { display: block; font-weight: 550; overflow-wrap: anywhere; }
.row .sub { display: block; color: var(--dim); font-size: .82rem; overflow-wrap: anywhere; }
.row .val { text-align: right; font-variant-numeric: tabular-nums; max-width: 58%; overflow-wrap: anywhere; }
.row .val .sub { text-align: right; }
.chev::after { content: ""; display: block; width: 7px; height: 7px; border-top: 2px solid var(--dim); border-right: 2px solid var(--dim); transform: rotate(45deg); margin-right: 2px; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; vertical-align: 1px; }
.dot.ok { background: var(--ok); } .dot.warn { background: var(--warn); } .dot.cool { background: var(--cool); }
.dot.bad { background: var(--bad); } .dot.pink { background: var(--pink); }
.tag { display: inline-block; margin-left: 8px; padding: 1px 9px; border-radius: 99px; background: rgba(255,127,168,.18); color: var(--pink-soft); font-size: .74rem; font-weight: 600; vertical-align: 1px; }

/* Readout: large light numerals */
.center { text-align: center; }
.readout { display: flex; justify-content: center; align-items: flex-end; gap: clamp(8px, 2.4vw, 20px); margin: 30px 0 8px; }
.readout div { display: flex; flex-direction: column; align-items: center; min-width: 0; }
.readout span { font-size: .8rem; color: var(--dim); }
.readout b {
  font-family: -apple-system, "SF Pro Display", "Segoe UI Variable Display", "Segoe UI", Roboto, system-ui, sans-serif;
  font-size: clamp(48px, 12vw, 88px); font-weight: 250; line-height: 1.05; letter-spacing: -.02em; font-variant-numeric: tabular-nums;
}
.readout i { font-style: normal; font-size: clamp(30px, 7vw, 52px); font-weight: 300; color: var(--dim); line-height: 1.55; }
.name { font-size: 1.3rem; font-weight: 650; letter-spacing: -.015em; margin: 6px 0 2px; overflow-wrap: anywhere; }
.meta { color: var(--dim); font-size: .9rem; margin: 0; }
.meter { height: 8px; max-width: 460px; margin: 20px auto 7px; background: var(--control); border-radius: 99px; overflow: hidden; }
.meter span { display: flex; height: 100%; }
.meter i { display: block; height: 100%; width: 0; }
.meter.slide span { animation: slide-in 1.2s var(--ease) .1s both; }
@keyframes slide-in { from { transform: translateX(-100%); } to { transform: translateX(0); } }
.legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 16px; color: var(--dim); font-size: .8rem; margin-top: 20px; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 6px; }

/* Panels, drawer, forms */
.panel.enter { animation: enter .5s var(--ease); }
@keyframes enter { from { opacity: 0; transform: translateX(var(--dx, 18px)); } }
.panel > .center > .seg { margin-top: 14px; }
.loading .hero { opacity: .45; }
.hero { transition: opacity .25s; }
.drawer { display: grid; grid-template-rows: 0fr; transition: grid-template-rows .5s var(--ease); }
.drawer.open { grid-template-rows: 1fr; }
.drawer > div { overflow: hidden; min-height: 0; }
.filters { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin: 38px 0 12px; }
.filters .selects { display: flex; gap: 8px; }
.filters select { width: auto; height: 36px; font-size: .86rem; }
.form { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 18px; }
.field { display: flex; flex-direction: column; gap: 6px; min-width: 0; font-size: .82rem; color: var(--dim); }
.field > * { color: var(--text); }
.field.wide { grid-column: 1 / -1; }
.field .seg { align-self: flex-start; height: 40px; }
.field .seg button { height: 34px; }
.searchbar { display: flex; gap: 10px; margin-top: 20px; }
.note { background: var(--surface); border-radius: 16px; padding: 13px 18px; margin-top: 16px; font-size: .9rem; }
.note.warn { background: rgba(255,159,10,.12); color: #ffd08a; }
.note.bad { background: rgba(255,105,97,.13); color: #ffb3ae; }
.empty { text-align: center; color: var(--dim); padding: 48px 12px; margin: 0; }
.small { font-size: .82rem; color: var(--dim); }
.code { margin: 0 0 12px; background: #121214; border-radius: 18px; overflow: hidden; }
.code figcaption { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 10px 0 18px; color: var(--dim); font-size: .8rem; overflow-wrap: anywhere; }
.code pre { margin: 0; padding: 10px 18px 16px; font: .8rem/1.6 ui-monospace, "Cascadia Mono", "SF Mono", Consolas, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.heat { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: .8rem; font-variant-numeric: tabular-nums; }
.heat th { color: var(--dim); font-weight: 500; padding: 4px; text-align: center; }
.heat th:first-child { text-align: left; }
.heat button { width: 100%; padding: 8px 4px; border-radius: 11px; background: var(--surface); transition: background .2s, transform .18s var(--ease); }
.heat button:hover { background: var(--control); }
.heat button:active { transform: scale(.96); }
.versus { display: grid; grid-template-columns: 1fr auto 1fr; }
.versus > * { padding: 12px 14px; border-top: 1px solid var(--line); text-align: center; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.versus > :nth-child(-n+3) { border-top: 0; font-weight: 650; }
.versus .k { color: var(--dim); font-size: .82rem; }
.versus .best { color: var(--pink-soft); font-weight: 650; }

@media (max-width: 560px) {
  .top { grid-template-columns: 1fr; justify-items: center; }
  .top .brand, .top .chip { grid-column: 1; justify-self: center; }
  .wrap { padding: 0 12px 60px; }
  .top { padding-left: 14px; padding-right: 14px; }
  .navbar { padding-left: 10px; padding-right: 10px; }
  .seg.main { display: flex; width: 100%; }
  .seg.main button { flex: 1 0 auto; padding: 0 8px; font-size: .84rem; }
  .form { grid-template-columns: 1fr; }
  .readout i { display: none; }
  .readout { gap: 22px; }
  .filters .selects { width: 100%; }
  .filters .selects select { flex: 1; min-width: 0; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
</head>
<body>
<header class="top">
  <div class="petals" aria-hidden="true">
    <i style="--x:5%;--y:22px;--s:22px;--r:-30deg;--o:0.85;--b:0px;--t:11s;--w:-2s"></i>
    <i style="--x:14%;--y:86px;--s:12px;--r:40deg;--o:0.5;--b:1.5px;--t:14s;--w:-9s"></i>
    <i style="--x:22%;--y:30px;--s:9px;--r:120deg;--o:0.35;--b:2.5px;--t:17s;--w:-5s"></i>
    <i style="--x:28%;--y:104px;--s:17px;--r:-70deg;--o:0.65;--b:0px;--t:12s;--w:-7s"></i>
    <i style="--x:36%;--y:8px;--s:10px;--r:65deg;--o:0.45;--b:1px;--t:15s;--w:-12s"></i>
    <i style="--x:63%;--y:12px;--s:13px;--r:-15deg;--o:0.55;--b:0.8px;--t:13s;--w:-4s"></i>
    <i style="--x:70%;--y:90px;--s:19px;--r:105deg;--o:0.75;--b:0px;--t:10s;--w:-6s"></i>
    <i style="--x:76%;--y:34px;--s:10px;--r:-120deg;--o:0.4;--b:2px;--t:16s;--w:-1s"></i>
    <i style="--x:83%;--y:80px;--s:13px;--r:35deg;--o:0.6;--b:0.5px;--t:12s;--w:-10s"></i>
    <i style="--x:91%;--y:18px;--s:24px;--r:70deg;--o:0.85;--b:0px;--t:9s;--w:-3s"></i>
    <i style="--x:96%;--y:102px;--s:11px;--r:-40deg;--o:0.35;--b:2.5px;--t:18s;--w:-14s"></i>
  </div>
  <div class="brand" id="brand">
    <span class="bloom" aria-hidden="true">__LOGO__</span>
    <svg class="wordmark" viewBox="0 0 545 104" role="img" aria-label="What The LLM">
      <defs><linearGradient id="wordmarkFill" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="545" y2="0">
        <stop offset="0" stop-color="#ffd3e1"/><stop offset=".5" stop-color="#ffa3c1"/><stop offset="1" stop-color="#ff7fa8"/>
      </linearGradient></defs>
      <g transform="translate(20 0) skewX(-11)">
        <path pathLength="1" d="M10 72C14 62 19 53 25 53C31 54 27 66 26 76C25 86 28 92 34 92C43 92 49 76 52 56C50 72 47 92 59 92C69 92 76 76 76 66C76 59 74 55 72 54C71 61 77 65 88 63C101 57 113 39 116 25C119 12 114 8 109 12C103 17 101 34 100 52L97 92C99 75 106 54 118 54C128 54 125 68 123 79C121 89 125 93 131 91C138 89 141 80 145 72C151 60 162 52 174 56C168 51 154 52 148 65C142 78 143 92 154 92C165 92 172 73 175 54L170 80C168 90 173 94 179 91C188 86 196 62 209 22L199 74C196 86 200 92 207 92C214 92 219 85 223 78"/>
        <path pathLength="1" d="M193 47C202 45 212 45 221 44"/>
        <path pathLength="1" d="M250 80C254 68 262 44 267 22L256 74C253 86 257 92 263 92C272 92 280 80 284 70C292 58 302 40 305 25C308 12 303 8 298 12C292 17 290 34 288 52L282 92C284 75 291 54 303 54C313 54 310 68 308 79C306 89 310 93 316 91C322 89 325 84 328 79C337 75 352 69 352 60C352 53 343 52 337 57C329 64 326 80 332 88C339 96 354 92 362 79"/>
        <path pathLength="1" d="M250 47C259 45 269 45 278 44"/>
        <path pathLength="1" d="M387 80C399 68 413 44 416 27C419 12 413 8 408 12C402 18 400 40 397 62C394 80 394 92 402 92C408 92 413 86 417 79C428 66 441 44 444 27C447 12 441 8 436 12C430 18 428 40 425 62C422 80 422 92 430 92C436 92 439 86 442 80C446 68 451 54 458 54C464 54 463 62 462 69L458 92C461 75 468 54 478 54C487 54 486 63 484 72L481 92C484 75 491 54 501 54C510 54 509 63 507 71L505 82C503 92 508 94 514 91C520 88 524 83 527 78"/>
      </g>
    </svg>
  </div>
  <button class="chip" id="simChip" data-go="pc" hidden>Simulated PC</button>
</header>
<script>
"use strict";
(() => {
  // The blossom rides the tip of each word while it is drawn, then glides back behind the title.
  const brand = document.getElementById('brand'), bloom = brand.querySelector('.bloom'), mark = brand.querySelector('.wordmark');
  const paths = [...mark.querySelectorAll('path')];
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const PLAN = [[.3, 1.35], [1.6, .2], [1.75, .95], [2.65, .2], [2.8, 1.15]];  // start and length of each stroke, in seconds
  const WORDS = [0, 2, 4], WRITTEN = 3.95, LAND = 1.25, SMALL = .34;
  const inOut = t => t < .5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2;
  const outBack = t => 1 + 2 * (t - 1) ** 3 + (t - 1) ** 2;
  const mix = (a, b, k) => a + (b - a) * k;
  let frame = 0;

  function play() {
    cancelAnimationFrame(frame);
    if (still.matches || document.hidden) return rest();
    const home = { x: bloom.offsetLeft + bloom.offsetWidth / 2, y: bloom.offsetTop + bloom.offsetHeight / 2 };
    const outer = brand.getBoundingClientRect(), inner = mark.getBoundingClientRect();
    const tip = (path, k) => {
      const p = path.getPointAtLength(k * path.getTotalLength()), m = path.getCTM();
      return { x: m.a * p.x + m.c * p.y + m.e + inner.left - outer.left, y: m.b * p.x + m.d * p.y + m.f + inner.top - outer.top };
    };
    const at = tip(paths[0], 0);
    let began, last, from;
    draw(0);
    const step = now => {
      began ??= now;
      const t = (now - began) / 1000, dt = Math.min(.05, (now - (last ?? now)) / 1000);
      last = now;
      draw(t);
      if (t < WRITTEN) {
        const i = WORDS.findLast(n => t >= PLAN[n][0]) ?? 0;
        const goal = tip(paths[i], inOut(Math.max(0, Math.min(1, (t - PLAN[i][0]) / PLAN[i][1]))));
        const follow = 1 - Math.exp(-dt * 16);
        at.x = mix(at.x, goal.x, follow);
        at.y = mix(at.y, goal.y, follow);
        place(at, home, SMALL, t * 150, Math.min(1, t / .25), 1);
      } else {
        from ??= { x: at.x, y: at.y };
        const k = Math.min(1, (t - WRITTEN) / LAND), e = inOut(k);
        const way = { x: mix(from.x, home.x, e), y: mix(from.y, home.y, e) - 34 * Math.sin(Math.PI * e) };
        place(way, home, mix(SMALL, 1, outBack(k)), mix(WRITTEN * 150, 706, e), mix(1, .26, e), k < .45 ? 1 : 0);
        if (k === 1) return rest();
      }
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }
  function draw(t) {
    paths.forEach((path, i) => {
      const k = inOut(Math.max(0, Math.min(1, (t - PLAN[i][0]) / PLAN[i][1])));
      path.style.strokeDashoffset = 1 - k;
      path.style.opacity = k ? 1 : 0;
    });
  }
  function place(at, home, scale, angle, opacity, front) {
    bloom.style.transform = `translate(${at.x - home.x}px, ${at.y - home.y}px) rotate(${angle}deg) scale(${scale})`;
    bloom.style.opacity = opacity;
    bloom.style.zIndex = front;
  }
  function rest() {
    bloom.removeAttribute('style');
    paths.forEach(path => path.removeAttribute('style'));
  }
  brand.addEventListener('click', play);
  play();
})();
</script>
<div class="navbar">
  <nav class="seg main" id="tabs" role="tablist" aria-label="Sections">
    <button role="tab" data-v="models">Models</button>
    <button role="tab" data-v="tune">Tune</button>
    <button role="tab" data-v="search">Search</button>
    <button role="tab" data-v="compare">Compare</button>
    <button role="tab" data-v="pc">My PC</button>
  </nav>
</div>

<main class="wrap">
  <section class="panel" id="models" role="tabpanel">
    <div class="center"><div class="seg" id="picks" role="tablist" aria-label="Suggestions"></div></div>
    <div class="hero center" aria-live="polite">
      <div class="readout" id="mReadout"></div>
      <h1 class="name" id="mName">Reading your hardware</h1>
      <p class="meta" id="mMeta"></p>
      <div id="mBody" hidden>
        <div class="meter" id="mMeter"></div>
        <p class="small" id="mMeterText"></p>
        <div class="actions">
          <button class="btn" id="detailsBtn" aria-expanded="false" aria-controls="details">Details</button>
          <button class="btn primary" id="setupBtn">Set it up</button>
        </div>
      </div>
      <p class="small" id="basis" hidden></p>
    </div>
    <div class="drawer" id="details" inert><div>
      <div class="legend" id="mLegend"></div>
      <h2>Configuration</h2>
      <div class="list" id="mParams"></div>
      <h2>Speed for each file and KV cache</h2>
      <div id="mHeat"></div>
    </div></div>

    <div class="filters">
      <div class="seg" id="kind" role="tablist" aria-label="Kind of model">
        <button role="tab" data-v="chat">Chat</button>
        <button role="tab" data-v="media">Image and audio</button>
      </div>
      <div class="selects" id="chatFilters">
        <select id="useCase" aria-label="Use">
          <option value="all">All uses</option><option value="coding">Coding</option><option value="reasoning">Reasoning</option>
          <option value="general">General</option><option value="vision">Vision</option><option value="fast">Fast</option>
        </select>
        <select id="priority" aria-label="Priority">
          <option value="balanced">Balanced</option><option value="speed">Speed first</option>
          <option value="quality">Quality first</option><option value="context">Long context</option>
        </select>
      </div>
    </div>
    <div class="list" id="modelList"></div>
    <div class="list" id="tooLargeRow" style="margin-top:12px">
      <label class="row"><span class="grow">Show models that don't fit</span><input type="checkbox" class="switch" id="showAll"></label>
    </div>
  </section>

  <section class="panel" id="tune" role="tabpanel" hidden>
    <form class="form" id="tuneForm">
      <label class="field wide">Model or Hugging Face repository
        <input type="text" id="tModel" list="catalog" autocomplete="off" spellcheck="false" placeholder="qwen3.5-4b">
      </label>
      <label class="field">App<select id="tApp"></select></label>
      <label class="field">Coding agent or chat app<select id="tHarness"></select></label>
      <label class="field">Context
        <select id="tCtx">
          <option value="">Automatic</option><option value="8192">8k</option><option value="16384">16k</option>
          <option value="32768">32k</option><option value="65536">64k</option><option value="131072">128k</option>
        </select>
      </label>
      <label class="field">KV cache
        <select id="tKv"><option value="">Automatic</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option></select>
      </label>
      <div class="field">Thinking
        <div class="seg" id="tThink" role="tablist" aria-label="Thinking">
          <button type="button" role="tab" data-v="auto">Automatic</button>
          <button type="button" role="tab" data-v="on">On</button>
          <button type="button" role="tab" data-v="off">Off</button>
        </div>
      </div>
      <div class="actions field wide" style="flex-direction:row;margin-top:6px"><button class="btn primary" type="submit">Get settings</button></div>
    </form>
    <div id="tuneOut" aria-live="polite"></div>
  </section>

  <section class="panel" id="search" role="tabpanel" hidden>
    <form class="searchbar" id="searchForm" role="search">
      <input type="search" id="sQ" autocomplete="off" spellcheck="false" placeholder="Model name, repository or link" aria-label="Search models">
      <button class="btn primary" type="submit">Search</button>
    </form>
    <div id="searchOut" aria-live="polite"><p class="empty">Any GGUF model on Hugging Face can be checked against your PC.</p></div>
  </section>

  <section class="panel" id="compare" role="tabpanel" hidden>
    <form id="vsForm">
      <div class="form">
        <label class="field">First model<input type="text" id="vsA" list="catalog" value="qwen3.5-4b" autocomplete="off" spellcheck="false"></label>
        <label class="field">Second model<input type="text" id="vsB" list="catalog" value="gemma4-e2b" autocomplete="off" spellcheck="false"></label>
      </div>
      <div class="actions"><button class="btn primary" type="submit">Compare</button></div>
    </form>
    <div id="vsOut" aria-live="polite"></div>
  </section>

  <section class="panel" id="pc" role="tabpanel" hidden>
    <div id="mine" hidden>
      <h2>Your PC</h2>
      <p class="small">Read from your browser. A web page cannot see memory sizes, so check these.</p>
      <div class="form">
        <label class="field wide">Graphics card<input type="text" id="myGpu" list="gpus" autocomplete="off" spellcheck="false" placeholder="No graphics card"></label>
        <label class="field">Video memory (GiB)<input type="number" id="myVram" min="0" max="512" step="1"></label>
        <label class="field">RAM (GiB)<input type="number" id="myRam" min="2" max="1024" step="1"></label>
        <label class="field">Processor threads<input type="number" id="myCores" min="1" max="256" step="1"></label>
      </div>
      <div id="myNotes"></div>
      <div class="actions"><button class="btn" id="myReset">Detect again</button></div>
      <datalist id="gpus"></datalist>
    </div>
    <h2>Hardware</h2>
    <div class="list" id="hwList"></div>
    <div id="hwWarn"></div>
    <div class="actions"><button class="btn" id="scanBtn">Scan again</button></div>
    <div class="list" id="scanList" style="margin-top:14px" hidden></div>

    <h2>Test another PC</h2>
    <div class="center"><div class="seg" id="simMode" role="tablist" aria-label="Which PC">
      <button role="tab" data-v="this">This PC</button><button role="tab" data-v="other">Another PC</button>
    </div></div>
    <div id="simBox" hidden>
      <div class="form">
        <label class="field wide">Configuration
          <select id="preset">
            <option value="rtx3060">RTX 3060 12 GB, 32 GB RAM</option>
            <option value="rtx4060ti">RTX 4060 Ti 16 GB, 32 GB RAM</option>
            <option value="rtx3090">RTX 3090 24 GB, 64 GB RAM</option>
            <option value="rtx4090">RTX 4090 24 GB, 64 GB RAM</option>
            <option value="rtx5090">RTX 5090 32 GB, 128 GB RAM</option>
            <option value="m4pro">Apple M4 Pro, 24 GB unified</option>
            <option value="cpu32">No GPU, 32 GB RAM</option>
            <option value="custom">Custom</option>
          </select>
        </label>
      </div>
      <div class="form" id="customBox" hidden>
        <label class="field">GPU memory (GiB)<input type="number" min="0" data-sim="gpu_vram" placeholder="12"></label>
        <label class="field">GPU bandwidth (GB/s)<input type="number" min="0" data-sim="gpu_bw" placeholder="360"></label>
        <label class="field">RAM (GiB)<input type="number" min="4" data-sim="ram" placeholder="32"></label>
        <label class="field">CPU cores<input type="number" min="1" data-sim="cpu_cores" placeholder="8"></label>
      </div>
    </div>

    <h2>Memory</h2>
    <div class="list">
      <label class="row"><span class="grow"><span class="title">Plan as if other apps were closed</span><span class="sub">Uses all of the video memory</span></span><input type="checkbox" class="switch" id="totalVram" checked></label>
      <label class="row"><span class="grow"><span class="title">Video memory kept free</span><span class="sub" id="reserveText">0.25 GiB</span></span><input type="range" id="reserve" min="0" max="4" step="0.25" value="0.25"></label>
      <label class="row"><span class="grow"><span class="title">Requests at the same time</span><span class="sub" id="parallelText">1</span></span><input type="range" id="parallel" min="1" max="8" step="1" value="1"></label>
      <label class="row"><span class="grow">Context length</span><select id="ctx" style="width:150px">
        <option value="">Automatic</option><option value="4096">4k</option><option value="8192">8k</option><option value="16384">16k</option>
        <option value="32768">32k</option><option value="65536">64k</option><option value="131072">128k</option></select></label>
      <label class="row"><span class="grow">KV cache</span><select id="kv" style="width:150px"><option value="">Automatic</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option></select></label>
    </div>

    <h2>Apps for this PC</h2>
    <div class="list" id="appList"></div>
    <h2>Coding agents and chat apps</h2>
    <div class="list" id="agentList"></div>
    <div id="agentCode" style="margin-top:12px"></div>

    <p class="small center" id="calText" style="margin-top:30px"></p>
    <div class="actions">
      <button class="btn" id="syncBtn">Update model list</button>
      <button class="btn" id="exportBtn">Export report</button>
    </div>
  </section>
  <datalist id="catalog"></datalist>
</main>

<script>
"use strict";
const O = __OPTIONS__;
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

const TIERS = {
  optimal_gpu: ['ok', 'Fits on the GPU'], tight_gpu: ['warn', 'Tight on the GPU'],
  hybrid: ['cool', 'GPU and RAM'], cpu_only: ['pink', 'CPU only'], too_large: ['bad', 'Does not fit'],
};
const PICKS = { 'Best Overall': 'Best', 'Fastest Response': 'Fastest', 'Best for Coding': 'Coding', 'Max Context': 'Long context' };
const PRESETS = {
  rtx3060: { gpu_name: 'RTX 3060', gpu_vram: 12, gpu_bw: 360, ram: 32, cpu_cores: 6 },
  rtx4060ti: { gpu_name: 'RTX 4060 Ti', gpu_vram: 16, gpu_bw: 288, ram: 32, cpu_cores: 8 },
  rtx3090: { gpu_name: 'RTX 3090', gpu_vram: 24, gpu_bw: 936, ram: 64, cpu_cores: 12 },
  rtx4090: { gpu_name: 'RTX 4090', gpu_vram: 24, gpu_bw: 1008, ram: 64, cpu_cores: 16 },
  rtx5090: { gpu_name: 'RTX 5090', gpu_vram: 32, gpu_bw: 1792, ram: 128, cpu_cores: 16 },
  m4pro: { gpu_name: 'M4 Pro', gpu_vram: 18, gpu_bw: 273, ram: 24, cpu_cores: 12 },
  cpu32: { cpu_only: true, ram: 32, cpu_cores: 8 },
};
const TABS = ['models', 'tune', 'search', 'compare', 'pc'];
const GROUPS = ['Model', 'Memory', 'Speed', 'Sampling', 'Behavior', 'Server', 'Harness'];

const S = {
  tab: 'models', data: null, sel: null, compared: false,
  sim: { mode: 'this', preset: 'rtx3060', custom: {} },
  opts: { useCase: 'all', priority: 'balanced', ctx: '', kv: '', totalVram: true, reserve: 0.25, parallel: 1, all: false },
};

const dot = t => `<i class="dot ${(TIERS[t] || ['pink'])[0]}"></i>`;
const tierName = t => (TIERS[t] || [null, t])[1];
const ctxK = n => !n ? '0' : n >= 1024 ? Math.round(n / 1024) + 'k' : String(n);
const note = (text, kind = '') => `<div class="note ${kind}">${esc(text)}</div>`;

async function api(path, params) {
  if (O.static) return window.wtlBrowser.api(path, params);  // Public website: Python runs in this page.
  let res;
  try { res = await fetch(path + (params ? '?' + params : '')); }
  catch { throw new Error('The dashboard server stopped. Run wtl web again.'); }
  const data = await res.json().catch(() => ({ error: `The server answered ${res.status}.` }));
  if (data.error) throw new Error(data.error);
  return data;
}

function params(extra = {}) {
  const p = new URLSearchParams(), o = S.opts;
  if (S.sim.mode === 'other') {
    Object.entries(PRESETS[S.sim.preset] || S.sim.custom).forEach(([k, v]) => { if (v !== '') p.set(k, v === true ? '1' : v); });
  }
  p.set('total_vram', o.totalVram ? '1' : '0');
  p.set('vram_reserve', o.reserve);
  p.set('parallel', o.parallel);
  p.set('use_case', o.useCase);
  p.set('priority', o.priority);
  if (o.ctx) p.set('ctx', o.ctx);
  if (o.kv) p.set('kv', o.kv);
  if (o.all) p.set('all', '1');
  Object.entries(extra).forEach(([k, v]) => p.set(k, v));
  return p;
}

/* ---- Segmented controls ---- */
function segmented(el, onChange) {
  const place = () => {
    const thumb = el.querySelector('.thumb'), on = el.querySelector('[aria-selected="true"]');
    if (!thumb) return;
    if (!on || !on.offsetWidth) { thumb.style.opacity = 0; el.classList.remove('ready'); return; }
    thumb.style.opacity = 1;
    thumb.style.width = on.offsetWidth + 'px';
    thumb.style.transform = `translateX(${on.offsetLeft}px)`;
    // Transitions start after the first placement, so nothing slides in from the edge on load.
    if (!el.classList.contains('ready')) { void thumb.offsetWidth; el.classList.add('ready'); }
  };
  el.pick = (value, notify) => {
    if (!el.querySelector('.thumb')) el.insertAdjacentHTML('afterbegin', '<i class="thumb"></i>');
    const buttons = [...el.querySelectorAll('button')];
    const index = buttons.findIndex(b => b.dataset.v === value);
    buttons.forEach((b, i) => {
      b.setAttribute('aria-selected', i === index);
      b.tabIndex = i === Math.max(index, 0) ? 0 : -1; // The group stays reachable with nothing selected.
    });
    place();
    if (notify && onChange) onChange(value);
  };
  el.value = () => el.querySelector('[aria-selected="true"]')?.dataset.v;
  el.addEventListener('click', e => { const b = e.target.closest('button'); if (b) el.pick(b.dataset.v, true); });
  el.addEventListener('keydown', e => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const all = [...el.querySelectorAll('button')];
    const next = all[(all.indexOf(document.activeElement) + step + all.length) % all.length];
    next.focus();
    el.pick(next.dataset.v, true);
  });
  new ResizeObserver(place).observe(el);
  return el;
}

/* ---- Readout ---- */
function readout(el, items) {
  if (el.childElementCount !== items.length * 2 - 1) {
    el.innerHTML = items.map(() => '<div><span></span><b data-n="0"></b></div>').join('<i aria-hidden="true">:</i>');
  }
  el.querySelectorAll('div').forEach((cell, i) => {
    const [label, value, digits = 0, suffix = ''] = items[i];
    cell.firstChild.textContent = label;
    count(cell.lastChild, value, digits, suffix);
  });
}

function count(el, to, digits, suffix) {
  const from = Number(el.dataset.n) || 0;
  const write = v => { el.textContent = v.toFixed(digits) + suffix; };
  el.dataset.n = to;
  cancelAnimationFrame(el._frame);
  clearTimeout(el._timer);
  if (reduced.matches || document.hidden || from === to) return write(to);
  const start = performance.now();
  const step = now => {
    const t = Math.min(1, (now - start) / 500);
    write(from + (to - from) * (1 - Math.pow(1 - t, 3)));
    if (t < 1) el._frame = requestAnimationFrame(step);
  };
  el._frame = requestAnimationFrame(step);
  el._timer = setTimeout(() => write(to), 700); // Frames can be paused in a background window.
}

const speedItems = f => [
  ['tok/s', f.speed.decode_tps, f.speed.decode_tps < 10 ? 1 : 0],
  f.n_gpu_layers ? ['GiB of VRAM', f.memory.gpu_total_gib, 1] : ['GiB of RAM', f.memory.ram_total_gib, 1],
  ['context', f.ctx_size >= 1024 ? Math.round(f.ctx_size / 1024) : f.ctx_size, 0, f.ctx_size >= 1024 ? 'k' : ''],
];

/* ---- Tabs ---- */
function go(name) {
  if (!TABS.includes(name)) name = 'models';
  const direction = TABS.indexOf(name) >= TABS.indexOf(S.tab) ? 1 : -1;
  const changed = name !== S.tab;
  S.tab = name;
  $$('.panel').forEach(p => {
    const on = p.id === name;
    p.hidden = !on;
    p.classList.remove('enter');
    if (on && changed) { p.style.setProperty('--dx', 22 * direction + 'px'); void p.offsetWidth; p.classList.add('enter'); }
  });
  $('#tabs').pick(name);
  history.replaceState(null, '', name === 'models' ? location.pathname : '#' + name);
  if (changed) scrollTo({ top: 0 });
  if (name === 'pc') loadPc();
  if (name === 'compare' && !S.compared) compare();
}

/* ---- Models ---- */
let loadSeq = 0;
async function load() {
  const mine = ++loadSeq;
  $('#models').classList.add('loading');
  try {
    const data = await api('/api/recommend', params());
    if (mine !== loadSeq) return;
    S.data = data;
    renderModels();
    renderHardware(data.hardware, data.config);
    if ($('#kind').value() === 'media') loadMedia();
    if (S.tab === 'pc') loadPc();
  } catch (e) {
    if (mine !== loadSeq) return;
    $('#mName').textContent = 'Could not read the models';
    $('#mMeta').textContent = e.message;
  } finally {
    if (mine === loadSeq) $('#models').classList.remove('loading');
  }
}

function renderModels() {
  const { proposals, recommendations } = S.data;
  const picks = $('#picks');
  picks.innerHTML = '<i class="thumb"></i>' + proposals.map((p, i) => `<button role="tab" data-v="${i}">${esc(PICKS[p.label] || p.label)}</button>`).join('');
  picks.hidden = !proposals.length;
  picks.classList.remove('ready');
  const kept = S.sel && recommendations.find(r => r.model.id === S.sel.model.id);
  show(kept || proposals[0]?.fit || recommendations[0]);
  renderList();
}

function renderList() {
  if ($('#kind').value() === 'media') return;
  const list = S.data?.recommendations || [];
  $('#modelList').innerHTML = list.map((f, i) => `
    <button class="row ${S.sel && S.sel.model.id === f.model.id ? 'on' : ''}" data-fit="${i}">
      <span class="grow"><span class="title">${esc(f.model.name)}</span>
        <span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${esc(f.quant.name)}</span></span>
      <span class="val">${f.fit_tier === 'too_large' ? '' : f.speed.decode_tps.toFixed(0) + ' tok/s'}<span class="sub">${ctxK(f.ctx_size)} context</span></span>
    </button>`).join('') || '<p class="empty">No model matches. Change the use, or show the models that don\'t fit.</p>';
}

function show(fit) {
  S.sel = fit || null;
  $('#mBody').hidden = !fit;
  if (!fit) {
    $('#mReadout').innerHTML = '';
    $('#mName').textContent = 'No model fits';
    $('#mMeta').textContent = 'Lower the context length in My PC, or pick another use.';
    return;
  }
  const same = p => p?.fit.model.id === fit.model.id && p.fit.quant.name === fit.quant.name && p.fit.ctx_size === fit.ctx_size;
  const current = $('#picks').value();
  $('#picks').pick(same(S.data.proposals[current]) ? current : String(S.data.proposals.findIndex(same)));
  readout($('#mReadout'), speedItems(fit));
  $('#mName').textContent = fit.model.name;
  $('#mMeta').innerHTML = `${dot(fit.fit_tier)}${tierName(fit.fit_tier)}, file ${esc(fit.quant.name)}`;

  const m = fit.memory, gpu = fit.n_gpu_layers > 0;
  const parts = [
    ['Weights', gpu ? m.gpu_weights_gib : m.weights_gib, '#ff7fa8'],
    ['KV cache', gpu ? m.gpu_kv_gib : m.kv_cache_gib, '#ffaec9'],
    ['Vision encoder', gpu ? m.mmproj_gib || 0 : 0, '#ffd9e6'],
    ['Compute', m.compute_buffer_gib, '#b4617d'],
    ['Overhead', m.runtime_overhead_gib, '#7d4a5c'],
  ].filter(([, v]) => v > 0);
  const used = parts.reduce((sum, p) => sum + p[1], 0);
  const budget = Math.max(gpu ? fit.vram_budget_gib : fit.ram_budget_gib, used, 0.1);
  const meter = $('#mMeter');
  if (!meter.firstElementChild) meter.innerHTML = '<span><i></i><i></i><i></i><i></i><i></i></span>';
  [...meter.firstElementChild.children].forEach((bar, n) => {
    bar.style.width = parts[n] ? (parts[n][1] / budget * 100) + '%' : '0';
    if (parts[n]) bar.style.background = parts[n][2];
  });
  // The filled part slides in again each time the figures change.
  const shape = parts.map(p => p[1].toFixed(2)).join() + budget.toFixed(2);
  if (meter.dataset.shape !== shape) {
    meter.dataset.shape = shape;
    meter.classList.remove('slide');
    void meter.offsetWidth;  // Restarts the animation.
    meter.classList.add('slide');
  }
  $('#mMeterText').textContent = `${used.toFixed(1)} of ${budget.toFixed(1)} GiB of ${gpu ? 'video memory' : 'RAM'} used`;
  $('#mLegend').innerHTML = parts.map(([k, v, c]) => `<span><i style="background:${c}"></i>${k} ${v.toFixed(2)} GiB</span>`).join('');

  const s = fit.speed, sm = fit.sampling || {};
  const rows = [
    ['Layers on the GPU', `${fit.n_gpu_layers} of ${fit.total_layers}`],
    ['Expected speed', `${s.decode_tps_low.toFixed(0)} to ${s.decode_tps_high.toFixed(0)} tok/s`],
    ['Prompt reading', `${s.prefill_tps.toFixed(0)} tok/s`],
    ['Limited by', s.bottleneck.replaceAll('_', ' ').replace('gpu', 'GPU').replace('ram', 'RAM').replace('cpu', 'CPU')],
    ['KV cache type', fit.kv_cache_type],
    ['Longest context on the GPU', fit.max_gpu_ctx ? ctxK(fit.max_gpu_ctx) : 'None'],
    ['RAM used', `${m.ram_total_gib.toFixed(1)} of ${fit.ram_budget_gib.toFixed(1)} GiB`],
    ['Temperature', sm.temperature],
    ['Top-p, top-k', sm.top_p != null ? `${sm.top_p}, ${sm.top_k}` : null],
    ['Score', `${fit.score.toFixed(0)} of 100`],
  ].filter(([, v]) => v !== null && v !== undefined);
  $('#mParams').innerHTML = rows.map(([k, v]) => `<div class="row"><span>${k}</span><span class="val">${esc(v)}</span></div>`).join('');
  if ($('#details').classList.contains('open')) loadHeat();
  renderList();
}

let heatSeq = 0;
async function loadHeat() {
  const fit = S.sel, mine = ++heatSeq;
  if (!fit) return;
  try {
    const m = await api('/api/compare', params({ model: fit.model.id }));
    if (mine !== heatSeq) return;
    S.cells = m.cells;
    $('#mHeat').innerHTML = `<table class="heat"><thead><tr><th>File</th>${m.kv_types.map(k => `<th>KV ${k}</th>`).join('')}</tr></thead><tbody>` +
      m.quants.map(q => `<tr><td>${esc(q)}</td>` + m.kv_types.map(kv => {
        const n = m.cells.findIndex(c => c.quant.name === q && c.kv_cache_type === kv), c = m.cells[n];
        if (!c) return '<td></td>';
        return `<td><button data-cell="${n}" title="${tierName(c.fit_tier)}, ${c.memory.total_gib.toFixed(1)} GiB">${dot(c.fit_tier)}${c.fit_tier === 'too_large' ? 'no' : c.speed.decode_tps.toFixed(0)}</button></td>`;
      }).join('') + '</tr>').join('') + '</tbody></table>';
  } catch (e) {
    if (mine === heatSeq) $('#mHeat').innerHTML = note(e.message, 'bad');
  }
}

async function loadMedia() {
  try {
    const d = await api('/api/media', params());
    if ($('#kind').value() !== 'media') return;
    $('#modelList').innerHTML = d.media.map(r => `
      <div class="row">
        <span class="grow"><span class="title">${esc(r.model.name)}</span>
          <span class="sub">${dot(r.fit_tier)}${tierName(r.fit_tier)}, ${esc(r.model.category)} with ${esc(r.model.recommended_tool)}</span></span>
        <span class="val">${r.model.vram_required_gib.toFixed(1)} GiB<span class="sub">${esc(r.estimated_speed)}</span></span>
      </div>`).join('');
  } catch (e) {
    $('#modelList').innerHTML = `<p class="empty">${esc(e.message)}</p>`;
  }
}

/* ---- Tune ---- */
function code(title, text) {
  return `<figure class="code"><figcaption><span>${esc(title)}</span><button class="btn small" type="button" data-copy>Copy</button></figcaption><pre>${esc(text.trimEnd())}</pre></figure>`;
}

function settingRows(settings) {
  return '<div class="list">' + settings.map(s => `
    <div class="row"><span class="grow"><span class="title">${esc(s.name)}</span><span class="sub">${esc(s.why)}</span></span>
      <span class="val">${esc(s.value)}</span></div>`).join('') + '</div>';
}

let tuneSeq = 0;
async function tune() {
  const model = $('#tModel').value.trim(), out = $('#tuneOut'), mine = ++tuneSeq;
  if (!model) { out.innerHTML = note('Type a model name or a Hugging Face repository first.', 'warn'); $('#tModel').focus(); return; }
  out.innerHTML = '<p class="empty">Working out the settings</p>';
  const p = params({ model, app: $('#tApp').value, harness: $('#tHarness').value, thinking: $('#tThink').value() });
  [['ctx', '#tCtx'], ['kv', '#tKv']].forEach(([key, id]) => { p.delete(key); if ($(id).value) p.set(key, $(id).value); });
  try {
    const t = await api('/api/tune', p);
    if (mine !== tuneSeq) return;
    const f = t.fit;
    const groups = GROUPS.map(g => [g, t.settings.filter(s => s.group === g)]).filter(([, l]) => l.length);
    const appFiles = ['Modelfile', 'start-llama-server.ps1', 'start-llama-server.sh'];
    let html = `<div class="center"><div class="readout" id="tReadout"></div>
      <h1 class="name">${esc(t.model_name)}</h1>
      <p class="meta">${dot(f.fit_tier)}${tierName(f.fit_tier)}, file ${esc(f.quant.name)}, for ${esc(t.app_name)}</p></div>`;
    html += t.warnings.map(w => note(w, 'warn')).join('');

    if (t.commands.length) {
      html += '<h2>Start the model</h2>';
      if (t.env_script) html += code('Server environment, PowerShell', t.env_script);
      t.files.filter(x => x.name === 'Modelfile').forEach(x => { html += code('Modelfile', x.content); });
      html += code('Commands', t.commands.join('\n'));
    }
    if (t.harness_setup) {
      html += `<h2>Connect ${esc(t.harness)}</h2>`;
      t.files.filter(x => !appFiles.includes(x.name)).forEach(x => { html += code(`${x.name}, in ${x.target}`, x.content); });
      if (t.harness_env_script) html += code('Environment, PowerShell', t.harness_env_script);
      if (t.harness_setup.run) html += code('Run', t.harness_setup.run);
      if (t.harness_setup.settings.length) html += settingRows(t.harness_setup.settings);
    }
    groups.forEach(([g, list]) => { html += `<h2>${g}</h2>` + settingRows(list); });
    const notes = [...t.notes, ...(t.harness_setup?.notes || [])];
    if (notes.length) html += '<h2>Good to know</h2><div class="list">' + notes.map(n => `<div class="row"><span class="sub">${esc(n)}</span></div>`).join('') + '</div>';
    out.innerHTML = html;
    readout($('#tReadout'), speedItems(f));
  } catch (e) {
    if (mine === tuneSeq) out.innerHTML = note(e.message, 'bad');
  }
}

function tuneModel(model) {
  $('#tModel').value = model;
  go('tune');
  tune();
}

/* ---- Search ---- */
let searchSeq = 0;
async function search(query) {
  const out = $('#searchOut'), mine = ++searchSeq;
  out.innerHTML = '<p class="empty">Searching Hugging Face</p>';
  try {
    if (!query.includes('/')) {
      const d = await api('/api/research', params({ q: query }));
      if (mine !== searchSeq) return;
      if (d.verdicts.length) {
        out.innerHTML = '<h2>Matching models</h2><div class="list">' + d.verdicts.map(v => {
          const f = v.fit, repo = f.model.hf_gguf_repo;
          return `<button class="row" ${repo ? `data-repo="${esc(repo)}"` : `data-tune="${esc(f.model.id)}"`}>
            <span class="grow"><span class="title">${esc(f.model.name)}</span><span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${esc(f.quant.name)}</span></span>
            <span class="val">${f.fit_tier === 'too_large' ? '' : f.speed.decode_tps.toFixed(0) + ' tok/s'}</span><span class="chev"></span></button>`;
        }).join('') + '</div>';
        return;
      }
    }
    await openRepo(query, mine);
  } catch (e) {
    if (mine === searchSeq) out.innerHTML = note(e.message, 'bad');
  }
}

async function openRepo(ref, mine = ++searchSeq) {
  const out = $('#searchOut');
  out.innerHTML = '<p class="empty">Reading the published files</p>';
  try {
    const d = await api('/api/hf', params({ repo: ref }));
    if (mine !== searchSeq) return;
    if (d.repositories) {
      out.innerHTML = d.repositories.length
        ? '<h2>Repositories</h2><div class="list">' + d.repositories.map(r => `<button class="row" data-repo="${esc(r)}"><span class="grow title">${esc(r)}</span><span class="chev"></span></button>`).join('') + '</div>'
        : '<p class="empty">Nothing found. Try a shorter name, or paste a Hugging Face link.</p>';
      return;
    }
    const m = d.model, repo = m.hf_gguf_repo;
    const traits = [m.supports_tools && 'tool calls', m.supports_thinking && 'thinking', m.mmproj_gib > 0 && 'vision'].filter(Boolean);
    out.innerHTML = `<div class="center" style="margin-top:28px"><h1 class="name">${esc(repo || m.name)}</h1>
        <p class="meta">${m.params_b.toFixed(1)}B parameters, up to ${ctxK(m.max_ctx)} context${traits.length ? ', ' + traits.join(', ') : ''}</p></div>
      <h2>Published files</h2>`;
    const row = f => {
      const target = repo && !f.quant.name.includes('@') ? `${repo}:${f.quant.name}` : ref;
      const best = f.quant.name === d.recommended;
      return `<button class="row ${best ? 'on' : ''}" data-tune="${esc(target)}">
        <span class="grow"><span class="title">${esc(f.quant.name)}${best ? '<span class="tag">Recommended</span>' : ''}</span>
          <span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${f.memory.weights_gib.toFixed(1)} GiB, ${(f.quant.quality_score * 100).toFixed(0)}% quality</span></span>
        <span class="val">${f.fit_tier === 'too_large' ? '' : f.speed.decode_tps.toFixed(0) + ' tok/s'}</span><span class="chev"></span></button>`;
    };
    const fitting = d.files.filter(f => f.fit_tier !== 'too_large').sort((a, b) => (b.quant.name === d.recommended) - (a.quant.name === d.recommended));
    const large = d.files.filter(f => f.fit_tier === 'too_large');
    out.innerHTML += fitting.length ? `<div class="list">${fitting.map(row).join('')}</div>` : '<p class="empty">No published file fits in the memory of this PC.</p>';
    if (large.length) {
      out.innerHTML += `<div class="list" style="margin-top:12px"><button class="row" data-large><span class="grow">Show ${large.length} larger file${large.length > 1 ? 's' : ''} that don't fit</span><span class="chev"></span></button></div>
        <div class="list" id="largeFiles" style="margin-top:12px" hidden>${large.map(row).join('')}</div>`;
    }
  } catch (e) {
    if (mine === searchSeq) out.innerHTML = note(e.message, 'bad');
  }
}

/* ---- Compare ---- */
async function compare() {
  const out = $('#vsOut'), a = $('#vsA').value.trim(), b = $('#vsB').value.trim();
  if (!a || !b) { out.innerHTML = note('Fill in both models.', 'warn'); return; }
  S.compared = true;
  out.innerHTML = '<p class="empty">Comparing</p>';
  try {
    const d = await api('/api/vs', params({ a, b }));
    const x = d.model_a, y = d.model_b;
    const rows = [
      ['File', f => f.quant.name],
      ['Speed', f => f.speed.decode_tps.toFixed(1) + ' tok/s', f => f.speed.decode_tps],
      ['Video memory', f => f.memory.gpu_total_gib.toFixed(1) + ' GiB'],
      ['Layers on the GPU', f => `${f.n_gpu_layers} of ${f.total_layers}`],
      ['Longest context on the GPU', f => f.max_gpu_ctx ? ctxK(f.max_gpu_ctx) : 'None', f => f.max_gpu_ctx || 0],
      ['Score', f => f.score.toFixed(0), f => f.score],
    ];
    out.innerHTML = '<div class="list versus" style="margin-top:24px">' +
      `<div>${esc(x.model.name)}</div><div></div><div>${esc(y.model.name)}</div>` +
      rows.map(([label, text, rank]) => {
        const l = rank ? rank(x) : 0, r = rank ? rank(y) : 0;
        return `<div class="${l > r ? 'best' : ''}">${esc(text(x))}</div><div class="k">${label}</div><div class="${r > l ? 'best' : ''}">${esc(text(y))}</div>`;
      }).join('') + '</div>';
  } catch (e) {
    out.innerHTML = note(e.message, 'bad');
  }
}

/* ---- My PC ---- */
function renderHardware(hw, cfg) {
  const gpu = hw.gpus?.[0], ram = hw.ram;
  const found = Object.entries(hw.runtimes || {}).filter(([, v]) => v).map(([k]) => k.replace('_path', '').replaceAll('_', ' '));
  const gpuSub = gpu ? [`${gpu.bandwidth_gbps.toFixed(0)} GB/s`, gpu.temp_c != null && `${gpu.temp_c} °C`, gpu.utilization_pct != null && `${gpu.utilization_pct}% busy`].filter(Boolean).join(', ') : 'Models run on the processor';
  const rows = [
    [gpu ? gpu.name : 'No graphics card', gpuSub, gpu ? `${gpu.vram_total_gib.toFixed(1)} GiB` : '', gpu ? `${gpu.vram_free_gib.toFixed(1)} free` : ''],
    ['Memory', [ram.ddr_generation, ram.speed_mt_s && `${ram.speed_mt_s} MT/s`, `${ram.bandwidth_gbps.toFixed(0)} GB/s`].filter(Boolean).join(', '), `${ram.total_gib.toFixed(1)} GiB`, `${ram.available_gib.toFixed(1)} free`],
    [hw.cpu.name, `${hw.cpu.physical_cores} cores, ${hw.cpu.logical_cores} threads`, '', ''],
    ['Disk', hw.disk.path, `${hw.disk.free_gib.toFixed(0)} GiB`, 'free'],
    ['Local AI apps found', found.join(', ') || 'None', '', ''],
  ];
  if (O.static) {
    rows.length = 0;
    rows.push([gpu ? gpu.name : 'No graphics card', gpuSub, gpu ? `${gpu.vram_total_gib.toFixed(1)} GiB` : '', ''],
      ['Memory', `about ${ram.bandwidth_gbps.toFixed(0)} GB/s`, `${ram.total_gib.toFixed(0)} GiB`, ''],
      ['Processor', `${hw.cpu.logical_cores} threads`, '', '']);
  }
  $('#hwList').innerHTML = rows.map(([title, sub, val, valSub]) => `
    <div class="row"><span class="grow"><span class="title">${esc(title)}</span><span class="sub">${esc(sub)}</span></span>
      <span class="val">${esc(val)}<span class="sub">${esc(valSub)}</span></span></div>`).join('');
  const warns = [];
  if (ram.layout_note) warns.push(ram.layout_note);
  if (ram.ddr_generation === 'DDR4' && ram.speed_mt_s && ram.speed_mt_s <= 2400) warns.push(`Your RAM runs at ${ram.speed_mt_s} MT/s. Turning on XMP or DOCP in the BIOS speeds up models that use RAM.`);
  if (hw.disk.free_gib > 0 && hw.disk.free_gib < 25) warns.push(`Only ${hw.disk.free_gib.toFixed(0)} GiB are free on ${hw.disk.path}. Model files are large.`);
  $('#hwWarn').innerHTML = warns.map(w => note(w, 'warn')).join('');
  $('#calText').innerHTML = O.static
    ? 'Speeds are estimates. To detect your hardware exactly and measure them, <a class="link" href="https://github.com/tonydetonyprime/localaifit">run wtl on your PC</a>.'
    : `Speed calibration ×${esc((cfg?.calibration_factor ?? 1).toFixed(2))}. Measure yours with: wtl bench --calibrate`;
}

let pcKey = '';
async function loadPc() {
  const key = params().toString();
  if (key === pcKey) return;
  pcKey = key;
  try {
    const [apps, agents] = await Promise.all([api('/api/apps', params()), api('/api/harnesses', params())]);
    $('#appList').innerHTML = apps.apps.slice(0, 6).map(r => `
      <div class="row"><span class="grow"><span class="title">${esc(r.app.name)}${r.installed ? '<span class="tag">Installed</span>' : ''}</span>
        <span class="sub">${esc(r.app.best_for)}</span></span></div>`).join('');
    S.agents = agents.harnesses;
    $('#agentList').innerHTML = S.agents.slice(0, 6).map((r, i) => `
      <button class="row" data-agent="${i}"><span class="grow"><span class="title">${esc(r.harness.name)}${r.installed ? '<span class="tag">Installed</span>' : ''}</span>
        <span class="sub">${esc(r.harness.category)}</span></span><span class="chev"></span></button>`).join('');
    $('#agentCode').innerHTML = '';
  } catch (e) {
    pcKey = '';
    $('#appList').innerHTML = `<p class="empty">${esc(e.message)}</p>`;
  }
}

function scan() {
  const list = $('#scanList'), button = $('#scanBtn');
  list.hidden = false;
  list.innerHTML = '';
  button.disabled = true;
  button.textContent = 'Scanning';
  const finish = () => { source.close(); button.disabled = false; button.textContent = 'Scan again'; pcKey = ''; load(); };
  // Each line arrives when its probe has finished, with the time it really took.
  const source = new EventSource('/api/scan-stream');
  source.onmessage = event => {
    const d = JSON.parse(event.data);
    if (d.done) return finish();
    list.insertAdjacentHTML('beforeend', `<div class="row"><span class="grow"><span class="sub">${esc(d.detail)}</span></span><span class="val sub">${d.ms} ms</span></div>`);
  };
  source.onerror = finish;
}

/* ---- Public website: the visitor's own hardware ---- */
function startInBrowser() {
  const web = window.wtlBrowser;
  $('#mine').hidden = false;
  $('#scanBtn').closest('.actions').hidden = true;
  $('#totalVram').closest('.row').hidden = true;
  web.onStep(text => { if (!S.data) $('#mMeta').textContent = text; });

  const fill = () => {
    const p = web.profile();
    $('#myGpu').value = p.gpu;
    $('#myVram').value = p.vram || '';
    $('#myRam').value = p.ram;
    $('#myCores').value = p.cores;
    $('#myNotes').innerHTML = web.saved() ? '' : p.notes.map(n => note(n)).join('');
    const card = p.gpu ? `${p.gpu}${p.vram ? ` with ${p.vram} GiB` : ''}` : 'no graphics card';
    $('#basis').hidden = false;
    $('#basis').innerHTML = `For ${esc(card)} and ${esc(p.ram)} GiB of RAM. <button class="link" data-go="pc">Change</button>`;
  };
  const refresh = () => { fill(); S.sel = null; pcKey = ''; load(); };

  web.ready.then(info => {
    O.models = info.models;
    O.gpus = info.gpus;
    $('#catalog').innerHTML = O.models.map(m => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join('');
    $('#gpus').innerHTML = O.gpus.map(g => `<option value="${esc(g.name)}"></option>`).join('');
    fill();
  }, () => {});  // load() shows the reason.

  const apply = () => web.use({
    gpu: $('#myGpu').value.trim(), vram: Number($('#myVram').value) || 0,
    ram: Number($('#myRam').value) || 16, cores: Number($('#myCores').value) || 8,
  }).then(refresh);
  $('#myGpu').addEventListener('change', e => {
    const known = (O.gpus || []).find(g => g.name.toLowerCase() === e.target.value.trim().toLowerCase());
    if (known) $('#myVram').value = known.vram;
    apply();
  });
  ['#myVram', '#myRam', '#myCores'].forEach(id => $(id).addEventListener('change', apply));
  $('#myReset').addEventListener('click', () => web.use(null).then(refresh));
}

/* ---- Start ---- */
function init() {
  $('#catalog').innerHTML = O.models.map(m => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join('');
  $('#tApp').innerHTML = O.apps.map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join('');
  $('#tApp').value = O.installedApp;
  $('#tHarness').innerHTML = '<option value="none">None</option>' + O.harnesses.map(h => `<option value="${esc(h)}">${esc(h)}</option>`).join('');
  $('#tHarness').value = 'opencode';

  segmented($('#tabs'), go);
  segmented($('#picks'), i => show(S.data.proposals[i].fit));
  segmented($('#kind'), kind => {
    $('#chatFilters').hidden = $('#tooLargeRow').hidden = kind === 'media';
    kind === 'media' ? loadMedia() : renderList();
  }).pick('chat');
  segmented($('#tThink')).pick('auto');
  segmented($('#simMode'), mode => {
    S.sim.mode = mode;
    $('#simBox').hidden = $('#simChip').hidden = mode === 'this';
    S.sel = null;
    load();
  }).pick('this');

  $('#tuneForm').addEventListener('submit', e => { e.preventDefault(); tune(); });
  $('#searchForm').addEventListener('submit', e => { e.preventDefault(); const q = $('#sQ').value.trim(); if (q) search(q); });
  $('#vsForm').addEventListener('submit', e => { e.preventDefault(); compare(); });

  const bind = (selector, key, read, event = 'change') => $(selector).addEventListener(event, e => { S.opts[key] = read(e.target); load(); });
  bind('#useCase', 'useCase', el => el.value);
  bind('#priority', 'priority', el => el.value);
  bind('#ctx', 'ctx', el => el.value);
  bind('#kv', 'kv', el => el.value);
  bind('#totalVram', 'totalVram', el => el.checked);
  bind('#showAll', 'all', el => el.checked);
  bind('#reserve', 'reserve', el => Number(el.value));
  bind('#parallel', 'parallel', el => Number(el.value));
  $('#reserve').addEventListener('input', e => { $('#reserveText').textContent = e.target.value + ' GiB'; });
  $('#parallel').addEventListener('input', e => { $('#parallelText').textContent = e.target.value; });

  $('#preset').addEventListener('change', e => { S.sim.preset = e.target.value; $('#customBox').hidden = e.target.value !== 'custom'; S.sel = null; load(); });
  $$('[data-sim]').forEach(el => el.addEventListener('change', () => { S.sim.custom[el.dataset.sim] = el.value; load(); }));

  $('#detailsBtn').addEventListener('click', () => {
    const open = $('#details').classList.toggle('open');
    $('#details').inert = !open;
    $('#detailsBtn').setAttribute('aria-expanded', open);
    if (open) loadHeat();
  });
  $('#setupBtn').addEventListener('click', () => tuneModel(S.sel.model.id));
  $('#scanBtn').addEventListener('click', scan);
  $('#syncBtn').addEventListener('click', async e => {
    const button = e.currentTarget;
    button.disabled = true;
    button.textContent = 'Updating';
    try {
      const d = await api('/api/sync');
      button.textContent = `${d.count} models`;
      load();
    } catch (err) {
      button.textContent = 'Update failed';
    }
    setTimeout(() => { button.disabled = false; button.textContent = 'Update model list'; }, 2500);
  });
  $('#exportBtn').addEventListener('click', () => {
    if (!S.data) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(S.data, null, 2)], { type: 'application/json' }));
    link.download = 'what-the-llm-report.json';
    link.click();
    URL.revokeObjectURL(link.href);
  });

  document.addEventListener('click', e => {
    const t = e.target.closest('[data-go], [data-fit], [data-cell], [data-tune], [data-repo], [data-agent], [data-large], [data-copy]');
    if (!t) return;
    const d = t.dataset;
    if (d.go) go(d.go);
    else if (d.fit) { show(S.data.recommendations[d.fit]); scrollTo({ top: 0, behavior: reduced.matches ? 'auto' : 'smooth' }); }
    else if (d.cell) show(S.cells[d.cell]);
    else if (d.tune) tuneModel(d.tune);
    else if (d.repo) openRepo(d.repo);
    else if ('large' in d) { $('#largeFiles').hidden = false; t.parentElement.remove(); }
    else if (d.agent) {
      const r = S.agents[d.agent];
      $('#agentCode').innerHTML = code(`Install ${r.harness.name}`, r.harness.install_cmd) + code('Run', r.setup_cmd);
    } else {
      navigator.clipboard.writeText(t.closest('.code').querySelector('pre').textContent)
        .then(() => { t.textContent = 'Copied'; }, () => { t.textContent = 'Select the text'; });
      setTimeout(() => { t.textContent = 'Copy'; }, 1400);
    }
  });
  addEventListener('hashchange', () => go(location.hash.slice(1)));

  go(location.hash.slice(1));
  if (O.static) startInBrowser();
  load();
}
init();
</script>
</body>
</html>
"""
