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
        _PAGE.replace("__LOGO__", logo.replace('width="256" height="256"', 'class="flower" width="128" height="128"'))
        .replace("__FAVICON__", favicon)
        .replace("__OPTIONS__", data)
    )


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<script>
(() => {
  let saved;
  try { saved = localStorage.getItem('wtl-theme'); } catch {}
  document.documentElement.dataset.theme = saved || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
})();
</script>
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
  --page: linear-gradient(180deg, #4a1d33 0, #321b28 240px, #231c20 560px, #1c1c1e 900px); --thumb: #63636a; --glass: rgba(57,57,60,.82); --shadow: rgba(0,0,0,.34); --hover: rgba(255,255,255,.045);
  --warn-text: #ffd08a; --bad-text: #ffb3ae; --code: #121214; --petal-color: #ffa3c1;
  --word-1: #ffd3e1; --word-2: #ffa3c1; --word-3: #ff7fa8; --bloom-back: #54253b;
  --meter-1: #ff7fa8; --meter-2: #ffaec9; --meter-3: #ffd9e6; --meter-4: #b4617d; --meter-5: #7d4a5c;
}
/* Light: white blushing into blossom pink, with the deep plum of the flower's heart for text */
:root[data-theme="light"] {
  color-scheme: light;
  --bg: #ffffff; --surface: #fff2f6; --control: #ffe3ed; --control-hi: #ffd2e1;
  --line: rgba(125,25,65,.11); --text: #3d0f20; --dim: #86596a;
  --pink: #e0457a; --pink-soft: #b4235a;
  --pink-fill: linear-gradient(180deg, #ffd9e6 0%, #ffb3cc 48%, #ff92b6 100%);
  --ok: #1d8a3c; --warn: #b26a00; --cool: #0f74a8; --bad: #c5342c;
  --page: linear-gradient(180deg, #ffd5e5 0, #ffe8f0 220px, #fff6f9 520px, #ffffff 900px);
  --thumb: #ffffff; --glass: rgba(255,255,255,.76); --shadow: rgba(150,35,80,.14); --hover: rgba(180,35,90,.05);
  --warn-text: #875000; --bad-text: #9c1f18; --code: #fff8fa; --petal-color: #ff9dbd;
  --word-1: #ff6f9e; --word-2: #e8507f; --word-3: #b4235a; --bloom-back: #ffd3e3;
  --meter-1: #f0568a; --meter-2: #ff94b8; --meter-3: #f9b9d0; --meter-4: #a94f6d; --meter-5: #6e3347;
}
* { box-sizing: border-box; }
html { scrollbar-gutter: stable; }
body {
  margin: 0; background: var(--page) no-repeat var(--bg); color: var(--text); min-height: 100vh; line-height: 1.45; font-size: 15px;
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
.top { position: relative; display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; row-gap: 8px; padding: 12px 18px 2px; overflow-x: clip; }  /* Drifting petals never widen the page */
.brand { grid-column: 2; position: relative; display: flex; align-items: center; justify-content: center; width: min(340px, 100%); height: 118px; }
.brand::before { content: ""; position: absolute; inset: -16px -30px; background: radial-gradient(closest-side, rgba(255,127,168,.17), transparent); pointer-events: none; }
.top .chip { grid-column: 3; justify-self: end; position: relative; }
.top .community { position: absolute; top: 14px; right: 18px; z-index: 1; display: inline-flex; align-items: center; justify-content: center; gap: 7px; height: 36px; padding: 0 15px 0 13px; border-radius: 99px; background: var(--control); font-size: .86rem; font-weight: 550; transition: background .25s, transform .2s var(--ease); }
.top .community:hover { background: var(--control-hi); }
.top .community:active { transform: scale(.95); }
.top .community[aria-current="page"] { background: var(--pink-fill); color: var(--plum); font-weight: 650; }
.community svg { width: 17px; height: 17px; fill: currentColor; }
/* The theme switch is a blossom: nearly white at night, pink by day. It turns one petal when pressed. */
.top .theme { position: absolute; top: 12px; left: 16px; z-index: 1; width: 40px; height: 40px; border-radius: 50%; transition: transform .25s var(--ease); }
.top .theme:hover { transform: scale(1.12); }
.top .theme:active { transform: scale(.92); }
.theme svg { display: block; width: 100%; height: 100%; transition: rotate 1.4s var(--ease); fill: #ffe4ec; stroke: #ff7fa8; }
.theme svg circle { stroke: none; fill: #d9447a; }
:root[data-theme="light"] .theme svg { fill: #ff9dbd; stroke: #b4235a; }
:root[data-theme="light"] .theme svg circle { fill: #8c1d46; }

/* A few petals drifting across the header; the far ones are smaller and soft */
.petals { position: absolute; inset: 0; overflow: hidden; pointer-events: none;
  -webkit-mask-image: linear-gradient(#000 70%, transparent); mask-image: linear-gradient(#000 70%, transparent); }
.petals i { position: absolute; left: var(--x); top: var(--y); width: var(--s); height: var(--s); opacity: var(--o); filter: blur(var(--b, 0px)); animation: fall var(--t) linear var(--w) infinite; }
.petals i::before { content: ""; display: block; width: 100%; height: 100%; background: var(--petal-color);
  -webkit-mask: var(--petal) center / contain no-repeat; mask: var(--petal) center / contain no-repeat; }
:root { --petal: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Cpath d='M50 96C20 76 4 46 20 22C30 7 44 8 50 24C56 8 70 7 80 22C96 46 80 76 50 96Z'/%3E%3C/svg%3E"); }
/* A shower of petals covers the change between light and dark */
.shower { position: fixed; inset: 0; z-index: 50; overflow: hidden; pointer-events: none; }
.shower i { position: absolute; left: var(--x); top: -30px; width: var(--s); height: var(--s); background: var(--c);
  -webkit-mask: var(--petal) center / contain no-repeat; mask: var(--petal) center / contain no-repeat;
  animation: shower var(--t) cubic-bezier(.3, .15, .6, 1) var(--w) both; }
@keyframes shower {
  from { translate: 0 0; rotate: var(--r); opacity: 0; }
  12% { opacity: var(--o); }
  50% { translate: calc(var(--dx) * .9) 55vh; }
  85% { opacity: var(--o); }
  to { translate: calc(var(--dx) * .4) calc(100vh + 60px); rotate: calc(var(--r) + 420deg); opacity: 0; }
}
::view-transition-old(root), ::view-transition-new(root) { animation-duration: .9s; animation-timing-function: ease-in-out; }
/* The switch is left out of the cross-fade: it stays live, so the blossom is seen turning. */
.top .theme { view-transition-name: theme-switch; }
::view-transition-old(theme-switch) { display: none; }
::view-transition-new(theme-switch) { animation: none; }
@keyframes fall {
  from { translate: 0 calc(-28px - var(--y)); rotate: var(--r); }
  50% { translate: 22px calc(72px - var(--y)); }
  to { translate: -8px calc(172px - var(--y)); rotate: calc(var(--r) + 240deg); }
}

/* The blossom writes the title, then settles behind it and keeps swaying */
.brand { cursor: pointer; }
/* The flower is faint, so a solid copy of its shape, in the colour behind it, keeps the falling petals underneath. */
.bloom { position: absolute; left: 14px; top: -6px; width: 128px; height: 128px; transform: rotate(-14deg); pointer-events: none; }
.bloom svg { position: absolute; inset: 0; display: block; animation: sway 7s ease-in-out infinite alternate; }
.bloom svg.back { fill: var(--bloom-back); stroke: var(--bloom-back); stroke-width: 9; stroke-linejoin: round; opacity: var(--back, 1); }
.bloom svg.flower { opacity: var(--fade, .26); }
.showering .brand { z-index: 51; }  /* The petal shower passes under the flower and its title too */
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
  position: absolute; top: 0; left: 0; border-radius: 99px; pointer-events: none;
  background: var(--thumb); box-shadow: 0 1px 4px var(--shadow); opacity: 0;
}
.seg.ready .thumb { transition: transform .48s var(--ease), width .48s var(--ease), height .48s var(--ease), opacity .2s; }
.seg button {
  position: relative; z-index: 1; flex: 0 0 auto; height: 30px; padding: 0 15px; border-radius: 99px;
  font-size: .86rem; font-weight: 550; white-space: nowrap; transition: color .3s;
}
.seg.main { background: var(--glass); backdrop-filter: blur(22px) saturate(1.6); -webkit-backdrop-filter: blur(22px) saturate(1.6); box-shadow: 0 6px 24px var(--shadow); }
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
  transition: background-color .2s;
}
/* Colour only: the `background` shorthand would drop the arrow of a select and slide it back. */
input:hover, select:hover { background-color: var(--control-hi); }
input::placeholder { color: var(--dim); }
select {
  appearance: none; -webkit-appearance: none; padding-right: 36px; cursor: pointer; text-overflow: ellipsis;
  background-image: linear-gradient(45deg, transparent 50%, var(--text) 50%), linear-gradient(135deg, var(--text) 50%, transparent 50%);
  background-position: right 19px center, right 14px center; background-size: 5px 5px; background-repeat: no-repeat;
}
option { background: var(--surface); }
.options { position: absolute; z-index: 20; max-height: min(330px, 50vh); overflow-y: auto; overscroll-behavior: contain; padding: 6px; background: var(--surface); border: 1px solid var(--line); border-radius: 20px; box-shadow: 0 18px 44px var(--shadow); }
.options button { display: block; width: 100%; padding: 8px 12px; border-radius: 13px; text-align: left; font-size: .92rem; overflow-wrap: anywhere; }
.options button small { display: block; color: var(--dim); font-size: .78rem; }
.options button:hover, .options button[aria-selected="true"] { background: var(--control); }
.options p { margin: 0; padding: 8px 12px; color: var(--dim); font-size: .82rem; }
input[type="range"] { accent-color: var(--pink); width: 180px; max-width: 100%; }
textarea { font: inherit; font-size: .92rem; color: inherit; width: 100%; min-height: 110px; resize: vertical; border: 0; border-radius: 18px; padding: 12px 17px; background: var(--control); transition: background-color .2s; }
textarea:hover { background-color: var(--control-hi); }
textarea::placeholder { color: var(--dim); }
#readyOut > .list { margin-top: 18px; }
#adOut > * + * { margin-top: 14px; }
.entry .more { text-align: left; margin-top: 10px; }
.entry .note { margin: 8px 0 0; }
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
button.row:hover { background: var(--hover); }
button.row:focus-visible { outline-offset: -3px; }
button.row.on { background: rgba(255,127,168,.11); }
.row .grow { flex: 1; min-width: 0; }
.row .title { display: block; font-weight: 550; overflow-wrap: anywhere; }
.row .sub { display: block; color: var(--dim); font-size: .82rem; overflow-wrap: anywhere; }
.row .val { text-align: right; font-variant-numeric: tabular-nums; max-width: 58%; overflow-wrap: anywhere; }
.row .val .sub { text-align: right; }
.row .pair { display: flex; gap: 8px; flex-shrink: 0; }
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
.note.warn { background: rgba(255,159,10,.14); color: var(--warn-text); }
.note.bad { background: rgba(255,105,97,.13); color: var(--bad-text); }
.note.pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.tag.loss { background: rgba(255,105,97,.22); color: var(--bad-text); }
.trust.unknown { color: var(--warn-text); }
#mTrust { margin: 2px 0 0; }
/* A phone gets its own short page: the models tab of a computer does not apply to it. */
.phone #models > :not(#phone), .phone #tabs button:not([data-v="models"]) { display: none; }
#phone .seg { flex-wrap: nowrap; margin: 0 auto; }
#phone .list + h2, #phone .note + h2 { margin-top: 22px; }
#phone a.row { color: inherit; text-decoration: none; }
.btn.back { margin-top: 20px; height: 38px; padding: 0 18px 0 16px; gap: 10px; }
.btn.back::before { content: ""; width: 8px; height: 8px; border-left: 2px solid var(--pink); border-bottom: 2px solid var(--pink); transform: rotate(45deg); }
.more { text-align: center; margin-top: 18px; }
.more.wide { grid-column: 1 / -1; margin-top: 0; }
.more > summary { display: inline-flex; list-style: none; cursor: pointer; }
.more > summary::-webkit-details-marker { display: none; }
.more > :not(summary) { text-align: left; margin-top: 12px; }
.more h2 { text-align: left; }
.seg .break { flex-basis: 100%; height: 0; }
.seg.chips { flex-wrap: wrap; justify-content: center; border-radius: 20px; margin: 16px 0 10px; }
/* The kinds of work: a grid that takes the width it is given, one column beside the rest on a wide window. */
.seg.chips.side { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); width: 100%; padding: 6px; margin: 0; overflow: visible; }
.seg.side .thumb, .seg.side button { border-radius: 14px; }
.seg.side button { height: auto; min-height: 36px; padding: 6px 12px; text-align: left; white-space: normal; }
.seg.side .group { grid-column: 1 / -1; padding: 8px 12px 2px; color: var(--dim); font-size: .76rem; font-weight: 600; }
@media (min-width: 900px) {
  .wrap:has(#work:not([hidden])) { max-width: 1100px; }
  .work { display: grid; grid-template-columns: 250px minmax(0, 1fr); gap: 32px; align-items: start; }
  .work-side { position: sticky; top: 66px; }
  .seg.chips.side { grid-template-columns: 1fr; }
}
.toggles { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin: 12px 0; }
.toggles .btn[aria-pressed="true"] { background: var(--pink-fill); color: var(--plum); box-shadow: inset 0 1px 0 rgba(255,255,255,.55); }
.answer { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 260px; overflow: auto; margin: 6px 0 10px; font-size: .9rem; }
.row.chosen { box-shadow: inset 3px 0 0 var(--pink); }
.row .btn[aria-pressed="true"] { background: var(--pink-fill); color: var(--plum); }
.asked { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 120px; overflow: auto; }
.row .sub.why { color: inherit; font-weight: 550; }
.intro { text-align: center; color: var(--dim); margin: 14px auto 16px; max-width: 46ch; }
.empty { text-align: center; color: var(--dim); padding: 48px 12px; margin: 0; }
.small { font-size: .82rem; color: var(--dim); }
.code { margin: 0 0 12px; background: var(--code); border: 1px solid var(--line); border-radius: 18px; overflow: hidden; }
.code figcaption { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 10px 0 18px; color: var(--dim); font-size: .8rem; overflow-wrap: anywhere; }
.code pre { margin: 0; padding: 10px 18px 16px; font: .8rem/1.6 ui-monospace, "Cascadia Mono", "SF Mono", Consolas, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.heat { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: .8rem; font-variant-numeric: tabular-nums; }
.heat th { color: var(--dim); font-weight: 500; padding: 4px; text-align: center; }
.heat th:first-child { text-align: left; }
.heat button { width: 100%; padding: 8px 4px; border-radius: 11px; background: var(--surface); transition: background .2s, transform .18s var(--ease); }
.heat button:hover { background: var(--control); }
.heat button:active { transform: scale(.96); }
.entry { position: relative; display: flex; gap: 12px; padding: 15px 18px; }
.entry + .entry::before { content: ""; position: absolute; top: 0; left: 18px; right: 0; border-top: 1px solid var(--line); }
.entry p { margin: 0; overflow-wrap: anywhere; }
.entry .grow { flex: 1; min-width: 0; }
.entry .title { font-weight: 600; }
.entry .why { margin: 6px 0; font-size: .9rem; }
.entry .rank { min-width: 1.4em; color: var(--dim); font-variant-numeric: tabular-nums; }
.entry .votes { align-self: flex-start; white-space: nowrap; background: var(--control); border-radius: 99px; padding: 4px 11px; font-size: .8rem; font-variant-numeric: tabular-nums; }
.entry .actions { justify-content: flex-start; gap: 8px; margin-top: 10px; }
.update { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 8px; }
.update .sub { margin: 0; }
.btn.mini { height: 32px; min-width: 0; padding: 0 14px; font-size: .82rem; }
a.btn { text-decoration: none; }
a.btn:not(.primary) { color: var(--text); }
.tag.plain { background: var(--control); color: var(--dim); }
/* The level a report earned: a colour and always the word. */
.tag.platinum { background: rgba(122,190,255,.22); color: var(--text); }
.tag.gold { background: rgba(255,196,61,.28); color: var(--text); }
.tag.silver { background: rgba(160,160,170,.26); color: var(--text); }
.tag.bronze { background: rgba(196,128,82,.28); color: var(--text); }
.tag.borked { background: rgba(255,105,97,.22); color: var(--bad-text); }
#worksHere h2 { margin-top: 24px; }
#cNear { margin-top: 4px; }
.versus { display: grid; grid-template-columns: 1fr auto 1fr; }
.versus > * { padding: 12px 14px; border-top: 1px solid var(--line); text-align: center; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.versus > :nth-child(-n+3) { border-top: 0; font-weight: 650; }
.versus .k { color: var(--dim); font-size: .82rem; }
.versus .best { color: var(--pink-soft); font-weight: 650; }

@media (max-width: 560px) {
  .row.setup { flex-wrap: wrap; justify-content: flex-end; }
  .row.setup .grow { flex-basis: 100%; }
  .top { grid-template-columns: 1fr; justify-items: center; }
  .top .brand, .top .chip { grid-column: 1; justify-self: center; }
  .wrap { padding: 0 12px 60px; }
  .top { padding-left: 14px; padding-right: 14px; }
  .top .community { top: 10px; right: 10px; width: 36px; padding: 0; }
  .community span { display: none; }
  .top .theme { top: 8px; left: 8px; }
  .navbar { padding-left: 10px; padding-right: 10px; }
  .seg.main { display: flex; width: 100%; }
  #picks { flex-wrap: wrap; justify-content: center; border-radius: 20px; }
  .seg.main button { flex: 1 0 auto; padding: 0 8px; font-size: .84rem; }
  .entry { flex-wrap: wrap; }
  .entry .grow { flex-basis: calc(100% - 1.4em - 12px); }
  .entry .votes { margin-left: calc(1.4em + 12px); }
  .form { grid-template-columns: 1fr; }
  .readout i { display: none; }
  .readout { gap: 22px; }
  .filters .selects { width: 100%; }
  .filters .selects select { flex: 1; min-width: 0; }
}
@media (max-width: 430px) {
  .navbar { padding: 8px 6px; }
  .seg.main { gap: 0; }
  .seg.main button { padding: 0 3px; font-size: .79rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
</head>
<body>
<header class="top">
  <div class="petals" aria-hidden="true">
    <i style="--x:13%;--y:22px;--s:22px;--r:-30deg;--o:0.85;--b:0px;--t:11s;--w:-2s"></i>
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
    <span class="bloom" aria-hidden="true"><svg class="back" viewBox="0 0 256 256"><path d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z" transform="rotate(0 128 128)"/><path d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z" transform="rotate(72 128 128)"/><path d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z" transform="rotate(144 128 128)"/><path d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z" transform="rotate(216 128 128)"/><path d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z" transform="rotate(288 128 128)"/></svg>__LOGO__</span>
    <svg class="wordmark" viewBox="0 0 545 104" role="img" aria-label="What The LLM">
      <defs><linearGradient id="wordmarkFill" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="545" y2="0">
        <stop offset="0" style="stop-color: var(--word-1)"/><stop offset=".5" style="stop-color: var(--word-2)"/><stop offset="1" style="stop-color: var(--word-3)"/>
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
  <button class="theme" id="themeBtn" type="button" aria-label="Switch theme">
    <svg viewBox="20 20 216 216" aria-hidden="true" stroke-width="9" stroke-linejoin="round">
      <defs><path id="blossomPetal" d="M128 128C108 112 82 92 86 64C90 40 108 26 121 30L128 42L135 30C148 26 166 40 170 64C174 92 148 112 128 128Z"/></defs>
      <use href="#blossomPetal" transform="rotate(0 128 128)"/><use href="#blossomPetal" transform="rotate(72 128 128)"/><use href="#blossomPetal" transform="rotate(144 128 128)"/><use href="#blossomPetal" transform="rotate(216 128 128)"/><use href="#blossomPetal" transform="rotate(288 128 128)"/>
      <circle cx="128" cy="128" r="17"/><circle cx="128" cy="90" r="6" transform="rotate(36 128 128)"/><circle cx="128" cy="90" r="6" transform="rotate(108 128 128)"/><circle cx="128" cy="90" r="6" transform="rotate(180 128 128)"/><circle cx="128" cy="90" r="6" transform="rotate(252 128 128)"/><circle cx="128" cy="90" r="6" transform="rotate(324 128 128)"/>
    </svg>
  </button>
  <button class="community" id="communityBtn" data-go="community" aria-label="Community"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3.6"/><path d="M2.5 19.5c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6z"/><circle cx="17" cy="9" r="2.8"/><path d="M16.6 13.6c3 .1 5 2.1 5 5.4h-4.5c-.1-2.1-.8-3.9-2.1-5.1.5-.2 1-.3 1.6-.3z"/></svg><span>Community</span></button>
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
    bloom.style.setProperty('--fade', opacity);
    bloom.style.setProperty('--back', 0);  // In flight the flower is see-through; the solid copy returns once it has landed.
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
    <button role="tab" data-v="work">My work</button>
    <button role="tab" data-v="run" id="runTab">Chat</button>
    <button role="tab" data-v="tune">Settings</button>
    <button role="tab" data-v="search">Search</button>
    <button role="tab" data-v="compare">Compare</button>
    <button role="tab" data-v="pc">My PC</button>
  </nav>
</div>

<main class="wrap">
  <section class="panel" id="models" role="tabpanel">
    <div id="phone" hidden>
      <p class="intro">Models small enough for your phone. A web page cannot read a phone's memory exactly, so choose yours.</p>
      <div class="center"><div class="seg" id="phoneRam" role="tablist" aria-label="Memory of your phone, in GiB">
        <button role="tab" data-v="4">4 GB</button><button role="tab" data-v="6">6 GB</button><button role="tab" data-v="8">8 GB</button>
        <button role="tab" data-v="12">12 GB</button><button role="tab" data-v="16">16 GB</button>
      </div></div>
      <p class="small center" id="phoneNote"></p>
      <div id="phoneOut" aria-live="polite"><p class="empty">Reading your phone</p></div>
      <p class="small center">Choosing for a computer instead? <button class="link" id="phoneOff">Enter its hardware</button></p>
    </div>
    <div id="healthNews" hidden></div>
    <p class="intro">Models that run well on your PC. Pick one to see how to get it.</p>
    <div class="center"><div class="seg" id="picks" role="tablist" aria-label="Suggestions"></div><p class="small" id="pickWhy"></p></div>
    <div class="hero center" aria-live="polite">
      <div class="readout" id="mReadout"></div>
      <h1 class="name" id="mName">Reading your hardware</h1>
      <p class="meta" id="mMeta"></p>
      <p class="small" id="mTrust"></p>
      <p class="small" id="mMeasured"></p>
      <div id="mBody" hidden>
        <div class="meter" id="mMeter"></div>
        <p class="small" id="mMeterText"></p>
        <div class="actions">
          <button class="btn" id="detailsBtn" aria-expanded="false" aria-controls="details">Technical details</button>
          <button class="btn" id="setupBtn">App settings</button>
          <button class="btn primary" id="getBtn">Get this model</button>
        </div>
      </div>
      <p class="small" id="basis" hidden></p>
    </div>
    <div class="drawer" id="details" inert><div>
      <div class="legend" id="mLegend"></div>
      <h2>How it would run</h2>
      <div class="list" id="mParams"></div>
      <h2>Estimated tokens a second of every version</h2>
      <div id="mHeat"></div>
    </div></div>

    <div id="news"></div>
    <div id="worksHere"></div>

    <div class="filters">
      <div class="seg" id="kind" role="tablist" aria-label="Kind of model">
        <button role="tab" data-v="chat">Text</button>
        <button role="tab" data-v="media">Images and sound</button>
      </div>
      <div class="selects" id="chatFilters">
        <select id="useCase" aria-label="Use">
          <option value="all">For anything</option><option value="coding">Writing code</option><option value="reasoning">Hard problems</option>
          <option value="general">Everyday chat</option><option value="vision">Reading images</option><option value="fast">Quick answers</option>
        </select>
        <select id="priority" aria-label="Priority">
          <option value="balanced">Balanced</option><option value="speed">Faster answers</option>
          <option value="quality">Better answers</option><option value="context">Longer texts</option>
        </select>
      </div>
    </div>
    <div class="list" id="modelList"></div>
    <p class="small center" id="untestedNote" hidden>Not ranked: a new model, placed by its size, age and popularity. The order of this list is our own, not a benchmark.</p>
    <div class="list" id="tooLargeRow" style="margin-top:12px">
      <label class="row"><span class="grow">Also show models too big for this PC</span><input type="checkbox" class="switch" id="showAll"></label>
    </div>
    <div id="hfPicks" aria-live="polite"></div>
  </section>

  <section class="panel" id="work" role="tabpanel" hidden>
    <p class="intro">Find the model that is best at what you do, by trying it on your own PC.</p>
    <div class="work">
      <div class="work-side">
        <h2>1. What do you do with it?</h2>
        <div class="seg chips side" id="wTask" role="tablist" aria-label="Kind of work"></div>
      </div>
      <div class="work-main">
        <div id="wText" hidden>
          <div id="wLocal">
            <h2>2. Models to compare</h2>
            <p class="small">Each one answers the same questions. Then you choose the best answer without knowing which model wrote it.</p>
            <div class="toggles" id="wModels"></div>
            <p class="small center" id="wModelsNote"></p>
            <div class="actions"><button class="btn primary" id="wStart">Start the test</button><button class="btn" id="wStop" hidden>Stop</button></div>
            <div id="wOut" aria-live="polite"></div>
          </div>
          <details class="more" id="wOursBox"><summary class="btn small">See the questions</summary>
            <p class="small">Choose the language you work in: a model can be good in English and poor in another.</p>
            <label class="field">Language<select id="wLang" style="width:180px"></select></label>
            <div id="wOurs"></div>
          </details>
        </div>
        <div id="wIdeas" aria-live="polite"></div>
      </div>
    </div>
  </section>

  <section class="panel" id="model" role="tabpanel" hidden>
    <div id="modelOut" aria-live="polite"></div>
  </section>

  <section class="panel" id="run" role="tabpanel" hidden>
    <p class="intro">Choose a model that is already on this PC, then talk to it.</p>
    <div id="runStatus" aria-live="polite"></div>
    <div id="runSetups"></div>
    <h2>Your models</h2>
    <div class="center" id="engineBox" hidden><p class="small">Chat in</p><div class="seg" id="engine" role="tablist" aria-label="Where to chat"></div></div>
    <div class="list" id="localList" style="margin-top:12px"></div>
    <p class="small center">The settings are chosen for your PC. To add a model, open its page from the Models tab.</p>
  </section>

  <section class="panel" id="tune" role="tabpanel" hidden>
    <p class="intro">Using a model inside another app or coding assistant? Get the exact settings to type in.</p>
    <form class="form" id="tuneForm">
      <label class="field wide">Model
        <input type="text" id="tModel" list="catalog" autocomplete="off" spellcheck="false" placeholder="For example qwen3.5-4b">
      </label>
      <label class="field">What for<select id="tUse">
        <option value="general">Everyday chat</option><option value="coding">Writing code</option><option value="reasoning">Hard problems</option>
        <option value="writing">Writing texts</option><option value="translation">Translation</option><option value="documents">Long documents</option>
      </select></label>
      <label class="field">App that runs the model<select id="tApp"></select></label>
      <label class="field">What you use it with<select id="tHarness"></select></label>
      <details class="more wide"><summary class="btn">Advanced choices</summary><div class="form">
      <label class="field">Conversation memory, in tokens
        <select id="tCtx">
          <option value="">Automatic</option><option value="8192">8k</option><option value="16384">16k</option>
          <option value="32768">32k</option><option value="65536">64k</option><option value="131072">128k</option>
        </select>
      </label>
      <label class="field">Memory saving (KV cache)
        <select id="tKv"><option value="">Automatic</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option></select>
      </label>
      <div class="field">Think before answering
        <div class="seg" id="tThink" role="tablist" aria-label="Think before answering">
          <button type="button" role="tab" data-v="auto">Automatic</button>
          <button type="button" role="tab" data-v="on">On</button>
          <button type="button" role="tab" data-v="off">Off</button>
        </div>
      </div>
      </div></details>
      <div class="actions field wide" style="flex-direction:row;margin-top:6px"><button class="btn primary" type="submit">Show the settings</button></div>
    </form>
    <div id="tuneOut" aria-live="polite"></div>
  </section>

  <section class="panel" id="search" role="tabpanel" hidden>
    <p class="intro">Type a model's name to see if your PC can run it.</p>
    <form class="searchbar" id="searchForm" role="search">
      <input type="search" id="sQ" autocomplete="off" spellcheck="false" placeholder="Model name or Hugging Face link" aria-label="Search models">
      <button class="btn primary" type="submit">Search</button>
    </form>
    <div id="searchOut" aria-live="polite"></div>
    <div id="explore">
      <h2>Or browse everything on Hugging Face</h2>
      <div class="center"><div class="seg chips" id="xKind" role="tablist" aria-label="Kind of model to browse">
        <button role="tab" data-v="text" data-gguf>Text</button><button role="tab" data-v="code" data-gguf>Code</button><button role="tab" data-v="reasoning" data-gguf>Hard tasks</button><button role="tab" data-v="translation" data-gguf>Translation</button>
        <button role="tab" data-v="vision" data-gguf>Read images</button><button role="tab" data-v="documents" data-gguf>Read documents</button>
        <button role="tab" data-v="image">Create images</button><button role="tab" data-v="edit">Edit images</button><button role="tab" data-v="video">Create video</button>
        <button role="tab" data-v="speech">Speech to text</button><button role="tab" data-v="voice">Text to speech</button><button role="tab" data-v="music">Music and sound</button>
        <button role="tab" data-v="search">Document search</button></div></div>
      <div class="center"><div class="seg chips" id="xSort" role="tablist" aria-label="Order of the list">
        <button role="tab" data-v="trending">Trending</button><button role="tab" data-v="new">Newest</button><button role="tab" data-v="likes">Most liked</button><button role="tab" data-v="downloads">Most downloaded</button>
        <i class="break" data-size></i><button role="tab" data-v="fit" data-size>Best for my PC</button><button role="tab" data-v="light" data-size>Lightest</button><button role="tab" data-v="heavy" data-size>Heaviest</button></div></div>
      <p class="small center" id="xNote"></p>
      <div id="xOut" aria-live="polite"></div>
    </div>
  </section>

  <section class="panel" id="community" aria-label="Community" hidden>
    <div class="center" style="margin-top:22px"><h1 class="name">Community</h1>
      <p class="meta">What people measured on their PC, and the models they share.</p></div>
    <div class="center"><div class="seg" id="cPart" role="tablist" aria-label="Part of the community page">
      <button role="tab" data-v="works">What works</button><button role="tab" data-v="models">Shared models</button><button role="tab" data-v="wanted">Wanted</button></div></div>
    <div id="cWantedBox" hidden>
      <p class="small center">What people need. Help with a comment starting with /pledge; a request is delivered only with a link that can be checked. No money.</p>
      <div class="actions"><a class="btn primary" href="https://github.com/tonydetonyprime/What-The-LLM/issues/new?template=wanted.yml" target="_blank" rel="noopener">Ask for something</a></div>
      <div id="cWanted" aria-live="polite"></div>
    </div>
    <div id="cSetupsBox">
      <p class="small center">Reports from real PCs. People send them themselves; nothing here is verified by us.</p>
      <div class="center"><div class="seg" id="cNear" role="tablist" aria-label="Which computers">
        <button role="tab" data-v="all">All</button><button role="tab" data-v="card">My card</button><button role="tab" data-v="near">Cards like mine</button>
      </div></div>
      <div id="cSetups" aria-live="polite"></div>
      <p class="small center"><a class="link" href="https://tonydetonyprime.github.io/What-The-LLM/digest.html" target="_blank" rel="noopener">This week's summary</a></p>
    </div>
    <div id="cModelsBox" hidden>
      <p class="small center">Ranked by their votes on GitHub.</p>
      <div class="actions"><a class="btn primary" id="cShare" href="https://github.com/tonydetonyprime/What-The-LLM/issues/new?template=share-model.yml" target="_blank" rel="noopener">Share a model</a></div>
      <div class="center"><div class="seg chips" id="cKind" role="tablist" aria-label="Kind of model">
        <button role="tab" data-v="all">All</button><button role="tab" data-v="text">Text</button><button role="tab" data-v="vision">Image to text</button>
        <button role="tab" data-v="image">Images</button><button role="tab" data-v="video">Video</button><button role="tab" data-v="audio">Sound</button>
        <button role="tab" data-v="search">Search</button></div></div>
      <div class="center"><div class="seg" id="cSort" role="tablist" aria-label="Order">
        <button role="tab" data-v="top">Top rated</button><button role="tab" data-v="new">New</button></div></div>
      <div id="cOut" aria-live="polite"></div>
    </div>
  </section>

  <section class="panel" id="compare" role="tabpanel" hidden>
    <p class="intro">See two models side by side.</p>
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
    <h2 id="healthTitle">Are your models up to date?</h2>
    <p class="small" id="healthIntro">Finds the models corrected since you downloaded them, broken tool calls, cut files and doubles. Hugging Face is asked, once a day, about the repositories your files came from. Nothing is changed unless you press Update.</p>
    <div class="actions" id="healthActions"><button class="btn" id="healthBtn">Check my models</button><button class="btn" id="healthDeep" hidden>Compare contents (slow)</button></div>
    <div id="healthOut" aria-live="polite"></div>

    <h2>Your computer</h2>
    <div class="list" id="hwList"></div>
    <div id="hwWarn"></div>
    <div class="actions"><button class="btn" id="scanBtn">Scan again</button></div>
    <div class="list" id="scanList" style="margin-top:14px" hidden></div>

    <h2>What slows this PC down</h2>
    <p class="small" id="docIntro">Problems that show no error message: slow memory, models on a hard disk, an app using only the processor. The check changes nothing.</p>
    <div class="actions" id="docActions"><button class="btn" id="docBtn">Run the check</button><button class="btn" id="docMeasure" hidden>Measure memory speed</button></div>
    <div id="docOut" aria-live="polite"></div>

    <h2>Ready setups</h2>
    <p class="small">The same three needs give a different model and settings on each computer. Speeds and memory are estimates.</p>
    <div class="actions"><label class="field">Language you work in<select id="readyLang" style="width:180px"></select></label></div>
    <div class="actions"><button class="btn" id="readyBtn">Work them out</button></div>
    <div id="readyOut" aria-live="polite"></div>

    <h2>Buying a used graphics card?</h2>
    <p class="small">Paste the advert, in English or French. It is compared with this PC; the price is never judged without a source.</p>
    <form id="adForm">
      <div class="form">
        <label class="field wide">Advert<textarea id="adText" maxlength="4000" placeholder="RTX 3060 12 GB, used for gaming, invoice included..."></textarea></label>
        <label class="field">Asked price<input type="number" id="adPrice" min="0" step="1"></label>
        <label class="field">Memory, if unclear (GiB)<input type="number" id="adVram" min="0" step="1"></label>
      </div>
      <div class="actions"><button class="btn" type="submit">Check the advert</button></div>
    </form>
    <div id="adOut" aria-live="polite"></div>

    <h2>Try another computer</h2>
    <div class="center"><div class="seg" id="simMode" role="tablist" aria-label="Which PC">
      <button role="tab" data-v="this">This PC</button><button role="tab" data-v="other">Another PC</button>
    </div></div>
    <div id="simBox" hidden>
      <div class="form">
        <label class="field wide">Configuration
          <select id="preset">
            <option value="rtx3060">RTX 3060 12 GB, 32 GB RAM</option>
            <option value="laptop4060">Laptop with RTX 4060 8 GB, 16 GB RAM</option>
            <option value="rx7800xt">AMD RX 7800 XT 16 GB, 32 GB RAM</option>
            <option value="arcb580">Intel Arc B580 12 GB, 32 GB RAM</option>
            <option value="rtx4060ti">RTX 4060 Ti 16 GB, 32 GB RAM</option>
            <option value="rtx3090">RTX 3090 24 GB, 64 GB RAM</option>
            <option value="rtx4090">RTX 4090 24 GB, 64 GB RAM</option>
            <option value="rtx5090">RTX 5090 32 GB, 128 GB RAM</option>
            <option value="m4pro">Apple M4 Pro, 24 GB unified</option>
            <option value="m1">Apple M1, 8 GB unified</option>
            <option value="cpu16">No GPU, 16 GB RAM</option>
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

    <details class="more"><summary class="btn">Advanced settings</summary>
    <div class="list">
      <label class="row"><span class="grow"><span class="title">Plan as if other apps were closed</span><span class="sub">Uses all of the video memory</span></span><input type="checkbox" class="switch" id="totalVram" checked></label>
      <label class="row"><span class="grow"><span class="title">Video memory kept free</span><span class="sub" id="reserveText">0.25 GiB</span></span><input type="range" id="reserve" min="0" max="4" step="0.25" value="0.25"></label>
      <label class="row"><span class="grow"><span class="title">Conversations at the same time</span><span class="sub" id="parallelText">1</span></span><input type="range" id="parallel" min="1" max="8" step="1" value="1"></label>
      <label class="row"><span class="grow">Conversation memory, in tokens</span><select id="ctx" style="width:150px">
        <option value="">Automatic</option><option value="4096">4k</option><option value="8192">8k</option><option value="16384">16k</option>
        <option value="32768">32k</option><option value="65536">64k</option><option value="131072">128k</option></select></label>
      <label class="row"><span class="grow">Memory saving (KV cache)</span><select id="kv" style="width:150px"><option value="">Automatic</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option></select></label>
    </div>

    </details>

    <h2>Apps you can use</h2>
    <div class="list" id="appList"></div>
    <h2>Assistants that work with them</h2>
    <div class="list" id="agentList"></div>
    <div id="agentCode" style="margin-top:12px"></div>

    <p class="small center" id="calText" style="margin-top:30px"></p>
    <div class="actions">
      <button class="btn" id="syncBtn">Update model list</button>
      <button class="btn" id="exportBtn">Save a report</button>
    </div>
  </section>
  <datalist id="catalog"></datalist>
  <p class="small center">Tried it? <a class="link" href="https://github.com/tonydetonyprime/What-The-LLM/issues/new?template=test-report.yml" target="_blank" rel="noopener">Tell us what worked and what did not</a></p>
</main>
<div class="options" id="options" role="listbox" aria-label="Suggestions" hidden></div>

<script>
"use strict";
const O = __OPTIONS__;
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

const TIERS = {
  optimal_gpu: ['ok', 'Runs well'], tight_gpu: ['warn', 'Runs, just fits'],
  hybrid: ['cool', 'Runs, a bit slower'], cpu_only: ['pink', 'Slow, without graphics card'], too_large: ['bad', 'Too big for this PC'],
};
const PICKS = { 'Best Overall': 'Best', 'Higher Quality': 'Smarter, slower', 'Fastest Response': 'Fastest', 'Best for Coding': 'For code', 'Max Context': 'Long texts' };
const PICK_WHY = {
  'Best Overall': 'The best balance here: good answers at a comfortable speed.',
  'Higher Quality': 'A stronger model. It answers more slowly on this PC.',
  'Fastest Response': 'The quickest to answer.',
  'Best for Coding': 'The pick for writing code.',
  'Max Context': 'Remembers the longest conversations and documents.',
};
const PRESETS = {
  rtx3060: { gpu_name: 'RTX 3060', gpu_vram: 12, gpu_bw: 360, ram: 32, cpu_cores: 6 },
  rtx4060ti: { gpu_name: 'RTX 4060 Ti', gpu_vram: 16, gpu_bw: 288, ram: 32, cpu_cores: 8 },
  laptop4060: { gpu_name: 'RTX 4060 Laptop', gpu_vram: 8, gpu_bw: 256, ram: 16, cpu_cores: 8 },
  rx7800xt: { gpu_name: 'RX 7800 XT', gpu_vram: 16, gpu_bw: 624, ram: 32, cpu_cores: 8 },
  arcb580: { gpu_name: 'Arc B580', gpu_vram: 12, gpu_bw: 456, ram: 32, cpu_cores: 8 },
  m1: { gpu_name: 'M1', gpu_vram: 6, gpu_bw: 68, ram: 8, cpu_cores: 8 },
  rtx3090: { gpu_name: 'RTX 3090', gpu_vram: 24, gpu_bw: 936, ram: 64, cpu_cores: 12 },
  rtx4090: { gpu_name: 'RTX 4090', gpu_vram: 24, gpu_bw: 1008, ram: 64, cpu_cores: 16 },
  rtx5090: { gpu_name: 'RTX 5090', gpu_vram: 32, gpu_bw: 1792, ram: 128, cpu_cores: 16 },
  m4pro: { gpu_name: 'M4 Pro', gpu_vram: 18, gpu_bw: 273, ram: 24, cpu_cores: 12 },
  cpu16: { cpu_only: true, ram: 16, cpu_cores: 4 },
  cpu32: { cpu_only: true, ram: 32, cpu_cores: 8 },
};
const TABS = ['models', 'work', 'run', 'tune', 'search', 'compare', 'pc', 'community', 'model'];  // The last two have no tab.
const GROUPS = ['Model', 'Memory', 'Speed', 'Sampling', 'Behavior', 'Server', 'Harness'];
const GROUP_NAMES = { Sampling: 'How it writes', Server: 'Local server', Harness: 'Assistant' };
const USES = { coding: 'writing code', reasoning: 'hard problems', general: 'everyday chat', vision: 'reading images', fast: 'quick answers',
  writing: 'writing texts', translation: 'translation', documents: 'long documents' };
// Where a sampling value comes from.
const BASIS = { card: "maker's model card", maker: "maker's own file", file: 'stored in the model file', usual: 'not from the maker' };

const S = {
  tab: 'models', data: null, sel: null, compared: false, community: null,
  sim: { mode: 'this', preset: 'rtx3060', custom: {} },
  opts: { useCase: 'all', priority: 'balanced', ctx: '', kv: '', totalVram: true, reserve: 0.25, parallel: 1, all: false },
};

const APP_NAMES = {
  ollama_path: 'Ollama', llama_cli_path: 'llama.cpp', llama_server_path: 'llama.cpp', llama_bench_path: 'llama.cpp',
  lmstudio_path: 'LM Studio', atomic_chat_path: 'Atomic Chat', unsloth_path: 'Unsloth', herdr_path: 'Herdr',
  jan_path: 'Jan', koboldcpp_path: 'KoboldCpp',
};
const untested = m => m.score_source === 'estimated' ? '<span class="tag plain">Not ranked</span>' : '';
// Plain words for technical figures. A token is about three quarters of an English word.
const asWords = tokens => Math.round(tokens * 0.75);
const shortWords = tokens => asWords(tokens) >= 1000 ? Math.round(asWords(tokens) / 1000) + 'k' : String(asWords(tokens));
const manyWords = tokens => (asWords(tokens) >= 1000 ? Math.round(asWords(tokens) / 1000) * 1000 : asWords(tokens)).toLocaleString('en');
const speedWord = tps => tps >= 30 ? 'very fast' : tps >= 12 ? 'fast' : tps >= 5 ? 'comfortable' : 'slow';
// A speed is always shown with where it comes from: an estimate is a word or a range, never a bare figure.
const figure = v => v < 10 ? v.toFixed(1) : v.toFixed(0);
const tokRange = s => `${figure(s.decode_tps_low)} to ${figure(s.decode_tps_high)} tok/s`;
const speedText = s => `${speedWord(s.decode_tps)}, estimated`;
const PUBLISHERS = { official: 'Official publisher', converter: 'Known converter', unknown: 'Unknown publisher' };
const COMMERCIAL = { yes: 'commercial use allowed', conditions: 'commercial use with conditions', no: 'no commercial use', unknown: 'read the licence' };
const trust = p => p ? `${PUBLISHERS[p.publisher]}, ${p.license}, ${COMMERCIAL[p.commercial]}, ${p.gated == null ? 'login not checked' : p.gated ? 'login required' : 'no login'}` : '';
const trustLine = p => p ? `<span class="sub trust ${p.publisher}">${esc(trust(p))}</span>` : '';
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
    thumb.style.height = on.offsetHeight + 'px';
    // Across and down: a row of choices can wrap onto a second line.
    thumb.style.transform = `translate(${on.offsetLeft}px, ${on.offsetTop}px)`;
    // Transitions start after the first placement, so nothing slides in from the edge on load.
    if (!el.classList.contains('ready')) { void thumb.offsetWidth; el.classList.add('ready'); }
  };
  el.place = place;  // For a selector that was hidden when its choice was made.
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
    const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: el.matches('.side') ? 1 : 0, ArrowUp: el.matches('.side') ? -1 : 0 }[e.key];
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
  if (typeof to === 'string') { el.dataset.n = 0; el.textContent = to; return; }  // A range.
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
  ['words a second, estimated', `${(f.speed.decode_tps_low * 0.75).toFixed(0)}–${(f.speed.decode_tps_high * 0.75).toFixed(0)}`],
  f.n_gpu_layers ? ['GiB of graphics memory', f.memory.gpu_total_gib, 1] : ['GiB of RAM', f.memory.ram_total_gib, 1],
  ['words it remembers', asWords(f.ctx_size) >= 1000 ? Math.round(asWords(f.ctx_size) / 1000) : asWords(f.ctx_size), 0, asWords(f.ctx_size) >= 1000 ? 'k' : ''],
];

/* ---- Tabs ---- */
function go(name) {
  if (name.startsWith('model=')) { S.modelId = decodeURIComponent(name.slice(6)); name = 'model'; }
  if (!TABS.includes(name) || (name === 'run' && !O.runToken) || (name === 'model' && !S.modelId)) name = 'models';
  // The other tabs estimate a computer: on a phone their figures would mean nothing.
  if (document.documentElement.classList.contains('phone') && name !== 'community') name = 'models';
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
  $('#communityBtn').setAttribute('aria-current', name === 'community' ? 'page' : 'false');
  const hash = name === 'model' ? '#model=' + encodeURIComponent(S.modelId) : '#' + name;
  history.replaceState(null, '', name === 'models' ? location.pathname : hash);
  if (changed) scrollTo({ top: 0 });
  if (name === 'run') loadRun();
  if (name === 'model') loadModelPage();
  if (name === 'pc') loadPc();
  if (name === 'work') loadWork().then(loadCandidates);
  if (name === 'community') loadCommunity();
  if (name === 'search') { $$('#explore .seg').forEach(el => el.place?.()); if (!S.explored) loadExplore(); }
  if (name === 'compare' && !S.compared) compare();
}

/* ---- The best model for one's own work (wtl best) ---- */
const work = { tasks: null, task: 'chat', found: null, chosen: {}, result: null, order: [], picks: {}, seq: 0, watching: false };
const GIB_FIT = { optimal_gpu: 'fits the graphics card', tight_gpu: 'just fits the card', hybrid: 'partly in RAM', cpu_only: 'no graphics card' };

async function loadWork() {
  if (work.tasks) { $('#wTask').place?.(); return; }
  try {
    const d = await api('/api/best', params());
    work.tasks = d.tasks;
    // Said before the click: which kinds are really tried, and which only get a list of models.
    const group = (title, list) => `<span class="group">${title}</span>` + list.map(t => `<button role="tab" data-v="${esc(t.id)}">${esc(t.title)}</button>`).join('');
    $('#wTask').innerHTML = group(O.runToken ? 'Tried on your PC' : 'With a chat model', d.tasks.filter(t => t.kind !== 'media'))
      + group('Suggestions only', d.tasks.filter(t => t.kind === 'media'));
    $('#wLang').innerHTML = Object.entries(d.languages).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join('');
    const lang = (navigator.language || 'en').slice(0, 2);
    $('#wLang').value = lang in d.languages ? lang : 'en';
    segmented($('#wTask'), pickWork);
    $('#wTask').pick(work.task);
    $('#wLang').onchange = () => pickWork(work.task);
    if (O.runToken) { $('#wStart').onclick = startTest; $('#wStop').onclick = () => runApi('/api/trial', { action: 'stop' }).catch(() => {}); }
    else {
      $('#wLocal').innerHTML = `<h2>Try it on your PC</h2><p class="small">A web page cannot start your models. Install What The LLM, then this tab tries them on the work you choose.</p>${code('Install and open', 'uv tool install git+' + REPO_URL + '.git\nwtl web')}`;
    }
    await pickWork(work.task);
    if (O.runToken) watchTest();  // A test started earlier is still there.
  } catch (e) { $('#wIdeas').innerHTML = note(e.message, 'bad'); }
}

async function pickWork(id) {
  work.task = id;
  const mine = ++work.seq, kind = work.tasks.find(t => t.id === id).kind;
  $('#wText').hidden = kind === 'media';
  $('#wIdeas').innerHTML = '';
  renderTryModels();
  const p = params();
  p.set('task', id);
  p.set('lang', $('#wLang').value);
  (work.found?.models || []).forEach(m => p.append('have', m.repo || m.name));
  try {
    const d = await api('/api/best', p);
    if (mine !== work.seq) return;
    if (d.kind === 'media') {
      $('#wIdeas').innerHTML = `<p class="small center">These cannot be tried from here. Here is what fits this PC, largest first.</p>` + (d.models.length
        ? `<div class="list">${d.models.map(m => `<div class="row"><span class="grow"><span class="title">${esc(m.name)}${m.fit === 'cpu_only' ? '<span class="tag plain">Slow here</span>' : ''}</span>
            <span class="sub">${esc(m.gib)} GiB to download, runs in ${esc(m.tool)}</span><span class="sub">${esc(m.speed)}</span></span></div>`).join('')}</div>`
        : '<p class="empty">Nothing in our list fits this PC.</p>');
      return;
    }
    $('#wOurs').innerHTML = `<div class="list">${d.examples.map(e => `<div class="row"><span class="grow"><span class="title">${esc(e.title)}</span><span class="sub asked">${esc(e.prompt)}</span></span></div>`).join('')}</div>`;
    $('#wIdeas').innerHTML = d.suggestions.length ? `<h2>${O.runToken ? 'Not on your PC, worth a try' : 'Models to try for this'}</h2><div class="list">${d.suggestions.map(m => `
      <button class="row" data-try="${esc(m.repo)}"><span class="grow"><span class="title">${esc(m.name)}</span><span class="sub why">${esc(m.why)}</span><span class="sub">${esc(m.gib)} GiB at ${esc(m.quant)}, about ${esc(m.tps)} tokens/s (estimate)</span></span><span class="chev"></span></button>`).join('')}</div>` : '';
  } catch (e) { if (mine === work.seq) $('#wIdeas').innerHTML = note(e.message, 'bad'); }
}

function renderTryModels() {
  if (!O.runToken) return;
  const box = $('#wModels'), said = $('#wModelsNote');
  if (!work.found) { box.innerHTML = '<p class="small">Looking for your models</p>'; said.textContent = ''; return; }
  const vision = work.task === 'vision', list = work.found.models.filter(m => !vision || m.vision);
  const chosen = work.chosen[work.task] ||= [...(work.found.defaults[work.task] || [])];
  box.innerHTML = list.map(m => `<button class="btn mini" type="button" data-model="${esc(m.key)}" aria-pressed="${chosen.includes(m.key)}"
    title="${esc(m.gib)} GiB${m.tps != null ? ', about ' + esc(m.tps) + ' tokens/s' : ''}">${esc(m.name)}</button>`).join('');
  const won = work.found.history.find(h => h.task === work.task);
  said.textContent = !list.length ? (vision ? 'None of your models reads images in LM Studio.' : 'No model found on this PC. Download one first.')
    : won ? `Your best so far: ${won.winner} (${won.date}).` : 'Up to 4. Each one is loaded, answers, then is stopped: large files take a while.';
  $('#wStart').disabled = !list.length;
  $$('#wModels button').forEach(b => b.onclick = () => {
    const at = chosen.indexOf(b.dataset.model);
    if (at >= 0) chosen.splice(at, 1); else if (chosen.length < 4) chosen.push(b.dataset.model);
    b.setAttribute('aria-pressed', chosen.includes(b.dataset.model));
  });
}

async function loadCandidates() {
  if (work.found || !O.runToken) return;
  renderTryModels();
  try {
    work.found = await runApi('/api/trial/models');
    renderTryModels();
    pickWork(work.task);  // The suggestions leave out what you have.
  } catch (e) { $('#wModels').innerHTML = note(e.message, 'bad'); }
}

async function startTest() {
  $('#wOut').innerHTML = '';
  try {
    await runApi('/api/trial', { action: 'start', task: work.task, lang: $('#wLang').value, models: work.chosen[work.task] || [] });
    watchTest();
  } catch (e) { $('#wOut').innerHTML = note(e.message, 'bad'); }
}

async function watchTest() {
  if (work.watching) return;
  work.watching = true;
  try {
    for (;;) {
      const s = await runApi('/api/trial');
      const running = s.state === 'running';
      $('#wStart').hidden = running;
      $('#wStop').hidden = !running;
      if (!running) {
        if (s.state === 'failed') $('#wOut').innerHTML = note(s.error, 'bad');
        if (s.state === 'done') showResult(s.result);
        break;
      }
      $('#wOut').innerHTML = `<p class="small center">${esc(s.message)}. You can use the other tabs meanwhile.</p>`;
      await new Promise(done => setTimeout(done, 1000));
    }
  } catch (e) { $('#wOut').innerHTML = note(e.message, 'bad'); }
  work.watching = false;
}

function showResult(result) {
  work.result = result;
  work.picks = {};
  // A new random order for each request, so a letter says nothing about the model.
  work.order = result.examples.map(e => e.answers.filter(a => a.text).map(a => ({ a, at: Math.random() })).sort((x, y) => x.at - y.at).map(x => x.a));
  const lost = result.models.filter(m => m.error).map(m => note(`${m.name}: ${m.error}`, 'bad')).join('');
  const failed = result.examples.flatMap(e => e.answers.filter(a => a.error).map(a => note(`${result.models.find(m => m.key === a.model).name}, "${e.title}": ${a.error}`)));
  const many = work.order.some(answers => answers.length > 1);
  $('#wOut').innerHTML = lost + failed.join('') + (many ? '<h2>Which answer is best?</h2><p class="small">Model names are shown after. Choose where one stands out.</p>' : '')
    + result.examples.map((e, i) => `<h2>${esc(e.title)}</h2><p class="small asked">${esc(e.prompt)}</p>
        <div class="list">${work.order[i].map((a, n) => `<div class="row" data-answer="${i}:${n}"><span class="grow"><span class="title">${'ABCD'[n]}<span class="who"></span></span>
          <div class="answer">${esc(a.text)}</div>${'check' in a ? `<span class="sub">${a.check ? 'Check failed: ' + esc(a.check) : 'Check passed'}</span>` : ''}
          ${many ? `<button class="btn mini" type="button" data-best="${i}:${n}" aria-pressed="false">Best</button>` : ''}</span></div>`).join('') || '<p class="empty">No answer.</p>'}</div>`).join('')
    + '<div class="actions"><button class="btn primary" type="button" id="wShow">Show the result</button></div><div id="wBoard"></div>';
  $$('#wOut [data-best]').forEach(b => b.onclick = () => {
    const [i, n] = b.dataset.best.split(':').map(Number);
    work.picks[i] = work.picks[i] === work.order[i][n].model ? undefined : work.order[i][n].model;
    work.order[i].forEach((a, k) => {
      const row = $(`#wOut [data-answer="${i}:${k}"]`), on = work.picks[i] === a.model;
      row.classList.toggle('chosen', on);
      row.querySelector('[data-best]').setAttribute('aria-pressed', on);
    });
  });
  $('#wShow').onclick = reveal;
}

async function reveal() {
  const picks = Object.fromEntries(Object.entries(work.picks).filter(([, v]) => v));
  try {
    const d = await runApi('/api/trial', { action: 'vote', picks });
    const names = Object.fromEntries(work.result.models.map(m => [m.key, m.name]));
    work.order.forEach((answers, i) => answers.forEach((a, n) => { $(`#wOut [data-answer="${i}:${n}"] .who`).textContent = `  ${names[a.model]}`; }));
    const best = d.board[0];
    $('#wBoard').innerHTML = `<div class="note">${esc(d.verdict)}</div><div class="list">${d.board.map((m, n) => `<div class="row"><span class="grow">
      <span class="title">${n + 1}. ${esc(m.name)}${!n && m.answered ? '<span class="tag">Best here</span>' : ''}</span>
      <span class="sub">${Object.keys(picks).length ? `chosen ${m.picks} time(s), ` : ''}${m.checks ? `${m.passed} of ${m.checks} checks passed, ` : ''}${m.seconds != null ? `${m.seconds} s per answer` : 'no answer'}${m.tps ? `, ${m.tps} tokens/s` : ''}</span></span></div>`).join('')}</div>
      ${best.answered ? `<div class="actions"><button class="btn primary" type="button" id="wChat">Chat with ${esc(best.name)}</button></div>` : ''}`;
    if (best.answered) $('#wChat').onclick = async () => { go('run'); await loadRun(); runModel(best.key); };
    work.found = null;  // The history changed.
    loadCandidates();
    $('#wBoard').scrollIntoView({ behavior: reduced.matches ? 'auto' : 'smooth', block: 'nearest' });
  } catch (e) { $('#wBoard').innerHTML = note(e.message, 'bad'); }
}

/* ---- Health of the downloaded models (wtl health) ---- */
const HEALTH_TAG = { problem: ['loss', 'Problem'], update: ['gold', 'Update'], unknown: ['plain', 'Unsure'], ok: ['plain', 'Fine'] };
const linked = text => esc(text).replace(/https:\/\/[^\s<]+/g, url => `<a href="${url}" target="_blank" rel="noopener">${url}</a>`);
const healthFinding = f => `<span class="sub">${esc(f.what)}</span>${!f.fix ? '' : f.fix.startsWith('Run: ')
  ? `<span class="sub"><code>${esc(f.fix.slice(5))}</code> <button class="btn mini" data-copy="${esc(f.fix.slice(5))}">Copy</button></span>`
  : `<span class="sub">${linked(f.fix)}</span>`}`;
const healthRow = m => `<div class="row"><span class="grow"><span class="title">${esc(m.name)}<span class="tag ${HEALTH_TAG[m.state][0]}">${HEALTH_TAG[m.state][1]}</span></span>
  <span class="sub">${esc(m.gib)} GiB, ${esc(m.app)}${m.repo ? ', ' + esc(m.repo) : ''}</span>${m.findings.map(f => healthFinding(m.update_bytes && f.level === 'update' ? { ...f, fix: '' } : f)).join('')}
  ${m.update_bytes ? `<span class="update" data-update="${esc(m.path)}" data-bytes="${Number(m.update_bytes)}"></span>` : ''}</span></div>`;

function renderHealth(r) {
  if (!r.models.length) { $('#healthOut').innerHTML = '<p>No model file found in LM Studio, Ollama or the Hugging Face cache.</p>'; return; }
  const shown = r.models.filter(m => m.state !== 'ok'), fine = r.models.filter(m => m.state === 'ok');
  const c = r.counts;
  $('#healthOut').innerHTML = [
    `<p><strong>${r.models.length} models, ${esc(r.total_gib)} GiB.</strong> ${c.problem} with a problem, ${c.update} with a newer version, ${c.unknown} unsure, ${c.ok} fine.</p>`,
    r.online ? '' : note('Offline: only the files themselves were checked.'),
    shown.length ? `<div class="list">${shown.map(healthRow).join('')}</div>` : '',
    fine.length ? `<p class="small">Fine: ${esc(fine.map(m => m.name).join(', '))}.${r.deep ? ' Their content is the published one.' : ' Sizes were compared, not contents.'}</p>` : '',
    ...r.duplicates.map(paths => `<p class="small">Stored more than once: ${paths.map(p => `<code>${esc(p)}</code>`).join(' and ')}</p>`),
    r.reclaimable_gib ? `<p class="small">Keeping one copy of each would free ${esc(r.reclaimable_gib)} GiB. Nothing was deleted.</p>` : '',
  ].join('');
}

const health = { path: '', shown: '', watching: false };  // path: the model whose button was pressed.
const gib = bytes => (bytes / 1024 ** 3).toFixed(1) + ' GiB';

// The button of a model with a corrected version: ask, download, say how it ended.
function paintUpdate(u) {
  $$('#healthOut [data-update]').forEach(box => {
    const path = box.dataset.update, size = gib(Number(box.dataset.bytes)), mine = u.path === path;
    const key = mine && u.state === 'running' ? 'running' : u.state === 'running' ? 'wait' : health.path === path ? 'ask' : mine ? u.state : 'idle';
    if (box.dataset.shown !== key) {
      box.dataset.shown = key;
      box.innerHTML = key === 'running' ? '<span class="sub" role="status"></span><button class="btn mini" data-do="stop">Stop</button>'
        : key === 'wait' ? '<span class="sub">Another model is being updated.</span>'
        : key === 'ask' ? `<span class="sub">Download ${size}? Your copy is replaced only once the new one is complete and checked.</span>
            <button class="btn mini primary" data-do="yes">Download and replace</button> <button class="btn mini" data-do="no">Cancel</button>`
        : `${key === 'failed' ? `<span class="sub">${linked(u.error)}</span>` : ''}<button class="btn mini primary" data-do="ask">Update (${size})</button>`;
    }
    if (key === 'running') box.firstChild.textContent = u.total ? `Downloading: ${Math.floor(100 * u.done / u.total)}% of ${gib(u.total)}` : 'Starting';
  });
}

async function pressUpdate(e) {
  const button = e.target.closest('[data-do]');
  if (!button) return;
  const path = button.closest('[data-update]').dataset.update, what = button.dataset.do;
  health.path = what === 'ask' ? path : '';
  try {
    const s = what === 'yes' ? await runApi('/api/health', { action: 'update', path })
      : what === 'stop' ? await runApi('/api/health', { action: 'stop' }) : await runApi('/api/health');
    paintUpdate(s.update);
    if (what === 'yes') watchHealth();
  } catch (error) { paintUpdate({ state: 'failed', path, error: error.message }); }
}

// On the first page: what the check of the day found, or that nothing was.
function healthNews(r) {
  const count = r.counts.update, box = $('#healthNews');
  box.hidden = !r.models.length;
  box.innerHTML = count ? `<div class="list"><button class="row" type="button"><span class="grow">
      <span class="title">${count === 1 ? 'One of your models has' : `${count} of your models have`} a corrected version</span>
      <span class="sub">${esc(r.models.filter(m => m.state === 'update').map(m => m.name).join(', '))}</span></span><span class="chev"></span></button></div>`
    : r.online ? `<p class="small center">Your ${r.models.length} downloaded models were checked: no newer version.</p>` : '';
  if (count) box.querySelector('button').onclick = () => { go('pc'); $('#healthTitle').scrollIntoView({ block: 'start' }); };
}

async function watchHealth() {
  if (health.watching) return;
  health.watching = true;
  const buttons = [$('#healthBtn'), $('#healthDeep')];
  try {
    for (;;) {
      const s = await runApi('/api/health'), checking = s.state === 'running', updating = s.update.state === 'running';
      buttons.forEach(b => b.disabled = checking || updating);
      if (checking) {
        const share = s.deep && s.total ? `, ${Math.round(100 * s.done / s.total)}%` : '';
        health.shown = '';
        $('#healthOut').innerHTML = `<p class="small">${s.deep ? 'Reading every file. You can keep using the dashboard' : 'Looking at your models'}${share}. ${esc(s.name)}</p>`;
      } else if (s.state === 'done') {
        if (health.shown !== String(s.at)) {
          health.shown = String(s.at);
          renderHealth(s.result);
          healthNews(s.result);
          if (s.update.state === 'done') $('#healthOut').insertAdjacentHTML('afterbegin', note(`${s.update.result.name} is now the published version.`));
          $('#healthBtn').textContent = 'Check again';
          $('#healthDeep').hidden = s.result.deep || !s.result.models.length;
        }
        paintUpdate(s.update);
      } else if (s.state === 'failed') $('#healthOut').innerHTML = note(s.error, 'bad');
      if (!checking && !updating) break;
      await new Promise(done => setTimeout(done, 700));
    }
  } catch (e) { $('#healthOut').innerHTML = note(e.message, 'bad'); }
  health.watching = false;
}

function setUpHealth() {
  if (!O.runToken) {
    $('#healthIntro').textContent = 'A web page cannot open your model files. The app on your PC can: it finds the models corrected since you downloaded them, broken tool calls, cut files and doubles.';
    $('#healthActions').innerHTML = `<a class="btn primary" href="${REPO_URL}/releases/latest/download/WhatTheLLM.exe">Download for Windows</a>
      <a class="btn" href="${REPO_URL}#quick-start" target="_blank" rel="noopener">Linux and Mac</a>`;
    $('#healthNews').hidden = false;
    $('#healthNews').innerHTML = `<div class="list"><button class="row" type="button"><span class="grow"><span class="title">Already have models on your PC?</span>
      <span class="sub">See which ones were corrected since you downloaded them</span></span><span class="chev"></span></button></div>`;
    $('#healthNews button').onclick = () => { go('pc'); $('#healthTitle').scrollIntoView({ block: 'start' }); };
    return;
  }
  const start = async options => {
    try { await runApi('/api/health', options); } catch (e) { $('#healthOut').innerHTML = note(e.message, 'bad'); return; }
    watchHealth();
  };
  $('#healthBtn').onclick = () => start({ deep: false });
  $('#healthDeep').onclick = () => start({ deep: true });
  $('#healthOut').addEventListener('click', pressUpdate);
  start({ daily: true });  // Once a day, unless turned off: a check done earlier is shown again.
}

/* ---- What slows this PC down (wtl doctor) ---- */
const DOC_TAG = { loss: ['loss', 'Loss'], unknown: ['plain', 'Not readable'], info: ['plain', 'Note'] };
const docRow = f => `<div class="row"><span class="grow"><span class="title">${esc(f.title)}<span class="tag ${DOC_TAG[f.state][0]}">${DOC_TAG[f.state][1]}</span></span>
  <span class="sub">${esc(f.found)}</span>${f.matters ? `<span class="sub">Affects: ${esc(f.matters)}</span>` : ''}
  ${f.fix ? `<span class="sub">What to do: ${esc(f.fix)}</span>` : ''}
  ${f.source ? `<a class="sub" href="${esc(f.source)}" target="_blank" rel="noopener">Source</a>` : ''}</span></div>`;
const trapLine = t => `${t.people} shared result${t.people > 1 ? 's' : ''} on ${esc({ Darwin: 'macOS' }[t.os] || t.os)}: ${esc(Object.entries(t.losses).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${DOC_NAMES[k] || k} (${n})`).join(', '))}.`;
const DOC_NAMES = { 'ram-speed': 'Memory speed', 'ram-channels': 'Memory channels', 'pcie-width': 'Graphics card slot', 'gpu-driver': 'Graphics driver',
  'gpu-power': 'Graphics card power limit', 'llama-cpu-only': 'llama.cpp build', 'lmstudio-cpu-only': 'LM Studio engine', 'on-battery': 'Power source',
  'power-saver': 'Power plan', 'shared-memory': 'Memory given to the graphics part', 'model-disk': 'Drive holding the models' };

function renderDoctor(d) {
  const lost = new Set(d.findings.filter(f => f.state === 'loss').map(f => f.id));
  const shown = d.findings.filter(f => f.state !== 'ok');
  const fine = d.findings.filter(f => f.state === 'ok' && !lost.has(f.id)).map(f => f.title);
  const m = d.measurement;
  $('#docOut').innerHTML = [
    lost.size ? '' : '<p>No loss found in what could be read.</p>',
    shown.length ? `<div class="list">${shown.map(docRow).join('')}</div>` : '',
    fine.length ? `<p class="small">Fine: ${esc(fine.join(', '))}.</p>` : '',
    `<p class="small">Not checked: ${esc(d.not_checked)}.</p>`,
    m ? `<p>Memory copy measured on ${esc(m.date)}: <strong>${esc(m.memory_gbs)} GB/s</strong>. Apply a fix, then measure again to compare.</p>` : '',
    ...d.changes.map(c => `<p class="small">Since ${esc(d.previous_date)}. ${esc(c)}</p>`),
    ...d.others.map(t => `<p class="small">People with this computer: ${trapLine(t)}</p>`),
    d.share ? `<p class="small">To help others with this computer, you can share this under your GitHub name: ${esc(d.board)}, ${esc(d.share.system)}: ${esc(d.share.losses.join(', '))}. Nothing is sent until you submit the form.</p>
      <div class="actions"><a class="btn" href="${esc(d.share.url)}" target="_blank" rel="noopener">Share on GitHub</a></div>` : '',
  ].join('');
}

async function runDoctor(measure) {
  const buttons = [$('#docBtn'), $('#docMeasure')];
  buttons.forEach(b => b.disabled = true);
  $('#docOut').innerHTML = `<p class="small">${measure ? 'Timing a memory copy. Close other programs for a fair result.' : 'Reading your PC. This takes a few seconds.'}</p>`;
  try {
    renderDoctor(await runApi('/api/doctor', measure ? {} : undefined));
    $('#docMeasure').hidden = false;
    $('#docBtn').textContent = 'Check again';
  } catch (e) { $('#docOut').innerHTML = note(e.message, 'bad'); }
  buttons.forEach(b => b.disabled = false);
}

async function setUpDoctor() {
  if (O.runToken) {
    $('#docBtn').onclick = () => runDoctor(false);
    $('#docMeasure').onclick = () => runDoctor(true);
    return;
  }
  // A web page cannot read the machine: say where the check runs, and show what others found.
  $('#docActions').remove();
  $('#docIntro').textContent = 'A web page cannot read your memory, drives or drivers. Install What The LLM and run wtl doctor on your PC: it finds slow memory, models on a hard disk and apps using only the processor, and changes nothing.';
  try {
    const { boards } = await api('/api/traps', new URLSearchParams());
    if (boards.length) {
      $('#docOut').innerHTML = `<div class="list">${boards.slice(0, 20).map(t => `<div class="row"><span class="grow"><span class="title">${esc(t.board)}</span><span class="sub">${trapLine(t)}</span></span></div>`).join('')}</div>`;
    }
  } catch { /* Offline: the instruction above is enough. */ }
}

/* ---- Ready setups (blueprints) and used cards: computed for this PC or the chosen one ---- */
function setUpReady() {
  const languages = { en: 'English', fr: 'French', es: 'Spanish', de: 'German', it: 'Italian', pt: 'Portuguese', nl: 'Dutch', pl: 'Polish', ru: 'Russian' };
  const mine = (navigator.language || 'en').slice(0, 2);
  $('#readyLang').innerHTML = Object.entries(languages).map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
  $('#readyLang').value = languages[mine] ? mine : 'en';
  $('#readyBtn').addEventListener('click', loadReady);
  $('#readyLang').addEventListener('change', () => { if ($('#readyOut').innerHTML) loadReady(); });
  $('#adForm').addEventListener('submit', e => { e.preventDefault(); checkAdvert(); });
}

function readyCard(s, language) {
  const head = `<p class="title">${esc(s.title)}</p><p class="small">${esc(s.about)}${s.from === 'built in' ? '' : ' (' + esc(s.from) + ')'}</p>`;
  if (s.error) return `<article class="entry"><div class="grow">${head}${note(s.error, 'warn')}</div></article>`;
  const facts = [s.app_name, `${ctxK(s.context)} context`, `${s.memory_gib} GiB`, s.tokens_per_second.replace(' (estimate)', '') + ' tokens a second, estimated',
    s.pages ? `about ${s.pages} pages of ${language}` : ''].filter(Boolean).join(', ');
  return `<article class="entry"><div class="grow">${head}
    <p class="why"><b>${esc(s.model.name)}</b> ${esc(s.model.quant)}</p><p class="small">${esc(facts)}</p><p class="small">${esc(trust(s.provenance))}</p>
    ${s.warnings.map(w => note(w, 'warn')).join('')}
    <details class="more"><summary class="btn mini">Commands to run</summary>${code(s.name, s.commands.join('\n'))}</details></div></article>`;
}

let readySeq = 0;
async function loadReady() {
  const mine = ++readySeq, out = $('#readyOut');
  out.innerHTML = '<p class="empty">Working out three setups</p>';
  try {
    const d = await api('/api/blueprints', params({ lang: $('#readyLang').value }));
    if (mine !== readySeq) return;
    out.innerHTML = `<div class="list">${d.blueprints.map(s => readyCard(s, d.languages[d.language] || 'text')).join('')}</div>`;
  } catch (e) { out.innerHTML = note(e.message, 'bad'); }
}

async function checkAdvert() {
  const out = $('#adOut'), text = $('#adText').value.trim();
  if (!text) { out.innerHTML = note('Paste the advert first.', 'warn'); return; }
  out.innerHTML = '<p class="empty">Reading the advert</p>';
  const extra = { text };
  if ($('#adPrice').value) extra.price = $('#adPrice').value;
  if ($('#adVram').value) extra.vram = $('#adVram').value;
  try {
    const d = await api('/api/gpu-ad', params(extra));
    const kind = { 'walk away': 'loss', 'ask first': 'gold' }[d.verdict] || '';
    const card = d.gpu ? d.gpu.toUpperCase() : 'Card not recognised';
    const memory = d.vram_gib ? `${d.vram_gib} GiB` : 'memory unclear: fill it in above';
    const better = (label, m) => m ? `<div class="row"><span class="grow"><span class="title">${label}</span><span class="sub">${esc(m.model)}, ${esc(m.where)}, ${esc(m.speed)}</span></span></div>` : '';
    const list = (title, items) => `<details class="more"><summary class="btn">${title}</summary><div class="list">${items.map(x => `<div class="row"><span>${esc(x)}</span></div>`).join('')}</div></details>`;
    const price = d.price ? ` Asked ${d.price}${d.price_per_gib ? ` (${d.price_per_gib} per GiB)` : ''}. ${d.price_note[0].toUpperCase() + d.price_note.slice(1)}.` : '';
    out.innerHTML = `<div class="list"><div class="row"><span class="grow"><span class="title">${esc(`${card}, ${memory}`)}<span class="tag ${kind}">${esc(d.verdict[0].toUpperCase() + d.verdict.slice(1))}</span></span>
        <span class="sub">${esc(d.why + price)}</span></span></div></div>
      ${d.flags.map(f => note(`"${f.found}": ${f.why}`, f.level === 'stop' ? 'bad' : 'warn')).join('')}
      <div class="list">${better(S.sim.mode === 'other' ? 'On the chosen computer' : 'On this PC now', d.now)}${better('With this card', d.after)}</div>
      ${list('Does it fit your PC?', d.compatibility)}${list('Ask the seller', d.questions)}${list('Before paying', d.tests)}`;
  } catch (e) { out.innerHTML = note(e.message, 'bad'); }
}

/* ---- Wanted board ---- */
const WANTED_URL = 'https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/wanted.json';
const checkable = u => /^https:\/\/(github\.com|huggingface\.co)\//.test(u || '');

async function loadWanted() {
  const out = $('#cWanted');
  out.innerHTML = '<p class="empty">Reading the requests</p>';
  try {
    const res = await fetch(WANTED_URL);
    if (!res.ok && res.status !== 404) throw new Error(res.status);
    const list = res.status === 404 ? [] : (await res.json()).requests || [];
    out.innerHTML = list.length
      ? '<div class="list" style="margin-top:18px">' + list.map(r => `<div class="row"><span class="grow"><span class="title">${esc(r.what)}</span>
          <span class="sub">${esc([r.state, `👍 ${Number(r.votes)}`, `${(r.pledges || []).length} pledge(s)`, r.done_when && 'done when: ' + r.done_when].filter(Boolean).join(', '))}</span></span>
          <span class="val">${checkable(r.deliverable) ? `<a class="btn mini" href="${esc(r.deliverable)}" target="_blank" rel="noopener">Delivered</a>` : ''}
          <a class="btn mini" href="${REPO_URL}/issues/${Number(r.issue)}" target="_blank" rel="noopener">Open</a></span></div>`).join('') + '</div>'
      : '<p class="empty">No request yet. Be the first to ask for something.</p>';
  } catch { out.innerHTML = note('The requests could not be loaded. Check your connection, then reload the page.', 'bad'); }
}

/* ---- Run: start a model on this PC and chat with it ---- */
async function runApi(path, body) {
  let res;
  try {
    res = await fetch(path, {
      method: body ? 'POST' : 'GET', body: body && JSON.stringify(body),
      headers: { 'X-WTL-Token': O.runToken, 'Content-Type': 'application/json' },
    });
  } catch { throw new Error('The dashboard server stopped. Run wtl web again.'); }
  const data = await res.json().catch(() => ({ error: `The server answered ${res.status}.` }));
  if (data.error) throw new Error(data.error);
  return data;
}

let runTimer = 0;
async function refreshRun(path = '/api/run', body) {
  clearTimeout(runTimer);
  try {
    renderRun(await runApi(path, body));
  } catch (e) {
    $('#runStatus').innerHTML = note(e.message, 'bad');
    delete $('#runStatus').dataset.seen;
    return;
  }
  const wait = S.run.test?.running ? 1000 : { starting: 1000, ready: 5000 }[S.run.state];
  if (wait) runTimer = setTimeout(() => { if (S.tab === 'run') refreshRun(); }, wait);
}

function renderRun(run) {
  S.run = run;
  const out = $('#runStatus'), seen = JSON.stringify(run);
  if (out.dataset.seen === seen) return;  // Redrawing would close the share preview.
  out.dataset.seen = seen;
  if (run.state === 'idle') { out.innerHTML = ''; return; }
  const title = { starting: 'Starting', ready: 'Ready', failed: 'Could not start' }[run.state];
  const facts = [
    run.context && `remembers about ${manyWords(run.context)} words`,
    run.tps && `${speedWord(run.tps)}, estimated`,
  ].filter(Boolean).join(', ');
  const open = run.state === 'ready' && run.url ? `<a class="btn primary" href="${esc(run.url)}" target="_blank" rel="noopener">Open chat</a>` : '';
  const testIt = run.state === 'ready' && !run.test?.running ? `<button class="btn" data-check>${run.test ? 'Check again' : 'Check it works for code'}</button>` : '';
  out.innerHTML = `<div class="center"><h1 class="name">${esc(run.name)}</h1><p class="meta">${title}${facts ? ': ' + esc(facts) : ''}${run.shared ? ', with shared settings' : ''}</p>
      ${run.message && run.state !== 'failed' ? `<p class="small">${esc(run.message)}</p>` : ''}
      <div class="actions">${open}${testIt}<button class="btn" data-stop>${run.state === 'failed' ? 'Close' : 'Stop'}</button></div></div>` +
    testResult(run) +
    (run.warning ? note(run.warning, 'warn') : '') +
    (run.state === 'failed' ? `<div class="note bad pre">${esc(run.message)}</div>` : '');
}

function testResult({ test, share }) {
  if (!test) return '';
  const rows = test.checks.map(c => `<div class="row"><span class="grow"><span class="title">${esc(c.title)}</span>
      ${c.passed ? '' : `<span class="sub">${esc(c.detail)}</span>`}</span><span class="val">${c.passed ? 'Yes' : 'No'}</span></div>`);
  if (test.running) rows.push('<div class="row"><span class="sub">Checking. This can take a few minutes on a slow PC.</span></div>');
  let html = '<h2>Can it help with code?</h2>' + (rows.length ? `<div class="list">${rows.join('')}</div>` : '');
  if (test.error) return html + note(test.error, 'bad');
  if (test.running) return html;
  html += `<p class="small">${test.passed} of ${test.total} passed. This shows whether it can work with files, not how good its code is.</p>`;
  if (share?.why_not) return html + note(share.why_not, 'warn');
  if (share?.url) html += sharePreview(share);
  return html;
}

// Everything that would be published is listed, in plain words, before anything is sent.
function sharePreview({ setup: s, url }) {
  const rows = [
    ['Graphics card', s.gpus > 1 ? `${s.gpu} (${s.gpus} cards)` : s.gpu],
    ['Graphics memory, RAM', `${s.vram_gib} GiB, ${s.ram_gib} GiB`],
    ['System and app', `${s.os}, ${s.engine === 'lmstudio' ? 'LM Studio' : 'llama.cpp'}`],
    ['Graphics card used', s.uses_gpu ? 'Yes' : 'No'],
    ['Model', s.repo],
    ['File', s.file],
    ['Settings', Object.entries(s.settings).map(([k, v]) => `${k.replaceAll('_', ' ')} ${v}`).join(', ')],
    ['Check result', `${s.passed} of ${s.total} passed`],
    ['Writing speed, measured', s.tps ? `${s.tps} tokens a second${s.tps_includes_prompt ? ', reading included' : ''}` : 'Not measured'],
    ['Reading speed, measured', s.prefill_tps ? `${s.prefill_tps} tokens a second` : 'Not measured'],
    ['Graphics memory, measured', s.vram_used_gib ? `${s.vram_used_gib} GiB` : 'Not measured'],
    ['Tool calling', TOOL_WORDS[s.tool_mode] || 'Unknown'],
    ['Agent tried', s.harness || 'None named'],
    ['Program version', s.runtime || 'Unknown'],
    ['Speculative decoding', s.speculative == null ? 'Unknown' : s.speculative ? 'Yes' : 'No'],
    ['Date', s.date],
    ['What The LLM version', s.wtl],
  ];
  return `<details class="more"><summary class="btn">Share these settings</summary>
    <p class="small">People with the same graphics card can then use them. This is everything that would be public, under your GitHub name. Nothing is sent until you confirm on GitHub.</p>
    <div class="list">${rows.map(([k, v]) => `<div class="row"><span>${k}</span><span class="val">${esc(v)}</span></div>`).join('')}</div>
    <div class="actions"><a class="btn primary" href="${esc(url)}" target="_blank" rel="noopener">Continue on GitHub</a></div></details>`;
}

const SETUPS_URL = 'https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/setups.json';
const LEVELS = ['borked', 'bronze', 'silver', 'gold', 'platinum'];
const levelTag = t => LEVELS.includes(t) ? `<span class="tag ${t}">${t[0].toUpperCase() + t.slice(1)}</span>` : '';
const TOOL_SHORT = { native: 'tools work (native)', generic: 'tools work (generic)', works: 'tools work', broken: 'tools broken' };
const ENGINE_NAMES = { lmstudio: 'LM Studio', 'llama.cpp': 'llama.cpp' };

async function reports() {
  if (!S.reports) {
    try {
      const res = await fetch(SETUPS_URL);
      S.reports = res.ok ? await res.json() : {};
    } catch { return {}; }  // Offline: try again next time.
  }
  return S.reports;
}
async function sharedSetups() {
  const score = s => LEVELS.indexOf(s.tier) * 1e9 + (s.up - s.down) * 1e6 + Date.parse(s.created_at || s.date || 0) / 1e9;
  return [...((await reports()).setups || [])].sort((a, b) => score(b) - score(a));
}

const fileName = file => file.split('/').pop().replace(/(-\d{5}-of-\d{5})?\.gguf$/i, '');
const sameCard = (a, b) => String(a).trim().toLowerCase() === String(b).trim().toLowerCase();
const myCard = () => S.data?.hardware?.gpus?.[0]?.name || '';
const onMyCard = x => !!myCard() && x.gpus.some(g => sameCard(g, myCard()));
const likeMine = x => x.class === S.data?.hardware_class;
// The same model whoever converted it.
const modelKey = n => n.split('/').pop().toLowerCase().replace(/(-\d{5}-of-\d{5})?\.gguf$/, '').replace(/[-_.](i?q\d\w*|bf16|f16)$/, '')
  .replace(/[-_.]gguf$/, '').replace(/^(nvidia|google|meta|qwen|microsoft|mistralai)[-_](?=[a-z])/, '').replace(/[^a-z0-9]/g, '');

const measured = x => x.tps == null ? 'speed not measured'
  : x.speed_reports > 1 ? `${figure(x.tps_min)} to ${figure(x.tps_max)} tok/s measured (n=${x.speed_reports})` : `${figure(x.tps)} tok/s measured (n=1)`;

// One line per model and kind of computer, summed over its reports.
function summaryRow(x, action) {
  const facts = [measured(x), TOOL_SHORT[x.tools], `${ctxK(Number(x.context))} context`, ENGINE_NAMES[x.engine], x.class,
    `${Number(x.n)} report${x.n > 1 ? 's' : ''}, last ${x.latest}`].filter(Boolean).join(', ');
  return `<div class="row setup"><span class="grow"><span class="title">${esc(fileName(x.file))}${levelTag(x.tier)}</span>
      <span class="sub">${esc(facts)}</span>${trustLine(x.provenance)}</span><span class="pair">${action}</span></div>`;
}

// One person's report.
function setupRow(s, action, showCard) {
  const facts = [
    showCard && `${s.gpu}${s.uses_gpu ? '' : ' (processor only)'}`,
    !showCard && !s.uses_gpu && 'processor only',
    s.tps ? `${figure(Number(s.tps))} tok/s measured` : 'speed not measured',
    `${s.passed}/${s.total} tool checks`,
    `${ctxK(Number(s.settings.context))} context`,
    `${ENGINE_NAMES[s.engine]}${s.runtime ? ` (${s.runtime.split(' ').pop()})` : ''}`,
    s.date,
    s.maintainer ? 'by the maintainer' : `by ${s.author}`,
  ].filter(Boolean).join(', ');
  const votes = s.up || s.down ? ` 👍 ${Number(s.up)} 👎 ${Number(s.down)}` : '';
  const vote = s.issue ? ` <a class="link" href="${REPO_URL}/issues/${Number(s.issue)}" target="_blank" rel="noopener">Vote</a>` : '';
  return `<div class="row setup"><span class="grow"><span class="title">${esc(fileName(s.file))}${levelTag(s.tier)}</span>
      <span class="sub">${esc(facts)}${votes}${vote}</span>${trustLine(s.provenance)}</span>${action}</div>`;
}

const getFile = s => outside(`${HF}${hfPath(s.repo)}/resolve/main/${hfPath(s.file)}?download=true`, 'Download');
const reportActions = x => `<button class="btn mini" data-reports="${esc(x.repo)}">Details</button> ${getFile(x)}`;

async function renderRunSetups() {
  const all = await sharedSetups(), box = $('#runSetups');
  if (!S.local) return;
  const mine = all.filter(s => sameCard(s.gpu, S.local.gpu));
  S.runnable = mine;
  const action = (s, i) => {
    const model = S.local.models.find(m => m.repo === s.repo && m.file === s.file && m.engines.includes(s.engine));
    return model ? `<button class="btn mini" data-setup="${i}">Use these settings</button>` : getFile(s);
  };
  box.innerHTML = mine.length
    ? `<h2>Tested by others with your graphics card</h2><div class="list">${mine.map((s, i) => setupRow(s, action(s, i))).join('')}</div>`
    : '';
}

// The models this person uses are remembered in this browser only.
const stored = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const keep = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} };  // Private windows may refuse.
const followed = () => stored('wtl-follow', []);
const follows = repo => followed().some(f => modelKey(f) === modelKey(repo));
const followButton = repo => `<button class="btn" data-follow="${esc(repo)}" aria-pressed="${follows(repo)}">${follows(repo) ? 'Following' : 'Follow'}</button>`;

function toggleFollow(repo) {
  keep('wtl-follow', follows(repo) ? followed().filter(f => modelKey(f) !== modelKey(repo)) : [...followed(), repo]);
  $$('[data-follow]').forEach(b => {
    const on = follows(b.dataset.follow);
    b.textContent = on ? 'Following' : 'Follow';
    b.setAttribute('aria-pressed', on);
  });
  renderNews();
}

// What changed for this card since the last visit. Only what reports and the list show.
async function renderNews() {
  const data = await reports(), box = $('#news');
  if (!S.data) return;
  if (S.lastVisit === undefined) {
    S.lastVisit = stored('wtl-seen', null);
    if (O.models.length) keep('wtl-seen', { at: new Date().toLocaleDateString('sv'), models: O.models.map(m => m.id) });
  }
  const since = S.lastVisit?.at || '', mine = (data.summaries || []).filter(x => onMyCard(x) || likeMine(x));
  const byRank = (a, b) => LEVELS.indexOf(b.tier) - LEVELS.indexOf(a.tier) || (b.tps || 0) - (a.tps || 0);
  const say = x => `${fileName(x.file)} (${x.tier}${x.tps == null ? '' : `, ${figure(x.tps)} tok/s measured`}, n=${x.n})`;
  const used = mine.filter(x => follows(x.repo)), best = [...used].sort(byRank)[0];
  const items = [];
  for (const x of [...mine].sort(byRank)) {
    if (best && !follows(x.repo) && x.tier !== 'borked' && (LEVELS.indexOf(x.tier) > LEVELS.indexOf(best.tier)
        || (x.tier === best.tier && x.tps && best.tps && x.tps >= 1.2 * best.tps))) {
      items.push([x.repo, 'Does better than what you follow', `${say(x)}, against ${say(best)}.`]);
    } else if (since && x.latest > since) items.push([x.repo, 'New report for computers like yours', say(x)]);
  }
  for (const r of (data.regressions || []).filter(r => r.class === S.data.hardware_class)) {
    const change = r.what === 'tools' ? 'tool calling stopped working' : `${figure(r.after)} tok/s instead of ${figure(r.before)}`;
    items.push([r.repo, `Got worse with ${r.version}`, `${fileName(r.file)}: ${change} (n=${r.n_after} against ${r.n_before}).`]);
  }
  for (const x of used.filter(x => x.best_settings)) {
    const settings = Object.entries(x.best_settings).map(([k, v]) => `${k.replaceAll('_', ' ')} ${v}`).join(', ');
    items.push([x.repo, `Fastest reported settings for ${fileName(x.file)}`, `${settings} (${figure(x.tps_max)} tok/s).`]);
  }
  const known = new Set(S.lastVisit?.models || []);
  if (known.size) {
    for (const f of S.data.recommendations) {
      if (f.fit_tier !== 'too_large' && !known.has(f.model.id)) items.push([f.model.id, 'New in the list and fits your PC', f.model.name]);
    }
  }
  box.innerHTML = items.length
    ? `<h2>New for your card</h2><div class="list">${items.slice(0, 8).map(([repo, title, text]) => `<div class="row"><span class="grow">
        <span class="title">${esc(title)}</span><span class="sub">${esc(text)}</span></span>
        <span class="pair"><button class="btn mini" data-reports="${esc(repo)}">Details</button></span></div>`).join('')}</div>`
    : '';
}

// What was measured on this card, or on cards like it, first thing on the page.
async function renderWorksHere() {
  const all = (await reports()).summaries || [], box = $('#worksHere');
  const mine = all.filter(x => onMyCard(x) || likeMine(x)).slice(0, 4);
  box.innerHTML = mine.length
    ? `<h2>Measured on ${mine.some(onMyCard) ? 'your graphics card' : 'computers like yours'}</h2><div class="list">${mine.map(x => summaryRow(x, reportActions(x))).join('')}</div>`
    : '';
}

async function showMeasured(fit) {
  const all = (await reports()).summaries || [], line = $('#mMeasured');
  if (S.sel !== fit) return;
  const found = all.find(x => x.repo === fit.model.hf_gguf_repo && x.file.toUpperCase().includes(fit.quant.name.toUpperCase()) && (onMyCard(x) || likeMine(x)));
  line.textContent = found ? `Reported for ${onMyCard(found) ? 'your card' : found.class}: ${measured(found)}.` : '';
}

async function renderCommunitySetups() {
  const data = await reports(), which = $('#cNear').value();
  const all = (data.summaries || []).filter(x => which === 'card' ? onMyCard(x) : which === 'near' ? likeMine(x) : true);
  const rules = Object.entries(data.rules || {}).reverse()
    .map(([level, text]) => `<div class="row"><span>${levelTag(level)}</span><span class="val">${esc(text)}</span></div>`).join('');
  $('#cSetups').innerHTML = (all.length
    ? `<div class="list">${all.map(x => summaryRow(x, reportActions(x))).join('')}</div>`
    : `<p class="empty">Nothing reported ${which === 'all' ? 'yet' : 'for this yet'}. On your PC, run <b>wtl verify</b>, or check a model in the Chat tab of wtl web, then share.</p>`)
    + (rules ? `<details class="more"><summary class="btn">How levels are decided</summary><div class="list">${rules}</div></details>` : '');
}

// A model's page: how tool calling went per program, then each report.
async function renderModelReports(repo) {
  const data = await reports(), box = $('#modelSetups'), key = modelKey(repo);
  if (!box) return;
  const rows = (data.matrix || []).filter(r => r.model === key).map(r => {
    const facts = [r.min_context && `checks passed from ${ctxK(Number(r.min_context))} context`, r.min_quant && `down to ${r.min_quant}`,
      Object.keys(r.harnesses || {}).length && `tried with ${Object.keys(r.harnesses).join(', ')}`,
      `${Number(r.n)} report${r.n > 1 ? 's' : ''}, last ${r.latest}`].filter(Boolean).join(', ');
    return `<div class="row"><span class="grow"><span class="title">${esc(ENGINE_NAMES[r.engine])}: ${esc(TOOL_SHORT[r.verdict])}</span>
        <span class="sub">${esc(r.repo)}, ${esc(facts)}</span></span></div>`;
  });
  const list = (await sharedSetups()).filter(s => modelKey(s.repo) === key).slice(0, 10);
  box.innerHTML = (rows.length ? `<h2>With a coding agent</h2><div class="list">${rows.join('')}</div>` : '')
    + (list.length ? `<h2>Reports and their settings</h2><div class="list">${list.map(s => setupRow(s,
      `<span class="val"><span class="sub">${esc(Object.entries(s.settings).map(([k, v]) => `${k.replaceAll('_', ' ')} ${v}`).join(', '))}</span></span>`, true)).join('')}</div>` : '');
}

function runSetup(index) {
  const s = S.runnable[index];
  const model = s && S.local.models.find(m => m.repo === s.repo && m.file === s.file);
  if (!model) return;
  renderRun({ state: 'starting', name: model.name, message: 'Reading the model file' });
  refreshRun('/api/run', { key: model.key, engine: s.engine, settings: s.settings });
  scrollTo({ top: 0, behavior: reduced.matches ? 'auto' : 'smooth' });
}

let localSeq = 0;
async function loadRun() {
  const mine = ++localSeq, list = $('#localList');
  refreshRun();
  if (!S.local) list.innerHTML = '<p class="empty">Looking for models</p>';
  try {
    const d = await runApi('/api/run/models');
    if (mine !== localSeq) return;
    S.local = d;
    const picker = $('#engine');
    $('#engineBox').hidden = d.engines.length < 2;
    picker.innerHTML = d.engines.map(e => `<button role="tab" data-v="${esc(e.id)}">${esc(e.name)}</button>`).join('');
    picker.classList.remove('ready');
    S.engine = d.engines.some(e => e.id === S.engine) ? S.engine : d.engines[0]?.id;
    if (S.engine) picker.pick(S.engine);
    renderLocal();
    renderRunSetups();
  } catch (e) {
    list.innerHTML = note(e.message, 'bad');
  }
}

function renderLocal() {
  const { models, engines } = S.local;
  const name = id => engines.find(e => e.id === id)?.name || id;
  $('#localList').innerHTML = models.map(m => {
    const facts = [`${m.size_gib.toFixed(1)} GiB`, m.tools && 'can use tools', !m.engines.includes(S.engine) && `${name(m.engines[0])} only`].filter(Boolean);
    return `<div class="row"><span class="grow"><span class="title">${esc(m.name)}</span><span class="sub">${esc(facts.join(', '))}</span></span>
      <button class="btn mini" data-run="${esc(m.key)}">Chat</button></div>`;
  }).join('') || `<p class="empty">${engines.length
    ? 'No downloaded model found. Open a model page and download one, then come back.'
    : 'Neither LM Studio nor llama.cpp was found. Install one of them, then reload the page.'}</p>`;
}

function runModel(key) {
  const model = S.local.models.find(m => m.key === key);
  if (!model) return;
  renderRun({ state: 'starting', name: model.name, message: 'Reading the model file' });
  refreshRun('/api/run', { key, engine: model.engines.includes(S.engine) ? S.engine : 'auto' });
  scrollTo({ top: 0, behavior: reduced.matches ? 'auto' : 'smooth' });
}

/* ---- Model page: what a model is and where to get it ---- */
let modelSeq = 0;
function openModel(id) {
  S.modelId = id;
  if (S.tab === 'model') loadModelPage();
  go('model');
}

async function loadModelPage() {
  const out = $('#modelOut'), mine = ++modelSeq, id = S.modelId;
  out.innerHTML = '<p class="empty">Reading the model</p>';
  try {
    const d = await api('/api/model', params({ id }));
    if (mine !== modelSeq) return;
    renderModelPage(d);
  } catch (e) {
    if (mine !== modelSeq) return;
    if (!id.includes('/')) { out.innerHTML = note(e.message, 'bad'); return; }
    // Not in our list: what people reported about it is still worth showing.
    out.innerHTML = `<div class="center" style="margin-top:22px"><h1 class="name">${esc(id.split('/').pop())}</h1>
        <p class="meta">Not in our list. Here is what people reported.</p></div>
      <div class="actions">${outside(HF + hfPath(id), 'See it on Hugging Face', 'btn primary')}${followButton(id)}</div><div id="modelSetups"></div>`;
    renderModelReports(id);
  }
}

const HF = 'https://huggingface.co/';
const outside = (url, label, cls = 'btn mini') => `<a class="${cls}" href="${esc(url)}" target="_blank" rel="noopener">${esc(label)}</a>`;
const hfPath = text => text.split('/').map(encodeURIComponent).join('/');

function renderModelPage({ model: m, files, recommended }) {
  const repo = m.hf_gguf_repo;
  const facts = [
    ['Good for', m.use_cases.map(u => USES[u] || u).join(', ')],
    ['Released', m.release_date],
    ['Can use tools, as coding assistants need', m.supports_tools ? 'Yes' : 'No'],
    ['Understands images', m.mmproj_gib > 0 ? 'Yes' : 'No'],
    ['Can remember up to', `about ${manyWords(m.max_ctx)} words`],
    ['Size of the model', `${m.params_b.toFixed(1)} billion parameters`],
    ['Times downloaded', m.downloads ? m.downloads.toLocaleString('en') : null],
    ['Place in our list', m.score_source === 'estimated' ? 'Not ranked: placed by its size and popularity' : 'Chosen by hand, not by a benchmark'],
  ].filter(([, v]) => v);
  const published = new Map((m.files || []).map(f => [f.quant, f]));
  const sizeOf = f => published.get(f.quant.name)?.size_gib ?? f.memory.weights_gib;
  const getButton = (f, label, cls) => {
    const file = published.get(f.quant.name);
    if (!repo || !file) return '';
    const folder = file.file.includes('/') ? file.file.slice(0, file.file.lastIndexOf('/')) : '';
    return file.parts > 1
      ? outside(`${HF}${hfPath(repo)}/tree/main/${hfPath(folder)}`, `${file.parts} parts`, cls)
      : outside(`${HF}${hfPath(repo)}/resolve/main/${hfPath(file.file)}?download=true`, label, cls);
  };
  const fileRow = f => `<div class="row ${f.quant.name === recommended ? 'on' : ''}"><span class="grow">
      <span class="title">${esc(f.quant.name)}${f.quant.name === recommended ? '<span class="tag">Best for this PC</span>' : ''}</span>
      <span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${sizeOf(f).toFixed(1)} GiB${f.fit_tier === 'too_large' ? '' : ', ' + speedText(f.speed)}</span></span>
      ${getButton(f, 'Download', 'btn mini')}</div>`;
  const best = files.find(f => f.quant.name === recommended);
  const fitting = files.filter(f => f.fit_tier !== 'too_large');
  const large = files.filter(f => f.fit_tier === 'too_large');
  let html = `<button class="btn mini back" data-go="models">Back to models</button>
    <div class="center"><h1 class="name">${esc(m.name)}</h1>
      <p class="meta">${best ? `${dot(best.fit_tier)}${tierName(best.fit_tier)}, ${speedText(best.speed)}` : 'Too big for this PC'}${untested(m)}</p>
      <p class="small">${esc(trust(m.provenance))}</p>
      <div class="actions">${best ? getButton(best, `Download (${sizeOf(best).toFixed(1)} GiB)`, 'btn primary') : ''}
        ${repo ? outside(HF + repo, 'See on Hugging Face', 'btn') + followButton(repo) : ''}</div></div>`;
  if (repo && best) {
    html += `<h2>The easy way to get it</h2><div class="list">
      <div class="row"><span class="grow"><span class="title">In LM Studio, search for "${esc(m.lmstudio_search || repo)}" and download it</span>
        <span class="sub">${O.runToken ? 'It then appears in the Chat tab.' : 'Then chat with it in LM Studio.'}</span></span></div></div>`;
  }
  html += `<h2>About this model</h2><div class="list">${facts.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span class="val">${esc(v)}</span></div>`).join('')}</div>
    <p class="small">The license and the author's description are on Hugging Face.</p>`;
  html += `<details class="more"><summary class="btn">All versions</summary>
    <p class="small">The same model in different sizes. Bigger ones answer a little better but need more memory.</p>
    ${fitting.length ? `<div class="list">${fitting.map(fileRow).join('')}</div>` : '<p class="empty">No version fits in the memory of this PC.</p>'}
    ${large.length ? `<h2>Too big for this PC</h2><div class="list">${large.map(fileRow).join('')}</div>` : ''}</details>`;
  const quant = recommended || files[0]?.quant.name;
  if (repo && quant && !quant.includes('@')) {
    html += '<details class="more"><summary class="btn">Download from a terminal</summary>' +
      code('LM Studio', `lms get ${HF}${repo} --select`) +
      code('Ollama', `ollama run hf.co/${repo}:${quant}`) +
      code('llama.cpp', `llama-server -hf ${repo}:${quant}`) + '</details>';
  }
  $('#modelOut').innerHTML = html + '<div id="modelSetups"></div>';
  renderModelReports(repo);
}

/* ---- Models ---- */
let loadSeq = 0;
async function load() {
  const mine = ++loadSeq;
  // Another computer or other settings: what was worked out before no longer applies.
  ++readySeq;
  $('#readyOut').innerHTML = $('#adOut').innerHTML = '';
  $('#models').classList.add('loading');
  try {
    if (O.static) {
      await window.wtlBrowser.ready;
      if (document.documentElement.classList.contains('phone')) return;
    }
    const data = await api('/api/recommend', params());
    if (mine !== loadSeq) return;
    S.data = data;
    renderModels();
    renderNews();
    renderWorksHere();
    renderHfPicks();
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
      <span class="grow"><span class="title">${esc(f.model.name)}${untested(f.model)}</span>
        <span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}${f.fit_tier === 'too_large' ? '' : ', ' + speedText(f.speed)}</span>${trustLine(f.model.provenance)}</span>
      <span class="val">${shortWords(f.ctx_size)} words<span class="sub">remembered</span></span>
    </button>`).join('') || '<p class="empty">No model matches. Change the use, or show the models that don\'t fit.</p>';
  $('#untestedNote').hidden = !list.some(f => untested(f.model));
}

function show(fit) {
  S.sel = fit || null;
  $('#mBody').hidden = !fit;
  if (!fit) {
    $('#mTrust').textContent = '';
    $('#mMeasured').textContent = '';
    $('#mReadout').innerHTML = '';
    $('#mName').textContent = 'No model fits';
    $('#mMeta').textContent = 'Pick another use, or lower the conversation memory under My PC, Advanced settings.';
    return;
  }
  const same = p => p?.fit.model.id === fit.model.id && p.fit.quant.name === fit.quant.name && p.fit.ctx_size === fit.ctx_size;
  const current = $('#picks').value();
  $('#picks').pick(same(S.data.proposals[current]) ? current : String(S.data.proposals.findIndex(same)));
  const picked = S.data.proposals[$('#picks').value()]?.label;
  // An app that cannot keep part of a mixture-of-experts model in RAM is much slower at it.
  $('#pickWhy').textContent = (PICK_WHY[picked] || '') + (picked === 'Higher Quality' && fit.n_cpu_moe ? ' This speed needs llama.cpp.' : '');
  readout($('#mReadout'), speedItems(fit));
  $('#mName').textContent = fit.model.name;
  $('#mMeta').innerHTML = `${dot(fit.fit_tier)}${tierName(fit.fit_tier)}, ${tokRange(fit.speed)} estimated${untested(fit.model)}`;
  $('#mTrust').textContent = trust(fit.model.provenance);
  showMeasured(fit);

  const m = fit.memory, gpu = fit.n_gpu_layers > 0;
  // What the screen and other programs hold, and what you set aside, is memory the model cannot have.
  const taken = gpu ? Math.max(0, fit.card_vram_gib - fit.vram_budget_gib) : 0;
  const parts = [
    ['Weights', (gpu ? m.gpu_weights_gib + (m.mmproj_gib || 0) : m.weights_gib), 'var(--meter-1)'],
    [`KV cache, ${fit.n_parallel} slot${fit.n_parallel > 1 ? 's' : ''}`, gpu ? m.gpu_kv_gib : m.kv_cache_gib, 'var(--meter-2)'],
    ['Compute buffers', m.compute_buffer_gib, 'var(--meter-4)'],
    ['Overhead: runtime', m.runtime_overhead_gib, 'var(--meter-5)'],
    ['Overhead: system, screen, set aside', taken, 'var(--meter-3)'],
  ].filter(([, v]) => v > 0);
  const used = parts.reduce((sum, p) => sum + p[1], 0);
  const budget = Math.max(gpu ? fit.card_vram_gib : fit.ram_budget_gib, used, 0.1);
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
  const free = Math.max(0, budget - used);
  $('#mMeterText').textContent = `${used.toFixed(1)} of ${budget.toFixed(1)} GiB of ${gpu ? 'graphics memory' : 'RAM'}, ${free.toFixed(1)} GiB of headroom. ` +
    (free < 0.5 ? 'That is little: we advise 0.5 GiB or more. ' : '') + (O.static && gpu ? 'A web page cannot see what your screen already uses. ' : '') + 'Estimates, not measurements.';
  $('#mLegend').innerHTML = parts.map(([k, v, c]) => `<span><i style="background:${c}"></i>${k} ${v.toFixed(2)} GiB</span>`).join('');

  const s = fit.speed, sm = fit.sampling || {};
  const rows = [
    ['Version of the file', fit.quant.name],
    ['Layers on the GPU', `${fit.n_gpu_layers} of ${fit.total_layers}`],
    ['Speed, estimated', tokRange(s)],
    ['Prompt reading, very rough estimate', `about ${s.prefill_tps.toFixed(0)} tok/s, can be half that`],
    ['Limited by', s.bottleneck.replaceAll('_', ' ').replace('gpu', 'GPU').replace('ram', 'RAM').replace('cpu', 'CPU')],
    ['KV cache type', fit.kv_cache_type],
    ['Longest context on the GPU', fit.max_gpu_ctx ? ctxK(fit.max_gpu_ctx) : 'None'],
    ['RAM used', `${m.ram_total_gib.toFixed(1)} of ${fit.ram_budget_gib.toFixed(1)} GiB`],
    ['Temperature', sm.temperature != null ? `${sm.temperature}, ${BASIS[sm.basis]}` : null],
    ['Top-p, top-k', sm.top_p != null ? `${sm.top_p}, ${sm.top_k}` : null],
    ['Fit score, our own formula', `${fit.score.toFixed(0)} of 100`],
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
        return `<td><button data-cell="${n}" title="${tierName(c.fit_tier)}, ${c.memory.total_gib.toFixed(1)} GiB">${dot(c.fit_tier)}${c.fit_tier === 'too_large' ? 'no' : figure(c.speed.decode_tps_low) + '–' + figure(c.speed.decode_tps_high)}</button></td>`;
      }).join('') + '</tr>').join('') + '</tbody></table>';
  } catch (e) {
    if (mine === heatSeq) $('#mHeat').innerHTML = note(e.message, 'bad');
  }
}

async function loadMedia() {
  $('#untestedNote').hidden = true;
  try {
    const d = await api('/api/media', params());
    if ($('#kind').value() !== 'media') return;
    $('#modelList').innerHTML = '<p class="small" style="padding:12px 18px 0">Rough figures, not measured on your PC. Memory and time change with the workflow.</p>' + d.media.map(r => `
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

// The handful of values to type into any app, and where they come from.
function settingsToUse(t) {
  const s = t.sampling, f = t.fit;
  const rows = [
    ['Temperature', s.temperature],
    ['Top-p', s.top_p],
    ['Top-k', s.top_k || 'off'],
    ['Min-p', s.min_p],
    ['Repeat penalty', s.repeat_penalty],
    s.presence_penalty > 0 ? ['Presence penalty', s.presence_penalty] : null,
    ['Context', `${ctxK(f.ctx_size)} tokens, about ${manyWords(f.ctx_size)} words`],
    t.thinking === null ? null : ['Think before answering', t.thinking ? 'On' : 'Off'],
  ].filter(Boolean);
  const source = s.source ? ' ' + outside(s.source, 'Check the source', 'link') : '';
  return `<h2>Settings for ${esc(USES[t.task] || t.task)}</h2>
    <div class="list">${rows.map(([k, v]) => `<div class="row"><span class="grow">${k}</span><span class="val">${esc(v)}</span></div>`).join('')}</div>
    <p class="note${s.basis === 'usual' ? ' warn' : ''}">${esc(s.note)}${source}</p>`;
}

let tuneSeq = 0;
async function tune() {
  const model = $('#tModel').value.trim(), out = $('#tuneOut'), mine = ++tuneSeq;
  if (!model) { out.innerHTML = note('Type a model name or a Hugging Face repository first.', 'warn'); $('#tModel').focus(); return; }
  out.innerHTML = '<p class="empty">Working out the settings</p>';
  const p = params({ model, use_case: $('#tUse').value, app: $('#tApp').value, harness: $('#tHarness').value, thinking: $('#tThink').value() });
  [['ctx', '#tCtx'], ['kv', '#tKv']].forEach(([key, id]) => { p.delete(key); if ($(id).value) p.set(key, $(id).value); });
  try {
    const t = await api('/api/tune', p);
    if (mine !== tuneSeq) return;
    const f = t.fit;
    const groups = GROUPS.map(g => [g, t.settings.filter(s => s.group === g)]).filter(([, l]) => l.length);
    const appFiles = ['Modelfile', 'start-llama-server.ps1', 'start-llama-server.sh'];
    let html = `<div class="center"><div class="readout" id="tReadout"></div>
      <h1 class="name">${esc(t.model_name)}</h1>
      <p class="meta">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${tokRange(f.speed)} estimated, in ${esc(t.app_name)}</p>
      <p class="small">${esc(trust(f.model.provenance))}</p></div>`;
    html += t.warnings.map(w => note(w, 'warn')).join('');
    html += settingsToUse(t);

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
    html += '<details class="more"><summary class="btn">Every setting, and why</summary>' +
      groups.map(([g, list]) => `<h2>${GROUP_NAMES[g] || g}</h2>` + settingRows(list)).join('') + '</details>';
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

/* ---- Community: models shared as GitHub issues, listed by a scheduled job ---- */
const TOOL_WORDS = { native: "Native to this model", generic: "Generic, the program improvises it", broken: 'Broken', works: 'Works' };
const REPO_URL = 'https://github.com/tonydetonyprime/What-The-LLM';
const COMMUNITY_URL = 'https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/community.json';

async function loadCommunity() {
  renderCommunitySetups();
  if (S.community) return renderCommunity();
  $('#cOut').innerHTML = '<p class="empty">Reading the community list</p>';
  try {
    const res = await fetch(COMMUNITY_URL);
    if (!res.ok && res.status !== 404) throw new Error(res.status);
    S.community = res.status === 404 ? [] : (await res.json()).models || [];
  } catch {
    $('#cOut').innerHTML = note('The community list could not be loaded. Check your connection, then reload the page.', 'bad');
    return;
  }
  renderCommunity();
}

const SECTIONS = {
  text: { choice: 'Chat' }, vision: { choice: 'Image to text' }, image: { choice: 'Image generation' },
  video: { choice: 'Video' }, audio: { choice: 'Speech and sound' }, search: { choice: 'Search and memory' },
};

function renderCommunity() {
  if (!S.community) return;
  const score = m => m.up - m.down, newest = (a, b) => String(b.created_at).localeCompare(String(a.created_at));
  const byVotes = (a, b) => score(b) - score(a) || b.up - a.up || newest(a, b);
  const kind = $('#cKind').value(), section = SECTIONS[kind];
  $('#cShare').href = `${REPO_URL}/issues/new?template=share-model.yml` + (section ? `&good-at=${encodeURIComponent(section.choice)}` : '');
  $('#cSetupsBox').hidden = !['all', 'text'].includes(kind);
  const list = S.community.filter(m => kind === 'all' || (m.kind || 'text') === kind)
    .sort($('#cSort').value() === 'new' ? newest : byVotes);
  const card = (m, i) => {
    const language = ['text', 'vision'].includes(m.kind || 'text');
    const facts = [m.good_at, language && `${Number(m.params_b).toFixed(1)} billion parameters`,
      m.size === 'largest' ? `largest file ${Number(m.min_gib).toFixed(1)} GiB` : `files from ${Number(m.min_gib).toFixed(1)} GiB`,
      ].filter(Boolean);
    const measured = m.speed ? ` They report ${m.speed}${m.hardware ? ' on ' + m.hardware : ''}.` : '';
    return `<article class="entry"><span class="rank">${i + 1}</span>
      <div class="grow"><p class="title">${esc(m.name)}</p><p class="small">${esc(facts.join(', '))}</p><p class="small">${esc(trust(m.provenance))}</p>
        <p class="why">${esc(m.why)}</p><p class="small">${esc(`Shared by ${m.author}, in their own words: nothing here is checked.${measured}`)}</p>
        <div class="actions">${language ? `<button class="btn mini" data-try="${esc(m.repo)}">Check on my PC</button>` : outside(HF + hfPath(m.repo), 'Get it on Hugging Face', 'btn mini')}
          <a class="btn mini" href="${REPO_URL}/issues/${Number(m.issue)}" target="_blank" rel="noopener">Vote on GitHub</a></div></div>
      <span class="votes">👍 ${Number(m.up)} 👎 ${Number(m.down)}</span></article>`;
  };
  $('#cOut').innerHTML = list.length
    ? '<div class="list" style="margin-top:18px">' + list.map(card).join('') + '</div>'
    : `<p class="empty">Nothing shared ${section ? 'in this section' : 'yet'}. Be the first to share a model.</p>`;
}

/* ---- Search ---- */
let searchSeq = 0;
async function search(query) {
  const out = $('#searchOut'), mine = ++searchSeq;
  $('#explore').hidden = true;
  out.innerHTML = '<p class="empty">Searching Hugging Face</p>';
  try {
    if (!query.includes('/')) {
      const d = await api('/api/research', params({ q: query }));
      if (mine !== searchSeq) return;
      if (d.verdicts.length) {
        out.innerHTML = '<h2>Matching models</h2><div class="list">' + d.verdicts.map(v => {
          const f = v.fit, repo = f.model.hf_gguf_repo;
          return `<button class="row" ${repo ? `data-repo="${esc(repo)}"` : `data-tune="${esc(f.model.id)}"`}>
            <span class="grow"><span class="title">${esc(f.model.name)}${untested(f.model)}</span><span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${esc(f.quant.name)}</span>${trustLine(f.model.provenance)}</span>
            <span class="val">${f.fit_tier === 'too_large' ? '' : speedText(f.speed)}</span><span class="chev"></span></button>`;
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
  $('#explore').hidden = true;
  scrollTo({ top: 0 });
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
        <p class="meta">${m.params_b.toFixed(1)}B parameters, up to ${ctxK(m.max_ctx)} context${traits.length ? ', ' + traits.join(', ') : ''}${untested(m)}</p>
        <p class="small">${esc(trust(m.provenance))}</p>
        ${repo ? `<div class="actions">${outside(HF + repo, 'Download on Hugging Face')}</div>` : ''}</div>
      <h2>Versions to choose from</h2>`;
    const row = f => {
      const target = repo && !f.quant.name.includes('@') ? `${repo}:${f.quant.name}` : ref;
      const best = f.quant.name === d.recommended;
      return `<button class="row ${best ? 'on' : ''}" data-tune="${esc(target)}">
        <span class="grow"><span class="title">${esc(f.quant.name)}${best ? '<span class="tag">Best for this PC</span>' : ''}</span>
          <span class="sub">${dot(f.fit_tier)}${tierName(f.fit_tier)}, ${f.memory.weights_gib.toFixed(1)} GiB, ${(f.quant.quality_score * 100).toFixed(0)}% of full quality</span></span>
        <span class="val">${f.fit_tier === 'too_large' ? '' : speedText(f.speed)}</span><span class="chev"></span></button>`;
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

/* ---- Browse Hugging Face ---- */
let exploreSeq = 0;
const many = n => n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1000 ? Math.round(n / 1000) + 'k' : String(n);

// What a list holds when Hugging Face has no category of its own for it.
const KIND_NOTE = { code: 'Models with "coder" in their name.', reasoning: 'Models their publisher marks for reasoning.', documents: 'Models with "ocr" in their name.' };
// Hugging Face orders its whole list; by size, only what it listed can be ordered: the files tell.
const LISTS = { trending: 'trending', new: 'newest', likes: 'most liked', downloads: 'most downloaded' };
const fitRank = file => ['ok', 'cool', 'pink', 'bad'].indexOf(fitOfFile(file.gib)[0]);
const BY_SIZE = {
  // On the graphics card the largest answers best; past it, the smallest is the least slow.
  fit: ['those that suit this PC best first and modified copies last', (a, b) => fitRank(a) - fitRank(b) || (fitRank(a) ? a.gib - b.gib : b.gib - a.gib)],
  light: ['lightest first', (a, b) => a.gib - b.gib],
  heavy: ['heaviest first', (a, b) => b.gib - a.gib],
};

async function loadExplore() {
  const out = $('#xOut'), mine = ++exploreSeq, kind = $('#xKind').value(), gguf = !!$('#xKind [data-v="' + kind + '"][data-gguf]');
  let choice = $('#xSort').value();
  if (!kind || !choice) return;
  S.explored = true;
  // Only where models come as GGUF files does their size say what a PC can run.
  $$('#xSort [data-size]').forEach(button => button.hidden = !gguf);
  if (!gguf && BY_SIZE[choice]) $('#xSort').pick(choice = S.xList || 'trending');
  $('#xSort').place();
  const size = BY_SIZE[choice], sort = size ? S.xList || 'trending' : choice;
  if (!size) S.xList = choice;
  $('#xNote').textContent = [KIND_NOTE[kind], size ? `The ${LISTS[sort]} models of Hugging Face, ${size[0]}, by the size of their usual file. We have not checked them.`
    : "Hugging Face's own list, in its order. We have not checked these models."].filter(Boolean).join(' ');
  out.innerHTML = '<p class="empty">Reading Hugging Face</p>';
  try {
    if (O.static) await window.wtlBrowser.ready;
    const d = await api('/api/explore', new URLSearchParams({ kind, sort, limit: size ? 48 : 24 }));
    if (mine !== exploreSeq) return;
    const draw = rows => rows.length
      ? `<div class="list">${rows.map(([m, file]) => hfRow(m, file)).join('')}</div>` : '<p class="empty">Nothing found.</p>';
    const plain = d.models.map(m => [m]);
    if (!size) out.innerHTML = draw(plain);
    else out.innerHTML = '<p class="empty">Reading the size of each file</p>';
    if (!S.data || !gguf || !d.models.length) { if (size) out.innerHTML = draw(plain); return; }
    const files = await Promise.all(d.models.map(m => mainFile(m.repo)));
    if (mine !== exploreSeq) return;
    let rows = d.models.map((m, i) => [m, files[i]]);
    // A file that could not be sized goes last.
    if (size) rows = [...rows.filter(r => r[1]).sort((a, b) => size[1](a[1], b[1])), ...rows.filter(r => !r[1])];
    if (choice === 'fit') rows.sort((a, b) => MODIFIED.test(a[0].repo) - MODIFIED.test(b[0].repo));  // Stable.
    out.innerHTML = draw(rows);
  } catch (e) {
    if (mine === exploreSeq) out.innerHTML = note(e.message, 'bad');
  }
}

/* ---- Hugging Face models that fit: judged by the size of their published files ---- */
// Modified copies, add-ons and speed-up helpers are not models to chat with.
const MODIFIED = /abliterat|heretic|uncensored|obliterat|chips-|unbound|gsq-rco|nsfw/i;
const ADD_ON = /lora|adapter|projector|mmproj|draft|dflash|dspark|eagle\d?[-_.]|(^|[\/_-])mtp[-_.]|imatrix\.gguf$/i;
// A 4 to 8 bit file far smaller than the name's parameter count is a helper, whatever it is called.
const tooSmall = (repo, file) => {
  const billions = Number(repo.match(/(\d+(?:\.\d+)?)B(?![a-z])/i)?.[1] || 0);
  return /q[45678]|f16/i.test(file.label) && file.gib < 0.3 * billions;
};
const mainFiles = new Map();  // repository -> promise of the file to judge it by
let hfSeq = 0;

function mainFile(repo) {
  if (!mainFiles.has(repo)) mainFiles.set(repo, (async () => {
    const res = await fetch(`${HF}api/models/${hfPath(repo)}/tree/main?recursive=true`);
    if (!res.ok) return null;
    const sizes = {};  // A model split into parts counts whole.
    const parts = /-\d{5}-of-\d{5}(?=\.gguf$)/i;
    for (const f of await res.json()) {
      if (f.type !== 'file' || !/\.gguf$/i.test(f.path) || ADD_ON.test(f.path)) continue;
      // Some repositories publish a file whole and in parts: two copies, not twice the model.
      const name = f.path.replace(parts, '') + (parts.test(f.path) ? '#' : '');
      sizes[name] = (sizes[name] || 0) + f.size;
    }
    const all = Object.entries(sizes).sort((a, b) => a[1] - b[1]);
    const pick = all.find(([n]) => /q4_k_m/i.test(n)) || all.find(([n]) => /q[45]/i.test(n)) || all[0];
    if (!pick) return null;
    const file = pick[0].replace(/#$/, '');
    const label = file.match(/((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16))\.gguf$/i)?.[1] || file.split('/').pop();
    return { label, gib: pick[1] / 2 ** 30 };
  })().catch(() => { mainFiles.delete(repo); return null; }));  // Offline or refused: ask again later.
  return mainFiles.get(repo);
}

// The file plus about 1 GiB for the program and the text it keeps in mind: [colour, words, fits well enough to propose].
function fitOfFile(gib) {
  const hw = S.data.hardware, card = (hw.gpus || []).reduce((sum, g) => sum + g.vram_total_gib, 0), need = gib + 1;
  const room = card + hw.ram.total_gib - 4;  // Leaving the system some memory.
  if (need <= card) return ['ok', 'Fits your graphics card', true];
  if (card && need <= Math.min(2 * card, room)) return ['cool', 'Runs, partly on the processor', true];
  if (need <= room) return ['pink', card ? 'Slow, mostly on the processor' : 'Runs on the processor', !card];
  return ['bad', 'Too big for this PC', false];
}
const fileLine = file => {
  const [colour, words] = fitOfFile(file.gib);
  return `<i class="dot ${colour}"></i>${words}, ${esc(file.label)} file of ${file.gib.toFixed(1)} GiB`;
};

function hfRow(m, file) {
  return `<div class="row setup"><span class="grow"><span class="title">${esc(m.repo)}</span>
      <span class="sub">${file ? fileLine(file) + ', ' : ''}${many(Number(m.likes))} likes, ${many(Number(m.downloads))} downloads, created ${esc(m.created)}</span>${trustLine(m.provenance)}</span>
    <span class="pair">${m.gguf ? `<button class="btn mini" data-try="${esc(m.repo)}">Check on my PC</button>` : ''}${outside(HF + hfPath(m.repo), 'Open')}</span></div>`;
}

// Under our own short list: what is trending on Hugging Face and would fit this PC.
async function renderHfPicks() {
  const box = $('#hfPicks'), mine = ++hfSeq;
  box.hidden = $('#kind').value() === 'media';
  // With automatic updates off, nothing is asked of Hugging Face on its own.
  if (!S.data || S.data.config?.auto_sync_hf === false) { box.innerHTML = ''; return; }
  try {
    if (!S.hfTrending) {  // What is rising, then what is used most.
      S.hfTrending = Promise.all(['trending', 'downloads'].map(sort => api('/api/explore', new URLSearchParams({ kind: 'text', sort, limit: 100 }))))
        .then(([rising, used]) => ({ models: [...rising.models, ...used.models] }));
    }
    const d = await S.hfTrending, seen = new Set(S.data.recommendations.map(f => modelKey(f.model.hf_gguf_repo || f.model.id)));
    const lastYear = new Date(Date.now() - 365 * 864e5).toISOString().slice(0, 10);
    const candidates = d.models.filter(m => {
      const key = modelKey(m.repo);
      // Only publishers we know: a trending name alone says nothing about what is inside.
      if (m.provenance.publisher === 'unknown' || MODIFIED.test(m.repo) || ADD_ON.test(m.repo) || seen.has(key)) return false;
      if (m.created < lastYear) return false;  // This part is about what is new.
      seen.add(key);  // One conversion of each model is enough.
      return true;
    }).slice(0, 24);
    const files = await Promise.all(candidates.map(m => mainFile(m.repo)));
    if (mine !== hfSeq) return;
    const fit = candidates.map((m, i) => [m, files[i]]).filter(([m, file]) => file && !tooSmall(m.repo, file) && fitOfFile(file.gib)[2]).slice(0, 8);
    box.innerHTML = fit.length ? `<h2>More from Hugging Face that fits your PC</h2>
      <p class="small">Trending or much downloaded this year, from model makers and well-known converters. Not chosen or tested by us; judged by the size of their files.</p>
      <div class="list">${fit.map(([m, file]) => hfRow(m, file)).join('')}</div>
      <div class="actions"><button class="btn" data-go="search">Browse all of Hugging Face</button></div>` : '';
  } catch {
    S.hfTrending = null;
    box.innerHTML = '';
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
      ['Version of the file', f => f.quant.name],
      ['Words a second, estimated', f => `${figure(f.speed.decode_tps_low * 0.75)} to ${figure(f.speed.decode_tps_high * 0.75)}`, f => f.speed.decode_tps],
      ['Publisher and licence', f => trust(f.model.provenance)],
      ['Graphics memory', f => f.memory.gpu_total_gib.toFixed(1) + ' GiB'],
      ['Words it can remember', f => f.max_gpu_ctx ? manyWords(f.max_gpu_ctx) : 'Not on the graphics card', f => f.max_gpu_ctx || 0],
      ['Fit score', f => f.score.toFixed(0), f => f.score],
    ];
    out.innerHTML = '<div class="list versus" style="margin-top:24px">' +
      `<div>${esc(x.model.name)}${untested(x.model)}</div><div></div><div>${esc(y.model.name)}${untested(y.model)}</div>` +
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
  const found = [...new Set(Object.entries(hw.runtimes || {}).filter(([, v]) => v).map(([k]) => APP_NAMES[k] || k.replace('_path', '')))];
  const gpuSub = gpu ? [`${gpu.bandwidth_gbps.toFixed(0)} GB/s`, gpu.temp_c != null && `${gpu.temp_c} °C`, gpu.utilization_pct != null && `${gpu.utilization_pct}% busy`].filter(Boolean).join(', ') : 'Models run on the processor';
  const rows = [
    [gpu ? gpu.name : 'No graphics card', gpuSub, gpu ? `${gpu.vram_total_gib.toFixed(1)} GiB` : '', gpu ? `${gpu.vram_free_gib.toFixed(1)} free` : ''],
    ['Memory', [ram.ddr_generation, ram.speed_mt_s && `${ram.speed_mt_s} MT/s`, `${ram.bandwidth_gbps.toFixed(0)} GB/s`].filter(Boolean).join(', '), `${ram.total_gib.toFixed(1)} GiB`, `${ram.available_gib.toFixed(1)} free`],
    [hw.cpu.name, `${hw.cpu.physical_cores} cores, ${hw.cpu.logical_cores} threads`, '', ''],
    ['Disk', hw.disk.path, `${hw.disk.free_gib.toFixed(0)} GiB`, 'free'],
    ['AI apps on this PC', found.join(', ') || 'None found', '', ''],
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
    ? 'Speeds are estimates. To detect your hardware exactly and measure them, <a class="link" href="https://github.com/tonydetonyprime/What-The-LLM">run wtl on your PC</a>.'
    : `Speeds are estimates. To measure yours, run: wtl bench --calibrate (current correction ×${esc((cfg?.calibration_factor ?? 1).toFixed(2))}).`;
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

/* ---- Public website on a phone ---- */
const PHONE_APPS = {
  Android: [['PocketPal AI', 'Free, works offline, downloads GGUF files from Hugging Face', 'https://play.google.com/store/apps/details?id=com.pocketpalai'],
    ['Google AI Edge Gallery', "Google's own app, with its own versions of Gemma", 'https://play.google.com/store/apps/details?id=com.google.ai.edge.gallery']],
  iOS: [['PocketPal AI', 'Free, works offline, downloads GGUF files from Hugging Face', 'https://apps.apple.com/us/app/pocketpal-ai/id6502579498'],
    ['Google AI Edge Gallery', "Google's own app, with its own versions of Gemma", 'https://apps.apple.com/us/app/google-ai-edge-gallery/id6749645337']],
};

function startOnPhone(web) {
  const profile = web.profile(), sizes = [4, 6, 8, 12, 16];
  // The browser's figure is rounded and capped, so the nearest offered size is only a starting point.
  const nearest = sizes.reduce((a, b) => Math.abs(b - profile.ram) < Math.abs(a - profile.ram) ? b : a);
  const saved = web.saved();
  document.documentElement.classList.add('phone');
  $('#phone').hidden = false;
  go(S.tab);
  const draw = async ram => {
    try {
      const data = await web.api('/api/phone', 'ram=' + ram);
      $('#phoneOut').innerHTML = `
        <h2>1. Install an app</h2>
        <div class="list">${PHONE_APPS[profile.os].map(([name, sub, url]) => `
          <a class="row" href="${url}" target="_blank" rel="noopener"><span class="grow"><span class="title">${name}</span><span class="sub">${sub}</span></span><span class="chev"></span></a>`).join('')}</div>
        <h2>2. In PocketPal, search for one of these and download its ${esc(data.models[0]?.quant || 'Q4_K_M')} file</h2>
        <div class="list">${data.models.map(m => `
          <div class="row"><span class="grow"><span class="title">${esc(m.name)}</span><span class="sub">${esc(m.repo)}</span>
            <span class="sub">${m.file_gib.toFixed(1)} GiB to download, about ${m.memory_gib.toFixed(1)} GiB of memory to run</span>${trustLine(m.provenance)}</span>
            <button class="btn mini" data-copy="${esc(m.repo)}">Copy</button></div>`).join('') || '<p class="empty">No model whose file we could check is small enough for this much memory.</p>'}</div>
        <p class="note">These fit in ${data.budget_gib.toFixed(0)} GiB, half of your memory: your phone needs the rest. That share is our own cautious choice. No speed is shown: it depends on your phone's chip and we have not measured it. A bigger model answers more slowly, so start with a small one.</p>`;
    } catch (e) {
      $('#phoneOut').innerHTML = `<p class="empty">${esc(e.message)}</p>`;
    }
  };
  if (!$('#phoneRam').pick) segmented($('#phoneRam'), v => { web.use({ kind: 'phone', ram: Number(v) }).then(() => draw(v)); });
  $('#phoneRam').pick(String(nearest));
  $('#phoneNote').textContent = saved?.ram ? '' : profile.notes.join(' ');
  draw(nearest);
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
    if (web.profile().kind === 'phone') startOnPhone(web);
  }, () => {});  // load() shows the reason.
  $('#phoneOff').addEventListener('click', () => web.use({ kind: 'computer', gpu: '', vram: 0, ram: 16, cores: 8 }).then(() => {
    document.documentElement.classList.remove('phone');
    $('#phone').hidden = true;
    refresh();
    go('pc');
  }));

  const apply = () => web.use({
    kind: 'computer', gpu: $('#myGpu').value.trim(), vram: Number($('#myVram').value) || 0,
    ram: Number($('#myRam').value) || 16, cores: Number($('#myCores').value) || 8,
  }).then(refresh);
  $('#myGpu').addEventListener('change', e => {
    const known = (O.gpus || []).find(g => g.name.toLowerCase() === e.target.value.trim().toLowerCase());
    if (known) $('#myVram').value = known.vram;
    apply();
  });
  ['#myVram', '#myRam', '#myCores'].forEach(id => $(id).addEventListener('change', apply));
  $('#myReset').addEventListener('click', () => web.use(null).then(() => web.profile().kind === 'phone' ? startOnPhone(web) : refresh()));
}

/* ---- Suggestions under a field: everything on click, then what matches the typing ---- */
const menu = { field: null, items: [], active: -1, timer: 0, seq: 0 };

function suggest(input) {
  // The browser's own list only offers what matches the text already in the field.
  input.source = $('#' + input.getAttribute('list'));
  input.removeAttribute('list');
  Object.entries({ role: 'combobox', 'aria-autocomplete': 'list', 'aria-expanded': 'false', 'aria-controls': 'options' })
    .forEach(([name, value]) => input.setAttribute(name, value));
  let entering = false;
  input.addEventListener('pointerdown', () => { entering = document.activeElement !== input; });
  input.addEventListener('focus', () => showOptions(input, ''));
  input.addEventListener('click', () => {
    if (entering) input.select();  // Typing then replaces the old name.
    if (menu.field !== input) showOptions(input, '');
    entering = false;
  });
  input.addEventListener('input', () => typing(input));
  input.addEventListener('blur', closeOptions);
  input.addEventListener('keydown', e => {
    const open = menu.field === input;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) showOptions(input, '');
      else highlight(menu.active + (e.key === 'ArrowDown' ? 1 : -1));
    } else if (e.key === 'Enter' && open && menu.active >= 0) {
      e.preventDefault();
      pickOption(menu.active);
    } else if (e.key === 'Enter') {
      closeOptions();
    } else if (e.key === 'Escape' && open) {
      e.preventDefault();
      closeOptions();
    }
  });
}

function showOptions(input, typed, online = []) {
  const text = typed.trim(), words = text.toLowerCase().split(/\s+/).filter(Boolean);
  // Models that run on this PC come first, best first.
  const fits = new Map(input.source.id !== 'catalog' ? [] : (S.data?.recommendations || [])
    .filter(f => f.fit_tier !== 'too_large').map((f, rank) => [f.model.id, { f, rank }]));
  const all = [...input.source.options].map(o => {
    const { f, rank = 1e9 } = fits.get(o.value) || {};
    return { value: o.value, title: o.textContent || o.value, rank,
      sub: f ? `${tierName(f.fit_tier)}, ${speedText(f.speed)}` : o.textContent ? o.value : '' };
  }).sort((a, b) => a.rank - b.rank);
  // "4b" must not find "14b".
  const has = (in_, w) => new RegExp((/^\d/.test(w) ? '(?<!\\d)' : '') + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).test(in_);
  const items = all.filter(i => words.every(w => has(`${i.title} ${i.value}`.toLowerCase(), w)));
  online.forEach(repo => items.push({ value: repo, title: repo, sub: 'Found on Hugging Face' }));
  if (text && !all.some(i => i.value.toLowerCase() === text.toLowerCase())) {
    items.push({ value: text, title: `Use “${text}”`, sub: 'Exactly what you typed' });
  }
  Object.assign(menu, { field: input, items, active: -1 });
  const box = $('#options'), at = input.getBoundingClientRect();
  box.innerHTML = items.map((i, n) => `<button type="button" role="option" tabindex="-1" id="option${n}" data-n="${n}" aria-selected="false">${esc(i.title)}${i.sub ? `<small>${esc(i.sub)}</small>` : ''}</button>`).join('')
    || '<p>Start typing a name.</p>';
  Object.assign(box.style, { left: `${at.left + scrollX}px`, top: `${at.bottom + scrollY + 6}px`, width: `${at.width}px` });
  box.hidden = false;
  box.scrollTop = 0;
  input.setAttribute('aria-expanded', 'true');
  input.removeAttribute('aria-activedescendant');
}

// Model fields also look on Hugging Face, once the typing pauses.
function typing(input) {
  showOptions(input, input.value);
  clearTimeout(menu.timer);
  const text = input.value.trim(), mine = ++menu.seq;
  if (input.source.id !== 'catalog' || text.length < 3 || text.includes('/')) return;
  menu.timer = setTimeout(async () => {
    try {
      const found = (await api('/api/hf', params({ repo: text }))).repositories || [];
      if (mine === menu.seq && menu.field === input && found.length) showOptions(input, input.value, found);
    } catch {}  // The known models are still listed.
  }, 400);
}

function highlight(n) {
  const rows = $$('#options [data-n]');
  if (!rows.length) return;
  menu.active = (n + rows.length) % rows.length;
  rows.forEach((row, i) => row.setAttribute('aria-selected', String(i === menu.active)));
  rows[menu.active].scrollIntoView({ block: 'nearest' });
  menu.field.setAttribute('aria-activedescendant', rows[menu.active].id);
}

function pickOption(n) {
  const input = menu.field, item = menu.items[n];
  if (!input || !item) return;
  input.value = item.value;
  closeOptions();
  input.dispatchEvent(new Event('change', { bubbles: true }));
}

function closeOptions() {
  clearTimeout(menu.timer);
  menu.seq++;
  $('#options').hidden = true;
  menu.field?.setAttribute('aria-expanded', 'false');
  menu.field?.removeAttribute('aria-activedescendant');
  menu.field = null;
}

$('#options').addEventListener('mousedown', e => e.preventDefault());  // The field keeps the focus.
$('#options').addEventListener('click', e => { const row = e.target.closest('[data-n]'); if (row) pickOption(Number(row.dataset.n)); });
addEventListener('resize', closeOptions);

/* ---- Light or dark ---- */
const lightSystem = matchMedia('(prefers-color-scheme: light)');
const useTheme = theme => {
  document.documentElement.dataset.theme = theme;
  const label = theme === 'light' ? 'Switch to the dark theme' : 'Switch to the light theme';
  $('#themeBtn').setAttribute('aria-label', label);
  $('#themeBtn').title = label;
};
useTheme(document.documentElement.dataset.theme);
function petalShower(theme) {
  $('.shower')?.remove();
  const colors = theme === 'light' ? ['#ff8fb4', '#ffb3cc', '#ff6f9e', '#ffc9da'] : ['#ffe4ec', '#ffc2d6', '#ff9dbd', '#fff6f9'];
  const box = document.createElement('div');
  box.className = 'shower';
  box.setAttribute('aria-hidden', 'true');
  const count = Math.round(Math.min(90, Math.max(40, innerWidth / 14)));
  for (let k = 0; k < count; k++) {
    const petal = document.createElement('i'), near = Math.random();  // Near petals are larger, clearer and faster.
    petal.style.cssText = `--x:${(k + Math.random()) / count * 100}%;--s:${9 + near * 17}px;--o:${.45 + near * .5};` +
      `--c:${colors[k % colors.length]};--r:${Math.random() * 360}deg;--dx:${(Math.random() - .35) * 180}px;` +
      `--t:${1.5 + (1 - near)}s;--w:${Math.random() * .6}s`;
    box.append(petal);
  }
  document.body.append(box);
  document.documentElement.classList.add('showering');
  clearTimeout(showerEnd);
  showerEnd = setTimeout(() => { box.remove(); document.documentElement.classList.remove('showering'); }, 3300);
}
let petalTurn = 0, showerEnd = 0;
$('#themeBtn').addEventListener('click', () => {
  petalTurn += 432;  // A whole turn and one petal, so it ends looking the same.
  $('#themeBtn svg').style.rotate = petalTurn + 'deg';
  const theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (still) useTheme(theme);
  else {
    petalShower(theme);
    if (document.startViewTransition) document.startViewTransition(() => useTheme(theme)).ready.catch(() => {});
    else useTheme(theme);
  }
  try { localStorage.setItem('wtl-theme', theme); } catch {}  // Private windows may refuse: it lasts the visit.
});
lightSystem.addEventListener('change', () => {
  try { if (localStorage.getItem('wtl-theme')) return; } catch {}
  useTheme(lightSystem.matches ? 'light' : 'dark');
});

/* ---- Start ---- */
function init() {
  $('#catalog').innerHTML = O.models.map(m => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join('');
  $('#tApp').innerHTML = O.apps.map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join('');
  $('#tApp').value = O.installedApp;
  $('#tHarness').innerHTML = '<option value="none">None</option>' + O.harnesses.map(h => `<option value="${esc(h)}">${esc(h)}</option>`).join('');
  $('#tHarness').value = 'none';
  // A coding tool means writing code, and any other use has no coding tool.
  $('#tHarness').addEventListener('change', () => {
    if (!['none', 'open-webui', 'anythingllm'].includes($('#tHarness').value)) $('#tUse').value = 'coding';
  });
  $('#tUse').addEventListener('change', () => {
    if ($('#tUse').value !== 'coding' && !['open-webui', 'anythingllm'].includes($('#tHarness').value)) $('#tHarness').value = 'none';
  });

  $$('input[list]').forEach(suggest);
  segmented($('#tabs'), go);
  segmented($('#picks'), i => show(S.data.proposals[i].fit));
  segmented($('#kind'), kind => {
    $('#chatFilters').hidden = $('#tooLargeRow').hidden = $('#hfPicks').hidden = kind === 'media';
    kind === 'media' ? loadMedia() : renderList();
  }).pick('chat');
  segmented($('#tThink')).pick('auto');
  segmented($('#cSort'), renderCommunity).pick('top');
  segmented($('#cKind'), renderCommunity).pick('all');
  segmented($('#cNear'), renderCommunitySetups).pick('all');
  segmented($('#xKind'), loadExplore).pick('text');
  segmented($('#xSort'), loadExplore).pick('trending');
  // A typed search takes the page; emptying the field brings the list back.
  $('#sQ').addEventListener('input', () => {
    if ($('#sQ').value.trim()) return;
    ++searchSeq;
    $('#searchOut').innerHTML = '';
    $('#explore').hidden = false;
  });
  segmented($('#cPart'), () => {
    const part = $('#cPart').value();
    $('#cSetupsBox').hidden = part !== 'works';
    $('#cModelsBox').hidden = part !== 'models';
    $('#cWantedBox').hidden = part !== 'wanted';
    if (part === 'wanted') loadWanted();
    $$('#cModelsBox .seg').forEach(el => el.place?.());
  }).pick('works');
  setUpReady();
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
  $('#getBtn').addEventListener('click', () => openModel(S.sel.model.id));
  if (!O.runToken) $('#runTab').remove();  // The public website cannot start anything.
  setUpDoctor();
  setUpHealth();
  segmented($('#engine'), value => { S.engine = value; renderLocal(); });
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
    const t = e.target.closest('[data-go], [data-run], [data-stop], [data-check], [data-setup], [data-fit], [data-cell], [data-tune], [data-repo], [data-try], [data-agent], [data-large], [data-reports], [data-follow], [data-copy]');
    if (!t) return;
    const d = t.dataset;
    if (d.go) go(d.go);
    else if (d.run) runModel(d.run);
    else if ('stop' in d) refreshRun('/api/stop', {});
    else if ('check' in d) refreshRun('/api/test', {});
    else if (d.setup) runSetup(d.setup);
    else if (d.fit) { show(S.data.recommendations[d.fit]); scrollTo({ top: 0, behavior: reduced.matches ? 'auto' : 'smooth' }); }
    else if (d.cell) show(S.cells[d.cell]);
    else if (d.tune) tuneModel(d.tune);
    else if (d.reports) openModel(d.reports);
    else if (d.follow) toggleFollow(d.follow);
    else if (d.repo) openRepo(d.repo);
    else if (d.try) { go('search'); $('#sQ').value = d.try; openRepo(d.try); }
    else if ('large' in d) { t.parentElement.nextElementSibling.hidden = false; t.parentElement.remove(); }
    else if (d.agent) {
      const r = S.agents[d.agent];
      $('#agentCode').innerHTML = code(`Install ${r.harness.name}`, r.harness.install_cmd) + code('Run', r.setup_cmd);
    } else {
      navigator.clipboard.writeText(d.copy || t.closest('.code').querySelector('pre').textContent)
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
