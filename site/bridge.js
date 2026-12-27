"use strict";
// Public website only: runs the dashboard's Python in a web worker, in place of the local server.
window.wtlBrowser = (() => {
  const KEY = 'wtl.pc';
  const worker = new Worker('worker.js');
  const waiting = new Map();
  let sequence = 0, onStep = () => {}, profile = null, detected = null, broken = null;

  const call = (method, arg) => new Promise((resolve, reject) => {
    if (broken) return reject(broken);
    const id = ++sequence;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, method, arg });
  });
  worker.onmessage = ({ data }) => {
    if (data.step) return onStep(data.step);
    const job = waiting.get(data.id);
    waiting.delete(data.id);
    if (!job) return;
    data.error ? job.reject(new Error(data.error)) : job.resolve(JSON.parse(data.result));
  };
  worker.onerror = () => {
    broken = new Error('The engine could not load. Check your connection and reload the page.');
    waiting.forEach(job => job.reject(broken));
    waiting.clear();
  };

  // The little a page is allowed to see of a computer.
  function seen() {
    const gl = document.createElement('canvas').getContext('webgl', { powerPreference: 'high-performance' });
    const info = gl && gl.getExtension('WEBGL_debug_renderer_info');
    return {
      renderer: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : '',
      memory: navigator.deviceMemory || null, cores: navigator.hardwareConcurrency || null, agent: navigator.userAgent,
      touch: navigator.maxTouchPoints || 0,
    };
  }
  // What the visitor typed stays in their browser.
  const saved = () => { try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; } };
  const store = value => { try { value ? localStorage.setItem(KEY, JSON.stringify(value)) : localStorage.removeItem(KEY); } catch {} };

  const ready = (async () => {
    detected = await call('detect', JSON.stringify(seen()));
    profile = { ...detected, ...saved() };
    return call('configure', JSON.stringify(profile));
  })();

  async function use(values) {
    await ready;
    store(values);
    profile = { ...detected, ...values };
    await call('configure', JSON.stringify(profile));
  }
  async function api(path, params) {
    await ready;
    const data = await call('api', path + (params ? '?' + params : ''));
    if (data.error) throw new Error(data.error);
    return data;
  }
  return { ready, api, use, saved, profile: () => profile, detected: () => detected, onStep: handler => { onStep = handler; } };
})();
