"use strict";
// Pyodide 0.29 ships Python 3.13, the newest version the project is tested on.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
// The registry is updated daily on GitHub; the copy shipped with the site is the fallback.
const REGISTRY = 'https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/models.json';
const step = text => postMessage({ step: text });

const ready = (async () => {
  step('Loading Python, a few seconds on the first visit');
  importScripts(PYODIDE + 'pyodide.js');
  const python = await loadPyodide({ indexURL: PYODIDE });
  step('Loading What The LLM');
  const archive = await fetch('wtl.zip');
  if (!archive.ok) throw new Error('wtl.zip is missing from the site.');
  python.unpackArchive(await archive.arrayBuffer(), 'zip', { extractDir: '/wtl' });
  python.runPython("import sys; sys.path.insert(0, '/wtl')");
  const browser = python.pyimport('local_ai_fit.browser');
  browser.install();
  step('Reading the model list');
  browser.load_models(REGISTRY, new URL('models.json', self.location).href);
  return browser;
})();

self.onmessage = async ({ data: { id, method, arg } }) => {
  try {
    const browser = await ready;
    postMessage({ id, result: browser[method](arg) });
  } catch (error) {
    postMessage({ id, error: String(error.message || error) });
  }
};
