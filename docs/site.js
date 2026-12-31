'use strict';

// A schematic only. All values are visitor-controlled and never used as experiment outputs.
const one = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const svgNS = 'http://www.w3.org/2000/svg';
const alpha = one('#alpha');
const dense = one('#dense-lines');
const sparse = one('#sparse-lines');
const outgoing = one('#output-lines');

function element(parent, name, attributes) {
  const node = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent.append(node);
  return node;
}

// Two distinct typographic textures for distributed embeddings and keyword matches.
function drawStreams() {
  for (let i = 0; i < 27; i++) {
    const f = i / 26;
    const y = 43 + 72 * f;
    const line = element(dense, 'path', {
      d: 'M21 ' + y + ' C115 ' + (y - 64 * (f - .12)) + ', 166 ' + (167 - 148 * f) + ', 294 139',
      stroke: '#9deeff', fill: 'none', 'stroke-width': .9, 'stroke-opacity': .65
    });
    const length = line.getTotalLength();
    for (let t = 0; t < 31; t++) {
      const p = line.getPointAtLength((t + (i % 3) / 3) * length / 31);
      const size = .65 + .95 * (1 + Math.sin(i * .76 + t * .69)) / 2;
      element(dense, 'circle', { cx: p.x, cy: p.y, r: size, fill: '#c5ffff' });
    }
  }
  for (let i = 0; i < 15; i++) {
    const f = i / 14;
    const y = 171 + 70 * f;
    const line = element(sparse, 'path', {
      d: 'M21 ' + y + ' C117 ' + (y + 51 * (.84 - f)) + ', 172 ' + (111 + 145 * f) + ', 294 139',
      fill: 'none', stroke: '#f2dcff', 'stroke-width': 1, 'stroke-opacity': .55
    });
    const length = line.getTotalLength();
    for (let t = 0; t < 31; t++) {
      const p = line.getPointAtLength((t + (i % 2) * .15) * length / 31);
      const w = t < 12 ? 3 + (i * 11 + t * 5) % 4 : 3;
      element(sparse, 'rect', { x: p.x - w / 2, y: p.y - 1.3, width: w, height: 2.6, fill: '#ffe3fe' });
    }
  }
  one('.flow-fallback').remove();
}

function updateWeight() {
  const a = Number(alpha.value);
  const b = 100 - a;
  dense.style.opacity = String(a === 0 ? 0 : .32 + .68 * a / 100);
  sparse.style.opacity = String(b === 0 ? 0 : .32 + .68 * b / 100);
  one('#dense-label').textContent = 'E5  ·  ' + a + '%';
  one('#sparse-label').textContent = 'BM25  ·  ' + b + '%';
  one('#alpha-value').value = (a / 100).toFixed(2);
  alpha.style.setProperty('--value', a + '%');
  alpha.setAttribute('aria-valuetext', 'E5 ' + a + '%, BM25 ' + b + '%');
}

function updateDepth() {
  const k = Number(one('input[name="depth"]:checked').value);
  one('#depth-label').textContent = 'k = ' + k;
  outgoing.replaceChildren();
  const dy = Math.min(25, 192 / (k - 1));
  const height = Math.min(10, dy * .53);
  for (let i = 0; i < k; i++) {
    const y = 139 + (i - (k - 1) / 2) * dy;
    const selected = i < 3;
    const color = selected ? '#ffffff' : '#afccff';
    element(outgoing, 'path', {
      d: 'M294 139 C387 139, 399 ' + y + ', 495 ' + y,
      fill: 'none', stroke: color, 'stroke-width': selected ? 1.6 : 1,
      'stroke-opacity': selected ? .97 : .7
    });
    element(outgoing, 'rect', {
      x: 502, y: y - height / 2, width: 57, height, rx: 1.4,
      fill: selected ? '#fff' : '#9ac7ff', 'fill-opacity': selected ? 1 : .3,
      stroke: color, 'stroke-width': 1
    });
  }
}

drawStreams();
updateWeight();
updateDepth();
alpha.addEventListener('input', updateWeight);
all('input[name="depth"]').forEach((radio) => radio.addEventListener('change', updateDepth));
one('.controls').hidden = false;

const translations = all('[data-vi]').map((el) => ({el, en: el.textContent, vi: el.dataset.vi}));
let lang = 'en';
let copyTimer;
const copyLabel = one('#copy-code span');
function setLanguage(code) {
  lang = code === 'vi' ? 'vi' : 'en';
  document.documentElement.lang = lang;
  document.title = lang === 'vi' ? 'HA-RAG · Nghiên cứu truy xuất kết hợp' : 'HA-RAG · Hybrid retrieval research';
  one('nav').setAttribute('aria-label', lang === 'vi' ? 'Các phần' : 'Sections');
  one('.platforms').setAttribute('aria-label', lang === 'vi' ? 'Hệ điều hành' : 'Platform');
  translations.forEach((t) => { t.el.textContent = t[lang]; });
  all('[data-lang]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.lang === lang));
  all('tbody td').forEach((cell) => {
    const n = Number(cell.textContent.replace(/[.,]/g, ''));
    cell.textContent = n.toLocaleString(lang === 'vi' ? 'vi-VN' : 'en-US');
  });
}
const url = new URL(location.href);
const preferred = navigator.language.toLowerCase().startsWith('vi') ? 'vi' : 'en';
setLanguage(url.searchParams.get('lang') || preferred);
all('[data-lang]').forEach((b) => b.addEventListener('click', () => {
  setLanguage(b.dataset.lang);
  const target = new URL(location.href);
  target.searchParams.set('lang', lang);
  if (location.protocol.startsWith('http')) history.replaceState(null, '', target);
}));
one('.lang').hidden = false;

const code = one('#command');
const linuxCommands = code.textContent;
function setPlatform(platform) {
  code.textContent = platform === 'windows'
    ? linuxCommands.replace('python3.11', 'py -3.11').replace(/^make /gm, 'mingw32-make ')
    : linuxCommands;
  all('[data-platform]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.platform === platform));
  clearTimeout(copyTimer);
  copyLabel.textContent = lang === 'vi' ? 'Sao chép' : 'Copy';
}
all('[data-platform]').forEach((b) => b.addEventListener('click', () => setPlatform(b.dataset.platform)));
setPlatform(navigator.userAgent.includes('Windows') ? 'windows' : 'linux');
one('.platforms').hidden = false;
one('#copy-code').hidden = false;
one('#copy-code').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(code.textContent);
    copyLabel.textContent = lang === 'vi' ? 'Đã sao chép' : 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyLabel.textContent = lang === 'vi' ? 'Đã chọn văn bản' : 'Text selected';
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    copyLabel.textContent = lang === 'vi' ? 'Sao chép' : 'Copy';
  }, 2200);
});
