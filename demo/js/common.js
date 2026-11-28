/* Shared helpers: colours from CSS variables, chip selectors, tooltip, small statistics. */
const D = window.DEMO;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COL = {
  ours: () => css('--cgmfm'), dimts: () => css('--dimts'), copy_paste: () => css('--copy'),
  fourierdiff: () => css('--grey'), diffwave: () => css('--grey'), diffusionts: () => css('--grey'),
  outlier: () => css('--atyp'), control: () => css('--ctrl'), real: () => css('--ink'),
};
const DASH = { fourierdiff: null, diffwave: '4,2', diffusionts: '1.5,2', copy_paste: '5,3' };
const GROUP = { outlier: 'Atypical', control: 'Matched control' };

function chips(sel, items, value, onChange, label) {
  const box = d3.select(sel).html('');
  if (label) box.append('span').attr('class', 'lab').text(label);
  const b = box.selectAll('button').data(items).join('button').attr('class', 'chip')
    .classed('on', d => d.key === value).text(d => d.name)
    .attr('disabled', d => (d.disabled ? true : null))
    .on('click', (e, d) => { b.classed('on', x => x.key === d.key); onChange(d.key); });
  return b;
}

const tip = {
  el: () => document.getElementById('tt'),
  show(e, html) { const t = this.el(); t.innerHTML = html; t.style.opacity = 1;
    t.style.left = (e.clientX + 12) + 'px'; t.style.top = (e.clientY + 12) + 'px'; },
  hide() { this.el().style.opacity = 0; },
};

function svgBox(sel, w, h) {
  return d3.select(sel).html('').append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', w);
}

/* Wilson score interval and exact one-sided binomial P(K >= k | p = 0.5). */
function wilson(k, n, z = 1.959964) {
  if (!n) return null;
  const p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d;
  const h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return { p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}
function binomP(k, n) {
  let s = 0, lc = 0;                      // log C(n, i) accumulated from i = 0
  const terms = [];
  for (let i = 0; i <= n; i++) { terms.push(lc); lc += Math.log(n - i) - Math.log(i + 1); }
  for (let i = k; i <= n; i++) s += Math.exp(terms[i] - n * Math.LN2);
  return Math.min(1, s);
}
function mulberry(seed) {
  return function () {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const fmt2 = d3.format('.2f');
