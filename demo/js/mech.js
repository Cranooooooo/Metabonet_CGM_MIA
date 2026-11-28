/* Section 3: apply each sequence transformation to a real day and show DiM-TS detections afterwards. */
const Mech = (function () {
  let key = 'sorted';
  const ops = {
    untouched: v => v,
    hourly: v => v.map((_, i) => d3.mean(v.slice(Math.floor(i / 12) * 12, Math.floor(i / 12) * 12 + 12))),
    level: v => { const m = d3.mean(v); return v.map(a => a - m); },
    zscore: v => { const m = d3.mean(v), s = d3.deviation(v); return v.map(a => (a - m) / (s + 1e-6)); },
    diff: v => v.slice(1).map((a, i) => a - v[i]),
    sorted: v => v.slice().sort(d3.ascending),
    'diff+sorted': v => v.slice(1).map((a, i) => a - v[i]).sort(d3.ascending),
  };
  const ylab = { untouched: 'Glucose (mmol/L)', hourly: 'Glucose (mmol/L)', level: 'Glucose − window mean (mmol/L)',
    zscore: 'Standardized glucose', diff: 'Change per 5 min (mmol/L)', sorted: 'Glucose (mmol/L)',
    'diff+sorted': 'Change per 5 min (mmol/L)' };

  function trace() {
    const v0 = D.example, v = ops[key](v0), ordered = key === 'sorted' || key === 'diff+sorted';
    const W = 560, H = 300, m = { l: 52, r: 10, t: 16, b: 34 }, h = (H - m.t - m.b - 30) / 2;
    const svg = svgBox('#mech-trace', W, H);
    const panel = (vals, y0, title, xl, yl, col) => {
      const x = d3.scaleLinear().domain([0, vals.length - 1]).range([m.l, W - m.r]);
      const ext = d3.extent(vals), pad = (ext[1] - ext[0]) * 0.08 || 1;
      const y = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).nice().range([y0 + h, y0]);
      svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y0 + h).attr('y2', y0 + h).attr('stroke', css('--faint'));
      svg.append('path').attr('fill', 'none').attr('stroke', col).attr('stroke-width', 1.3)
        .attr('d', d3.line().x((_, i) => x(i)).y(d => y(d))(vals));
      svg.append('text').attr('x', m.l + 4).attr('y', y0 - 4).attr('font-weight', 600).attr('font-size', 12).text(title);
      svg.append('text').attr('x', W - m.r).attr('y', y0 + h + 16).attr('text-anchor', 'end').attr('font-size', 11)
        .attr('fill', css('--mute')).text(xl);
      svg.append('text').attr('transform', `translate(12,${y0 + h / 2}) rotate(-90)`).attr('text-anchor', 'middle')
        .attr('font-size', 10.5).attr('fill', css('--mute')).text(yl);
    };
    panel(v0, m.t, 'Original real day (288 readings, 5-min)', 'time →', 'mmol/L', css('--ink'));
    const t = D.transforms.find(q => q.key === key);
    panel(v, m.t + h + 46, `After: ${t.name}`, ordered ? 'value rank →' : 'time →', ylab[key].replace(' (mmol/L)', ''), css('--dimts'));
    d3.select('#mech-note').text(`Removes: ${t.removes}.`);
  }

  function bars() {
    const W = 380, H = 300, m = { l: 34, r: 8, t: 28, b: 52 };
    const svg = svgBox('#mech-bars', W, H);
    const base = D.transforms[0].det, now = D.transforms.find(q => q.key === key).det;
    const x = d3.scaleBand().domain(D.cells).range([m.l, W - m.r]).padding(0.28);
    const y = d3.scaleLinear().domain([0, 26]).range([H - m.b, m.t]);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).tickValues([0, 5, 10, 15, 20, 26]));
    svg.append('text').attr('x', m.l).attr('y', 14).attr('font-weight', 600).text('DiM-TS targets detected (of 26)');
    D.cells.forEach((c, i) => {
      const bx = x(c), bw = x.bandwidth();
      svg.append('rect').attr('x', bx).attr('width', bw).attr('y', y(base[i])).attr('height', y(0) - y(base[i]))
        .attr('fill', 'none').attr('stroke', css('--faint')).attr('stroke-dasharray', '3,2');
      svg.append('rect').attr('x', bx + bw * 0.15).attr('width', bw * 0.7).attr('y', y(0)).attr('height', 0)
        .attr('fill', css('--dimts')).transition().duration(450).attr('y', y(now[i])).attr('height', y(0) - y(now[i]));
      svg.append('text').attr('x', bx + bw / 2).attr('y', y(now[i]) - 5).attr('text-anchor', 'middle').attr('font-weight', 650)
        .attr('fill', css('--dimts')).text(now[i]);
      svg.append('text').attr('x', bx + bw / 2).attr('y', H - m.b + 16).attr('text-anchor', 'middle').attr('font-size', 11)
        .text(D.cell_names[c].replace(' + basal', ' +')).append('tspan').attr('x', bx + bw / 2).attr('dy', 13)
        .text(c === 'd1_c2' ? 'basal' : '');
    });
    svg.append('text').attr('x', W - m.r).attr('y', H - 4).attr('text-anchor', 'end').attr('font-size', 11).attr('fill', css('--mute'))
      .text('dashed: original sequences');
  }

  function render() { trace(); bars(); }
  function init() {
    chips('#mech-ctl', D.transforms.map(t => ({ key: t.key, name: t.name })), key, k => { key = k; render(); }, 'Operation');
    render();
  }
  return { init, redraw: render };
})();
