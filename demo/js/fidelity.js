/* Section 4: KS distances for 20 metrics, and cumulative distributions for MAG and TIR (one-day glucose). */
const Fidelity = (function () {
  let cell = 'd1_c1', metric = 'MAG';
  const SERIES = [['real', 'Real background'], ['copy_paste', 'Copy-paste'], ['dimts', 'DiM-TS'], ['ours', 'CGM-FM']];

  function ks() {
    const rows = D.ks[cell], W = 560, rh = 17, gh = 18, m = { l: 108, r: 14, t: 22, b: 40 };
    let y = m.t; const pos = []; let last = null;
    rows.forEach(r => { if (r.group !== last) { y += gh; last = r.group; pos.push({ head: r.group, y: y - 6 }); } pos.push({ r, y: y + rh / 2 }); y += rh; });
    const H = y + m.b, svg = svgBox('#ks', W, H);
    const x = d3.scaleLinear().domain([0, 0.5]).range([m.l, W - m.r]);
    [0, 0.1, 0.2, 0.3, 0.4, 0.5].forEach(t => svg.append('line').attr('x1', x(t)).attr('x2', x(t)).attr('y1', m.t).attr('y2', y)
      .attr('stroke', css('--soft')));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${y + 2})`).call(d3.axisBottom(x).ticks(5));
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', y + 34).attr('text-anchor', 'middle').text('KS distance to real windows (lower is closer)');
    [['ours', 'CGM-FM'], ['dimts', 'DiM-TS'], ['copy_paste', 'Copy-paste (sampling noise)']].forEach(([k, n], i) => {
      const lx = m.l + i * 120;
      svg.append('circle').attr('cx', lx).attr('cy', 8).attr('r', 4).attr('fill', k === 'copy_paste' ? css('--panel') : COL[k]())
        .attr('stroke', k === 'copy_paste' ? css('--faint') : 'none');
      svg.append('text').attr('x', lx + 8).attr('y', 12).attr('font-size', 11).text(n);
    });
    pos.forEach(p => {
      if (p.head) { svg.append('text').attr('x', 0).attr('y', p.y).attr('font-weight', 600).attr('font-size', 11).attr('fill', css('--mute')).text(p.head); return; }
      const r = p.r, v = [r.ours, r.dimts, r.copy_paste];
      svg.append('text').attr('x', m.l - 8).attr('y', p.y + 4).attr('text-anchor', 'end').attr('font-size', 11.5).text(r.metric);
      svg.append('line').attr('x1', x(d3.min(v))).attr('x2', x(d3.max(v))).attr('y1', p.y).attr('y2', p.y).attr('stroke', css('--rule')).attr('stroke-width', 1.5);
      svg.append('circle').attr('cx', x(r.copy_paste)).attr('cy', p.y).attr('r', 3.6).attr('fill', css('--panel')).attr('stroke', css('--faint'));
      [['dimts', r.dimts], ['ours', r.ours]].forEach(([k, val]) => svg.append('circle').attr('cx', x(val)).attr('cy', p.y).attr('r', 4.2)
        .attr('fill', COL[k]()).on('mousemove', e => tip.show(e, `${r.metric}, ${D.arm_names[k]}: KS ${val.toFixed(3)}`)).on('mouseout', () => tip.hide()));
    });
  }

  function ecdf() {
    const W = 380, H = 280, m = { l: 44, r: 12, t: 12, b: 64 };
    const svg = svgBox('#ecdf', W, H);
    const xd = metric === 'MAG' ? [0, 6] : [0, 100];
    const x = d3.scaleLinear().domain(xd).range([m.l, W - m.r]), y = d3.scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - m.b + 32).attr('text-anchor', 'middle')
      .text(metric === 'MAG' ? 'MAG, rate of glucose change (mmol/L/h)' : 'TIR 3.9–10.0 mmol/L (%)');
    svg.append('text').attr('transform', `translate(12,${(H - m.b + m.t) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Cumulative fraction');
    SERIES.forEach(([k, n], i) => {
      const pts = D.dist[k][metric].map(([a, b]) => [x(Math.min(Math.max(a, xd[0]), xd[1])), y(b)]);
      svg.append('path').attr('fill', 'none').attr('stroke', COL[k]()).attr('stroke-width', k === 'real' ? 2.4 : 1.4)
        .attr('stroke-dasharray', k === 'copy_paste' ? '4,3' : null).attr('d', d3.line().curve(d3.curveStepAfter)([[x(xd[0]), y(0)], ...pts]));
      const lx = m.l + (i % 2) * 150, ly = H - 14 + Math.floor(i / 2) * 0 - (i < 2 ? 14 : 0);
      svg.append('line').attr('x1', lx).attr('x2', lx + 16).attr('y1', ly - 4).attr('y2', ly - 4).attr('stroke', COL[k]())
        .attr('stroke-width', 2).attr('stroke-dasharray', k === 'copy_paste' ? '4,3' : null);
      svg.append('text').attr('x', lx + 22).attr('y', ly).attr('font-size', 11).text(n);
    });
  }

  function init() {
    chips('#fid-cell', D.cells.map(c => ({ key: c, name: D.cell_names[c] })), cell, k => { cell = k; ks(); }, 'Setting');
    chips('#fid-metric', [{ key: 'MAG', name: 'Glucose change rate (MAG)' }, { key: 'TIR', name: 'Time in range' }], metric,
      k => { metric = k; ecdf(); });
    ks(); ecdf();
  }
  return { init, redraw: () => { ks(); ecdf(); } };
})();
