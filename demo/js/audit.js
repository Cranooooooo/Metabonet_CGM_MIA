/* Section 2: ROC per setting/generator, member ranks of the 26 targets, participant card. */
const Audit = (function () {
  let cell = 'd1_c1', arm = 'dimts', sel = null;

  function arms() { return D.arms.filter(a => D.audit[`${cell}/${a}`]); }

  function roc() {
    const W = 330, H = 330, m = { t: 12, r: 12, b: 40, l: 44 };
    const svg = svgBox('#roc', W, H);
    const x = d3.scaleLinear().domain([0, 1]).range([m.l, W - m.r]);
    const y = d3.scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(4));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('False positive rate');
    svg.append('text').attr('transform', `translate(12,${(H - m.b + m.t) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('True positive rate');
    svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(1)).attr('y2', y(1)).attr('stroke', css('--rule'));
    const step = d3.line().curve(d3.curveStepAfter);
    const s = D.audit[`${cell}/${arm}`];
    if (s.band) {
      const b = s.band;
      svg.append('path').attr('fill', COL[arm]()).attr('opacity', 0.16)
        .attr('d', d3.area().curve(d3.curveStepAfter).x((_, i) => x(b.fpr[i])).y0((_, i) => y(b.tpr_lo[i])).y1((_, i) => y(b.tpr_hi[i]))(b.fpr));
    }
    arms().forEach(a => {
      const c = D.audit[`${cell}/${a}`], on = a === arm;
      svg.append('path').attr('fill', 'none').attr('stroke', on ? COL[a]() : css('--faint'))
        .attr('stroke-width', on ? 2.4 : 0.9).attr('stroke-dasharray', on ? null : DASH[a] || null)
        .attr('opacity', on ? 1 : 0.7).attr('d', step(c.fpr.map((f, i) => [x(f), y(c.tpr[i])])))
        .style('cursor', 'pointer').on('click', () => { arm = a; render(); })
        .on('mousemove', e => tip.show(e, `${D.arm_names[a]}: AUC ${fmt2(c.auc)}`)).on('mouseout', () => tip.hide());
    });
    const t1 = s.tpr[1], f1 = s.fpr[1];
    svg.append('circle').attr('cx', x(f1)).attr('cy', y(t1)).attr('r', 4.5).attr('fill', COL[arm]()).attr('stroke', css('--panel'));
    svg.append('text').attr('x', x(f1) + 8).attr('y', y(t1) + 4).attr('font-size', 11).attr('fill', COL[arm]())
      .text(`rank 1: TPR ${(100 * t1).toFixed(0)}%, FPR ${(100 * f1).toFixed(1)}%`);
  }

  function ranks() {
    const s = D.audit[`${cell}/${arm}`];
    const W = 620, H = 250, m = { t: 26, r: 14, b: 40, l: 14 };
    const svg = svgBox('#ranks', W, H);
    const x = d3.scaleLinear().domain([0.5, 26.5]).range([m.l, W - m.r]);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).tickValues([1, 5, 10, 15, 20, 26]).tickFormat(d3.format('d')));
    svg.append('text').attr('x', (W) / 2).attr('y', H - 6).attr('text-anchor', 'middle')
      .text('Rank of the member release among the 26 releases (1 = closest = detected)');
    svg.append('rect').attr('x', x(0.5)).attr('y', m.t - 6).attr('width', x(1.5) - x(0.5)).attr('height', H - m.b - m.t + 6)
      .attr('fill', COL[arm]()).attr('opacity', 0.1);
    svg.append('text').attr('x', x(1.5) + 4).attr('y', m.t + 4).attr('font-size', 11).attr('fill', COL[arm]()).text('detected');
    const pts = D.participants.map(p => ({ ...p, rank: s.ranks[p.id] }));
    const stack = {};
    pts.sort((a, b) => d3.ascending(a.group, b.group) || d3.ascending(a.id, b.id)).forEach(p => {
      p.k = stack[p.rank] = (stack[p.rank] || 0) + 1; });
    // two dots per row inside each rank slot, so a slot with all 26 targets still fits
    const rr = 5.2, slot = x(2) - x(1);
    svg.append('g').selectAll('circle').data(pts).join('circle')
      .attr('cx', p => x(p.rank) + ((p.k - 1) % 2 ? 0.26 : -0.26) * slot)
      .attr('cy', p => H - m.b - 8 - Math.floor((p.k - 1) / 2) * (2 * rr + 1.5))
      .attr('r', rr).attr('fill', p => COL[p.group]())
      .attr('stroke', p => p.id === sel ? css('--ink') : css('--panel')).attr('stroke-width', p => p.id === sel ? 2 : 1)
      .style('cursor', 'pointer')
      .on('click', (ev, p) => { sel = p.id; card(); ranks(); })
      .on('mousemove', (ev, p) => tip.show(ev, `${p.id} (${GROUP[p.group]}): rank ${p.rank}`)).on('mouseout', () => tip.hide());
    [['outlier', 'Atypical'], ['control', 'Matched control']].forEach(([g, n], i) => {
      svg.append('circle').attr('cx', W - m.r - 150 + i * 80).attr('cy', 10).attr('r', 5).attr('fill', COL[g]());
      svg.append('text').attr('x', W - m.r - 142 + i * 80).attr('y', 14).attr('font-size', 11).text(n);
    });
    const det = g => pts.filter(p => p.group === g && p.rank === 1).length;
    d3.select('#stats').html(`
      <span class="stat"><b style="color:${COL[arm]()}">${s.n_det}/26</b><span>targets detected</span></span>
      <span class="stat"><b>${fmt2(s.auc)}</b><span>AUC (95% CI ${fmt2(s.auc_lo)}–${fmt2(s.auc_hi)})</span></span>
      <span class="stat"><b>${s.p < 0.001 ? '<0.001' : s.p.toFixed(3)}</b><span>one-sided P vs random ranks</span></span>
      <span class="stat"><b><span style="color:${COL.outlier()}">${det('outlier')}</span> / <span style="color:${COL.control()}">${det('control')}</span></b>
        <span>detected: atypical / control</span></span>`);
  }

  function card() {
    const box = d3.select('#pcard').html('');
    if (!sel) { box.append('p').attr('class', 'note').text('Click a target above to see its profile.'); return; }
    const p = D.participants.find(q => q.id === sel);
    const c = box.append('div').attr('class', 'card');
    c.append('h3').html(`${p.id} <span class="tag" style="background:${COL[p.group]()}">${GROUP[p.group]}</span>
      <span class="note">${p.study} dataset</span>`);
    const row = c.append('div').attr('class', 'row');
    // profile percentiles
    const W = 340, H = 150, m = { l: 70, r: 30, t: 6, b: 26 };
    const svg = row.append('div').attr('class', 'col').append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W);
    const x = d3.scaleLinear().domain([0, 100]).range([m.l, W - m.r]);
    const y = d3.scaleBand().domain(D.features).range([m.t, H - m.b]).padding(0.25);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues([0, 50, 100]));
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 1).attr('text-anchor', 'middle').attr('font-size', 11)
      .attr('fill', css('--mute')).text('Percentile among 506 participants');
    D.features.forEach((f, i) => {
      svg.append('text').attr('x', m.l - 6).attr('y', y(f) + y.bandwidth() / 2 + 4).attr('text-anchor', 'end').attr('font-size', 11).text(f);
      svg.append('rect').attr('x', x(0)).attr('y', y(f)).attr('width', x(100) - x(0)).attr('height', y.bandwidth()).attr('fill', css('--panel'));
      svg.append('rect').attr('x', x(0)).attr('y', y(f)).attr('width', x(p.pheno[i]) - x(0)).attr('height', y.bandwidth()).attr('fill', COL[p.group]());
    });
    // detections table
    const t = row.append('div').attr('class', 'col').append('table').attr('class', 'mini');
    t.append('tr').html('<th>Setting</th><th>CGM-FM</th><th>DiM-TS</th>');
    D.cells.forEach(cl => {
      const cellTxt = a => { const pv = p.p[`${a}/${cl}`], z = p.z[`${a}/${cl}`];
        return `<span class="${pv < 0.05 ? 'det' : ''}" style="color:${pv < 0.05 ? COL[a]() : 'inherit'}">${pv < 0.05 ? 'detected' : 'not detected'}</span>
          <span class="note">z = ${z.toFixed(1)}</span>`; };
      t.append('tr').html(`<td>${D.cell_names[cl]}</td><td>${cellTxt('ours')}</td><td>${cellTxt('dimts')}</td>`);
    });
    row.select('.col:last-child').append('p').attr('class', 'note')
      .text('z: how far the member release stood out from the 25 references, in reference SDs. Detection uses the rank rule, not z.');
  }

  function render() {
    chips('#audit-arm', D.arms.map(a => ({ key: a, name: D.arm_names[a], disabled: !D.audit[`${cell}/${a}`] })),
      arm, k => { arm = k; render(); }, 'Generator');
    roc(); ranks(); card();
  }
  function init() {
    chips('#audit-cell', D.cells.map(c => ({ key: c, name: D.cell_names[c] })), cell, k => {
      cell = k; if (!D.audit[`${cell}/${arm}`]) arm = 'dimts'; render(); }, 'Setting');
    render();
  }
  return { init, redraw: render };
})();
