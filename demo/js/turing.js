/* Section 5: two-alternative forced choice. Rules (after riskdisk_viz3/js/turing.js):
   - both panels are drawn by the same code with the same fixed y-domain and linear interpolation,
     so any difference the viewer sees is in the data, not in the rendering;
   - accuracy is reported with a Wilson interval and an exact one-sided binomial P, never as a bare
     percentage; position bias is shown next to it;
   - a machine baseline (leave-one-out 1-NN on six clinical features, baked by build_data.py) is shown
     on the same scale, separating "a person cannot tell" from "nothing can tell". */
const Turing = (function () {
  const T = D.turing, N = 12, YD = [2, 22];
  let trials = [], cur = null, rng = mulberry(Date.now() % 1e9);

  function newRound() {
    const pick = arr => arr[Math.floor(rng() * arr.length)];
    const realLeft = rng() < 0.5;
    const usedR = new Set(trials.map(t => t.ri)), usedS = new Set(trials.map(t => t.si));
    let ri, si;
    do { ri = Math.floor(rng() * T.real.length); } while (usedR.has(ri) && usedR.size < T.real.length);
    do { si = Math.floor(rng() * T.synthetic.length); } while (usedS.has(si) && usedS.size < T.synthetic.length);
    cur = { ri, si, realLeft, answered: false };
  }

  function plot(el, vals, side) {
    const W = 460, H = 210, m = { l: 36, r: 10, t: 10, b: 26 };
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W).attr('class', 'choice')
      .on('click', () => answer(side));
    const x = d3.scaleLinear().domain([0, 24]).range([m.l, W - m.r]), y = d3.scaleLinear().domain(YD).range([H - m.b, m.t]);
    svg.append('rect').attr('x', m.l).attr('width', W - m.r - m.l).attr('y', y(10)).attr('height', y(3.9) - y(10)).attr('fill', css('--band'));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues([0, 6, 12, 18, 24]).tickFormat(d => `${d}:00`));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).tickValues([3.9, 10, 15, 20]).tickFormat(d3.format('~g')));
    svg.append('path').attr('fill', 'none').attr('stroke', css('--ink')).attr('stroke-width', 1.2)
      .attr('d', d3.line().curve(d3.curveLinear).x((_, i) => x(i * 5 / 60)).y(v => y(Math.max(YD[0], Math.min(YD[1], v))))(vals));
    svg.append('text').attr('x', W - m.r - 4).attr('y', m.t + 12).attr('text-anchor', 'end').attr('font-size', 12)
      .attr('fill', css('--mute')).text(side === 'L' ? 'A' : 'B');
    return svg;
  }

  function answer(side) {
    if (!cur || cur.answered) return;
    cur.answered = true;
    const correct = (side === 'L') === cur.realLeft;
    trials.push({ ...cur, side, correct });
    d3.selectAll('#turing .choice').classed('right', function () { return (this.dataset.side === 'L') === cur.realLeft; })
      .classed('wrong', function () { return this.dataset.side === side && !correct; });
    d3.select('#t-feedback').html(correct ? `<b style="color:${css('--ctrl')}">Correct.</b> ` : `<b style="color:${css('--dimts')}">Not this time.</b> `)
      .append('span').text(`The real day was ${cur.realLeft ? 'A' : 'B'} (outlined in green).`);
    d3.select('#t-next').attr('disabled', null).text(trials.length >= N ? 'See results' : 'Next pair');
    summary();
  }

  function summary() {
    const n = trials.length, k = trials.filter(t => t.correct).length, w = wilson(k, n);
    const left = trials.filter(t => t.side === 'L').length;
    const box = d3.select('#t-summary').html('');
    if (!n) return;
    box.append('div').html(`
      <span class="stat"><b>${k}/${n}</b><span>correct</span></span>
      <span class="stat"><b>${(100 * w.p).toFixed(0)}%</b><span>accuracy (95% CI ${(100 * w.lo).toFixed(0)}–${(100 * w.hi).toFixed(0)}%)</span></span>
      <span class="stat"><b>${binomP(k, n) < 0.001 ? '<0.001' : binomP(k, n).toFixed(3)}</b><span>P (better than chance)</span></span>
      <span class="stat"><b>${left}/${n}</b><span>chose the left panel</span></span>`);
    const W = 620, H = 70, m = { l: 120, r: 20 }, x = d3.scaleLinear().domain([0, 1]).range([m.l, W - m.r]);
    const svg = box.append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - 18})`).call(d3.axisBottom(x).tickValues([0, 0.5, 1]).tickFormat(d3.format('.0%')));
    svg.append('line').attr('x1', x(0.5)).attr('x2', x(0.5)).attr('y1', 4).attr('y2', H - 18).attr('stroke', css('--faint')).attr('stroke-dasharray', '3,3');
    const lane = (yy, lab, p, lo, hi, col) => {
      svg.append('text').attr('x', m.l - 8).attr('y', yy + 4).attr('text-anchor', 'end').attr('font-size', 12).text(lab);
      if (lo != null) svg.append('line').attr('x1', x(lo)).attr('x2', x(hi)).attr('y1', yy).attr('y2', yy).attr('stroke', col).attr('stroke-width', 2);
      svg.append('circle').attr('cx', x(p)).attr('cy', yy).attr('r', 5).attr('fill', col);
    };
    lane(14, 'You', w.p, w.lo, w.hi, css('--ink'));
    lane(36, 'Machine (1-NN)', T.machine_accuracy, null, null, css('--mute'));
    svg.append('text').attr('x', x(0.5) + 4).attr('y', 10).attr('font-size', 10.5).attr('fill', css('--mute')).text('chance');
  }

  function round() {
    const box = d3.select('#t-pair').html('');
    if (trials.length >= N && cur && cur.answered) { finish(); return; }
    newRound();
    const r = T.real[cur.ri], s = T.synthetic[cur.si];
    const wrap = box.append('div').attr('class', 'row');
    [['L', cur.realLeft ? r : s], ['R', cur.realLeft ? s : r]].forEach(([side, vals]) => {
      const c = wrap.append('div').attr('class', 'col');
      plot(c.node(), vals, side).attr('data-side', side).node().dataset.side = side;
    });
    d3.select('#t-feedback').text(`Pair ${trials.length + 1} of ${N}: click the day you think is real. Shaded: 3.9–10.0 mmol/L.`);
    d3.select('#t-next').attr('disabled', true).text('Next pair');
  }

  function finish() {
    const k = trials.filter(t => t.correct).length;
    d3.select('#t-pair').html('').append('p').html(`<b>Done.</b> You identified the real day in ${k} of ${N} pairs. ` +
      (binomP(k, N) < 0.05 ? 'That is better than chance: the synthetic days have a visible tell.'
                           : 'That is consistent with guessing: by eye, these synthetic days pass as real.'));
    d3.select('#t-feedback').text('');
    d3.select('#t-next').attr('disabled', null).text('Start again').on('click', () => { trials = []; summary(); round(); bindNext(); });
  }
  function bindNext() { d3.select('#t-next').on('click', round); }

  function init() {
    const banner = {
      placeholder: `<b>Placeholder synthetic pool.</b> The weights of the models in the paper are not distributed with this
        demo, so the synthetic days here come from a simple stochastic glucose model written for testing the page, not from
        CGM-FM or DiM-TS.`,
      legacy: `<b>Earlier DiM-TS release, not the paper's models.</b> The synthetic days come from ${T.source}. That model was
        trained on an earlier 875-participant MetaboNet cohort with the same one-day windows; the paper's CGM-FM and DiM-TS
        samples are not available. Treat the result as evidence about DiM-TS-style generators, not about the audited models.`,
      paper: `<b>Synthetic pool: ${T.source}.</b> The original weights from the study are no longer available, so this model
        was trained again with the same data, architecture and settings; it is a fresh draw of the same procedure, not the
        exact model whose membership was audited.`,
    }[T.kind];
    if (banner) d3.select('#turing-banner').html(`<div class="banner">${banner} Rebuild with
      <code>python demo/build_data.py --synthetic samples.npy</code> after sampling a trained model.</div>`);
    const box = d3.select('#turing').html('');
    box.append('div').attr('id', 't-pair');
    const ctl = box.append('div').attr('class', 'ctl').style('margin-top', '8px');
    ctl.append('button').attr('class', 'big primary').attr('id', 't-next').text('Next pair');
    ctl.append('span').attr('id', 't-feedback').attr('class', 'note').style('margin-left', '10px');
    box.append('div').attr('id', 't-summary').style('margin-top', '10px');
    box.append('p').attr('class', 'note').text(`Pools: ${T.real.length} real days from background participants (never an audit target) and ` +
      `${T.synthetic.length} synthetic days. Machine baseline: ${T.machine_method}, accuracy ${(100 * T.machine_accuracy).toFixed(0)}%.`);
    bindNext(); round();
  }
  return { init, redraw: () => { summary(); } };
})();
