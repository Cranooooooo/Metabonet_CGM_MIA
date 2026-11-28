/* Section 1: draw a target, see the 26 generators and where the member release ranks.
   Only the member's rank is stored, so the 25 references are shown as the remaining rank slots. */
const How = (function () {
  let arm = 'dimts', cell = 'd1_c1', target = null, drawn = [];
  const W = 980, H = 250;

  function pick() {
    const ids = Object.keys(D.audit[`${cell}/${arm}`].ranks).filter(id => !drawn.includes(id));
    if (!ids.length) drawn = [];
    const pool = ids.length ? ids : Object.keys(D.audit[`${cell}/${arm}`].ranks);
    target = pool[Math.floor(Math.random() * pool.length)];
    drawn.push(target);
    draw(true);
  }

  function draw(animate) {
    const a = D.audit[`${cell}/${arm}`], col = COL[arm]();
    const svg = svgBox('#how-plot', W, H);
    const ids = Object.keys(a.ranks).sort();
    const tIdx = ids.indexOf(target);
    // left: 26 generators, the one that includes the target highlighted
    svg.append('text').attr('x', 0).attr('y', 14).attr('font-weight', 600)
      .text(target ? `Target ${target}: which generator saw it?` : 'Press "Draw a target"');
    const gx = d3.range(26).map(i => ({ i, x: 8 + (i % 13) * 30, y: 32 + Math.floor(i / 13) * 34 }));
    const g = svg.append('g');
    g.selectAll('rect').data(gx).join('rect').attr('x', d => d.x).attr('y', d => d.y).attr('width', 24)
      .attr('height', 24).attr('rx', 3).attr('fill', d => d.i === tIdx ? col : css('--soft'))
      .attr('stroke', d => d.i === tIdx ? col : css('--rule'));
    g.selectAll('text').data(gx).join('text').attr('x', d => d.x + 12).attr('y', d => d.y + 16)
      .attr('text-anchor', 'middle').attr('font-size', 10)
      .attr('fill', d => d.i === tIdx ? '#fff' : css('--mute')).text(d => `G${d.i + 1}`);
    svg.append('text').attr('x', 8).attr('y', 116).attr('class', 'note').attr('fill', css('--mute'))
      .text(target ? `Coloured: trained on background + ${target} (member). Grey: background + another target.` :
        'Each box is one generator trained on the 475 background participants plus one target.');
    // right: rank strip
    const x0 = 430, x1 = W - 20, y = 70;
    const x = d3.scaleLinear().domain([1, 26]).range([x0, x1]);
    svg.append('text').attr('x', x0).attr('y', 14).attr('font-weight', 600)
      .text('Releases ranked by distance to the target’s real windows');
    svg.append('text').attr('x', x0).attr('y', y + 32).attr('fill', css('--mute')).attr('font-size', 11).text('closest (rank 1)');
    svg.append('text').attr('x', x1).attr('y', y + 32).attr('text-anchor', 'end').attr('fill', css('--mute'))
      .attr('font-size', 11).text('farthest (26)');
    svg.append('line').attr('x1', x0).attr('x2', x1).attr('y1', y).attr('y2', y).attr('stroke', css('--rule'));
    if (!target) return;
    const r = a.ranks[target];
    const dots = svg.append('g').selectAll('circle').data(d3.range(1, 27)).join('circle')
      .attr('cy', y).attr('r', k => k === r ? 7 : 4)
      .attr('fill', k => k === r ? col : css('--panel')).attr('stroke', k => k === r ? col : css('--faint'));
    if (animate) dots.attr('cx', (x0 + x1) / 2).transition().duration(600).attr('cx', k => x(k));
    else dots.attr('cx', k => x(k));
    const det = r === 1;
    svg.append('text').attr('x', x(r)).attr('y', y - 14).attr('text-anchor', r < 4 ? 'start' : r > 23 ? 'end' : 'middle')
      .attr('fill', col).attr('font-weight', 600).text(`member release: rank ${r}`);
    svg.append('text').attr('x', x0).attr('y', 140).attr('font-size', 16).attr('font-weight', 650)
      .attr('fill', det ? col : css('--ink')).text(det ? 'Detected' : 'Not detected');
    svg.append('text').attr('x', x0).attr('y', 162).attr('fill', css('--mute'))
      .text(det ? `p = 1/26 = 0.038 < 0.05: the generator gave ${target} away.`
                : `p = ${r}/26 = ${(r / 26).toFixed(3)}: indistinguishable from the references.`);
    const p = D.participants.find(q => q.id === target);
    svg.append('text').attr('x', x0).attr('y', 190).attr('fill', css('--mute'))
      .text(`${target} is ${p.group === 'outlier' ? 'an atypical participant' : 'a matched control'} (${p.study} dataset).`);
    svg.append('text').attr('x', x0).attr('y', 222).attr('font-weight', 600)
      .text(`${D.arm_names[arm]}, ${D.cell_names[cell]}: ${a.n_det} of 26 targets detected overall.`);
  }

  function init() {
    const arms = ['ours', 'dimts', 'copy_paste'].map(k => ({ key: k, name: D.arm_names[k] }));
    chips('#how-ctl', arms, arm, k => { arm = k; draw(false); }, 'Generator');
    d3.select('#how-ctl').append('button').attr('class', 'big primary').style('margin-left', '10px')
      .text('Draw a target').on('click', pick);
    d3.select('#how-note').text('Detection uses only ranks, so it needs no distributional assumption; ' +
      'with 26 releases the smallest attainable p is 1/26.');
    draw(false);
  }
  return { init, redraw: () => draw(false) };
})();
