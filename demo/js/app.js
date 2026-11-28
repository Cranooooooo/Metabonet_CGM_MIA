/* Navigation, theme toggle and section start-up. */
(function () {
  const secs = [['s-how', 'How it works'], ['s-audit', 'Audit explorer'], ['s-mech', 'Where DiM-TS leaks'],
                ['s-fid', 'Clinical fidelity'], ['s-turing', 'Turing test']];
  const nav = d3.select('#nav').selectAll('a').data(secs).join('a').attr('href', d => `#${d[0]}`).text(d => d[1]);
  const obs = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) nav.classed('on', d => d[0] === e.target.id);
  }), { rootMargin: '-40% 0px -55% 0px' });
  secs.forEach(([id]) => obs.observe(document.getElementById(id)));
  const mods = [How, Audit, Mech, Fidelity, Turing];
  mods.forEach(m => m.init());
  document.getElementById('theme').addEventListener('click', e => {
    e.preventDefault();
    const root = document.documentElement, dark = matchMedia('(prefers-color-scheme: dark)').matches;
    const curDark = root.dataset.theme ? root.dataset.theme === 'dark' : dark;
    root.dataset.theme = curDark ? 'light' : 'dark';
    [How, Audit, Mech, Fidelity].forEach(m => m.redraw());
  });
})();
