/* Softmax slide: the reference slide of the 21-slide deck (trip map, idea box, pseudo code, step player, one Try it).
   Numbers: tools/numbers.json models.step1000.all_scores_top10 (scores) and top10 (probabilities). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, el, player, setBars } = D;
  const stage = $('#sxStage');
  if (!stage) return;

  const TOTAL = 1871.50;                       // e^score added up over all 90 characters = e^7.4284 ÷ 0.89934
  const CH = ['s', 't', '␣', 'n', 'd', ','];   // ␣ = the space
  const SCORE = [7.4284, 3.5376, 3.3591, 3.3026, 3.2080, 2.3954];
  const RAISED = [1683.11, 34.38, 28.76, 27.18, 24.73, 10.97, 62.37];   // last: the other 84 together = TOTAL − the 6
  const PROB = RAISED.map(r => r / TOTAL);
  const pct = p => (p * 100).toFixed(1) + '%';   // one decimal: “s” shows 89.9%

  // geometry in px inside the 466 × 450 stage
  const X0 = 14, CW = 50, GAP = 13, BASE = 312, TOP = 262, SY = 372, SH = 40, SW = 7 * CW + 6 * GAP;
  const cx = k => X0 + k * (CW + GAP);
  const put = (n, x, y, w, h) => Object.assign(n.style, { left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px' });

  const bars = RAISED.map((_, k) => el('div', 'sx-bar' + (k === 0 ? ' ans' : k === 6 ? ' rest' : '')));
  const vals = RAISED.map(() => el('div', 'sx-v'));
  const chs = [...CH.map(c => el('div', 'sx-ch', `“${c}”`)), el('div', 'sx-ch sx-rest', '84 others')];
  const axis = el('div', 'sx-axis'), total = el('div', 'sx-total'), key = el('div', 'sx-key'), base = el('div', 'sx-base');
  stage.append(base, ...bars, ...vals, ...chs, axis, total, key);
  chs.forEach((c, k) => put(c, cx(k) - 8, BASE + 8, CW + 16, 40));
  put(base, X0 - 6, BASE, SW + 12, 1.5);

  function columns(hs, labels) {
    stage.classList.remove('is-strip');
    bars.forEach((b, k) => { const h = hs[k] > 0 ? Math.max(hs[k], 2) : 0; put(b, cx(k), BASE - h, CW, h); });
    vals.forEach((v, k) => { v.textContent = labels[k]; v.classList.remove('in'); put(v, cx(k) - 10, BASE - Math.max(hs[k], 0) - 24, CW + 20, 20); v.style.opacity = labels[k] ? 1 : 0; });
    chs.forEach(c => { c.style.opacity = 1; });
    base.style.opacity = 1;
    total.style.opacity = 0; key.style.opacity = 0;
  }
  function strip(eLabel, totalText, keyText) {
    stage.classList.add('is-strip');
    let x = X0;
    bars.forEach((b, k) => { const w = RAISED[k] / TOTAL * SW; put(b, x, SY, w, SH); x += w; });
    vals.forEach((v, k) => { v.style.opacity = k === 0 ? 1 : 0; });
    vals[0].textContent = eLabel; vals[0].classList.add('in');
    put(vals[0], X0, SY + 10, RAISED[0] / TOTAL * SW, 20);
    chs.forEach(c => { c.style.opacity = 0; });
    base.style.opacity = 0;
    total.textContent = totalText; total.style.opacity = 1;
    key.textContent = keyText; key.style.opacity = 1;
  }
  const say = t => { axis.textContent = t; };
  put(axis, 226, 0, 240, 20); put(total, X0, SY - 30, SW, 22); put(key, X0, SY + SH + 10, SW, 20);

  const zero = RAISED.map(() => 0), blank = RAISED.map(() => '');
  player($('#softmax .sx-anim'), [
    { cap: '<b>Scores.</b> The model\'s top 6 scores for the next character. 84 more characters score lower.',
      to: () => { columns([...SCORE.map(s => s * 33), 0], [...SCORE.map(s => s.toFixed(2)), '≤ 1.88']); say('score'); } },
    { cap: '<b>Raise e to each score.</b> Every result is above 0, and a lead grows: 7.43 becomes 1,683, while 3.54 becomes only 34.',
      to: () => { columns(RAISED.map(r => r / RAISED[0] * TOP), RAISED.map(r => Math.round(r).toLocaleString('en-US'))); say('e ^ score'); } },
    { cap: '<b>Add them all up.</b> Laid end to end, all 90 results come to 1,871. “s” alone is 1,683 of it.',
      to: () => { strip('1,683', 'all 90 added up: 1,871', 'the thin pieces: “t” 34 · “␣” 29 · “n” 27 · “d” 25 · “,” 11 · 84 others 62'); say('added up'); }, ms: 1800 },
    { cap: '<b>Divide each by the total.</b> The same line now stands for 100%. “s” gets 1,683 ÷ 1,871 = 89.9%.',
      to: () => { strip('89.9%', '100%', `“t” ${pct(PROB[1])} · “␣” ${pct(PROB[2])} · “n” ${pct(PROB[3])} · “d” ${pct(PROB[4])} · “,” ${pct(PROB[5])} · 84 others ${pct(PROB[6])}`); say('÷ 1,871'); }, ms: 1800 },
    { cap: '<b>Probabilities.</b> Every one above 0%, all adding up to 100%. The top guess is “s”, at 89.9%; the other 89 share the last 10.1%.',
      to: () => { columns(PROB.map(p => p * TOP / PROB[0]), PROB.map(pct)); say('probability'); } },
  ], { reset: () => { columns(zero, blank); say(''); } });

  /* Try it: move the score of "t"; every other score stays as it is */
  const slider = $('#sxSlider'), out = $('#sxVal'), box = $('#sxBars');
  function paint() {
    const x = +slider.value, ri = Math.exp(x), t = TOTAL - RAISED[1] + ri;
    const pe = RAISED[0] / t, pi = ri / t;
    out.textContent = x.toFixed(2);
    setBars(box, [{ label: '“s”', p: pe }, { label: '“t”', p: pi }], 0);
  }
  slider.addEventListener('input', paint);
  paint();
});
