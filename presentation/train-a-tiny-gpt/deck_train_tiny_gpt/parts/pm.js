/* Story slides 11-13: ff (Think), norm (Repeat 5 times), probs (Score). Each slide: a step player (D.player) on real
   numbers copied from tools/story.json or tools/numbers.json (key named beside it), or computed from them by the rule
   the slide states (GELU, LayerNorm, softmax). "t" = trained (step 1,000), "u" = untrained (step 0, seed 1234). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, sv, player } = D;
  const show = c => (c === ' ' ? '␣' : c);
  const num = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const pct = p => (p * 100).toFixed(1) + '%';
  const T = (x, y, text, cls, extra = {}) => sv('text', { x, y, class: cls, ...extra }, text);
  const hide = (nodes, h = true) => nodes.forEach(x => x.classList.toggle('is-hidden', h));
  const radio = (box, pick) => $$('.seg-b', box).forEach(b => b.setAttribute('aria-checked', String(b.dataset.s === pick)));
  // restart a draw-in (stroke-dashoffset 1 -> 0) on SVG paths that carry pathLength="1"
  const drawIn = (svg, paths) => {
    paths.forEach(p => { p.style.transition = 'none'; p.classList.remove('in'); });
    void svg.getBoundingClientRect();
    paths.forEach(p => { p.style.transition = ''; p.classList.add('in'); });
  };
  // the step 0 / step 1,000 switch: pick(which) shows that model's end state
  const modelSwitch = (box, pick) => box.addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) pick(b.dataset.s); });
  // per-model step captions: the player draws the trained ones; setCaps rewrites the list for the model that is picked
  const capsFor = (t, u) => ({ t, u: t.map((c, k) => u[k] ?? c) });
  const setCaps = (fig, caps) => $$('.anim-t', fig).forEach((t, k) => {
    const m = /^\s*<b>(.*?)<\/b>\s*(.*)$/s.exec(caps[k]);
    t.innerHTML = `<b>${m[1]}</b> <span class="anim-d">${m[2]}</span>`;
  });

  /* ================================================================ 10 · Think: widen, switch, narrow, add back */
  {
    const erf = x => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);   // Abramowitz-Stegun 7.1.26
      return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
    const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
    const M = {
      t: { // tools/numbers.json models.step1000.ff_pre_first8_layer1 / ff_act_first8_layer1; tools/story.json step1000.think, stages[1..2]
        pre: [-0.3969, -0.1983, 0.0936, 0.4238, -0.0431, 0.1952, 0.1196, -0.1984],
        act: [-0.1372, -0.0836, 0.0503, 0.2814, -0.0208, 0.1127, 0.0655, -0.0836],
        on: 107,
        before: [0.1011, -0.03166, 0.04255, -0.0461, 0.14205, -0.03749, -0.0526, -0.06689],
        out: [0.20152, 0.31405, 0.08737, 0.21014, -0.08324, 0.60434, -0.23728, 0.28201],
        after: [0.30262, 0.28239, 0.12992, 0.16404, 0.05882, 0.56685, -0.28987, 0.21512],
        p: [0.0733, 0.16833], guess: ['m', 'n'] },
      u: { // the same keys under models.step0 / story.json step0
        pre: [-0.0864, 0.2146, 0.0849, 0.2129, 0.2221, -0.2633, -0.1688, -0.1151],
        act: [-0.0402, 0.1256, 0.0453, 0.1244, 0.1306, -0.1043, -0.0731, -0.0523],
        on: 128,
        before: [-0.04059, -0.04142, 0.01325, 0.0176, 0.04467, -0.04186, 0.03386, -0.044],
        out: [-0.04877, -0.04542, 0.05586, 0.02307, 0.04584, -0.02924, 0.09354, 0.00361],
        after: [-0.08935, -0.08683, 0.06911, 0.04067, 0.09051, -0.0711, 0.1274, -0.0404],
        p: [0.01161, 0.01128], guess: ['L', 'j'] },
    };
    let which = 't';
    const svg = sv('svg', { viewBox: '0 0 540 392' });
    // the size row: 128 -> 512 -> 128, + the e's numbers (block widths to scale: 40 px per 128 numbers)
    const blk = (x, w) => sv('rect', { class: 'tk-blk', x, y: 22, width: w, height: 22, rx: 4 });
    const A = blk(0, 40), B = blk(104, 160), C = blk(336, 40), R = blk(440, 40);
    const lA = T(0, 64, '128, tidied', 'pm-t tk-bl'), lB = T(184, 64, '512 sums', 'pm-t tk-bl', { 'text-anchor': 'middle' });
    const lC = T(356, 64, '128 sums', 'pm-t tk-bl', { 'text-anchor': 'middle' }), lR = T(460, 64, 'the e’s 128', 'pm-t tk-bl', { 'text-anchor': 'middle' });
    const plus = T(408, 40, '+', 'tk-plus', { 'text-anchor': 'middle' });
    const mid = { 'text-anchor': 'middle' };
    svg.append(A, B, C, R, lA, lB, lC, lR, plus, T(72, 14, 'widen', 'pm-m', mid), T(72, 38, '→', 'pm-m', mid),
      T(300, 14, 'narrow', 'pm-m', mid), T(300, 38, '→', 'pm-m', mid), T(424, 14, 'add back', 'pm-m', mid));
    // the switch chart: x = number going in (−1 to 1), y = coming out (−0.4 to 1)
    const X = v => 34 + (v + 1) / 2 * 256, Y = v => 262 - (v + 0.4) / 1.4 * 150;
    svg.append(T(0, 100, 'THE SWITCH (GELU)', 'pm-k'));
    [-1, 0, 1].forEach(v => svg.append(sv('line', { class: v ? 'pm-grid-l' : 'pm-axis', x1: X(v), x2: X(v), y1: 112, y2: 262 }), T(X(v), 280, num(v, 0), 'pm-m', mid)));
    [0, 0.5, 1].forEach(v => svg.append(sv('line', { class: v ? 'pm-grid-l' : 'pm-axis', x1: 34, x2: 290, y1: Y(v), y2: Y(v) }), T(28, Y(v) + 4, v === 0.5 ? '0.5' : num(v, 0), 'pm-m', { 'text-anchor': 'end' })));
    svg.append(T(162, 298, 'number going in → coming out', 'pm-m', mid));
    const same = sv('line', { class: 'tk-same', x1: X(-0.4), y1: Y(-0.4), x2: X(1), y2: Y(1) });
    const sameT = T(X(-0.95), Y(0.86), 'dashed: unchanged', 'pm-m');
    const dotsT = T(X(-0.95), Y(0.86) + 18, 'dots: 8 of the 512 sums', 'pm-g pm-halo');
    const pts = [];
    for (let v = -1; v <= 1.0001; v += 0.04) pts.push(`${X(v).toFixed(1)},${Y(gelu(v)).toFixed(1)}`);
    const curve = sv('polyline', { class: 'tk-curve', points: pts.join(' '), pathLength: 1 });
    const dots = M.t.pre.map(() => sv('circle', { class: 'tk-dot', r: 6 }));
    const head = T(0, 322, '', 'pm-m');
    const dlHi = T(0, 0, '', 'pm-g pm-halo'), dlLo = T(0, 0, '', 'pm-g pm-halo');
    svg.append(same, sameT, dotsT, curve, ...dots, dlHi, dlLo);
    // right panel: how many of the 512 are switched on, then the effect on the guess
    const onK = T(330, 100, 'SWITCHED ON', 'pm-k'), onN = T(330, 132, '', 'pm-big');
    const onBg = sv('rect', { class: 'tk-on-bg', x: 330, y: 144, width: 210, height: 12, rx: 6 });
    const onBar = sv('rect', { class: 'tk-on', x: 330, y: 144, height: 12, rx: 6 });
    const onM = T(330, 178, 'above 0.1 (our count cut-off)', 'pm-m');
    const onG = [onK, onN, onBg, onBar, onM];
    const chK = T(330, 216, 'CHANCE OF “s”', 'pm-k'), chM = T(330, 234, 'if it scored the e now', 'pm-m');
    const chN = T(330, 266, '', 'pm-big g'), chG = T(330, 290, '', 'pm-t');
    const chGrp = [chK, chM, chN, chG];
    svg.append(...onG, ...chGrp);
    // the add back: the first 8 of the e's 128 numbers
        svg.append(head);
    const rowY = [344, 366, 388], rowL = ['e’s numbers', '+ think', '= new'];
    const rows = rowY.map((y, r) => {
      const g = sv('g', { class: 'tk-row' });
      g.append(T(0, y, rowL[r], r === 2 ? 'tk-new' : 'pm-t'));
      const cells = Array.from({ length: 8 }, (_, i) => T(116 + 53 * (i + 1), y, '', r === 2 ? 'tk-new' : 'pm-t', { 'text-anchor': 'end' }));
      g.append(...cells);
      svg.append(g);
      return { g, cells };
    });
    $('#ffStage').append(svg);

    function fill() {                                  // put the chosen model's numbers in
      const m = M[which];
      dots.forEach((d, i) => { d.setAttribute('cx', X(m.pre[i])); d.setAttribute('cy', Y(m.act[i])); });
      const hi = m.pre.indexOf(Math.max(...m.pre)), lo = m.pre.indexOf(Math.min(...m.pre));
      Object.assign(dlHi, { textContent: `${num(m.pre[hi], 3)} → ${num(m.act[hi], 3)}` });
      dlHi.setAttribute('x', X(m.pre[hi]) - 10); dlHi.setAttribute('y', Y(m.act[hi]) - 10); dlHi.setAttribute('text-anchor', 'end');
      Object.assign(dlLo, { textContent: `${num(m.pre[lo], 3)} → ${num(m.act[lo], 3)}` });
      dlLo.setAttribute('x', X(m.pre[lo]) - 6); dlLo.setAttribute('y', Y(m.act[lo]) + 24);
      onN.textContent = `${m.on} of 512`;
      onBar.setAttribute('width', 210 * m.on / 512);
      chN.textContent = `${pct(m.p[0])} → ${pct(m.p[1])}`;
      chG.textContent = `top guess “${m.guess[0]}” → “${m.guess[1]}”`;
      head.textContent = `${which === 't' ? 'trained' : 'untrained'}: the first 8 of the e’s 128 numbers (120 more)`;
      [m.before, m.out, m.after].forEach((v, r) => rows[r].cells.forEach((c, i) => { c.textContent = num(v[i], 3); }));
    }
    const lit = (...on) => [[A, lA], [B, lB], [C, lC], [R, lR]].forEach((g, k) => g.forEach(x => x.classList.toggle('lit', on.includes(k))));
    const onLine = yes => dots.forEach((c, i) => { const m = M[which]; c.style.transform = yes ? `translateY(${Y(m.pre[i]) - Y(m.act[i])}px)` : ''; });
    const switched = () => { drawIn(svg, [curve]); hide([same, sameT, dotsT, ...dots], false); onLine(false); hide([dlHi, dlLo, ...onG], false); onBar.style.transform = 'scaleX(1)'; };
    const CAPS = capsFor([
      '<b>A tidied copy.</b> Start from the e’s 128 numbers (first 8 below). The weighted sums get a tidied copy of them (slide 7 shows how).',
      '<b>Widen: 512 weighted sums.</b> Each has its own 128 weights and a bias. A sum comes out big and positive only when the e’s numbers line up with its weights: each tests for one combination.',
      '<b>The switch.</b> Big positive numbers pass almost whole; negative ones shrink toward 0. So mainly the combinations found get through: 107 of the 512 come out above 0.1 (0.1 is only our cut-off for counting; the model itself has none).',
      '<b>Narrow: 128 weighted sums.</b> Each: 512 weights + a bias. Widen + narrow: 131,712 weights a layer (+256 for its tidy-up = 131,968, slide 5); × 5 = 658,560, almost two thirds of the model.',
      '<b>Add back.</b> The 128 results are added to the e’s numbers, number by number. The e’s numbers are never replaced, only added to.',
      '<b>The effect.</b> If the model scored the “e” now, “s” would go from 7.3% to 16.8%, and the top guess from “m” to “n”.',
    ], [, ,
      '<b>The switch.</b> Big positive numbers pass almost whole; negative ones shrink toward 0. Untrained, 128 of 512 come out above 0.1, but the weights are random, so what gets through is no help.',
      , ,
      '<b>The effect.</b> Untrained, the same think moves “s” from 1.2% to 1.1%: random weights do not help the guess.',
    ]);
    const fig = $('#ff .tk-anim');
    const pl = player(fig, [
      { cap: CAPS.t[0], to: () => { lit(0); hide([head, rows[0].g], false); } },
      { cap: CAPS.t[1], to: () => { B.style.transform = 'scaleX(1)'; lit(1); } },
      { cap: CAPS.t[2], to: switched,
        run: async ({ ok }) => { drawIn(svg, [curve]); hide([same, sameT, dotsT], false); if (!await ok(1000)) return; onLine(true); hide(dots, false); if (!await ok(700)) return; switched(); await ok(1600); } },
      { cap: CAPS.t[3], to: () => { lit(2); hide([rows[1].g], false); } },
      { cap: CAPS.t[4], to: () => { lit(2, 3); hide([plus, rows[2].g], false); } },
      { cap: CAPS.t[5], to: () => { hide(chGrp, false); }, ms: 2000 },
    ], { reset: () => {
      fill(); lit(); B.style.transform = 'scaleX(0.25)';
      curve.style.transition = 'none'; curve.classList.remove('in');
      onBar.style.transform = 'scaleX(0)'; onLine(true);
      hide([same, sameT, dotsT, ...dots, dlHi, dlLo, ...onG, ...chGrp, plus, head, ...rows.map(r => r.g)]);
    } });
    modelSwitch($('#tkPick'), s => { which = s; radio($('#tkPick'), s); setCaps(fig, CAPS[s]); pl.stop(); pl.jump(5); });
  }

  /* ================================================================ 11 · Repeat 5 times: the chance of "s" after every step */
  {
    // tools/story.json step1000.stages / step0.stages: p_s (chance of "s") and top3[0] (top guess) after each of the 11 stages
    const PT = [0.01945, 0.0733, 0.16833, 0.12952, 0.12587, 0.20932, 0.67859, 0.62814, 0.79538, 0.80366, 0.89934];
    const GT = ['a', 'm', 'n', 'd', 'd', 's', 's', 's', 's', 's', 's'];
    const PU = [0.01025, 0.01161, 0.01128, 0.01139, 0.00995, 0.00816, 0.00958, 0.00947, 0.01139, 0.01134, 0.01049];
    const L = 76, W = 42.18, Y0 = 250, PX = 2.16;      // plot left, slot width, 0% line, px per 1%
    const cx = i => L + W * (i + 0.5), Y = p => Y0 - p * 100 * PX;
    const svg = sv('svg', { viewBox: '0 0 540 392' });
    const mid = { 'text-anchor': 'middle' };
    // legend
    svg.append(sv('rect', { class: 'ly-bar ly-key', x: 0, y: 2, width: 14, height: 14, rx: 3 }), T(20, 14, 'trained (step 1,000)', 'pm-t'),
      sv('rect', { class: 'ly-bar ly-key top', x: 196, y: 2, width: 14, height: 14, rx: 3 }), T(216, 14, '“s” on top', 'pm-t'));
    const keyU = [sv('line', { class: 'ly-u', x1: 322, x2: 348, y1: 9, y2: 9 }), T(354, 14, 'untrained (step 0)', 'pm-t')];
    svg.append(...keyU);
    // layer bands, gridlines, axis
    const bands = [1, 2, 3, 4, 5].map(l => sv('rect', { class: 'ly-band', x: L + W * (2 * l - 1) + 2, y: 30, width: 2 * W - 4, height: 296, rx: 8 }));
    svg.append(...bands);
    [0, 0.25, 0.5, 0.75, 1].forEach(p => svg.append(sv('line', { class: p ? 'pm-grid-l' : 'pm-axis', x1: L, x2: 540, y1: Y(p), y2: Y(p) }), T(L - 8, Y(p) + 4, Math.round(p * 100) + '%', 'pm-m', { 'text-anchor': 'end' })));
    const bars = PT.map((_, i) => sv('rect', { class: 'ly-bar', x: cx(i) - 11, width: 22, rx: 3 }));
    const vals = PT.map((p, i) => T(cx(i), Y(p) - 6, (p * 100).toFixed(1), 'pm-t', mid));   // in %, as the axis
    const guess = GT.map((g, i) => T(cx(i), 272, `“${g}”`, 'pm-t ly-guess' + (g === 's' ? ' top' : ''), mid));
    const names = PT.map((_, i) => T(cx(i), 294, i ? (i % 2 ? 'look' : 'think') : 'start', 'pm-m', mid));
    const layers = [1, 2, 3, 4, 5].map(l => T(L + W * 2 * l, 316, `layer ${l}`, 'pm-t', mid));
    svg.append(...bars, ...vals, ...guess, ...names, ...layers, T(0, 272, 'top guess', 'pm-m'), T(0, 294, 'after', 'pm-m'));
    // untrained: a dashed line at about 1%
    const uLine = sv('polyline', { class: 'ly-u', points: PU.map((p, i) => `${cx(i)},${Y(p)}`).join(' ') });
    const uDots = PU.map((p, i) => sv('circle', { class: 'ly-ud', cx: cx(i), cy: Y(p), r: 3 }));
    svg.append(uLine, ...uDots);
    // the note in the empty upper left
    const say1 = T(L + 16, 114, '', 'pm-g'), say2 = T(L + 16, 134, '', 'pm-t');   // between the 75% and 50% lines
    svg.append(say1, say2);
    // under the chart: what a bar means
    svg.append(T(0, 348, 'bar = the chance of “s” if the model scored the e’s', 'pm-m'), T(0, 368, 'numbers right after that stage (the scoring of slide 13)', 'pm-m'));
    $('#lyStage').append(svg);
    const up = (...ks) => ks.forEach(i => { Object.assign(bars[i].style, { y: Y(PT[i]) + 'px', height: (PT[i] * 100 * PX) + 'px' }); bars[i].classList.toggle('top', GT[i] === 's'); hide([vals[i], guess[i]], false); });
    const band = l => bands.forEach((b, k) => b.classList.toggle('now', k + 1 === l));
    const say = (a, b) => { say1.textContent = a; say2.textContent = b; };
    player($('#norm .ly-anim'), [
      { cap: '<b>Start numbers.</b> Each bar: how sure of “s” the model would be if it scored the e’s numbers right after that stage. Start: 1.9%; top guess “a”.',
        to: () => { up(0); say('start numbers: 1.9%', 'they know only “e” and its place'); } },
      { cap: '<b>Layer 1.</b> A layer is one round: tidy-up, look back, tidy-up, think. Look back: 7.3%. Think: 16.8%. “s” is third; “n” leads.',
        to: () => { up(1, 2); band(1); say('layer 1: 1.9% → 16.8%', 'top guess “n”, “s” third'); } },
      { cap: '<b>Layer 2: a dip.</b> 13.0%, then 12.6%; top guess “d”. Not every stage lifts “s”: training only judges the final guess.',
        to: () => { up(3, 4); band(2); say('layer 2: 13.0%, 12.6%', 'top guess “d”'); } },
      { cap: '<b>Layer 3: “s” on top.</b> After its look back, “s” is the top guess for the first time (20.9%). After its think: 67.9%.',
        to: () => { up(5, 6); band(3); say('layer 3: “s” on top', '20.9%, then 67.9%'); }, ms: 1800 },
      { cap: '<b>Layers 4 and 5.</b> 62.8% and 79.5%, then 80.4% and 89.9%: the final answer. Each layer has its own 198,272 weights (66,304 look back + 131,968 think, slide 5).',
        to: () => { up(7, 8, 9, 10); band(5); say('after 5 layers: 89.9%', 'from 1.9% at the start'); } },
      { cap: '<b>Untrained: flat.</b> The same 11 stages with the random starting weights (step 0): 0.8% to 1.2% at every stage. Nothing builds up.',
        to: () => { band(0); hide([uLine, ...uDots, ...keyU], false); say('untrained: about 1%', '0.8% to 1.2% at all 11 stages'); }, ms: 2000 },
    ], { reset: () => {
      bars.forEach(b => { Object.assign(b.style, { y: Y0 + 'px', height: '0px' }); b.classList.remove('top'); });
      hide([...vals, ...guess, uLine, ...uDots, ...keyU]); band(0); say('', '');
    } });

    // the tidy-up picture: the first 8 of the e's start numbers, going in and tidied (tools/numbers.json models.step1000.layernorm)
    const IN = [-0.0102, -0.005, -0.005, -0.022, 0.0569, -0.0474, 0.0386, 0.0238];
    const OUT = [-0.2749, -0.1711, -0.1633, -0.5495, 1.3084, -1.1215, 0.8818, 0.5604];
    const pic = sv('svg', { viewBox: '0 0 500 76' });
    const PXl = v => 300 + v * 120;                        // −1.5 .. 1.5 over 120 .. 480
    [-1, 0, 1].forEach(v => pic.append(sv('line', { class: v ? 'pm-grid-l' : 'pm-axis', x1: PXl(v), x2: PXl(v), y1: 4, y2: 58 }), T(PXl(v), 74, num(v, 0), 'pm-m', { 'text-anchor': 'middle' })));
    [[14, 'going in'], [46, 'tidied']].forEach(([y, t]) => pic.append(sv('line', { class: 'pm-grid-l', x1: 120, x2: 480, y1: y, y2: y }), T(0, y + 5, t, 'pm-t')));
    IN.forEach(v => pic.append(sv('circle', { class: 'ln-dot', cx: PXl(v), cy: 14, r: 4 })));
    OUT.forEach(v => pic.append(sv('circle', { class: 'ln-dot out', cx: PXl(v), cy: 46, r: 5 })));
    pic.append(T(PXl(0.1) + 4, 19, '−0.05 to 0.06', 'pm-m ln-lab'));
    $('#lnPic').append(pic);
  }

  /* ================================================================ 12 · Score: 90 weighted sums, then softmax */
  {
    // tools/numbers.json: models.<step>.all_scores_top10 (scores) and models.<step>.top10 (probabilities);
    // the untrained "s" row: models.step0.score_answer.total, p_answer, rank_answer
    const PR = {
      t: [['s', 7.4284, 0.89934], ['t', 3.5376, 0.01837], [' ', 3.3591, 0.01537], ['n', 3.3026, 0.01452], ['d', 3.2080, 0.01321],
        [',', 2.3954, 0.00586], ['i', 1.8800, 0.00350], ['r', 1.8444, 0.00338], ['e', 1.8339, 0.00334], ['a', 1.5694, 0.00257]],
      u: [['L', 0.6500, 0.02018], ['J', 0.5019, 0.0174], ['j', 0.4453, 0.01644], ['Q', 0.4244, 0.0161], ['F', 0.4002, 0.01572],
        ['"', 0.3572, 0.01506], ['8', 0.3542, 0.01501], ['1', 0.3355, 0.01473], ['0', 0.3143, 0.01442], ['~', 0.3091, 0.01435],
        ['s', -0.00374, 0.010494]],
    };
    const rest = k => (1 - PR[k].reduce((a, r) => a + r[2], 0)) * 100;   // what the characters not listed share
    const MORE = {
      t: `… 80 more characters share the last ${rest('t').toFixed(1)}% · ␣ = space`,
      u: `“s” is rank 51 of 90 · 79 more characters share the last ${rest('u').toFixed(1)}%`,
    };
    const CAP = {
      t: 'Trained: “s” has by far the biggest score (7.43), so softmax gives it <b>89.9%</b>, rank 1. Bars run from 0% to 100%.',
      u: 'Untrained: every score is close to 0, so every character gets close to 1/90 = 1.1%. “s” gets 1.0%.',
    };
    const rows = $('#prRows'), chips = $$('#probs .pr-chip');
    const lis = PR.u.map(() => {
      const li = el('li');
      const t = el('span', 'pr-t'); t.append(el('span', 'pr-f'));
      li.append(el('span', 'pr-c'), el('span', 'pr-s'), t, el('span', 'pr-p'));
      rows.append(li);
      return li;
    });
    let which = 't';
    function render(phase) {                     // 0: characters only, 1: + scores, 2: + probabilities
      lis.forEach((li, i) => {
        const r = PR[which][i];
        li.hidden = !r;
        if (!r) return;
        const [c, s, p] = r;
        li.children[0].textContent = `“${show(c)}”`;
        li.children[1].textContent = num(s, Math.abs(s) < 0.005 ? 3 : 2);
        li.children[1].style.opacity = phase >= 1 ? 1 : 0;
        li.children[3].textContent = pct(p);
        li.children[3].style.opacity = phase >= 2 ? 1 : 0;
        li.children[2].firstChild.style.setProperty('--w', phase >= 2 ? p : 0);
        li.classList.toggle('is-ans', phase >= 2 && c === 's');
        li.classList.toggle('is-sep', i === 10);
      });
      chips.forEach(ch => ch.classList.toggle('lit', +ch.dataset.k <= phase + 1));
      $('#prMore').textContent = phase >= 2 ? MORE[which] : '';
      $('#prCap').innerHTML = phase >= 2 ? CAP[which] : '';
      radio($('#prPick'), which);
    }
    const CAPS = capsFor([
      '<b>One last tidy-up.</b> After layer 5, the e’s 128 numbers get one last tidy-up, with its own scale and shift weights.',
      '<b>90 weighted sums: scores.</b> Each possible next character has its own 128 weights and a bias; its weighted sum is its score. Top 10 shown; “s” leads with 7.43.',
      '<b>Softmax: probabilities.</b> As on slide 10: raise 2.718 to each score, divide by the total. All 90 add up to 100%; “s” gets 89.9%, the guess.',
    ], [,
      '<b>90 weighted sums: scores.</b> Each possible next character has its own 128 weights and a bias. Untrained, every score is close to 0: the top, “L”, has 0.65; “s” has −0.004.',
      '<b>Softmax: probabilities.</b> As on slide 10: raise 2.718 to each score, divide by the total. Near-equal scores give near-equal shares, about 1.1% each; “s” gets 1.0%, rank 51.',
    ]);
    const fig = $('#probs .pr-anim');
    const pl = player(fig, [
      { cap: CAPS.t[0], to: () => render(0) },
      { cap: CAPS.t[1], to: () => render(1), ms: 1800 },
      { cap: CAPS.t[2], to: () => render(2), ms: 1800 },
    ], { reset: () => { render(0); chips.forEach(ch => ch.classList.remove('lit')); } });
    modelSwitch($('#prPick'), s => {
      pl.stop(); pl.jump(2); which = s; setCaps(fig, CAPS[s]);
      lis.forEach(li => li.children[2].firstChild.style.setProperty('--w', 0));
      render(1);
      requestAnimationFrame(() => requestAnimationFrame(() => render(2)));
    });
  }
});
