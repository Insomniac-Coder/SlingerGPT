/* Part 2: slides 8, 10-12 (norm, attention, ff, probs); the Softmax slide (9) lives in p2_sx.js.
   Each slide: a step player (D.player) on real numbers, copied from tools/numbers.json or tools/line.json (key named
   beside it), or computed from them by the rule the slide states (LayerNorm, softmax, GELU). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, sv, clamp, player } = D;
  const EX = 'Trane Technologie';                            // tools/numbers.json: example.text
  const show = c => (c === ' ' ? '␣' : c === '\n' ? '⏎' : c);
  const num = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const pct = p => (p >= 0.1 ? Math.round(p * 100) : (p * 100).toFixed(1)) + '%';
  const radio = (box, attr, pick) => $$('.seg-b', box).forEach(b => b.setAttribute('aria-checked', String(b.dataset[attr] === pick)));
  const put = (n, x, y, w, h) => Object.assign(n.style, { left: x + 'px', top: y + 'px', ...(w != null && { width: w + 'px' }), ...(h != null && { height: h + 'px' }) });
  const T = (x, y, text, cls, extra = {}) => sv('text', { x, y, class: cls, ...extra }, text);
  // restart a draw-in (stroke-dashoffset 1 -> 0) on SVG paths that carry pathLength="1"
  const drawIn = (svg, paths) => {
    paths.forEach(p => { p.style.transition = 'none'; p.classList.remove('in'); });
    void svg.getBoundingClientRect();
    paths.forEach(p => { p.style.transition = ''; p.classList.add('in'); });
  };

  /* ================================================================ 8 · LayerNorm: 8 numbers, one lane each */
  {
    const stage = $('#nmStage');
    // tools/numbers.json: models.step1000.layernorm (input_first8, mean, spread, scale_first8, shift_first8, output_first8)
    const IN = [-0.0102, -0.0050, -0.0050, -0.0220, 0.0569, -0.0474, 0.0386, 0.0238];
    const OUT = [-0.2749, -0.1711, -0.1633, -0.5495, 1.3084, -1.1215, 0.8818, 0.5604];
    const AVG = 0.00103, SPREAD = 0.04243;
    const MID = IN.map(x => x - AVG), DIV = MID.map(x => x / SPREAD);
    const lo = -1.6, hi = 1.6, L = 20, R = 380, X = v => L + (v - lo) / (hi - lo) * (R - L);
    const lane = k => 66 + k * 38, TOP = 46, BOT = 352;
    const say = el('div', 'nm-say'), vh = el('div', 'nm-vh', 'VALUE');
    const band = el('div', 'nm-band'), avg = el('div', 'nm-avg'), axis = el('div', 'nm-axis');
    put(say, 0, 0); put(vh, 398, 22, 82, 20); put(axis, 10, BOT, 376, null);
    const ticks = [-1, 0, 1].flatMap(v => {
      const t = el('div', 'nm-tick' + (v === 0 ? ' zero' : '')), l = el('div', 'nm-tl', num(v, 0));
      put(t, X(v), TOP, null, BOT - TOP); put(l, X(v), BOT + 6);
      return [t, l];
    });
    const lanes = IN.map((_, k) => { const n = el('div', 'nm-lane'); put(n, 10, lane(k), 376, null); return n; });
    const dots = IN.map(() => el('div', 'nm-dot')), vals = IN.map(() => el('div', 'nm-val'));
    vals.forEach((v, k) => put(v, 398, lane(k) - 10, 82, 20));
    const foot = el('div', 'nm-tl', 'one row per number · the first 8 of 128');
    put(foot, 10, BOT + 34); foot.style.width = '400px'; foot.style.marginLeft = '0'; foot.style.textAlign = 'left';
    stage.append(say, vh, ...ticks, axis, band, avg, ...lanes, ...dots, ...vals, foot);
    const spot = (xs, d, out = false) => {
      dots.forEach((n, k) => { put(n, X(xs[k]), lane(k)); n.style.opacity = 1; n.classList.toggle('out', out); });
      vals.forEach((n, k) => { n.textContent = num(xs[k], d); n.classList.toggle('out', out); });
    };
    const bandAt = (c, s) => { put(band, X(c - s), TOP, X(c + s) - X(c - s), BOT - TOP); band.style.opacity = 1; put(avg, X(c), TOP, null, BOT - TOP); avg.style.opacity = 1; };
    const tell = h => { say.innerHTML = h; };
    player($('#norm .nm-anim'), [
      { cap: '<b>Bunched near 0.</b> The first 8 of the last “e”’s 128 running numbers going into layer 1: all between −0.05 and +0.06.',
        to: () => { spot(IN, 4); tell('the numbers going in'); } },
      { cap: '<b>Find average and spread.</b> The average of all 128 is 0.00103. The spread, how far they typically sit from it, is 0.042 (shaded).',
        to: () => { bandAt(AVG, SPREAD); tell('line: average 0.00103 · shaded: 1 spread either side'); } },
      { cap: '<b>Subtract the average.</b> Every number moves by −0.00103: a tiny move, as the average was already near 0. Now it is exactly 0.',
        to: () => { spot(MID, 4); bandAt(0, SPREAD); tell('− average: the average is now <b>0</b>'); } },
      { cap: '<b>Divide by the spread.</b> Each number ÷ 0.04243. The shaded band stretches to 1 either side, and the numbers spread out: the first, −0.0112, becomes −0.265.',
        to: () => { spot(DIV, 3); bandAt(0, 1); tell('÷ spread: the spread is now <b>1</b>'); }, ms: 1800 },
      { cap: '<b>Scale and shift.</b> Each place has 2 learned weights. The first: −0.265 × 0.9801 − 0.0149 = −0.275. Out comes a steady-sized row.',
        to: () => { spot(OUT, 3, true); tell('× scale + shift: <b>out</b>'); } },
    ], { reset: () => {
      dots.forEach((n, k) => { put(n, X(0), lane(k)); n.style.opacity = 0; n.classList.remove('out'); });
      vals.forEach(n => { n.textContent = ''; n.classList.remove('out'); });
      put(band, X(0), TOP, 0, BOT - TOP); band.style.opacity = 0; put(avg, X(0), TOP, null, BOT - TOP); avg.style.opacity = 0;
      tell('');
    } });
  }

  /* ================================================================ 10 · Attention: question, labels, shares, contents */
  {
    const stage = $('#atStage');
    // tools/numbers.json: models.step1000.attention[layer][head].shares, at the last place (16, the last "e"); 5 layers x 4 heads
    const SH = [[[0.0044,0.0011,0.0082,0.0022,0.0019,0.0143,0.01,0.0037,0.0043,0.0193,0.0101,0.0734,0.0418,0.2249,0.0913,0.3697,0.1192],[0.0019,0.0043,0.0116,0.0021,0.0021,0.0016,0.0022,0.0004,0.0007,0.0027,0.003,0.0055,0.0194,0.0321,0.1432,0.6916,0.0756],[0.0196,0.0011,0.0007,0.0006,0.0007,0.0024,0.0197,0.0006,0.0105,0.0004,0.0019,0.0223,0.0209,0.1063,0.59,0.1219,0.0802],[0.0098,0.0047,0.0137,0.0063,0.0014,0.0133,0.0116,0.0011,0.005,0.0085,0.0154,0.0432,0.0768,0.1546,0.373,0.1748,0.0868]],
      [[0.0025,0.0001,0.0006,0.0001,0.0016,0.0,0.0089,0.0023,0.0012,0.0005,0.0016,0.0618,0.0602,0.4108,0.3984,0.0307,0.0187],[0.0011,0.0004,0.0044,0.0,0.0008,0.0,0.0007,0.0014,0.0002,0.002,0.0037,0.0247,0.0157,0.0656,0.0062,0.8324,0.0407],[0.0051,0.0013,0.0095,0.0002,0.0018,0.0008,0.0157,0.0068,0.0063,0.0404,0.0174,0.3508,0.1405,0.1298,0.0729,0.1799,0.0207],[0.0028,0.0017,0.0027,0.0001,0.0006,0.0,0.006,0.0021,0.0072,0.0221,0.0056,0.0041,0.2367,0.0056,0.42,0.2001,0.0826]],
      [[0.0008,0.0,0.0002,0.0,0.0002,0.0001,0.0035,0.005,0.0012,0.0006,0.001,0.0118,0.0107,0.0447,0.5803,0.0764,0.2635],[0.0001,0.0,0.0,0.0,0.0,0.0,0.0,0.0005,0.0003,0.0001,0.0001,0.0053,0.0105,0.0022,0.1598,0.457,0.3641],[0.0041,0.0016,0.001,0.0003,0.0025,0.0,0.0697,0.0138,0.0064,0.0046,0.0078,0.0972,0.0546,0.0588,0.4917,0.1194,0.0668],[0.0028,0.0015,0.0041,0.0042,0.0037,0.0002,0.0085,0.0573,0.0182,0.0511,0.0067,0.0507,0.0598,0.0445,0.3655,0.2736,0.0474]],
      [[0.0132,0.0032,0.0002,0.0001,0.0154,0.006,0.0894,0.0403,0.0112,0.0039,0.0073,0.0497,0.0067,0.103,0.0549,0.49,0.1055],[0.0002,0.0006,0.003,0.0004,0.0006,0.0,0.0001,0.0008,0.0136,0.0029,0.0001,0.0175,0.0184,0.025,0.0294,0.84,0.0475],[0.0001,0.0001,0.0012,0.0,0.0045,0.0,0.0,0.0066,0.0001,0.0189,0.0021,0.1268,0.0107,0.1562,0.0615,0.0762,0.535],[0.0005,0.0009,0.0337,0.0056,0.0232,0.0,0.0007,0.0027,0.0101,0.012,0.0082,0.0547,0.1893,0.0768,0.1227,0.2468,0.2122]],
      [[0.0076,0.0121,0.0122,0.0316,0.1082,0.0001,0.0004,0.0633,0.1475,0.149,0.0267,0.0871,0.1638,0.0058,0.0723,0.0156,0.0967],[0.0028,0.0141,0.0134,0.0318,0.1313,0.0069,0.0067,0.0051,0.0078,0.1325,0.204,0.091,0.2197,0.0175,0.0319,0.0313,0.0523],[0.0086,0.0157,0.0887,0.0521,0.1319,0.0537,0.0073,0.0436,0.0191,0.1101,0.0159,0.1319,0.0804,0.0383,0.0423,0.0608,0.0996],[0.0012,0.0085,0.0058,0.0095,0.0066,0.0013,0.0001,0.0098,0.0757,0.0077,0.0267,0.2517,0.337,0.147,0.0451,0.0182,0.0481]]];
    // tools/numbers.json: models.step1000.attention[0][1].scores (layer 1, head 2) at the last place
    const SC = [-4.148,-3.324,-2.333,-4.033,-4.055,-4.298,-3.995,-5.583,-5.128,-3.774,-3.699,-3.077,-1.813,-1.312,0.183,1.758,-0.455];
    // tools/line.json: example_attention[0][1][10]: layer 1, head 2, the "n" at place 10 (it sees places 0-10 only)
    const ROW10 = [0.003,0.004,0.002,0.001,0.003,0.003,0.016,0.024,0.018,0.876,0.05];
    const n = EX.length, cw = 476 / n, cx = i => 12 + cw * (i + 0.5);
    const Y0 = 275, YS = 80, PS = 28, PP = 218, BY = 54;   // share and score baselines (scores here run −5.58 to 1.76), px per score unit, px per 100% share, mix box bottom
    const svg = sv('svg', { viewBox: '0 0 500 360' });
    const say = T(0, 14, '', 'at-say');
    const zero = sv('line', { class: 'at-zero', x1: 6, x2: 494, y1: YS, y2: YS });
    const tiles = [], chs = [], bars = [], flows = [];
    for (let i = 0; i < n; i++) {
      tiles.push(sv('rect', { class: 'at-tile', x: cx(i) - 10, y: 326, width: 20, height: 26, rx: 5 }));
      chs.push(T(cx(i), 345, show(EX[i]), 'at-ch', { 'text-anchor': 'middle' }));
      bars.push(sv('rect', { class: 'at-bar', x: cx(i) - 7, width: 14, rx: 2 }));
      flows.push(sv('path', { class: 'at-arc', pathLength: 1 }));
    }
    const tops = [0, 1, 2].map(() => T(0, 0, '', 'at-bv', { 'text-anchor': 'middle' }));
    const q = T(cx(n - 1) + 10, 316, 'question', 'at-q', { 'text-anchor': 'end' });
    const hid = T(500, 316, 'hidden', 'at-hid', { 'text-anchor': 'end' });
    const what = T(cx(0) - 10, 316, '', 'at-what', { 'text-anchor': 'start' });   // names the tiles: labels, then contents
    const box = sv('rect', { class: 'at-box', x: 330, y: BY - 30, width: 170, height: 30, rx: 8 });
    const boxT = T(415, BY - 10, '', 'at-boxt', { 'text-anchor': 'middle' });
    svg.append(say, zero, ...flows, ...bars, ...tops, box, boxT, ...tiles, ...chs, q, hid, what);
    stage.append(svg);
    const tell = t => { say.textContent = t; };
    const hide = (nodes, h = true) => nodes.forEach(x => x.classList.toggle('is-hidden', h));
    function looks(asker = n - 1, later = false) {        // which tile asks, and whether later characters are greyed
      tiles.forEach((t, i) => { t.classList.toggle('ask', i === asker); t.classList.toggle('later', later && i > asker); });
      chs.forEach((c, i) => { c.classList.toggle('ask', i === asker); c.classList.toggle('later', later && i > asker); });
      hide([hid], !later);
    }
    const barH = (v, isScore) => Math.abs(v) * (isScore ? PS : PP);
    function barsTo(vals, isScore) {
      const top3 = vals.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3), base = isScore ? YS : Y0;
      bars.forEach((b, i) => {
        const v = vals[i] ?? 0, h = barH(v, isScore), y = v >= 0 ? base - h : base;
        Object.assign(b.style, { y: y + 'px', height: (i < vals.length ? Math.max(h, 0.5) : 0) + 'px' });
        b.classList.toggle('top', top3[0][1] === i);
      });
      // label the tallest 3 (shares under 5% stay unlabelled); a label leans away from a neighbour whose bar reaches
      // further on its side (above 0: taller; below 0: deeper), stays inside the picture, and moves off a clash
      const placed = [];
      top3.forEach(([v, i], k) => {
        const t = tops[k], neg = v < 0, far = j => j >= 0 && j < vals.length && (neg ? vals[j] < v : vals[j] > v);
        if (!isScore && k > 0 && v < 0.05) { hide([t]); return; }
        const text = isScore ? num(v, 2) : pct(v), w = 8 * text.length;
        let anchor = far(i - 1) && !far(i + 1) ? 'start' : far(i + 1) && !far(i - 1) ? 'end' : 'middle';
        let x = cx(i) + (anchor === 'start' ? -6 : anchor === 'end' ? 6 : 0);
        if ((anchor === 'start' ? x + w : anchor === 'middle' ? x + w / 2 : x) > 498) { anchor = 'end'; x = 498; }
        const x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
        let y = neg ? base + barH(v, isScore) + 16 : base - barH(v, isScore) - 6;
        while (placed.some(([a0, a1, ay]) => x0 < a1 && x0 + w > a0 && Math.abs(y - ay) < 16)) y += neg ? 16 : -16;
        placed.push([x0, x0 + w, y]);
        Object.assign(t, { textContent: text });
        t.setAttribute('x', x); t.setAttribute('y', y); t.setAttribute('text-anchor', anchor);
        hide([t], false);
      });
      hide(bars, false);
      hide([zero], !isScore);
    }
    // the asker takes its mix: a line from every share bar (1% or more) into its box, as thick as the share
    function flowTo(shares, asker) {
      barsTo(shares, false);
      const ex = clamp(cx(asker), 345, 485);
      flows.forEach((f, j) => {
        if (j >= shares.length || shares[j] < 0.01) { f.setAttribute('d', ''); return; }   // lines under 1% are left out
        const xj = cx(j), yj = Y0 - barH(shares[j], false) - 2, ym = (yj + BY) / 2;
        f.setAttribute('d', `M ${xj} 322 L ${xj} ${yj} C ${xj} ${ym}, ${ex} ${ym}, ${ex} ${BY}`);
        f.style.strokeWidth = Math.max(1, shares[j] * 26) + 'px';
      });
      boxT.textContent = `new numbers for “${show(EX[asker])}”`;
      hide([box, boxT], false);
      drawIn(svg, flows);
    }
    const noFlows = () => { flows.forEach(f => { f.style.transition = 'none'; f.classList.remove('in'); f.setAttribute('d', ''); }); hide([box, boxT]); };
    const vowels = on => tiles.forEach((t, i) => t.classList.toggle('pick', on && i < n - 1 && 'aeiou'.includes(EX[i])));   // the vowels before the last “e”
    const pickShow = (l, h) => { radio($('#atLayer'), 'l', String(l)); radio($('#atHead'), 'h', String(h)); };

    const st = { l: 0, h: 1 };   // the Try it's layer and head (the animation's last step sets them too)
    const pl = player($('#attention .at-anim'), [
      { cap: '<b>“e” asks a question.</b> From its running numbers the last “e” makes a question (query): 32 numbers. Every character so far, “e” too, shows a label (key).',
        to: () => { looks(); hide([q], false); tiles.forEach(t => t.classList.add('lab')); what.textContent = 'every character: a label (key)'; tell('layer 1 · head 2 (one of its 4 questions) · “e” asks'); } },
      { cap: '<b>Each label gets a score.</b> Question · label gives each character a match score. Above the dashed 0 line is a good match, hanging below a poor one. Best: “i”, 1.76.',
        to: () => { hide([q]); barsTo(SC, true); tell('bars: match scores (dashed line = 0)'); }, ms: 1800 },
      { cap: '<b>Softmax makes shares.</b> Softmax turns the 17 scores into shares of 100%: “i” 69%, “g” 14%, “e” itself 8%. The rest get very little.',
        to: () => { tiles.forEach(t => t.classList.remove('lab')); what.textContent = ''; barsTo(SH[0][1], false); tell('bars: shares, all 17 add up to 100%'); }, ms: 1800 },
      { cap: '<b>“e” takes a mix.</b> Each character also holds content (value), 32 numbers. “e” takes 69% of “i”’s, 14% of “g”’s, and so on, added up.',
        to: () => { flowTo(SH[0][1], n - 1); what.textContent = 'every character: its content (value)'; tell('“e” takes 69% “i” · 14% “g” · 8% “e” · 9% the rest'); }, ms: 2000 },
      { cap: '<b>No peeking.</b> Here the “n” at place 10 asks. The 6 characters after it come later, so it cannot see them: in training, later characters are the answers.',
        to: () => { looks(10, true); flowTo(ROW10, 10); what.textContent = ''; tell('“n” at place 10 asks · 88% to the character just before it'); }, ms: 2000 },
      { cap: '<b>4 heads, 4 questions.</b> A layer asks 4 questions at once (heads). In this line, layer 4, head 3 favours the vowels before it. Results: joined, mixed, added back.',
        to: () => { looks(); vowels(true); flowTo(SH[3][2], n - 1); pickShow(3, 2); st.l = 3; st.h = 2; tell('layer 4 · head 3 · itself 54%, then the o’s and the i'); }, ms: 2000 },
    ], { reset: () => {
      looks(); vowels(false); noFlows(); hide([...bars, ...tops, zero, q]);
      tiles.forEach(t => t.classList.remove('lab')); what.textContent = '';
      bars.forEach(b => Object.assign(b.style, { y: Y0 + 'px', height: '0px' }));
      st.l = 0; st.h = 1; pickShow(0, 1); tell('');
      $('#atRead').textContent = 'Bars and lines show each share (lines under 1% not drawn). Pick any layer and head.';
    } });

    /* Try it: where the last "e" looks, for any layer and head */
    const read = $('#atRead');
    const mk = (box, attr, count, label) => {
      for (let i = 0; i < count; i++) {
        const b = el('button', 'seg-b', String(i + 1));
        b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset[attr] = String(i);
        b.setAttribute('aria-label', `${label} ${i + 1}`);
        box.append(b);
      }
    };
    mk($('#atLayer'), 'l', 5, 'Layer'); mk($('#atHead'), 'h', 4, 'Head');
    read.textContent = 'Bars and lines show each share (lines under 1% not drawn). Pick any layer and head.';
    function pick() {
      const { l, h } = st;              // the choice just clicked: jump() below resets st
      pl.stop(); pl.jump(5);
      st.l = l; st.h = h;
      what.textContent = '';
      const s = SH[st.l][st.h], k = s.indexOf(Math.max(...s));
      looks(); vowels(false); hide([q]); flowTo(s, n - 1); pickShow(st.l, st.h);
      tell(`layer ${st.l + 1} · head ${st.h + 1} · where the last “e” looks`);
      read.innerHTML = `Layer ${st.l + 1}, head ${st.h + 1}: the biggest share, <b>${pct(s[k])}</b>, goes to “${show(EX[k])}” (place ${k}${k === n - 1 ? ', itself' : ''}).`;
    }
    $('#atLayer').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { st.l = +b.dataset.l; pick(); } });
    $('#atHead').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { st.h = +b.dataset.h; pick(); } });
  }

  /* ================================================================ 11 · Feed-forward: widen, GELU, narrow, add back */
  {
    const stage = $('#ffStage');
    // GELU drawn from its formula; erf by Abramowitz and Stegun 7.1.26 (error below 0.0000002)
    const erf = x => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
      return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
    const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
    // tools/numbers.json: models.step1000.ff_pre_first8_layer1 -> ff_act_first8_layer1
    const PRE = [-0.3969, -0.1983, 0.0936, 0.4238, -0.0431, 0.1952, 0.1196, -0.1984];
    const ACT = [-0.1372, -0.0836, 0.0503, 0.2814, -0.0208, 0.1127, 0.0655, -0.0836];
    const W = 500, H = 420, pad = { l: 46, r: 10, t: 116, b: 40 };
    const X = v => pad.l + (v + 2) / 4 * (W - pad.l - pad.r);
    const Y = v => H - pad.b - (v + 1) / 3 * (H - pad.t - pad.b);
    const svg = sv('svg', { viewBox: `0 0 ${W} ${H}` });
    // the size row: 128 -> 512 -> 128, + running numbers (block widths to scale: 40 px per 128 numbers)
    const blk = (x, w) => sv('rect', { class: 'ff-blk', x, y: 26, width: w, height: 22, rx: 4 });
    const A = blk(0, 40), B = blk(112, 160), C = blk(344, 40), R2 = blk(440, 40);
    const lA = T(20, 68, '128', 'ff-bl', { 'text-anchor': 'middle' }), lB = T(192, 68, '512', 'ff-bl', { 'text-anchor': 'middle' });
    const lC = T(364, 68, '128', 'ff-bl', { 'text-anchor': 'middle' });
    const lR = [T(460, 68, 'running', 'ff-bl', { 'text-anchor': 'middle' }), T(460, 84, 'numbers', 'ff-bl', { 'text-anchor': 'middle' })];
    const plus = T(412, 44, '+', 'ff-plus', { 'text-anchor': 'middle' });
    const kids = [A, B, C, R2, lA, lB, lC, ...lR, plus, T(76, 18, 'widen', 'ff-ar', { 'text-anchor': 'middle' }), T(76, 42, '→', 'ff-ar', { 'text-anchor': 'middle' }),
      T(308, 18, 'narrow', 'ff-ar', { 'text-anchor': 'middle' }), T(308, 42, '→', 'ff-ar', { 'text-anchor': 'middle' })];
    // the GELU chart
    [-2, -1, 0, 1, 2].forEach(v => kids.push(sv('line', { class: v ? 'ff-grid-l' : 'ff-axis', x1: X(v), x2: X(v), y1: pad.t, y2: H - pad.b }), T(X(v), H - pad.b + 18, num(v, 0), 'ff-lbl', { 'text-anchor': 'middle' })));
    [-1, 0, 1, 2].forEach(v => kids.push(sv('line', { class: v ? 'ff-grid-l' : 'ff-axis', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), T(pad.l - 8, Y(v) + 4, num(v, 0), 'ff-lbl', { 'text-anchor': 'end' })));
    kids.push(T((pad.l + W - pad.r) / 2, H - 4, 'number going in → coming out of GELU', 'ff-axt', { 'text-anchor': 'middle' }));
    const same = sv('line', { class: 'ff-same', x1: X(-1), y1: Y(-1), x2: X(2), y2: Y(2) });
    const sameT = T(X(-1.9), Y(1.75), 'dashed: unchanged', 'ff-lbl');
    const pts = [];
    for (let v = -2; v <= 2.0001; v += 0.05) pts.push(`${X(v).toFixed(1)},${Y(gelu(v)).toFixed(1)}`);
    const curve = sv('polyline', { class: 'ff-curve', points: pts.join(' '), pathLength: 1 });
    const curveT = T(X(1.3) + 6, Y(0.8), 'GELU', 'ff-axt');
    const dots = PRE.map((v, i) => sv('circle', { class: 'ff-dot', cx: X(v), cy: Y(ACT[i]), r: 6 }));
    const dl = [T(X(PRE[3]) + 12, Y(ACT[3]) + 22, '0.424 → 0.281', 'ff-dl'),
      T(X(PRE[0]) - 12, Y(ACT[0]) + 26, '−0.397 → −0.137', 'ff-dl', { 'text-anchor': 'end' })];
    kids.push(same, sameT, curve, curveT, ...dots, ...dl);
    svg.append(...kids);
    stage.append(svg);
    const hide = (nodes, h = true) => nodes.forEach(x => x.classList.toggle('is-hidden', h));
    const lit = (...on) => [[A, lA], [B, lB], [C, lC], [R2, ...lR]].forEach((g, k) => g.forEach(x => x.classList.toggle('lit', on.includes(k))));
    const onLine = (yes) => dots.forEach((c, i) => { c.style.transform = yes ? `translateY(${Y(PRE[i]) - Y(ACT[i])}px)` : ''; });
    const passed = () => { onLine(false); hide(dots, false); hide(dl, false); };
    player($('#ff .ff-anim'), [
      { cap: '<b>Widen to 512.</b> 512 weighted sums of the last “e”’s 128 numbers: four times as many numbers to work with.',
        to: () => { B.style.transform = 'scaleX(1)'; lit(1); } },
      { cap: '<b>GELU, a smooth switch.</b> Big positive numbers pass almost unchanged; negative ones are squeezed toward 0. The dashed line shows “unchanged”.',
        to: () => { drawIn(svg, [curve]); hide([same, sameT, curveT], false); lB.textContent = '512 · GELU'; }, ms: 1800 },
      { cap: '<b>8 real numbers go through.</b> The first 8 of 512 in layer 1, all small. The 4 positives keep over half; the 4 negatives keep less, ending nearer 0.',
        to: passed,
        run: async ({ ok }) => { onLine(true); hide(dots, false); if (!await ok(900)) return; passed(); await ok(1600); } },
      { cap: '<b>Narrow back to 128.</b> 128 weighted sums of the 512 give a result the same size as the running numbers.',
        to: () => { lit(2); } },
      { cap: '<b>Add back.</b> The result is added to the running numbers: they are never replaced, only added to. That is the trip’s “add back”.',
        to: () => { lit(2, 3); hide([plus], false); } },
    ], { reset: () => {
      B.style.transform = 'scaleX(0.25)'; lit(0); lB.textContent = '512';
      curve.style.transition = 'none'; curve.classList.remove('in');
      hide([same, sameT, curveT, plus, ...dots, ...dl]); onLine(true);
    } });
    const read = $('#ffRead');
    D.hoverChart(svg, W, H, pad, X, v => Y(gelu(v)), x => {
      const v = Math.round(clamp(-2 + (x - pad.l) / (W - pad.l - pad.r) * 4, -2, 2) * 100) / 100;
      read.innerHTML = `GELU(${num(v, 2)}) = <b>${num(gelu(v), 3)}</b>${v < -0.5 ? ': mostly switched off' : v > 1 ? ': passes almost unchanged' : ''}`;
      return v;
    });
  }

  /* ================================================================ 12 · Scores to probabilities */
  {
    // tools/numbers.json: models.<step>.all_scores_top10 (scores) and models.<step>.top10 (probabilities)
    const PR = {
      t: [['s', 7.4284, 0.89934], ['t', 3.5376, 0.01837], [' ', 3.3591, 0.01537], ['n', 3.3026, 0.01452], ['d', 3.2080, 0.01321],
        [',', 2.3954, 0.00586], ['i', 1.8800, 0.00350], ['r', 1.8444, 0.00338], ['e', 1.8339, 0.00334], ['a', 1.5694, 0.00257]],
      u: [['L', 0.6500, 0.02018], ['J', 0.5019, 0.0174], ['j', 0.4453, 0.01644], ['Q', 0.4244, 0.0161], ['F', 0.4002, 0.01572],
        ['"', 0.3572, 0.01506], ['8', 0.3542, 0.01501], ['1', 0.3355, 0.01473], ['0', 0.3143, 0.01442], ['~', 0.3091, 0.01435]],
    };
    const CAP = {
      t: 'Step 1,000: the top 10 of 90. Green: “s”, the right next character. Bars run from 0% to 100%.',
      u: 'Step 0, random weights: the top 10 all get 1.4% to 2.0%. “s” is not even here: 1.0%, rank 51 of 90.',
    };
    const rows = $('#prRows'), chips = $$('#probs .pr-chip');
    const lis = PR.t.map(() => {
      const li = el('li');
      const t = el('span', 'pr-t'); t.append(el('span', 'pr-f'));
      li.append(el('span', 'pr-c'), el('span', 'pr-s'), t, el('span', 'pr-p'));
      rows.append(li);
      return li;
    });
    let which = 't';
    function render(phase) {                     // 0: characters only, 1: + scores, 2: + probabilities
      PR[which].forEach(([c, s, p], i) => {
        const li = lis[i];
        li.children[0].textContent = `“${show(c)}”`;
        li.children[1].textContent = num(s, 2);
        li.children[1].style.opacity = phase >= 1 ? 1 : 0;
        li.children[3].textContent = (p * 100).toFixed(1) + '%';   // one decimal: “s” shows 89.9%
        li.children[3].style.opacity = phase >= 2 ? 1 : 0;
        li.children[2].firstChild.style.setProperty('--w', phase >= 2 ? p : 0);
        li.classList.toggle('is-ans', phase >= 2 && c === 's');
      });
      chips.forEach(ch => ch.classList.toggle('lit', +ch.dataset.k <= phase + 1));
      $('#prCap').innerHTML = phase >= 2 ? CAP[which] : '';
      radio($('#prPick'), 's', which);
    }
    const pl = player($('#probs .pr-anim'), [
      { cap: '<b>One last tidy-up.</b> After layer 5, a last LayerNorm steadies the last “e”’s 128 running numbers.',
        to: () => render(0) },
      { cap: '<b>90 weighted sums: scores.</b> Each possible next character gets one weighted sum of those numbers: its score. Here the top 10; “s” leads with 7.43.',
        to: () => render(1), ms: 1800 },
      { cap: '<b>Softmax: probabilities.</b> The same softmax turns the 90 scores into shares of 100%: “s” gets 89.9%, “t” 1.8%.',
        to: () => render(2), ms: 1800 },
    ], { reset: () => { which = 't'; render(0); chips.forEach(ch => ch.classList.remove('lit')); } });
    $('#prPick').addEventListener('click', e => {
      const b = e.target.closest('.seg-b');
      if (!b) return;
      pl.stop(); pl.jump(2); which = b.dataset.s;
      lis.forEach(li => li.children[2].firstChild.style.setProperty('--w', 0));
      requestAnimationFrame(() => requestAnimationFrame(() => render(2)));
      render(1);
    });
  }
});
