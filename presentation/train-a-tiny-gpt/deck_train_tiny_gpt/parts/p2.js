/* Part 2, slide 9 (id attention): look back, part 1: the e's question meets each label, giving 17 match scores.
   Slide 10 (id softmax: shares and the mix) lives in p2_sx.js. Numbers: tools/story.json, layer 1, head 2, the last
   "e" (place 16), for the trained model (step1000) and the one training starts from (step0); the products are worked
   from the numbers shown, by the rule the slide states. */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, player } = D;
  const stage = $('#lbStage');
  if (!stage) return;
  const EX = 'Trane Technologie';
  const show = c => (c === ' ' ? '␣' : c);
  const num = (v, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const fig = $('#attention .lb-anim');
  const put = (n, x, y, w, h) => Object.assign(n.style, { left: x + 'px', top: y + 'px', ...(w != null && { width: w + 'px' }), ...(h != null && { height: h + 'px' }) });

  // tools/story.json <step>.look_back: question[0..3] (the e's), labels[15][0..3] (the i's), match[15], score (all 17)
  const DATA = {
    t: { q: [-1.99739, -0.84506, 1.1897, 0.57733], k: [0.49508, -0.84898, 0.82395, 2.11527], match: 9.94673,
      score: [-4.14754, -3.32432, -2.33348, -4.03273, -4.0553, -4.29822, -3.99502, -5.58279, -5.12795, -3.7744, -3.69861, -3.07693, -1.81344, -1.31212, 0.18322, 1.75835, -0.45514],
      cap: '<b>Step 1,000.</b> Training changed the weights until the e’s question lines up with the label of the character just before it: “i” fits best, 1.76.',
      // the step list's sentences for this model (titles stay the same)
      caps: ['32 weighted sums of its tidied numbers; the first 4 shown. The 1st, −1.997, is the weighted sum of slide 8. Every character also makes a label and a content.',
        'The “e” compares with the 17 characters up to itself, never later ones: the next one, “s”, is the answer it must guess.',
        'The e’s question meets the i’s label: 1st × 1st, 2nd × 2nd, … all 32 pairs. −1.997 × 0.495 = −0.989. Same signs give a plus, opposite signs a minus.',
        'All 32 products added: 9.95; the pluses outweigh the minuses, so the label lines up with the question. Then ÷ 5.66, the square root of 32 (why: box on the right): 9.95 ÷ 5.66 = 1.76.',
        'The same for every label, the e’s own too. “i” fits best (1.76), then “g” (0.18). The rest fall below 0.'] },
    u: { q: [-0.12899, -0.13496, -0.22724, 0.11833], k: [-0.07246, 0.19364, -0.08939, 0.26017], match: 0.47651,
      score: [0.00557, 0.0065, 0.01952, 0.00764, 0.04314, -0.08362, 0.00962, 0.05101, 0.01984, 0.05306, 0.03251, 0.05067, -0.11264, 0.03206, -0.02431, 0.08424, -0.00611],
      cap: '<b>Step 0, random weights.</b> All 17 scores sit between −0.11 and 0.08: no character fits better than any other yet.',
      caps: ['32 weighted sums of its tidied numbers; the first 4 shown. The 1st, −0.129, is the weighted sum of slide 8 with the starting weights.',
        'The “e” compares with the 17 characters up to itself, never later ones: the next one, “s”, is the answer it must guess.',
        'The e’s question meets the i’s label, all 32 pairs. −0.129 × −0.072 = 0.009. With random weights every product is tiny.',
        'All 32 products added: only 0.48, because random weights give tiny products. Then ÷ 5.66, the square root of 32: 0.48 ÷ 5.66 = 0.08.',
        'The same for every label. All 17 sit between −0.11 and 0.08: nothing stands out.'] },
  };
  const n = EX.length, CW = 500 / (n + 1), cx = i => CW * (i + 0.5);
  const ZERO = 262, PX = 14, TILE = 368;                  // the dashed 0 line, px per score unit, tile row

  // the worked sum: header, the e's question, the i's label, the products, the total
  const tab = el('div', 'lb-tab');
  const row = (name, cls) => { const r = el('div', 'lb-row ' + cls); r.append(el('span', 'lb-name', name), ...[0, 1, 2, 3].map(() => el('span', 'lb-v')), el('span', 'lb-more', '… 28 more')); tab.append(r); return r; };
  const head = el('div', 'lb-row lb-head'); head.append(el('span', 'lb-name', ''), ...['1st', '2nd', '3rd', '4th'].map(t => el('span', 'lb-v', t)), el('span', 'lb-more', 'of 32'));
  tab.append(head);
  const rq = row('“e” question', 'q'), rk = row('“i” label', 'k'), rp = row('multiplied', 'p');
  const rs = el('div', 'lb-row lb-sum'); tab.append(rs);
  const say = el('div', 'lb-say'), zero = el('div', 'lb-zero'), zl = el('div', 'lb-zl', '0');
  put(say, 0, 0, 500); put(tab, 0, 24, 500); put(zero, 0, ZERO, 500); put(zl, 0, ZERO - 18);
  const bars = [], tops = [0, 1, 2].map(() => el('div', 'lb-bv'));
  const tiles = [...EX, 's'].map((c, i) => {
    const t = el('div', 'lb-tile' + (i === n - 1 ? ' ask' : i === n ? ' next' : ''), show(c));
    put(t, cx(i) - 12, TILE, 24, 26);
    if (i < n) { const b = el('div', 'lb-bar'); put(b, cx(i) - 8, ZERO, 16, 0); bars.push(b); }
    return t;
  });
  const hid = el('div', 'lb-hid', 'next: hidden');
  put(hid, 380, TILE - 24, 120);
  stage.append(say, tab, zero, zl, ...bars, ...tops, ...tiles, hid);

  let which = 't', at = 0;                                 // which model; how far the picture has got (1-5)
  const hide = (nodes, h) => nodes.forEach(x => x.classList.toggle('is-hidden', h));
  function paint() {
    const d = DATA[which];
    const r3 = v => Math.round(v * 1000) / 1000;
    [rq, rk, rp].forEach((r, j) => $$('.lb-v', r).forEach((s, i) => { s.textContent = num(j === 0 ? d.q[i] : j === 1 ? d.k[i] : r3(d.q[i]) * r3(d.k[i]), 3); }));
    const pr = d.q.map((v, i) => r3(v) * r3(d.k[i]));   // the 4 products shown, added in the open
    const sum4 = pr.map((v, i) => (i === 0 ? num(v, 3) : (v < 0 ? ' − ' : ' + ') + Math.abs(v).toFixed(3))).join('');
    rs.innerHTML = `add up all 32 products:<br>${sum4} + 28 more = <b>${num(d.match)}</b><br>÷ 5.66 (= √32) = match score <b class="lb-m">${num(d.score[15])}</b>`;
    hide([rq, head], at < 1); hide([rk, rp], at < 3); hide([rs], at < 4);
    tiles.forEach((t, i) => { t.classList.toggle('lab', at >= 2 && i < n); t.classList.toggle('cmp', at >= 3 && at < 5 && i === 15); });
    hide([tiles[n], hid], at < 2);
    // bars: the match score of each character, above or below the dashed 0 line (the same scale for both models)
    const on = at >= 5, s = d.score, order = s.map((v, i) => i).sort((a, b) => s[b] - s[a]);
    const label = which === 't' ? [order[0], order[1], order[n - 1]] : [order[0], order[n - 1]];
    bars.forEach((b, i) => {
      const h = on ? Math.max(Math.abs(s[i]) * PX, 1.5) : 0;
      put(b, cx(i) - 8, s[i] >= 0 || !on ? ZERO - (on ? h : 0) : ZERO, 16, h);
      b.classList.toggle('top', which === 't' && i === order[0]);
    });
    tops.forEach((t, k) => {
      const i = label[k];
      if (!on || i == null) { hide([t], true); return; }
      const v = s[i], h = Math.abs(v) * PX;
      t.textContent = num(v);
      put(t, cx(i) - 30, v >= 0 ? ZERO - h - 20 : ZERO + h + 2, 60);
      hide([t], false);
    });
    hide([zero, zl], !on);
    say.innerHTML = ['', 'the “e” makes its question: 32 numbers, the first 4 shown', 'it may compare with the 17 characters up to itself',
      'the e’s question meets the i’s label, pair by pair', 'add up, divide: one match score', 'bars: the match score of every character so far'][at];
    $('#lbCap').innerHTML = on ? d.cap : '';
    $$('#lbPick .seg-b').forEach(b => b.setAttribute('aria-checked', String(b.dataset.s === which)));
    $$('.anim-d', fig).forEach((s, k) => { s.innerHTML = d.caps[k]; });   // the step list tells the picked model's numbers
  }
  const go = k => () => { at = k; paint(); };
  const TITLES = ['The “e” makes a question.', 'Only earlier characters.', 'Multiply pair by pair.', 'Add up, ÷ 5.66.', 'All 17 match scores.'];
  const pl = player(fig, TITLES.map((t, k) => ({ cap: `<b>${t}</b> ${DATA.t.caps[k]}`, to: go(k + 1), ms: [1400, 1400, 1800, 1800, 2000][k] })),
    { reset: () => { at = 0; paint(); } });   // Replay walks whichever model is picked

  $('#lbPick').addEventListener('click', e => {
    const b = e.target.closest('.seg-b');
    if (!b) return;
    pl.stop(); pl.jump(4); which = b.dataset.s; paint();
  });
});
