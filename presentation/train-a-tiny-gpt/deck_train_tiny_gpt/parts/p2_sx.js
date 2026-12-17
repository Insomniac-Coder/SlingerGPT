/* Slide 10 (id softmax): look back, part 2: softmax turns the 17 match scores into shares, the "e" takes that share of
   each content (the mix), 4 heads do this side by side, and the result is added back.
   Numbers: tools/story.json <step>.look_back (score, shares, contents, mix), layer 1, head 2, place 16; the 4 heads:
   tools/numbers.json models.<step>.attention[0][head].shares. Raised numbers and the total are worked from the scores. */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, player } = D;
  const stage = $('#sxStage');
  if (!stage) return;
  const EX = 'Trane Technologie';
  const show = c => (c === ' ' ? '␣' : c);
  const num = (v, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const fig = $('#softmax .sx-anim');
  const pct = p => (which === 't' ? Math.round(p * 100) : (p * 100).toFixed(1)) + '%';   // trained: whole %, so 69 + 14 + 8 + 9 = 100; step 0: one decimal
  const put = (n, x, y, w, h) => Object.assign(n.style, { left: x + 'px', top: y + 'px', ...(w != null && { width: w + 'px' }), ...(h != null && { height: h + 'px' }) });

  const DATA = {
    t: { score: [-4.14754, -3.32432, -2.33348, -4.03273, -4.0553, -4.29822, -3.99502, -5.58279, -5.12795, -3.7744, -3.69861, -3.07693, -1.81344, -1.31212, 0.18322, 1.75835, -0.45514],
      shares: [0.00188, 0.00429, 0.01156, 0.00211, 0.00207, 0.00162, 0.00219, 0.00045, 0.00071, 0.00274, 0.00295, 0.00549, 0.01944, 0.03209, 0.14316, 0.69164, 0.07561],
      // contents[15], [14], [16] (the i, the g, the e itself), first 3 of 32; mix, first 3 of 32
      cont: [[-0.01871, 0.56053, 0.43707], [-0.10439, -0.11662, 0.6708], [-0.09593, 0.18229, 0.0918]], mix: [-0.03785, 0.40635, 0.41189],
      // numbers.json models.step1000.attention[0][h].shares: the 2 biggest for each head [place, share]
      heads: [[[15, 0.3697], [13, 0.2249]], [[15, 0.6916], [14, 0.1432]], [[14, 0.59], [15, 0.1219]], [[14, 0.373], [15, 0.1748]]],
      cap: '<b>Step 1,000.</b> “i” gets 69% (an even share would be 100% ÷ 17 = 5.9%, dashed). So the mix is mostly the i’s content: the “e” now carries that an “i” is just before it.',
      caps: ['From slide 9, one per character so far. Some are below 0, so they cannot be shares yet.',
        'Every result is above 0, and a lead grows: 1.758 becomes 5.80, 0.18 only 1.20, −5.58 almost 0.',
        'Laid end to end, the 17 results come to 8.39. “i” alone is 5.80 of it.',
        'The same line now stands for 100%. “i” gets 5.80 ÷ 8.39 = 69%.',
        '“i” 69%, “g” 14%, the “e” itself 8%, the other 14 together 9%. All above 0, adding up to 100%.',
        'Each share × that character’s content, added up. The 2nd number: 69% × 0.56 + 14% × −0.12 + … = 0.41.'] },
    u: { score: [0.00557, 0.0065, 0.01952, 0.00764, 0.04314, -0.08362, 0.00962, 0.05101, 0.01984, 0.05306, 0.03251, 0.05067, -0.11264, 0.03206, -0.02431, 0.08424, -0.00611],
      shares: [0.05843, 0.05849, 0.05926, 0.05856, 0.06067, 0.05345, 0.05867, 0.06115, 0.05927, 0.06128, 0.06003, 0.06113, 0.05192, 0.06, 0.05671, 0.06322, 0.05776],
      cont: [[-0.1645, 0.25572, 0.12461], [0.14405, -0.322, 0.20805], [0.12397, -0.31775, 0.19823]], mix: [-0.0586, -0.12451, 0.16084],
      heads: [[[3, 0.0633], [1, 0.0632]], [[15, 0.0632], [9, 0.0613]], [[11, 0.0633], [15, 0.0631]], [[0, 0.0647], [4, 0.0634]]],
      cap: '<b>Step 0, random weights.</b> Every share is near 5.9% (5.2% to 6.3%): the “e” takes about the same from every character, so it learns nothing about which one is just before it.',
      caps: ['From slide 9, one per character so far. All 17 are near 0, between −0.11 and 0.08.',
        'Scores near 0 all become about 1 (0.89 to 1.09): there is no lead to grow.',
        'Laid end to end, the 17 results come to 17.21. “i” is 1.09 of it.',
        'The same line now stands for 100%. “i” gets 1.09 ÷ 17.21 = 6.3%.',
        '“i” 6.3%, “g” 5.7%, the “e” itself 5.8%, the other 14 together 82.2%: nearly even, 1/17 = 5.9% each.',
        'Each share × that character’s content, added up. The 2nd number: 6.3% × 0.26 + 5.7% × −0.32 + … = −0.12.'] },
  };
  const n = EX.length, CW = 500 / n, cx = i => CW * (i + 0.5);
  const ZERO = 68, BASE = 176, PS = 14, PR = 22, PP = 160, SY = 80, SH = 38;   // score 0 line, bars' base, px per score / raised unit / 100%, strip
  const say = el('div', 'sx-say'), zero = el('div', 'sx-zero'), even = el('div', 'sx-even'), evenT = el('div', 'sx-evt', 'even: 5.9%');
  const total = el('div', 'sx-total'), key = el('div', 'sx-key');
  const bars = [...EX].map(() => el('div', 'sx-bar'));
  const tops = [0, 1, 2].map(() => el('div', 'sx-bv'));
  const tiles = [...EX].map((c, i) => { const t = el('div', 'sx-tile' + (i === n - 1 ? ' ask' : ''), show(c)); put(t, cx(i) - 12, BASE + 8, 24, 26); return t; });
  // the mix: share × content, added up number by number (first 3 of 32 shown)
  const tab = el('div', 'sx-tab');
  const row = (cls) => { const r = el('div', 'sx-row ' + cls); r.append(el('span', 'sx-sh'), el('span', 'sx-nm'), ...[0, 1, 2].map(() => el('span', 'sx-v')), el('span', 'sx-more')); tab.append(r); return r; };
  const rh = row('sx-h'), rows = [row('i'), row('g'), row('e'), row('rest')], rm = row('sx-mix');
  rh.children[1].textContent = 'content (slide 9)'; rh.children[5].textContent = 'of 32'; rh.children[2].textContent = '1st'; rh.children[3].textContent = '2nd'; rh.children[4].textContent = '3rd';
  rm.children[1].textContent = '= the mix'; rm.children[5].textContent = '… 29 more';
  put(say, 0, 0, 500); put(zero, 0, ZERO, 500); put(tab, 0, BASE + 44, 500);
  stage.append(say, zero, even, evenT, ...bars, ...tops, total, key, ...tiles, tab);

  let which = 't', at = 0;
  const hide = (nodes, h) => nodes.forEach(x => x.classList.toggle('is-hidden', h));
  // columns: one bar per character; signed (scores, around the dashed 0 line) or from the base (raised, shares)
  function columns(vals, signed, scale, lab, fmt) {
    stage.classList.remove('is-strip');
    bars.forEach((b, i) => {
      const v = vals[i], h = Math.max(Math.abs(v) * scale, 1.5);
      put(b, cx(i) - 9, signed ? (v >= 0 ? ZERO - h : ZERO) : BASE - h, 18, h);
    });
    tops.forEach((t, k) => {
      const i = lab[k];
      if (i == null) { hide([t], true); return; }
      const v = vals[i], h = Math.abs(v) * scale, y = signed ? (v >= 0 ? ZERO - h - 19 : ZERO + h + 1) : BASE - h - 19;
      t.textContent = fmt(v); put(t, cx(i) - 30, y, 60); hide([t], false);
    });
    hide([zero], !signed); hide([total, key], true); hide(tiles, false);
  }
  // strip: the 17 raised numbers laid end to end, 490 px for the total
  function strip(raised, sum, top, totalText, keyText) {
    stage.classList.add('is-strip');
    let x = 5;
    bars.forEach((b, i) => { const w = raised[i] / sum * 490; put(b, x, SY, w, SH); x += w; });
    hide(tops, true);
    total.textContent = totalText; put(total, 5, SY - 30, 490);
    key.innerHTML = keyText; put(key, 5, SY + SH + 8, 490);
    hide([total, key], false); hide([zero], true); hide(tiles, true);
  }
  function paint() {
    const d = DATA[which], raised = d.score.map(Math.exp), sum = raised.reduce((a, b) => a + b, 0);
    const order = d.score.map((v, i) => i).sort((a, b) => d.score[b] - d.score[a]), top = order[0];
    const lab = which === 't' ? [order[0], order[1], order[2]] : [order[0], order[n - 1]];
    bars.forEach((b, i) => b.classList.toggle('top', which === 't' && i === top));
    if (at <= 0) { columns(d.score.map(() => 0), false, 0, [], num); hide([...bars, ...tiles], true); }
    else hide(bars, false);
    if (at === 1) columns(d.score, true, PS, which === 't' ? [order[0], order[1], order[n - 1]] : [order[0], order[n - 1]], v => num(v));
    if (at === 2) columns(raised, false, PR, lab, v => num(v));
    if (at === 3) strip(raised, sum, top, `all 17 added up: ${num(sum)}`, `“${show(EX[top])}” alone: ${num(raised[top])} of it`);
    if (at === 4) strip(raised, sum, top, 'the same line ÷ ' + num(sum) + ' = 100%', `“${show(EX[top])}”: ${num(raised[top])} ÷ ${num(sum)} = <b>${pct(d.shares[top])}</b>`);
    if (at >= 5) columns(d.shares, false, PP, lab, pct);
    put(even, 0, BASE - PP / n, 500); put(evenT, 0, BASE - PP / n - 19, 90);
    hide([even, evenT], at < 5);
    // the mix table
    const others = 1 - d.shares[15] - d.shares[14] - d.shares[16];
    [[15, d.shares[15]], [14, d.shares[14]], [16, d.shares[16]]].forEach(([i, s], k) => {
      const r = rows[k].children;
      r[0].textContent = pct(s) + ' ×'; r[1].textContent = `“${show(EX[i])}”${i === 16 ? ' itself' : ''}`;
      d.cont[k].forEach((v, j) => { r[2 + j].textContent = num(v); });
    });
    const ro = rows[3].children;
    ro[0].textContent = pct(others) + ' ×'; ro[1].textContent = 'the other 14'; ro[2].textContent = ro[3].textContent = ro[4].textContent = '…';
    d.mix.forEach((v, j) => { rm.children[2 + j].textContent = num(v); });
    hide([tab], at < 6);
    say.innerHTML = ['', 'bars: the 17 match scores (dashed line = 0)', '2.718 raised to each score: every one above 0', 'laid end to end', 'divided by the total', 'bars: shares of 100%', 'the “e” takes its share of each content'][at];
    $('#sxCap').innerHTML = at >= 5 ? d.cap : '';
    $$('#sxPick .seg-b').forEach(b => b.setAttribute('aria-checked', String(b.dataset.s === which)));
    $$('.anim-d', fig).forEach((s, k) => { s.innerHTML = d.caps[k]; });   // the step list tells the picked model's numbers
    // the 4 heads of layer 1 (right column)
    $('#sxHeads').innerHTML = d.heads.map((h, k) => `<li${k === 1 ? ' class="this"' : ''}><span class="sx-hn">head ${k + 1}</span><span class="sx-hb"><i style="width:${(h[0][1] * 100).toFixed(1)}%"></i></span><span>${h.map(([i, s]) => `“${show(EX[i])}” ${pct(s)}`).join(' · ')}</span></li>`).join('');
  }
  const go = k => () => { at = k; paint(); };
  const TITLES = ['17 match scores.', 'Raise 2.718 to each.', 'Add them all up.', 'Divide by the total.', 'Shares.', 'Take the mix.'];
  const pl = player(fig, TITLES.map((t, k) => ({ cap: `<b>${t}</b> ${DATA.t.caps[k]}`, to: go(k + 1), ms: [1400, 1800, 1800, 1800, 1800, 2000][k] })),
    { reset: () => { at = 0; paint(); } });   // Replay walks whichever model is picked

  $('#sxPick').addEventListener('click', e => {
    const b = e.target.closest('.seg-b');
    if (!b) return;
    pl.stop(); pl.jump(5); which = b.dataset.s; paint();
  });
});
