/* Build your own LLM — slide deck logic (framework from The Next Word Is Ours). Plain script, no dependencies, works from file://. */
(() => {
  'use strict';

  /* ------------------------------------------------------------------ helpers */
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const html = document.documentElement;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const fmt = n => Math.round(n).toLocaleString('en-US');
  const softmax = (logits, t = 1) => {
    const m = Math.max(...logits);
    const e = logits.map(x => Math.exp((x - m) / t));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map(x => x / s);
  };
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const HL = ['var(--hl1)', 'var(--hl2)', 'var(--hl3)', 'var(--hl4)', 'var(--hl5)'];

  /* ------------------------------------------------------------------ tokenizer (approximate) */
  // Illustration only: real tokenizers learn their pieces from data. This keeps common words whole,
  // splits long rare words at familiar endings, and gives punctuation and digit groups their own tokens.
  const WHOLE = new Set(('about after again against because before being between business company could customer customers ' +
    'document documents every first going important information language little machine models number other people really ' +
    'should something their there these thing think those through today under using where which while would years answer ' +
    'answers private security server servers contract contracts policy product revenue support tickets network ourselves ' +
    'quarterly knowledge inside council proposal harness training trained')
    .split(' '));
  const SUFFIXES = ['ization', 'isation', 'ations', 'ation', 'ments', 'ment', 'ness', 'ities', 'ity', 'ings', 'ing', 'ible', 'able',
    'less', 'ful', 'ous', 'ive', 'ise', 'ize', 'ers', 'est', 'ed', 'er', 'ly', 'al', 'es'];
  const chunk = s => {
    if (s.length <= 6 || WHOLE.has(s.toLowerCase())) return [s];
    const out = [];
    for (let i = 0; i < s.length;) {
      const left = s.length - i;
      const len = left <= 6 ? left : 4 + (out.length % 2);
      out.push(s.slice(i, i + len));
      i += len;
    }
    return out;
  };
  const splitWord = w => {
    const lw = w.toLowerCase();
    if (w.length <= 6 || WHOLE.has(lw)) return [w];
    for (const suf of SUFFIXES) {
      if (lw.endsWith(suf) && w.length - suf.length >= 3) return [...chunk(w.slice(0, -suf.length)), w.slice(-suf.length)];
    }
    return chunk(w);
  };
  const PIECE = /\s*[A-Za-zÀ-ɏ]+|['’][a-z]+|\s*\d+|\s*[^\s\w]|\s+/gu;
  function tokenize(text) {
    const out = [];
    for (const [s] of text.matchAll(PIECE)) {
      let lead = s.match(/^\s*/)[0];
      const core = s.slice(lead.length);
      if (lead.length > 1 || lead.includes('\n')) { out.push(lead); lead = ''; }
      if (!core) { if (lead) out.push(lead); continue; }
      let parts;
      if (/^\d+$/.test(core)) parts = core.match(/\d{1,3}/g);
      else if (/^[A-Za-zÀ-ɏ]+$/.test(core)) parts = splitWord(core);
      else parts = [core];
      parts[0] = lead + parts[0];
      out.push(...parts);
    }
    return out;
  }

  /* headings: split into tokens, each with its own highlighter colour */
  $$('[data-gen]').forEach(h => {
    let i = 0;
    const walker = document.createTreeWalker(h, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const frag = document.createDocumentFragment();
      for (const t of tokenize(node.nodeValue)) {
        // the space before a word stays outside its span, so a span never breaks across two lines
        const lead = t.match(/^\s*/)[0];
        if (lead) frag.append(lead);
        if (lead === t) continue;
        const s = el('span', 'tk', t.slice(lead.length));
        s.style.setProperty('--i', i);
        s.style.setProperty('--hl', HL[i++ % HL.length]);
        frag.append(s);
      }
      node.replaceWith(frag);
    }
  });
  if (!reduced) html.classList.add('js-motion');
  const generate = slide => $$('[data-gen]', slide).forEach(h => { h.classList.remove('gen'); void h.offsetWidth; h.classList.add('gen'); });

  /* ------------------------------------------------------------------ deck: one slide per screen */
  const slides = $$('.slide');
  const track = $('#track');
  const bar = $('#bar');
  const drawer = $('#drawer');
  const engBtn = $('#engBtn');
  const hooks = {};            // slide id -> function run when the slide comes into view
  const slideNo = id => slides.indexOf(document.getElementById(id)?.closest('.slide')) + 1;
  const fillXrefs = root => $$('a.xref', root).forEach(a => { if (!a.textContent.trim()) a.textContent = 'slide ' + slideNo(a.getAttribute('href').slice(1)); });
  slides.forEach((s, k) => { const c = $('.eyebrow .ch', s); if (c) c.textContent = String(k + 1).padStart(2, '0'); });
  fillXrefs(document);
  let backTo = -1;
  const backBtn = $('#backBtn');
  const visible = new Set();   // flow mode: slides currently on screen
  let cur = 0;
  let S = 1;                   // current scale of the 1600 × 860 canvas
  let animating = false;
  const isDeck = () => html.classList.contains('deck');
  const isActive = id => (isDeck() ? slides[cur].id === id : visible.has(id));

  function fit() {
    const want = innerWidth >= 900 && innerHeight >= 520 ? 'deck' : 'flow';
    const changed = !html.classList.contains(want);
    if (changed) { html.classList.remove('deck', 'flow'); html.classList.add(want); }
    if (isDeck()) {
      const vh = innerHeight - bar.offsetHeight;
      S = Math.min(innerWidth / 1600, vh / 860);
      html.style.setProperty('--vh', vh + 'px');
      html.style.setProperty('--s', S);
    } else {
      S = 1;
    }
    return changed;
  }

  function enter(i) {
    const s = slides[i];
    html.dataset.tone = s.classList.contains('dark') ? 'dark' : 'light';
    generate(s);
    $$('[data-count]', s).forEach(countUp);
    hooks[s.id]?.();
  }

  function go(i, instant = false) {
    i = clamp(i, 0, slides.length - 1);
    if (!isDeck()) { slides[i].scrollIntoView({ behavior: reduced || instant ? 'auto' : 'smooth' }); return; }
    const same = i === cur && slides[i].classList.contains('on');
    cur = i;
    if (instant || reduced) track.style.transition = 'none';
    html.style.setProperty('--i', i);
    if (instant || reduced) { void track.offsetHeight; track.style.transition = ''; }
    slides.forEach((s, k) => s.classList.toggle('on', k === i));
    animating = !instant && !reduced;
    setTimeout(() => { animating = false; }, 820);
    if (!same) enter(i);
    const a = document.activeElement;
    if (a && a !== document.body && a.closest?.('.slide') && !slides[i].contains(a)) a.blur();
    updateBar();
    closeDrawer();
    try { history.replaceState(null, '', '#' + slides[i].id); } catch { /* sandboxed: fine */ }
  }

  function updateBar() {
    const n = slides.length;
    $('#barLabel').textContent = (slides[cur].dataset.label || '').replace(/^\d+\s*·\s*/, '');
    $('#barCount').textContent = `${String(cur + 1).padStart(2, '0')} / ${n}`;
    $('#barFill').style.setProperty('--p', cur / (n - 1));
    $('#prevBtn').disabled = cur === 0;
    $('#nextBtn').disabled = cur === n - 1;
    engBtn.hidden = !$('.eng-note', slides[cur]);
  }

  function openDrawer() {
    const note = $('.eng-note', slides[cur]);
    if (!note) return;
    $('#drawerBody').replaceChildren(...$$('p', note).map(p => p.cloneNode(true)));
    drawer.hidden = false;
    engBtn.setAttribute('aria-expanded', 'true');
  }
  function closeDrawer() {
    drawer.hidden = true;
    engBtn.setAttribute('aria-expanded', 'false');
  }
  engBtn.addEventListener('click', () => (drawer.hidden ? openDrawer() : closeDrawer()));
  $('#drawerClose').addEventListener('click', closeDrawer);
  $('#prevBtn').addEventListener('click', () => go(cur - 1));
  $('#nextBtn').addEventListener('click', () => go(cur + 1));

  // Anything that can scroll on its own (the note drawer, a long text box) keeps the wheel.
  function scrollsItself(target, dy) {
    for (let n = target; n && n !== document.body; n = n.parentElement) {
      if (n.classList?.contains('slide')) return false;
      const oy = getComputedStyle(n).overflowY;
      if ((oy === 'auto' || oy === 'scroll' || n.tagName === 'TEXTAREA') && n.scrollHeight > n.clientHeight + 1) {
        if (dy > 0 && n.scrollTop + n.clientHeight < n.scrollHeight - 1) return true;
        if (dy < 0 && n.scrollTop > 0) return true;
      }
    }
    return false;
  }

  // One wheel gesture = one slide. A trackpad keeps sending events after a flick (inertia), so after
  // moving, the rest of that stream is ignored until there is a short pause.
  let wheelAcc = 0, lastWheel = 0, lastNav = -1e9;
  addEventListener('wheel', e => {
    if (!isDeck() || e.ctrlKey) return;
    const dy = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
    if (scrollsItself(e.target, dy)) return;
    e.preventDefault();
    const now = performance.now();
    const gap = now - lastWheel;
    lastWheel = now;
    if (gap > 180) wheelAcc = 0;
    if (animating || (gap < 180 && now - lastNav < 2500)) return;
    wheelAcc += dy;
    if (Math.abs(wheelAcc) < 40) return;
    const dir = Math.sign(wheelAcc);
    wheelAcc = 0;
    lastNav = now;
    go(cur + dir);
  }, { passive: false });

  addEventListener('keydown', e => {
    if (e.key === 'Escape') { closeDrawer(); if (e.target.matches?.('input, select, textarea')) e.target.blur(); return; }
    if (!isDeck() || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target;
    if (t.closest?.('textarea, select, [contenteditable], input:not([type="range"]):not([type="checkbox"])')) {
      if (e.key === 'PageDown' || e.key === 'PageUp') { e.preventDefault(); if (!animating) go(cur + (e.key === 'PageDown' ? 1 : -1)); }
      return;
    }
    const onRange = t.matches?.('input[type="range"]');
    const onButton = t.closest?.('button, a, label');
    let d = 0;
    switch (e.key) {
      case 'ArrowRight': case 'ArrowDown': if (!onRange) d = 1; break;
      case 'ArrowLeft': case 'ArrowUp': if (!onRange) d = -1; break;
      case 'PageDown': d = 1; break;
      case 'PageUp': d = -1; break;
      case ' ': if (!onButton && !onRange) d = e.shiftKey ? -1 : 1; break;
      case 'Home': if (onRange) return; go(0); e.preventDefault(); return;
      case 'End': if (onRange) return; go(slides.length - 1); e.preventDefault(); return;
      default: return;
    }
    if (!d) return;
    e.preventDefault();
    if (!animating) go(cur + d);
  });

  let tx = 0, ty = 0;
  const viewport = $('#viewport');
  viewport.addEventListener('touchstart', e => { const p = e.touches[0]; tx = p.clientX; ty = p.clientY; }, { passive: true });
  viewport.addEventListener('touchend', e => {
    if (!isDeck() || e.target.closest('input, textarea, select')) return;
    const p = e.changedTouches[0];
    const dx = p.clientX - tx, dy = p.clientY - ty;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < 50) return;
    go(cur + (Math.abs(dy) > Math.abs(dx) ? -Math.sign(dy) : -Math.sign(dx)));
  }, { passive: true });

  // links to other slides ("#what") move the deck instead of the page
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const target = document.getElementById(a.getAttribute('href').slice(1));
    const slide = target?.closest('.slide');
    if (!slide) return;
    e.preventDefault();
    if (a.classList.contains('xref')) { backTo = cur; backBtn.textContent = `Back to slide ${cur + 1}`; backBtn.hidden = false; }
    go(slides.indexOf(slide));
  });
  backBtn.addEventListener('click', () => { backBtn.hidden = true; go(backTo); });

  // flow mode: slides fire their hooks as they scroll into view
  if ('IntersectionObserver' in window) {
    const fio = new IntersectionObserver(es => {
      for (const e of es) {
        const id = e.target.id;
        if (e.isIntersecting) {
          if (isDeck() || visible.has(id)) continue;
          visible.add(id);
          cur = slides.indexOf(e.target);
          enter(cur);
        } else {
          visible.delete(id);
        }
      }
    }, { threshold: 0.35 });
    slides.forEach(s => fio.observe(s));
  }

  /* shared probability bars */
  function setBars(box, items, chosen = -1) {
    if (box.children.length !== items.length) {
      box.replaceChildren(...items.map(() => {
        const r = el('div', 'bar-row');
        r.append(el('span', 'bar-label'), el('span', 'bar-track'), el('span', 'bar-val'));
        r.children[1].append(el('span', 'bar-fill'));
        return r;
      }));
    }
    items.forEach((it, i) => {
      const r = box.children[i];
      r.children[0].textContent = it.label;
      r.children[2].textContent = (it.p * 100 < 1 && it.p > 0 ? '<1' : Math.round(it.p * 100)) + '%';
      r.children[1].firstChild.style.setProperty('--w', it.p);
      r.classList.toggle('chosen', i === chosen);
    });
  }
  const paintRange = r => r.style.setProperty('--fill', ((r.value - r.min) / (r.max - r.min) * 100) + '%');
  $$('.range').forEach(r => { paintRange(r); r.addEventListener('input', () => paintRange(r)); });

  function countUp(n) {
    const end = +n.dataset.count;
    if (!end || reduced) return;
    const t0 = performance.now();
    const tick = now => {
      const k = clamp((now - t0 - 350) / 1100);
      n.textContent = fmt(end * (1 - Math.pow(1 - k, 3)));
      if (k < 1) requestAnimationFrame(tick);
    };
    n.textContent = '0';
    requestAnimationFrame(tick);
  }

  /* ------------------------------------------------------------------ 1: a model writing */
  const SEQS = [   // illustrative probabilities, as the caption on the title slide says
    { prompt: 'To build a language model, you first need', steps: [
      [[' lots', .34], [' a', .29], [' to', .14], [' data', .12], [' good', .06]],
      [[' of', .93], [' and', .03], [' more', .02], [' clean', .01], [' data', .01]],
      [[' clean', .31], [' text', .29], [' data', .24], [' good', .09], [' high', .05]],
      [[' text', .62], [' data', .27], [' examples', .05], [' writing', .03], [' code', .02]],
      [['.', .71], [',', .14], [' and', .09], [' from', .04], ['!', .01]],
    ] },
    { prompt: 'A language model writes its answer one', steps: [
      [[' token', .48], [' word', .41], [' piece', .05], [' letter', .03], [' step', .02]],
      [[' at', .91], [' after', .05], [' by', .02], [' per', .01], [' each', .01]],
      [[' a', .97], [' the', .02], [' each', .005], [' one', .003], [' any', .002]],
      [[' time', .98], [' go', .01], [' moment', .005], [' step', .003], [' turn', .002]],
      [['.', .86], [',', .08], [' and', .04], ['!', .01], [' until', .01]],
    ] },
    { prompt: 'SlingerGPT nano learned from books,', steps: [
      [[' code', .38], [' websites', .24], [' Wikipedia', .16], [' papers', .12], [' maths', .06]],
      [[' and', .72], [',', .21], [' or', .03], [' plus', .02], [' with', .02]],
      [[' maths', .33], [' Wikipedia', .27], [' chats', .18], [' papers', .12], [' websites', .06]],
      [['.', .84], [' problems', .07], [',', .05], [' text', .02], ['!', .02]],
    ] },
  ];
  const genPrompt = $('.gen-prompt');
  const genOut = $('.gen-out');
  const genBars = $('#genBars');
  const genPause = $('#genPause');
  const label = t => (t.trim() ? `"${t.trim()}"` : t);
  const toItems = step => step.map(([t, p]) => ({ label: label(t), p }));
  let genPaused = false;
  async function running() { while (genPaused || !isActive('top') || document.hidden) await sleep(150); }
  async function runGen() {
    for (let si = 0; ; si++) {
      const seq = SEQS[si % SEQS.length];
      genPrompt.textContent = seq.prompt;
      genOut.replaceChildren();
      for (const step of seq.steps) {
        await running();
        setBars(genBars, step.map(([t]) => ({ label: label(t), p: 0 })));
        await sleep(30);
        setBars(genBars, toItems(step));
        await sleep(950);
        await running();
        setBars(genBars, toItems(step), 0);
        await sleep(520);
        genOut.append(el('span', 'new', step[0][0]));
        await sleep(480);
      }
      await sleep(2800);
    }
  }
  if (reduced) {
    genOut.textContent = SEQS[0].steps.map(s => s[0][0]).join('');
    setBars(genBars, toItems(SEQS[0].steps[3]), 0);
    genPause.hidden = true;
  } else {
    genPause.addEventListener('click', () => {
      genPaused = !genPaused;
      genPause.textContent = genPaused ? 'Play' : 'Pause';
      genPause.setAttribute('aria-pressed', String(genPaused));
    });
    setBars(genBars, toItems(SEQS[0].steps[0]));
    runGen();
  }

  /* ------------------------------------------------------------------ 3: train a tiny model */
  // Real gradient descent on five scores: each step shows it the right answer ("Paris") and nudges every score
  const TRAIN_WORDS = ['Paris', 'London', 'beautiful', 'a', 'Lyon'];
  const TRAIN_LR = 0.6;
  let logits, trainStep, losses, training = false;
  const trainBars = $('#trainBars'), trainMsg = $('#trainMsg'), lossSvg = $('#lossChart');
  const lossOf = () => -Math.log(softmax(logits)[0]);
  function renderTrain() {
    const p = softmax(logits);
    const top = p.indexOf(Math.max(...p));
    setBars(trainBars, TRAIN_WORDS.map((w, i) => ({ label: `"${w}"`, p: p[i] })), top);
    const guess = $('#trainGuess');   // the blank shows its best guess at this point in training
    guess.textContent = TRAIN_WORDS[top];
    guess.classList.toggle('is-right', top === 0);
    const pc = Math.round(p[0] * 100);
    trainMsg.textContent =
      trainStep === 0 ? `Step 0. It has no idea yet: its top guess is "${TRAIN_WORDS[top]}".` :
      top !== 0 ? `Step ${trainStep}. Getting warmer: "Paris" is now at ${pc}%.` :
      p[0] < 0.9 ? `Step ${trainStep}. "Paris" is now its top guess, at ${pc}%.` :
      `Step ${trainStep}. Learned (${pc}%). Real training does this for trillions of words at once.`;
    drawLoss();
  }
  function drawLoss() {
    const W = 420, H = 170, l = 34, r = 10, t = 10, b = 26;
    const n = Math.max(20, losses.length - 1), maxL = 3;
    const X = i => l + (i / n) * (W - l - r);
    const Y = v => t + (1 - clamp(v / maxL)) * (H - t - b);
    const pts = losses.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    const last = losses[losses.length - 1];
    lossSvg.innerHTML =
      [1, 2, 3].map(v => `<line class="grid-line" x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="svg-label" x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join('') +
      `<line class="axis" x1="${l}" x2="${W - r}" y1="${Y(0)}" y2="${Y(0)}"/>` +
      `<text class="svg-label" x="${l - 8}" y="${Y(0) + 4}" text-anchor="end">0</text>` +
      `<text class="svg-label" x="${W - r}" y="${H - 6}" text-anchor="end">training steps → ${losses.length - 1}</text>` +
      `<polyline class="loss-line" points="${pts}"/>` +
      `<circle class="loss-dot" cx="${X(losses.length - 1)}" cy="${Y(last)}" r="5"/>`;
  }
  function trainOnce() {
    const p = softmax(logits);
    logits = logits.map((v, i) => v - TRAIN_LR * (p[i] - (i === 0 ? 1 : 0)));
    trainStep++;
    losses.push(lossOf());
  }
  async function train(n) {
    if (training) return;
    training = true;
    for (let k = 0; k < n; k++) { trainOnce(); renderTrain(); if (!reduced && n > 1) await sleep(70); }
    training = false;
  }
  function resetTrain() { logits = [-0.9, 0.3, 0.6, 0.4, 0.1];   // "Paris" starts as a long shot (7%)
    trainStep = 0; losses = [lossOf()]; renderTrain(); }
  $('#train1').addEventListener('click', () => train(1));
  $('#train20').addEventListener('click', () => train(20));
  $('#trainReset').addEventListener('click', () => { if (!training) resetTrain(); });
  resetTrain();


  /* ------------------------------------------------------------------ build-your-own-LLM demos
     Every number below is a measured result from the SlingerGPT nano project (sources in presenter-notes.pdf),
     except where a comment says it is illustrative or a rule of thumb. */
  const fmtM = n => (n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + 'B' : (n / 1e6).toFixed(n >= 1e8 ? 0 : 1) + 'M');
  const fmtGB = b => (b >= 1e9 ? (b / 1e9).toFixed(b >= 1e11 ? 0 : 1) + ' GB' : Math.round(b / 1e6) + ' MB');
  const nf = n => n.toLocaleString('en-US');

  // horizontal bars: one measure, rows {label, sub, value, shown, ours, cls}; bars grow when the slide arrives
  function hbars(box, rows, { max, guess } = {}) {
    const top = max ?? Math.max(...rows.map(r => r.value));
    box.replaceChildren(...rows.map(r => {
      const li = el('li', [r.ours ? 'ours' : '', r.cls || ''].join(' ').trim());
      const l = el('span', 'hb-l', r.label);
      if (r.sub) l.append(el('small', null, r.sub));
      const t = el('span', 'hb-t'), f = el('span', 'hb-f');
      f.dataset.w = clamp(r.value / top);
      t.append(f);
      if (guess != null) { const g = el('span', 'hb-guess'); g.style.setProperty('--g', clamp(guess / top)); t.append(g); }
      li.append(l, t, el('span', 'hb-v', r.shown));
      return li;
    }));
    grow(box);
  }
  function grow(box, from0 = false) {
    const fills = $$('.hb-f', box);
    if (from0 && !reduced) { fills.forEach(f => { f.style.transition = 'none'; f.style.setProperty('--w', 0); }); void box.offsetWidth; fills.forEach(f => { f.style.transition = ''; }); }
    requestAnimationFrame(() => fills.forEach(f => f.style.setProperty('--w', f.dataset.w)));
  }
  const growOn = (id, box) => { const prev = hooks[id]; hooks[id] = () => { prev?.(); grow(box, true); }; };

  /* 04: the data mix (group shares of the prepared text) */
  // share of the 30B tokens read: 0.9 x main + 0.1 x anneal, from data/nano/manifest.json ("shares for 30B trained")
  const MIX = [['Educational web pages', 41.6], ['Code and computer explanations', 18.1], ['Maths', 10.1],
    ['AI-written textbooks (Cosmopedia)', 9.2], ['Wikipedia', 7.4], ['Books', 5.1], ['Chats', 4.0], ['Science papers', 2.5], ['Q&A, not technical', 1.4]];
  const mixBox = $('#mixBars');
  hbars(mixBox, MIX.map(([l, v]) => ({ label: l, value: v, shown: v.toFixed(1) + '%' })), { max: 45 });
  growOn('data', mixBox);

  /* 08: recall of a name planted 100 tokens back, 50M tests (each row adds a change) */
  const recallBox = $('#recallBars');
  hbars(recallBox, [
    { label: 'Full look-back in every layer', sub: 'the starting 50M design · two seeds', value: 25.2, shown: '25.2%' },
    { label: 'Look back 256 tokens in 10 of 14 layers', sub: 'cheaper, recall halves · one seed', value: 11.65, shown: '~11.7%', cls: 'fail' },
    { label: '+ 2 × Engram', sub: 'one seed', value: 17.8, shown: '17.8%' },
    { label: '+ attention sink', sub: 'one seed', value: 21.0, shown: '21.0%' },
    { label: '+ window 512, every other layer full', sub: 'the design nano uses · two seeds', value: 28.9, shown: '28.9%', ours: true },
    { label: "Pico's recipe, for reference", sub: 'two seeds', value: 26.2, shown: '26.2%' },
  ], { max: 35 });
  growOn('attention', recallBox);

  /* 06: real token splits from nano's (16,384) and pico's (4,096) token lists */
  const TOKS = {
    nano: [['The', ' capital', ' of', ' France', ' is', ' Paris', '.'],
      ['Ph', 'ot', 'os', 'ynthesis', ' turns', ' sunlight', ' into', ' sugar', '.'],
      ['1', '2', '3', '4', '5', ' +', ' ', '6', '7', '8', ' =', ' ', '1', '3', '0', '2', '3'],
      ['def', ' train', '(', 'self', ',', ' steps', '):'],
      ['hello', ' was', 'sup']],
    pico: [['The', ' capital', ' of', ' Fr', 'ance', ' is', ' Par', 'is', '.'],
      ['P', 'h', 'ot', 'os', 'y', 'nt', 'hes', 'is', ' turn', 's', ' sun', 'light', ' into', ' su', 'gar', '.'],
      ['12', '3', '45', ' +', ' 6', '78', ' =', ' 13', '0', '23'],
      ['def', ' tra', 'in', '(', 'self', ',', ' steps', '):'],
      ['he', 'll', 'o', ' was', 's', 'up']],
  };
  const tokRows = $('#tokRows');
  function showToks(which) {
    tokRows.replaceChildren(...TOKS[which].map(row => {
      const li = el('li'), p = el('p');
      row.forEach(t => p.append(el('span', 'tokc', t.replace(/^ /, '·'))));
      const n = el('p', 'tr-n'); n.append(el('b', null, String(row.length)), ' tokens');
      li.append(p, n);
      return li;
    }));
    $$('#tokens .seg-b').forEach(b => b.setAttribute('aria-checked', String(b.dataset.tl === which)));
  }
  $$('#tokens .seg-b').forEach(b => b.addEventListener('click', () => showToks(b.dataset.tl)));
  showToks('nano');

  /* 07: the stack, part by part */
  const PARTS = {
    table: ['Token table', '16,384 tokens × 768 numbers = 12.58M weights · 16-bit',
      'Turns each token into its list of 768 numbers. The output step reuses the same table, so it is stored only once.'],
    first: ['Layer 1', 'attention + middle part · 16-bit',
      'Like every layer: attention lets each token look back at earlier tokens (<a class="xref" href="#attention"></a>), then the middle part works on each token on its own (<a class="xref" href="#middle"></a>). The first and last layers are kept in 16-bit; whether that helps was never tested.'],
    engram: ['Engram lookup', '8 tables × 69,203 rows × 64 = 35.43M, plus 0.79M of readers = 36.22M · read once',
      'Adds what it has stored for the last 2 and last 3 tokens, through a gate that decides how much (<a class="xref" href="#engram"></a>).'],
    inner: ['Layers 2 to 21', '20 layers × 6.93M = 138.61M weights · 4-bit (NVFP4)',
      'Each has 12-head attention (2.36M weights) and a middle part of 1,984 neurons (4.57M). Every other layer sees all 2,048 tokens it can read at once; the rest look back 512.'],
    last: ['Layer 22', 'attention + middle part · 16-bit',
      'The last layer, kept in 16-bit like the first. Its output goes straight to the scoring step.'],
    out: ['Output scores', '16,384 scores · reuses the token table',
      "Compares the final 768 numbers with every row of the token table to score all 16,384 tokens. Scores are capped at ±30, a guard against unstable training."],
  };
  const stackDetail = $('#stackDetail');
  function showPart(key) {
    const [t, k, d] = PARTS[key];
    const p = el('p'); p.innerHTML = d; fillXrefs(p);   // d is this file's own text
    stackDetail.replaceChildren(el('h3', null, t), el('p', 'sd-k', k), p);
    $$('#stackList button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.part === key)));
  }
  $$('#stackList button').forEach(b => b.addEventListener('click', () => showPart(b.dataset.part)));
  showPart('inner');

  /* 10: the Engram's 8 tables, one row lit in each (decoration) */
  $('#efGrid')?.replaceChildren(...Array.from({ length: 8 }, (_, k) => { const s = el('span'); const i = el('i'); i.style.setProperty('--y', (8 + (k * 37) % 36) + 'px'); s.append(i); return s; }));

  /* 11: one weight in each format */
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  const toBF16 = v => { f32[0] = v; const b = u32[0]; const r = (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000; u32[0] = r >>> 0; return f32[0]; };
  const E4M3 = (() => {   // every non-negative FP8 e4m3 value: exponent bias 7, largest 448
    const v = new Set([0]);
    for (let e = 0; e < 16; e++) for (let m = 0; m < 8; m++) {
      if (e === 15 && m === 7) continue;   // NaN
      v.add(e === 0 ? (m / 8) * 2 ** -6 : (1 + m / 8) * 2 ** (e - 7));
    }
    return [...v].sort((a, b) => a - b);
  })();
  const FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const nearest = (grid, v) => { const s = Math.sign(v) || 1, a = Math.abs(v); let best = grid[0]; for (const g of grid) if (Math.abs(g - a) < Math.abs(best - a)) best = g; return s * best; };
  const rdSlider = $('#rdSlider'), rdOut = $('#rdOut');
  function showRound() {
    const v = rdSlider.value / 1000;
    $('#rdVal').textContent = v.toFixed(4);
    f32[0] = v;
    const rows = [['32-bit', f32[0]], ['16-bit (BF16)', toBF16(v)], ['8-bit (FP8)', nearest(E4M3, v)], ['4-bit, scale 0.2', nearest(FP4, v / 0.2) * 0.2]];
    rdOut.replaceChildren(...rows.map(([n, q], k) => {
      const li = el('li', k === 3 ? 'ours' : null);
      li.append(el('span', null, n), el('b', null, q.toFixed(k === 0 ? 7 : 4)), el('i', null, v ? `off by ${(Math.abs(q - v) / v * 100).toFixed(k === 0 ? 5 : 1)}%` : 'exact'));
      return li;
    }));
    const q4 = nearest(FP4, v / 0.2);
    $('#rdWork').textContent = `4-bit, step by step: ${v.toFixed(4)} ÷ 0.2 = ${(v / 0.2).toFixed(3)} → the nearest number 4-bit can write is ${q4} → ${q4} × 0.2 = ${(q4 * 0.2).toFixed(4)}`;
  }
  rdSlider.addEventListener('input', showRound);
  showRound();

  /* 12: a block of 16 weights rounded to 4-bit (random example weights) */
  const nvGrid = $('#nvGrid'), nvMsg = $('#nvMsg');
  let nvW = [];
  const gauss = () => { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  function nvShow(rounded) {
    const big = Math.max(...nvW.map(Math.abs)), scale = big / 6;
    const q = nvW.map(w => nearest(FP4, w / scale) * scale);
    nvGrid.replaceChildren(...nvW.map((w, i) => {
      const c = el('div', 'nv-cell' + (rounded && Math.abs(q[i] - w) > 0.05 * big ? ' moved' : ''));
      c.append(el('span', 'a', w.toFixed(4)), el('span', 'b', rounded ? q[i].toFixed(4) : ''));
      return c;
    }));
    if (!rounded) { nvMsg.textContent = 'Sixteen example weights, as training stores them.'; return; }
    const err = nvW.reduce((s, w, i) => s + Math.abs(q[i] - w), 0) / nvW.reduce((s, w) => s + Math.abs(w), 0);
    nvMsg.textContent = `The largest (${big.toFixed(4)}) sets the scale: ÷ 6 = ${scale.toFixed(4)}. Each weight became the nearest of 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6 times it. Average change: ${(err * 100).toFixed(1)}% of the weights' size.`;
  }
  function nvNew() { nvW = Array.from({ length: 16 }, () => +(gauss() * 0.02).toFixed(4)); nvShow(false); }
  $('#nvRound').addEventListener('click', () => nvShow(true));
  $('#nvNew').addEventListener('click', nvNew);
  nvNew();

  /* 14: memory for a model of any size (rules of thumb, not measurements) */
  const memSlider = $('#memSlider'), memOut = $('#memOut');
  const MEM_LO = 50e6, MEM_HI = 70e9, NANO = 201.5e6;
  const memSize = x => MEM_LO * (MEM_HI / MEM_LO) ** (x / 100);
  memSlider.value = Math.round(100 * Math.log(NANO / MEM_LO) / Math.log(MEM_HI / MEM_LO));
  function showMem() {
    const n = +memSlider.value === Math.round(100 * Math.log(NANO / MEM_LO) / Math.log(MEM_HI / MEM_LO)) ? NANO : memSize(+memSlider.value);
    $('#memVal').textContent = n === NANO ? '201.5M' : fmtM(n);
    const card = b => (b <= 12e9 ? 'fits a 12 GB laptop card' : b <= 32e9 ? 'one 32 GB card' : b <= 80e9 ? 'one 80 GB data-centre card' : `${Math.ceil(b / 80e9)}+ data-centre cards`);
    const rows = [['Training, about 16 bytes a weight', n * 16], ['Answering in 16-bit, 2 bytes a weight', n * 2], ['If every weight were 4-bit, about 0.56 bytes', n * 4.5 / 8]];
    memOut.replaceChildren(...rows.map(([t, b], k) => { const li = el('li', k === 2 ? 'ours' : null); li.append(el('span', null, t), el('b', null, fmtGB(b)), el('i', null, card(b))); return li; }));
  }
  memSlider.addEventListener('input', showMem);
  showMem();

  /* SVG helpers for the two line charts */
  const SVGNS2 = 'http://www.w3.org/2000/svg';
  const sv = (tag, attrs, text) => { const n = document.createElementNS(SVGNS2, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text != null) n.textContent = text; return n; };
  function hoverChart(svg, W, H, pad, xs, ys, onAt) {
    const cross = sv('line', { class: 'c-cross', y1: pad.t, y2: H - pad.b, x1: -10, x2: -10 });
    const dot = sv('circle', { class: 'c-dot', r: 6, cx: -20, cy: -20, opacity: 0 });
    const hit = sv('rect', { class: 'c-hit', x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b });
    svg.append(cross, dot, hit);
    const move = e => {
      const r = svg.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width * W;
      const k = onAt(x);
      cross.setAttribute('x1', xs(k)); cross.setAttribute('x2', xs(k));
      dot.setAttribute('cx', xs(k)); dot.setAttribute('cy', ys(k)); dot.setAttribute('opacity', 1);
    };
    hit.addEventListener('pointermove', move);
    hit.addEventListener('pointerdown', move);
  }

  /* 15: nano's learning-rate schedule: warm-up over 2%, then cosine to zero (peak 0.0039, 57,220 updates) */
  const STEPS = 57220, PEAK = 0.0039, WARM = Math.round(0.02 * STEPS);
  const lrAt = s => (s < WARM ? PEAK * s / WARM : PEAK * 0.5 * (1 + Math.cos(Math.PI * (s - WARM) / (STEPS - WARM))));
  (function drawSched() {
    const svg = $('#schedChart'), W = 720, H = 300, pad = { l: 66, r: 16, t: 16, b: 40 };
    const X = s => pad.l + s / STEPS * (W - pad.l - pad.r), Y = v => H - pad.b - v / 0.0042 * (H - pad.t - pad.b);
    svg.replaceChildren();
    [0, 0.001, 0.002, 0.003, 0.004].forEach(v => { svg.append(sv('line', { class: 'c-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), sv('text', { class: 'c-lbl', x: pad.l - 10, y: Y(v) + 4, 'text-anchor': 'end' }, v.toFixed(3))); });
    [0, 10000, 20000, 30000, 40000, 50000].forEach(s => svg.append(sv('text', { class: 'c-lbl', x: X(s), y: H - pad.b + 22, 'text-anchor': 'middle' }, s ? (s / 1000) + 'k' : '0')));
    svg.append(sv('text', { class: 'c-lbl', x: W - pad.r, y: H - 4, 'text-anchor': 'end' }, 'update'));
    svg.append(sv('text', { class: 'c-lbl', x: W - pad.r, y: pad.t + 12, 'text-anchor': 'end' }, 'learning rate ↑'));
    const pts = []; for (let s = 0; s <= STEPS; s += 200) pts.push(`${X(s).toFixed(1)},${Y(lrAt(s)).toFixed(1)}`);
    svg.append(sv('polyline', { class: 'c-line', points: pts.join(' ') }));
    svg.append(sv('text', { class: 'c-note', x: X(WARM) + 10, y: Y(PEAK) - 6 }, 'peak 0.0039 after 2% warm-up'));
    const read = $('#schedRead');
    hoverChart(svg, W, H, pad, s => X(s), s => Y(lrAt(s)), x => {
      const s = Math.round(clamp((x - pad.l) / (W - pad.l - pad.r)) * STEPS);
      read.textContent = `Update ${nf(s)}: learning rate ${lrAt(s).toFixed(5)}`;
      return s;
    });
  })();

  /* 17: the run's held-out error (lower is better), checks from the server log */
  const CURVE = [[250, 1.1269], [500, 0.8214], [1000, 0.7251], [2000, 0.6613], [5000, 0.6162], [10000, 0.598], [20000, 0.5786],
    [30000, 0.5636], [40000, 0.5467], [50000, 0.5316], [51250, 0.5299], [55000, 0.5273], [57220, 0.5265]];
  (function drawCurve() {
    const svg = $('#curveChart'), W = 1400, H = 440, pad = { l: 70, r: 150, t: 16, b: 44 };
    const X = s => pad.l + s / STEPS * (W - pad.l - pad.r), Y = v => pad.t + (1.15 - v) / (1.15 - 0.5) * (H - pad.t - pad.b);
    svg.replaceChildren();
    svg.append(sv('rect', { class: 'c-anneal', x: X(51498), y: pad.t, width: X(STEPS) - X(51498), height: H - pad.t - pad.b }));
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1].forEach(v => svg.append(sv('line', { class: 'c-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), sv('text', { class: 'c-lbl', x: pad.l - 10, y: Y(v) + 4, 'text-anchor': 'end' }, v.toFixed(1))));
    [0, 10000, 20000, 30000, 40000, 50000].forEach(s => svg.append(sv('text', { class: 'c-lbl', x: X(s), y: H - pad.b + 24, 'text-anchor': 'middle' }, s ? (s / 1000) + 'k' : '0')));
    svg.append(sv('text', { class: 'c-lbl', x: W - pad.r, y: H - 6, 'text-anchor': 'end' }, 'update'));
    svg.append(sv('text', { class: 'c-lbl', x: X(14000), y: pad.t + 14, 'text-anchor': 'start' }, '↑ held-out error per letter (lower is better)'));
    svg.append(sv('line', { class: 'c-goal', x1: pad.l, x2: W - pad.r, y1: Y(0.53), y2: Y(0.53) }));
    svg.append(sv('rect', { class: 'c-band', x: W - pad.r + 8, width: 14, y: Y(0.58), height: Y(0.53) - Y(0.58), rx: 3 }));
    svg.append(sv('text', { class: 'c-note', x: W - pad.r + 30, y: Y(0.555) + 4 }, 'forecast 0.53–0.58'));
    svg.append(sv('text', { class: 'c-note', x: W - pad.r + 30, y: Y(0.53) + 22 }, 'goal 0.53'));
    svg.append(sv('text', { class: 'c-note', x: X(51498) - 8, y: pad.t + 18, 'text-anchor': 'end' }, 'last 10%: best text only'));
    svg.append(sv('polyline', { class: 'c-line', points: CURVE.map(([s, v]) => `${X(s).toFixed(1)},${Y(v).toFixed(1)}`).join(' ') }));
    const read = $('#curveRead');
    hoverChart(svg, W, H, pad, k => X(CURVE[k][0]), k => Y(CURVE[k][1]), x => {
      let k = 0; CURVE.forEach(([s], i) => { if (Math.abs(X(s) - x) < Math.abs(X(CURVE[k][0]) - x)) k = i; });
      const [s, v] = CURVE[k];
      read.textContent = `Update ${nf(s)}: held-out error ${v}` + (v <= 0.53 ? ' (below the goal of 0.53)' : '');
      return k;
    });
  })();

  /* 19: forgetting after 500 updates at three chat learning rates (rise in held-out error over the base 0.52123) */
  const lrBox = $('#lrBars');
  hbars(lrBox, [
    { label: '0.0039 ÷ 20', sub: '0.000195', value: 1.54, shown: '+1.54%', cls: 'fail' },
    { label: '0.0039 ÷ 40', sub: '0.0000975', value: 0.94, shown: '+0.94%', cls: 'pass' },
    { label: '0.0039 ÷ 80', sub: '0.0000488 · used', value: 0.51, shown: '+0.51%', ours: true },
  ], { max: 2, guess: 1 });
  growOn('chat', lrBox);

  /* 21: the chat versions */
  const VERS = [
    ['v5', '', '500 updates at the tested rate', 'Passed every check: held-out 0.52380.'],
    ['v6', '', '2,000 updates, with practice on 5,060 facts it already knew', 'Held-out 0.52503.'],
    ['v7', 'good', 'A 4,000-update schedule; the copy at update 3,000 was kept', 'Went live on 4 Dec. Forgetting 0.96%; automatic fact quiz 97 of 117 in its own words.'],
    ['v8', 'bad', 'Full-sentence reading and fact practice', 'Bare one-to-three-word replies 54 → 1, but the name came out “Gunslam” and Paris became “Nice”. v7 stayed live.'],
    ['v9', 'bad', 'Long answers after short questions, taking room from old practice', '5 fewer facts on the quiz (within chance). Stopped; the rule since: add new practice on top.'],
    ['v10', '', 'The same practice, added on top with a longer run', 'Short replies after two quick questions 15 → 3 of 24. Name and maker right 9 of 12 in the big chat test (“Gunslam”).'],
    ['v11', '', '1,051 fixed practice answers; the System line on every chat', 'Forgetting 0.81%; facts 180 (177 on later sheets) against v7\'s 168 / 174, within chance; made-up details (counted by hand) 125 against 93–102; name 24 of 30.'],
    ['v12', 'bad', "Pico's practice recipe on nano", 'The longest answers, but the name right only 2 of 30 on its own. Failed.'],
    ['v13', 'bad', "v11's practice for 10,000 updates", 'Forgot 1.36%. Failed.'],
    ['v14', 'bad', 'General text up to 35%, and a “who asked again” set; 10,000 updates', 'Name 30 of 30 on its own, but forgot 1.05%: failed by 0.05.'],
    ['Blend', 'live', '25% v14 + 75% v11, averaged weight by weight (see Blending)', 'Forgetting 0.86%, name 29 of 30, facts 175 against v11\'s 177. Live since 7 Dec.'],
  ];
  const tlRow = $('#tlRow'), tlDetail = $('#tlDetail');
  function showVer(k) {
    const [n, , ch, res] = VERS[k];
    const a = el('div'); a.append(el('p', 'td-k', 'What changed'), el('p', null, ch));
    const b = el('div'); b.append(el('p', 'td-k', 'What happened'), el('p', null, res));
    tlDetail.replaceChildren(el('h3', null, n === 'Blend' ? 'The blend' : n), a, b);
    $$('button', tlRow).forEach((x, i) => x.setAttribute('aria-pressed', String(i === k)));
  }
  tlRow.replaceChildren(...VERS.map(([n, cls], k) => {
    const li = el('li'), b = el('button', cls); b.type = 'button';
    b.append(el('b', null, n), el('i'), el('small', null, { good: 'went live', bad: 'failed', live: 'live now', '': 'kept going' }[cls]));
    b.addEventListener('click', () => showVer(k));
    li.append(b); return li;
  }));
  showVer(2);

  /* 23: measured blends between v11 and v14 (share of v14) */
  const BLENDS = [
    { name: 'v11 alone', forget: 0.81, name30: 24, more9: 0, facts: '177' },
    { name: '25% v14 + 75% v11 · live', forget: 0.86, name30: 29, more9: 1, facts: '175' },
    { name: '50% v14 + 50% v11', forget: 0.87, name30: 30, more9: 2, facts: 'not marked' },
    { name: '75% v14 + 25% v11', forget: 0.98, name30: 29, more9: 3, facts: 'not marked' },
    { name: 'v14 alone', forget: 1.05, name30: 30, more9: 5, facts: '173 (own sheet)' },
  ];
  const blendSlider = $('#blendSlider'), blendOut = $('#blendOut');
  function showBlend() {
    const b = BLENDS[+blendSlider.value];
    const tile = (k, v, n, cls) => { const d = el('div', cls); d.append(el('p', 'bo-k', k), el('p', 'bo-v', v), el('p', 'bo-n', n)); return d; };
    blendOut.replaceChildren(
      tile('Forgetting', b.forget.toFixed(2) + '%', b.forget < 1 ? 'passes (under 1%)' : 'fails (1% or more)', b.forget < 1 ? 'pass' : 'fail'),
      tile('Name right', `${b.name30} / 30`, 'with no page protection', b.name30 >= 29 ? 'pass' : ''),
      tile('“Explain more” misread', `${b.more9} / 9`, 'follow-ups misread; lower is better', b.more9 <= 1 ? 'pass' : b.more9 >= 3 ? 'fail' : ''),
      tile('Facts right', b.facts, 'of 300, hand-marked', ''));
    blendSlider.setAttribute('aria-valuetext', b.name);
  }
  blendSlider.addEventListener('input', showBlend);
  showBlend();

  /* 24: LoRA size on nano (arithmetic: r × (in + out) per matrix; per layer qkv 768→2304, o 768→768, up 768→3968, down 1984→768) */
  const RANKS = [4, 8, 16, 32, 64, 128], loraSlider = $('#loraSlider'), loraOut = $('#loraOut');
  function showLora() {
    const r = RANKS[+loraSlider.value];
    $('#loraVal').textContent = r;
    const one = 2 * 768 * r, all = r * 12096 * 22;
    const rows = [['One 768 × 768 matrix, full', 589824, ''], ['… with LoRA at this rank', one, (one / 589824 * 100).toFixed(1) + '% of it'],
      ["All of nano's 22 layers with LoRA", all, (all / 201535752 * 100).toFixed(2) + '% of nano']];
    loraOut.replaceChildren(...rows.map(([t, n, p], k) => { const li = el('li', k ? 'ours' : null); li.append(el('span', null, t), el('b', null, nf(n)), el('i', null, p)); return li; }));
  }
  loraSlider.addEventListener('input', showLora);
  showLora();

  /* 25: benchmarks, measured 9 Dec with one scoring file for every model (work/scratch/bench) */
  const MODELS = [
    ['SlingerGPT 1 nano', '201.5M · 30B tokens', true, { say: 97, pick: 103, hs: 39.3, arce: 53.6, arcc: 27.7, obqa: 33.6, wino: 52.7, avg: 41.4 }],
    ['SlingerGPT 1 pico', '97M · 6B tokens', true, { say: 56, pick: 82, hs: 33.2, arce: 48.0, arcc: 24.5, obqa: 30.6, wino: 48.0, avg: 36.8 }],
    ['GPT-2 small', '124M · 40 GB of web text', false, { say: 25, pick: 73, hs: 31.3, arce: 43.9, arcc: 22.8, obqa: 27.4, wino: 50.4, avg: 35.2 }],
    ['GPT-2 medium', '355M · 40 GB of web text', false, { say: 52, pick: 88, hs: 39.8, arce: 49.5, arcc: 25.7, obqa: 29.6, wino: 53.0, avg: 39.5 }],
    ['GPT-Neo', '125M · 300B tokens', false, { say: 21, pick: 76, hs: 30.6, arce: 43.8, arcc: 23.2, obqa: 26.6, wino: 51.9, avg: 35.2 }],
    ['Pythia', '160M · 300B tokens', false, { say: 21, pick: 74, hs: 30.6, arce: 44.7, arcc: 24.4, obqa: 27.8, wino: 52.4, avg: 36.0 }],
    ['Pythia', '410M · 300B tokens', false, { say: 49, pick: 93, hs: 40.6, arce: 52.9, arcc: 24.2, obqa: 29.4, wino: 52.8, avg: 40.0 }],
    ['SmolLM2', '135M · 2T tokens', false, { say: 101, pick: 110, hs: 43.5, arce: 64.4, arcc: 29.1, obqa: 33.8, wino: 53.4, avg: 44.9 }],
    ['SmolLM2', '360M · 4T tokens', false, { say: 111, pick: 117, hs: 56.5, arce: 70.2, arcc: 36.4, obqa: 37.0, wino: 59.4, avg: 51.9 }],
  ];
  const TESTS = [
    ['say', 'Quiz: own words', '117 general-knowledge sentences to finish (“The capital of France is”), in its own words. Out of 117; no guessing floor.', 117, null, v => String(v)],
    ['pick', 'Quiz: picking', 'The same 117 questions, picking the likeliest of four answers. Guessing gets about 29.', 117, 29.25, v => String(v)],
    ['avg', 'Five-test average', 'Average of the five standard tests below. Guessing gets about 30%.', 100, 30, v => v.toFixed(1) + '%'],
    ['hs', 'HellaSwag', 'Pick the sensible ending of an everyday scene (10,042 questions). Guessing: 25%.', 100, 25, v => v.toFixed(1) + '%'],
    ['arce', 'ARC Easy', 'School science questions, easy set (2,376). Guessing: about 25%.', 100, 25, v => v.toFixed(1) + '%'],
    ['arcc', 'ARC Challenge', 'School science questions, hard set (1,172). Guessing: about 25%.', 100, 25, v => v.toFixed(1) + '%'],
    ['obqa', 'OpenBookQA', 'Science questions that need a fact plus common sense (500). Guessing: 25%.', 100, 25, v => v.toFixed(1) + '%'],
    ['wino', 'WinoGrande', 'Who does “he” or “it” mean? (1,267). Guessing: 50%.', 100, 50, v => v.toFixed(1) + '%'],
  ];
  const benchBox = $('#benchBars'), benchTabs = $('#benchTabs');
  function showBench(key) {
    const [, , cap, max, guess, show] = TESTS.find(t => t[0] === key);
    $('#benchCap').textContent = cap + ' Higher is better.';
    const rows = MODELS.map(([n, sub, ours, s]) => ({ label: n, sub, ours, value: s[key], shown: show(s[key]) })).sort((a, b) => b.value - a.value);
    hbars(benchBox, rows, { max, guess });
    $$('.seg-b', benchTabs).forEach(b => b.setAttribute('aria-checked', String(b.dataset.k === key)));
  }
  benchTabs.replaceChildren(...TESTS.map(([k, name]) => { const b = el('button', 'seg-b', name); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.k = k; b.addEventListener('click', () => showBench(k)); return b; }));
  showBench('say');
  growOn('bench', benchBox);

  function relayoutDemos() { /* every chart here is an SVG with a viewBox or plain CSS: nothing to re-measure */ }


  /* BUILD:polish START */
  /* ------------------------------------------------------------------ deck-wide polish */
  // Entrances are CSS keyed to .slide.on (styles.css, BUILD:polish). This adds what CSS cannot do alone: decorative
  // layers, a few measurements, the cost chart drawing itself, clickable harness rings, the four-part bar and the
  // slide list. Everything is skipped or shown in its final state under reduced motion and in flow (phone) mode.
  const SVGNS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs = {}) => { const n = document.createElementNS(SVGNS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };
  const motionOn = () => !reduced && isDeck();
  const chain = (id, fn) => { const prev = hooks[id]; hooks[id] = () => fn(prev); };
  const frameOf = id => $(`#${id} > .frame`);
  // position of a node inside its slide's 1600 × 860 canvas, from layout offsets (unaffected by any transform)
  const canvasPos = n => { let x = 0, y = 0; for (let p = n; p && !p.classList?.contains('frame'); p = p.offsetParent) { x += p.offsetLeft; y += p.offsetTop; } return { x, y, w: n.offsetWidth, h: n.offsetHeight }; };

  // .pz-in marks a slide for a moment after it arrives, for entrances that must not replay on every click
  const pzTimers = new Map();
  const classWatch = new MutationObserver(recs => {
    for (const r of recs) {
      const s = r.target, on = s.classList.contains('on'), was = (r.oldValue || '').split(/\s+/).includes('on');
      if (on === was) continue;
      clearTimeout(pzTimers.get(s));
      s.classList.toggle('pz-in', on);
      if (on) pzTimers.set(s, setTimeout(() => s.classList.remove('pz-in'), 2600));
    }
  });
  slides.forEach(s => classWatch.observe(s, { attributes: true, attributeFilter: ['class'], attributeOldValue: true }));

  /* finish: a slow drifting glow behind every dark slide */
  $$('.slide.dark').forEach(s => { const g = el('div', 'pz-glow'); g.setAttribute('aria-hidden', 'true'); s.prepend(g); });

  /* finish: a soft sheen that follows the cursor across plain cards */
  let sheenCard = null, sheenXY = null, sheenRaf = 0;
  document.addEventListener('pointermove', e => {
    if (!isDeck() || e.pointerType === 'touch') return;
    const c = e.target.closest?.('.slide.on .card') || null;
    if (c && !c.dataset.pzSheen) {
      c.dataset.pzSheen = getComputedStyle(c).backgroundImage === 'none' ? 'on' : 'off';
      c.classList.toggle('pz-sheen', c.dataset.pzSheen === 'on');
    }
    sheenCard = c && c.classList.contains('pz-sheen') ? c : null;
    if (!sheenCard) return;
    sheenXY = [e.clientX, e.clientY];
    if (!sheenRaf) sheenRaf = requestAnimationFrame(() => {
      sheenRaf = 0;
      if (!sheenCard || !sheenXY) return;
      const r = sheenCard.getBoundingClientRect();
      sheenCard.style.setProperty('--pz-mx', Math.round((sheenXY[0] - r.left) / S) + 'px');
      sheenCard.style.setProperty('--pz-my', Math.round((sheenXY[1] - r.top) / S) + 'px');
    });
  }, { passive: true });

  /* bottom bar: the parts of the talk on the progress track, read from the title slide's agenda */
  const PZ_PARTS = (() => {
    const parts = $$('.hero-agenda a[href^="#"]').map(a => ({
      jump: slides.findIndex(s => s.id === a.getAttribute('href').slice(1)),
      name: [...a.childNodes].filter(n => n.nodeType === 3).map(n => n.nodeValue).join('').trim() || a.textContent.trim(),
    })).filter(p => p.jump >= 0).sort((p, q) => p.jump - q.jump);
    if (!parts.length) parts.push({ jump: 0, name: 'The talk' });
    parts.forEach((p, k) => { p.from = k ? p.jump : 0; });
    parts.forEach((p, k) => { p.to = k < parts.length - 1 ? parts[k + 1].from - 1 : slides.length - 1; });
    return parts;
  })();
  const partOf = i => Math.max(0, PZ_PARTS.findIndex(p => i >= p.from && i <= p.to));
  const COUNT_WORDS = ['One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight'];
  const partName = k => `Part ${k + 1} of ${PZ_PARTS.length} · ${PZ_PARTS[k].name}`;
  const slideName = s => (s.dataset.label || s.id).replace(/^\d+\s*·\s*/, '');
  const pzTrack = el('div', 'pz-track');
  const pzLabel = el('p', 'pz-label');
  const pzSegs = el('div', 'pz-segs');
  pzSegs.setAttribute('role', 'group');
  pzSegs.setAttribute('aria-label', 'Parts of the talk');
  let peek = -1;
  const segBtns = PZ_PARTS.map((p, k) => {
    const b = el('button', 'pz-seg');
    b.type = 'button';
    b.style.flexGrow = p.to - p.from + 1;
    b.setAttribute('aria-label', `Go to part ${k + 1} of ${PZ_PARTS.length}: ${p.name}, slides ${p.from + 1} to ${p.to + 1}`);
    const track = el('span', 'pz-seg-bar');
    track.append(el('span', 'pz-seg-fill'));
    b.append(track);
    b.addEventListener('click', e => { go(p.jump); if (e.detail) b.blur(); });
    b.addEventListener('pointerenter', () => { peek = k; paintParts(); });
    b.addEventListener('pointerleave', () => { peek = -1; paintParts(); });
    b.addEventListener('focus', () => { peek = k; paintParts(); });
    b.addEventListener('blur', () => { peek = -1; paintParts(); });
    return b;
  });
  pzSegs.append(...segBtns);
  pzTrack.append(pzLabel, pzSegs);
  $('#barTrack').after(pzTrack);

  // the slide counter opens the slide list
  const barCount = $('#barCount');
  const countBtn = el('button', 'pz-count');
  countBtn.type = 'button';
  countBtn.setAttribute('aria-haspopup', 'dialog');
  countBtn.setAttribute('aria-expanded', 'false');
  countBtn.setAttribute('aria-controls', 'pzNav');
  countBtn.innerHTML = '<svg class="pz-count-ico" viewBox="0 0 14 14" aria-hidden="true"><rect width="6" height="6" rx="1.5"/><rect x="8" width="6" height="6" rx="1.5"/><rect y="8" width="6" height="6" rx="1.5"/><rect x="8" y="8" width="6" height="6" rx="1.5"/></svg>';
  barCount.replaceWith(countBtn);
  countBtn.append(barCount);

  const nav = $('#pzNav'), navGrid = $('#pzNavGrid');
  $('#pzNavTitle').textContent = `All ${slides.length} slides`;
  navGrid.replaceChildren(...PZ_PARTS.map((p, k) => {
    const sec = el('section', 'pz-nav-part');
    sec.append(el('p', 'pz-nav-pn', `Part ${k + 1}`), el('p', 'pz-nav-pt', p.name));
    const list = el('ol', 'pz-nav-list');
    for (let i = p.from; i <= p.to; i++) {
      const a = el('a', 'pz-nav-item');
      a.setAttribute('href', '#' + slides[i].id);
      a.dataset.i = i;
      a.append(el('span', 'pz-nav-n', String(i + 1).padStart(2, '0')), el('span', 'pz-nav-t', slideName(slides[i])));
      const li = el('li');
      li.append(a);
      list.append(li);
    }
    sec.append(list);
    return sec;
  }));
  const navItems = $$('.pz-nav-item', nav);
  const navOpen = () => !nav.hidden;
  let navBack = null;
  function markNav() {
    navItems.forEach(a => { if (+a.dataset.i === cur) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
    $$('.pz-nav-part', nav).forEach((s, k) => s.classList.toggle('is-cur', k === partOf(cur)));
  }
  function openNav() {
    if (!isDeck() || navOpen()) return;
    markNav();
    navBack = document.activeElement;
    nav.hidden = false;
    countBtn.setAttribute('aria-expanded', 'true');
    navItems.find(a => +a.dataset.i === cur)?.focus({ preventScroll: true });
  }
  function closeNav(jumped = false) {
    if (!navOpen()) return;
    nav.hidden = true;
    countBtn.setAttribute('aria-expanded', 'false');
    const back = !jumped && navBack?.isConnected && navBack !== document.body ? navBack : countBtn;
    back.focus?.({ preventScroll: true });
  }
  countBtn.addEventListener('click', () => (navOpen() ? closeNav() : openNav()));
  // an item is a plain #link: the deck's own link handler moves to the slide; this only closes the list
  nav.addEventListener('click', e => {
    if (e.target.closest('[data-pz-close]')) closeNav();
    else if (e.target.closest('.pz-nav-item')) { closeNav(true); if (e.detail) document.activeElement?.blur(); }
  });
  const partStarts = PZ_PARTS.map(p => navItems.findIndex(a => +a.dataset.i === p.from));
  addEventListener('keydown', e => {
    const mods = e.ctrlKey || e.metaKey || e.altKey;
    if (navOpen()) {
      const i = navItems.indexOf(document.activeElement);
      const to = j => navItems[clamp(j, 0, navItems.length - 1)].focus();
      const across = d => { // same row in the neighbouring part
        const k = partOf(i < 0 ? cur : +navItems[i].dataset.i), row = i < 0 ? 0 : i - partStarts[k];
        const n = clamp(k + d, 0, PZ_PARTS.length - 1), p = PZ_PARTS[n];
        to(partStarts[n] + Math.min(row, p.to - p.from));
      };
      let handled = !mods;
      if (handled) switch (e.key) {
        case 'Escape': case 'g': case 'G': closeNav(); break;
        case 'ArrowDown': to(i + 1); break;
        case 'ArrowUp': to(i < 0 ? 0 : i - 1); break;
        case 'ArrowRight': across(1); break;
        case 'ArrowLeft': across(-1); break;
        case 'Home': case 'PageUp': to(0); break;
        case 'End': case 'PageDown': to(navItems.length - 1); break;
        case ' ': if (i >= 0) navItems[i].click(); else handled = false; break;
        case 'Tab': {
          const f = $$('button, a', nav), j = f.indexOf(document.activeElement);
          f[((e.shiftKey ? j - 1 : j + 1) + f.length) % f.length].focus();
          break;
        }
        default: handled = false;
      }
      if (e.key === 'Escape') handled = true;
      if (handled) { e.preventDefault(); e.stopImmediatePropagation(); }
      return;
    }
    if ((e.key === 'g' || e.key === 'G') && !mods && isDeck() && !e.target.closest?.('input, textarea, select, [contenteditable]')) {
      e.preventDefault();
      openNav();
    }
  }, true);
  // while the list is open the wheel belongs to it, not to the deck
  addEventListener('wheel', e => { if (navOpen()) e.stopImmediatePropagation(); }, { capture: true, passive: true });

  function paintParts() {
    const k = partOf(cur);
    segBtns.forEach((b, j) => {
      const p = PZ_PARTS[j];
      b.style.setProperty('--f', cur > p.to ? 1 : cur < p.from ? 0 : (cur - p.from + 1) / (p.to - p.from + 1));
      b.classList.toggle('is-peek', j === peek);
      if (j === k) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    pzLabel.classList.toggle('is-peek', peek >= 0);
    pzLabel.textContent = peek >= 0 ? `Go to part ${peek + 1} · ${PZ_PARTS[peek].name}`
      : cur === 0 ? `${COUNT_WORDS[PZ_PARTS.length - 1] || PZ_PARTS.length} parts` : slides[cur].dataset.bar || partName(k);   // a closing slide names itself
    countBtn.setAttribute('aria-label', `Slide ${cur + 1} of ${slides.length}. Open the slide list (G)`);
    if (navOpen()) markNav();
  }
  // updateBar() rewrites the counter on every move: follow it rather than touching go()
  new MutationObserver(paintParts).observe(barCount, { childList: true, characterData: true, subtree: true });
  paintParts();

  // layout-dependent pieces are measured in canvas px; redo them when fonts arrive or the mode changes
  const remeasure = () => { if (isDeck()) relayoutDemos(); else closeNav(); };
  document.fonts?.ready.then(remeasure);
  let pzResize = 0;
  addEventListener('resize', () => { clearTimeout(pzResize); pzResize = setTimeout(remeasure, 200); });
  /* BUILD:polish END */

  /* ------------------------------------------------------------------ start */
  function relayout() {
    const modeChanged = fit();
    relayoutDemos();
    if (modeChanged) {
      slides.forEach(s => s.classList.remove('on'));
      visible.clear();
      if (isDeck()) go(cur, true); else slides[cur].scrollIntoView();
    }
  }
  let resizeT = 0;
  addEventListener('resize', () => { clearTimeout(resizeT); resizeT = setTimeout(relayout, 120); });
  document.fonts?.ready.then(relayoutDemos);

  fit();
  const startId = location.hash.slice(1);
  cur = Math.max(0, slides.findIndex(s => s.id === startId));
  if (isDeck()) go(cur, true);
  else if (cur) slides[cur].scrollIntoView();
  updateBar();
})();
