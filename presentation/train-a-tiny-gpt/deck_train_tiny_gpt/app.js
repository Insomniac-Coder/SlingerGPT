/* Train a tiny GPT — slide deck logic (framework from The Next Word Is Ours, as in Build your own LLM). Plain script, no dependencies, works from file://. */
(() => {
  'use strict';

  /* ------------------------------------------------------------------ helpers */
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const html = document.documentElement;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const REDUCED = reduced;
  const STILL = /[?&]still\b/.test(location.search);   // screenshots: no motion at all
  if (STILL) html.classList.add('still');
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
  if (!reduced && !/[?&]still\b/.test(location.search)) html.classList.add('js-motion');   // ?still: screenshots with no entrance effects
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
    if (a.classList.contains('xref') || a.closest('.trip')) { backTo = cur; backBtn.textContent = `Back to slide ${cur + 1}`; backBtn.hidden = false; }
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
      r.children[2].textContent = (it.p * 100 < 1 && it.p > 0 ? '<1' : it.p < 0.1 ? (it.p * 100).toFixed(1) : Math.round(it.p * 100)) + '%';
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

  function relayoutDemos() { /* every chart here is an SVG with a viewBox or plain CSS: nothing to re-measure */ }


  /* BUILD:polish START */
  /* ------------------------------------------------------------------ deck-wide polish */
  // Entrances are CSS keyed to .slide.on (styles.css, BUILD:polish). This adds what CSS cannot do alone: decorative
  // layers, a few measurements, the cost chart drawing itself, clickable harness rings, the four-part bar and the
  // slide list. Everything is skipped or shown in its final state under reduced motion and in flow (phone) mode.
  const SVGNS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs = {}) => { const n = document.createElementNS(SVGNS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };
  const motionOn = () => !reduced && !STILL && isDeck();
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
    b.setAttribute('aria-label', `Go to part ${k + 1} of ${PZ_PARTS.length}: ${p.name}, ${p.from === p.to ? `slide ${p.from + 1}` : `slides ${p.from + 1} to ${p.to + 1}`}`);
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

  /* BUILD:teach START */
  /* ------------------------------------------------------------------ shared teaching pieces (the 21-slide deck)
     1. Trip map: <nav class="trip" data-here="norm"></nav> draws one character's trip (slide "model") as a row of
        stops and lights the ones named in data-here (space separated). data-note adds a short note at the end;
        data-back reverses the arrows (the backward pass). Stops: token tables norm attention ff scores softmax probs loss
        (stops: token tables attention ff layers probs loss; "loss" is drawn only when lit or with data-loss).
     2. Pseudo code: <figure class="pseudo"><figcaption>…</figcaption><pre>plain lines</pre></figure>. Text after "#" turns
        into a quiet comment; leading words repeat / for each / if / else / return / then are set in bold.
     3. player(root, steps, opts): a step-by-step animation with Play / Pause / Replay, "Next step" and a clickable list
        of the steps. steps: [{ cap: 'html', to(), ms } or { cap, to(), run: async ({ ok, tween }) => {} }]. Write cap as
        '<b>Short title.</b> One or two plain sentences.': the list shows every title, and the open step's sentences.
        to() puts the picture in the state at the END of that step (CSS transitions animate it); run() can animate by
        hand and must stop when `await ok(ms)` returns false. opts.reset() puts the picture in its starting state.
        It resets and plays once each time its slide comes on screen; with reduced motion it shows the end state. */
  // the story's stages (slides 5-12): Token -> Start numbers -> [Look back -> Think] x 5 layers -> Score -> (Loss).
  // data-here keys: token tables attention ff layers probs loss ("layers" lights the whole x 5 group).
  const STOPS = [['token', 'Token', 'tokens'], ['tables', 'Start numbers', 'tables'], ['attention', 'Look back', 'attention'],
    ['ff', 'Think', 'ff'], ['probs', 'Score', 'probs'], ['loss', 'Loss', 'loss']];
  $$('.trip').forEach(nav => {
    const here = (nav.dataset.here || '').split(/\s+/).filter(Boolean);
    const back = 'back' in nav.dataset;
    nav.setAttribute('aria-label', 'Where this slide sits in the story: one character\'s trip through the model');
    nav.classList.toggle('trip-back', back);
    const lit = k => here.includes(k) || (here.includes('layers') && (k === 'attention' || k === 'ff'));
    const chip = ([k, name, id]) => {
      const a = el('a', 'trip-chip' + (lit(k) ? ' here' : ''), name);
      a.href = '#' + id;
      if (lit(k)) a.setAttribute('aria-current', 'step');
      return a;
    };
    const arrow = () => el('span', 'trip-arr', back ? '←' : '→');
    const layer = el('span', 'trip-layer' + (here.includes('layers') ? ' here' : ''));
    const x5 = el('a', 'trip-x5', '× 5 layers');
    x5.href = '#norm';
    layer.append(chip(STOPS[2]), arrow(), chip(STOPS[3]), x5);
    const row = [chip(STOPS[0]), arrow(), chip(STOPS[1]), arrow(), layer, arrow(), chip(STOPS[4])];
    if (here.includes('loss') || 'loss' in nav.dataset) row.push(arrow(), chip(STOPS[5]));
    if (nav.dataset.note) row.push(el('span', 'trip-note', nav.dataset.note));
    nav.replaceChildren(...row);
  });

  $$('.pseudo pre').forEach(pre => {
    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    pre.innerHTML = pre.textContent.split('\n').map(line => {
      const h = line.indexOf('#');
      let code = esc(h < 0 ? line : line.slice(0, h));
      const note = h < 0 ? '' : `<span class="pc-c">${esc(line.slice(h))}</span>`;
      code = code.replace(/^(\s*)(repeat|for each|if|else|return|then|while)\b/, '$1<b class="pc-k">$2</b>');
      return code + note;
    }).join('\n');
  });

  // runs fn with every transition inside root switched off, so a state is reached at once
  const instant = (root, fn) => { root.classList.add('anim-instant'); fn(); void root.offsetWidth; root.classList.remove('anim-instant'); };
  const ease = k => 1 - Math.pow(1 - k, 3);
  const still = /[?&]still\b/.test(location.search);   // screenshots: every player shows its end state
  function player(root, steps, { reset = () => {}, autoplay = true } = {}) {
    const reduced = REDUCED || still;
    const id = root.closest('.slide').id;
    let ep = 0, at = -1, playing = false, paused = false;
    const side = $('.anim-side', root) || root;
    const ctl = el('div', 'anim-ctl');
    const playB = el('button', 'btn btn-small btn-primary anim-play', 'Play');
    const nextB = el('button', 'btn btn-small anim-next', 'Next step');
    playB.type = nextB.type = 'button';
    ctl.append(playB, nextB);
    const list = el('ol', 'anim-steps');
    const items = steps.map((s, k) => {
      const li = el('li');
      const b = el('button', 'anim-step');
      b.type = 'button';
      // cap '<b>Title.</b> detail': only the open step shows its detail, the rest show just the title
      const m = /^\s*<b>(.*?)<\/b>\s*(.*)$/s.exec(s.cap);
      b.innerHTML = `<span class="anim-n">${k + 1}</span><span class="anim-t">${m ? `<b>${m[1]}</b> <span class="anim-d">${m[2]}</span>` : s.cap}</span>`;
      b.addEventListener('click', () => { stop(); jump(k - 1); runOne(k); });
      li.append(b);
      return li;
    });
    list.append(...items);
    side.append(ctl, list);
    const paint = (now = -1) => {
      const open = now >= 0 ? now : at;
      items.forEach((li, k) => { li.classList.toggle('done', k <= at && k !== now); li.classList.toggle('now', k === now); li.classList.toggle('open', k === open); });
      playB.textContent = playing ? (paused ? 'Resume' : 'Pause') : at >= steps.length - 1 ? 'Replay' : at < 0 ? 'Play' : 'Play on';
      nextB.disabled = at >= steps.length - 1 && !playing;
    };
    const stop = () => { ep++; playing = false; paused = false; };
    const jump = k => { at = k; instant(root, () => { reset(); for (let i = 0; i <= k; i++) steps[i].to?.(); }); paint(); };
    const ctx = mine => {
      const alive = () => ep === mine;
      const ok = async (ms = 0) => { await sleep(ms); while (alive() && (paused || !isActive(id) || document.hidden)) await sleep(120); return alive(); };
      const tween = (ms, fn) => new Promise(res => {
        if (reduced) { fn(1); res(); return; }
        const t0 = performance.now();
        const tick = now => { if (!alive()) return;   /* cancelled: never resolves, so the old step stops here */ if (paused) { requestAnimationFrame(tick); return; } const k = clamp((now - t0) / ms); fn(ease(k)); if (k < 1) requestAnimationFrame(tick); else res(); };
        requestAnimationFrame(tick);
      });
      return { ok, tween, alive };
    };
    async function step(k, c) {
      paint(k);
      const s = steps[k];
      if (reduced) s.to?.();
      else if (s.run) await s.run(c);
      else { s.to?.(); await c.ok(s.ms ?? 1400); }
      if (!c.alive()) return false;
      at = k; paint();
      return true;
    }
    async function runOne(k) {
      const mine = ++ep; playing = true; paused = false;
      await step(k, ctx(mine));
      if (ep === mine) { playing = false; paint(); }
    }
    async function playFrom(k) {
      const mine = ++ep; playing = true; paused = false; paint(k);
      const c = ctx(mine);
      for (let i = k; i < steps.length; i++) {
        if (!await step(i, c)) return;
        if (i < steps.length - 1 && !await c.ok(500)) return;
      }
      if (ep === mine) { playing = false; paint(); }
    }
    playB.addEventListener('click', () => {
      if (playing) { paused = !paused; paint(items.findIndex(li => li.classList.contains('now'))); return; }
      if (at >= steps.length - 1) jump(-1);
      playFrom(at + 1);
    });
    // Next step: a step that is running is finished at once, then the next one plays
    nextB.addEventListener('click', () => {
      const now = items.findIndex(li => li.classList.contains('now'));
      if (playing) { stop(); jump(Math.max(at, now)); }
      if (at < steps.length - 1) runOne(at + 1);
    });
    const start = () => { stop(); if (reduced) { jump(steps.length - 1); return; } jump(-1); if (autoplay) sleep(700).then(() => { if (isActive(id) && at < 0 && !playing) playFrom(0); }); };
    chain(id, prev => { prev?.(); start(); });
    jump(reduced ? steps.length - 1 : -1);
    return { jump, play: () => playFrom(at + 1), stop: () => { stop(); paint(); } };
  }
  // ?measure: after loading, list every slide whose content is taller or wider than the 1600 × 860 canvas (tools/measure.sh)
  if (/[?&]measure\b/.test(location.search)) setTimeout(() => {
    const rows = slides.map((s, k) => { const p = $('.pad', s); return p ? [k + 1, s.id, p.scrollHeight, p.scrollWidth] : [k + 1, s.id, 0, 0]; });
    const pre = el('pre', null, JSON.stringify(rows));
    pre.id = 'measure';
    document.body.append(pre);
  }, 1500);
  /* BUILD:teach END */

  /* ------------------------------------------------------------------ this deck's live parts (parts/p*.js)
     Each part file runs before this one and pushes a function onto window.DECK_PARTS; it gets the helpers below. */
  const DECK = { $, $$, el, html, reduced, clamp, sleep, fmt, softmax, HL, hooks, slides, isDeck, isActive, setBars,
                 countUp, hbars, grow, growOn, sv, hoverChart, motionOn, chain, nf, player, instant, ease };
  (window.DECK_PARTS || []).forEach(f => { try { f(DECK); } catch (err) { console.error('deck part failed:', err); } });
  // Labels set in capitals (.trainer-k and friends) must not change quoted text: in this deck “m” and “M” are different
  // tokens. Every “…” inside them keeps its own case.
  $$('.trainer-k, .idea-k, .callout-title, .pseudo figcaption, .eyebrow').forEach(box => {
    const walk = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
    const texts = [];
    while (walk.nextNode()) if (/“[^”]*”/.test(walk.currentNode.nodeValue)) texts.push(walk.currentNode);
    texts.forEach(t => {
      const frag = document.createDocumentFragment();
      t.nodeValue.split(/(“[^”]*”)/).forEach((part, i) => frag.append(i % 2 ? el('span', 'asis', part) : document.createTextNode(part)));
      t.replaceWith(frag);
    });
  });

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
