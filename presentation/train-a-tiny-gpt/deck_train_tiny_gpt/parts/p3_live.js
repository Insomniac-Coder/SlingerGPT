/* Slide 23: train the real model from the deck. serve.py (opened with start_deck.cmd) runs demo_cpp/tiny_gpt.exe and
   passes its output here as it is printed; this reads the table rows and the samples out of that text. Opened any other
   way, the same view replays the rehearsal (demo_cpp/expected_output.txt) at the second each line appeared. */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, sv, nf, reduced } = D;
  if (!$('#live')) return;

  // demo_cpp/expected_output.txt, the rehearsal (a byte the console cannot show alone is written as U+FFFD)
  const REC = "Book: 771,503 characters, 79 different ones. Learning from the first 90%, testing on the last 10%.\nModel: 5 layers, 4 heads, width 128, looks back 64 characters = 1,020,111 weights.\nEach step reads 32 snippets of 64 characters. Loss = how surprised it is by each next character\n(4.37 = blind guessing, lower is better).\n\n\n--- what it writes after 0 steps ---\n?H�RGE,O YyJNkhjI�EpCx7r�SNM9.Sc�KES�95*aHE�RQ�rKFVhhDQiRskoW�7haz2ShjxY(-vQmXOu�EYzU1uX;zECNNB7QywiXTW�q(rX9N�AwOf9vdTv_Q mW?aXUEY�fh��d7O�KnUOauizh�YJ-b? G(�a*JB.sK:�zPbTn?Iq9m_;iXlctO��;Uv1wA�x)\n9_\n-------------------------------------\n\n  step   loss on text it learns from   loss on text it never saw   time\n    50                 3.53                         2.82        7 s\n   100                 2.58                         2.46       13 s\n\n--- what it writes after 100 steps ---\nor  thon\nb.\n\n“What as, s ditheoncha. y s ar de fosis oren tth heare bonerd buthollll, f tus aruter s Dathpinot st ind he he hen pathe. the Mre wisther on we. t\n”\n”\n’miy h\n\n\n”’yuprer nda n \n-------------------------------------\n\n   150                 2.41                         2.36       20 s\n   200                 2.34                         2.28       26 s\n\n--- what it writes after 200 steps ---\na war he overistox ghits arer, as fomad he rames donl winn catilld or an-inthe ochs thasse tourt anit ande ond aror\nthe\nacind he oow mikand y his wathas cith hared\nrary ly reat hand fout thas can har \n-------------------------------------\n\n   250                 2.24                         2.18       33 s\n   300                 2.14                         2.11       40 s\n\n--- what it writes after 300 steps ---\n“Corle; the To minis fe sers ticlesce, “\nto bintice ice ton of seaved rast Indought marded the\nmusbe aper lows in to if ore t sun to toe the sunrosaced erte of the hin theim is stanead,\nthe her?�\n-------------------------------------\n\n   350                 2.05                         2.02       47 s\n   400                 1.99                         1.95       54 s\n\n--- what it writes after 400 steps ---\n“I mare wale. I was hirre the mader sroven in a hing gether selly to the shise now to the wits oode he were proy lookets it to was helvaling\nive becteran and oup------i poust to this he she damowace\n-------------------------------------\n\n   450                 1.93                         1.92       61 s\n   500                 1.88                         1.87       68 s\n\n--- what it writes after 500 steps ---\nC“Creschome! Houck and though stere shace, suld of litterest\nanded in it, where was bearmeareds; and a Meneties)shicener\nday, nowerand were to the seethey? It the whe beary ques I with of me goad\nan\n-------------------------------------\n\n   550                 1.83                         1.82       75 s\n   600                 1.81                         1.80       82 s\n\n--- what it writes after 600 steps ---\nand he can to be dille--would the Miss to pet all sal was seencher’s there to his\nisspercurated him dreamed the nacknowerded the thank the near his\nmust to rea comemplise and would would souch have \n-------------------------------------\n\n   650                 1.76                         1.75       89 s\n   700                 1.74                         1.74       96 s\n\n--- what it writes after 700 steps ---\n\n\n\n\nI orefence the whomeny desed of, of which a reft nothat his to in A dowith strong Monseteried\napwionderming from of Mr. Deawh a fore shad it is the with nevot, as\ntwere that stray was it stract ou\n-------------------------------------\n\n   750                 1.71                         1.70      103 s\n   800                 1.69                         1.68      110 s\n\n--- what it writes after 800 steps ---\ngrouble of a ampater areep the looked or, and a cleates glity the to theigge of\nthe unaaw nothing). “Well ampenows what peatinHe which the Bland, the\nair of a lettle, were by fathing offully meres, \n-------------------------------------\n\n   850                 1.66                         1.67      117 s\n   900                 1.65                         1.65      124 s\n\n--- what it writes after 900 steps ---\nof him courtion, who be efore the teeple at of a ben, on wing an there\npoor it, and red to praced your the countook in she woulding him,” said MarKe\nWhat, and withder he strong of away makerned of t\n-------------------------------------\n\n   950                 1.64                         1.64      131 s\n  1000                 1.63                         1.63      138 s\n\n--- what it writes after 1000 steps ---\nagiation, and trutined anything to the was and a heir and forter in the\nmike scall of the windoughtley had him in the nothing about to his brought the\nall) of roumper,\nMiss for defty breating out his \n-------------------------------------\n\nSaved to tiny_gpt.bin. Try:  tiny_gpt write \"It was the\" 400\n";
  const DASHES = '-'.repeat(37);
  const STEPS = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000];

  const $status = $('#ltStatus'), $text = $('#ltText'), $chips = $('#ltChips'), $which = $('#ltWhich');
  const $start = $('#ltStart'), $stop = $('#ltStop'), $real = $('#ltReal'), $fast = $('#ltFast');
  const $raw = $('#ltRaw'), $write = $('#ltWrite'), $writeBtn = $('#ltWriteBtn'), $prompt = $('#ltPrompt');
  const say = t => { $status.textContent = t; };

  let out = '';            // everything the program has printed so far (live), or the rehearsal so far (replay)
  let source = 'none';     // 'live' | 'replay' | 'none'
  let server = false, trained = false, running = null, replayTimer = 0, clock = 0, t0 = 0;
  let device = 'cpu', gpuName = null;   // where to train: 'gpu' (tiny_gpt_gpu.exe) or 'cpu' (tiny_gpt.exe)
  const $devs = $$('.lt-devb');
  const where = () => (device === 'gpu' ? `the graphics chip (${gpuName})` : 'the processor');
  function setDevice(d) { device = d; $devs.forEach(b => b.setAttribute('aria-checked', String(b.dataset.dev === d))); }
  $devs.forEach(b => b.addEventListener('click', () => { if (!b.disabled) setDevice(b.dataset.dev); }));
  let mode = 'sample';     // 'sample' | 'raw' | 'write'
  let picked = -1;         // a sample picked with a chip; -1 = follow the newest
  let writing = null;      // { prompt, text } while writing with the trained model
  let dirty = true, dispKey = '', dispLen = 0, lastFrame = 0;

  /* 1. the program's output -> table rows [step, learns-from loss, never-saw loss, seconds] and samples */
  function parse(s) {
    const rows = [], samples = [];
    for (const m of s.matchAll(/^ +(\d+) +(\d+\.\d+) +(\d+\.\d+) +(\d+) s$/gm)) rows.push([+m[1], +m[2], +m[3], +m[4]]);
    const bits = s.split(/^--- what it writes after (\d+) steps ---\n/m);
    for (let i = 1; i < bits.length; i += 2) {
      const end = bits[i + 1].indexOf('\n' + DASHES);
      samples.push({ step: +bits[i], text: end < 0 ? bits[i + 1] : bits[i + 1].slice(0, end), done: end >= 0 });
    }
    return { rows, samples, saved: /^Saved to /m.test(s) };
  }

  /* 2. the chart: loss every 50 steps, both columns, against blind guessing */
  const W = 600, H = 268, P = { l: 54, r: 30, t: 28, b: 42 }, YMIN = 1.4, YMAX = 4.6;
  const X = s => P.l + s / 1000 * (W - P.l - P.r), Y = v => H - P.b - (v - YMIN) / (YMAX - YMIN) * (H - P.t - P.b);
  const chart = $('#ltChart');
  [1.5, 2, 2.5, 3, 3.5, 4, 4.5].forEach(v => chart.append(
    sv('line', { class: 'c-grid', x1: P.l, x2: W - P.r, y1: Y(v), y2: Y(v) }),
    sv('text', { class: 'c-lbl', x: P.l - 8, y: Y(v) + 4, 'text-anchor': 'end' }, v.toFixed(1))));
  chart.append(sv('line', { class: 'c-axis', x1: P.l, x2: W - P.r, y1: H - P.b, y2: H - P.b }));
  [0, 250, 500, 750, 1000].forEach(s => chart.append(sv('text', { class: 'c-lbl', x: X(s), y: H - P.b + 18, 'text-anchor': 'middle' }, nf(s))));
  chart.append(sv('text', { class: 'lt-axis', x: P.l - 8, y: 16 }, '↑ loss (lower is better)'),
               sv('text', { class: 'lt-axis', x: W - P.r, y: H - 2, 'text-anchor': 'end' }, 'step →'),
               sv('line', { class: 'lt-blind', x1: P.l, x2: W - P.r, y1: Y(4.37), y2: Y(4.37) }));
  const learn = sv('polyline', { class: 'lt-learn' }), never = sv('polyline', { class: 'lt-never' });
  const dot = sv('circle', { class: 'lt-dot', r: 5.5, cx: -20, cy: -20 });
  chart.append(learn, never, dot);

  /* 3. the step chips: one per sample, filled in as the samples arrive */
  const chipBtns = STEPS.map(k => {
    const b = el('button', 'lt-chip', nf(k));
    b.type = 'button';
    b.setAttribute('aria-label', `What it wrote after ${nf(k)} steps`);
    b.addEventListener('click', () => {
      if (!b.classList.contains('has')) return;
      const samples = parse(out).samples;
      picked = k === samples[samples.length - 1]?.step ? -1 : k;
      setMode('sample');
    });
    return b;
  });
  $chips.replaceChildren(el('span', 'lt-chips-k', 'after step'), ...chipBtns);

  function setMode(m) {
    mode = m;
    $raw.setAttribute('aria-pressed', String(m === 'raw'));
    $text.classList.toggle('raw', m === 'raw');
    dirty = true;
  }
  $raw.addEventListener('click', () => setMode(mode === 'raw' ? 'sample' : 'raw'));

  /* 4. drawing everything from the current text (cheap: the whole output is about 10 KB) */
  function draw(now) {
    const { rows, samples } = parse(out);
    const last = rows[rows.length - 1];
    $('#ltStep').textContent = nf(last ? last[0] : 0);
    const secs = source === 'live' && running ? Math.floor((now - t0) / 1000) : source === 'replay' && replayTimer ? Math.floor(clock) : last ? last[3] : 0;
    $('#ltSecs').textContent = `${secs} s`;
    $('#ltLoss').textContent = last ? last[2].toFixed(2) : '–';
    $('#ltProg').style.setProperty('--p', last ? last[0] / 1000 : 0);
    learn.setAttribute('points', rows.map(r => `${X(r[0]).toFixed(1)},${Y(r[1]).toFixed(1)}`).join(' '));
    never.setAttribute('points', rows.map(r => `${X(r[0]).toFixed(1)},${Y(r[2]).toFixed(1)}`).join(' '));
    if (last) { dot.setAttribute('cx', X(last[0])); dot.setAttribute('cy', Y(last[2])); } else { dot.setAttribute('cx', -20); }
    const newest = samples[samples.length - 1];
    chipBtns.forEach((b, i) => {
      const s = samples.find(x => x.step === STEPS[i]);
      b.classList.toggle('has', !!s && s.text.length > 0);
      b.classList.toggle('on', mode === 'sample' && !!s && s.step === (picked >= 0 ? picked : newest?.step));
    });
    if (mode === 'raw') {
      $which.textContent = 'The program\'s own output, as printed';
      if ($text.textContent !== out) { $text.textContent = out; $text.scrollTop = $text.scrollHeight; }
      return;
    }
    let key, full, done, head;
    if (mode === 'write' && writing) {
      key = 'w:' + writing.n; full = writing.text; done = writing.done;
      head = `Written by the model you just trained · your start is green`;
    } else {
      const s = picked >= 0 ? samples.find(x => x.step === picked) : newest;
      if (!s) { $which.textContent = 'What it writes · press Start'; $text.textContent = ''; return; }
      key = 's:' + source + s.step; full = s.text; done = s.done;
      head = `What it writes · after ${nf(s.step)} steps` + (rows.length && s.step ? ` · loss ${(rows.find(r => r[0] === s.step) || last)[2].toFixed(2)}` : s.step ? '' : ' · random weights');
    }
    if (key !== dispKey) { dispKey = key; dispLen = reduced || picked >= 0 ? full.length : 0; }
    $which.textContent = head;
    const shown = full.slice(0, Math.floor(dispLen));
    const typingOn = dispLen < full.length || !done;
    if (mode === 'write' && writing) {
      const pre = shown.slice(0, writing.prompt.length), rest = shown.slice(writing.prompt.length);
      $text.replaceChildren(el('span', 'prompt', pre), rest, ...(typingOn ? [el('span', 'cur', ' ')] : []));
    } else {
      $text.replaceChildren(shown, ...(typingOn ? [el('span', 'cur', ' ')] : []));
    }
    if (typingOn) $text.scrollTop = $text.scrollHeight;   // keep the newest characters in view
  }
  function frame(now) {
    const dt = Math.min(0.1, (now - (lastFrame || now)) / 1000);
    lastFrame = now;
    dispLen += dt * 260;   // the typewriter: about 260 characters a second, never ahead of the real text
    draw(now);
    requestAnimationFrame(frame);
  }

  /* 5. buttons */
  function setButtons() {
    const busy = !!running || !!replayTimer;
    $start.disabled = !server || busy;
    $start.textContent = trained && source === 'live' ? 'Train again' : 'Start training';
    $stop.disabled = !busy;
    $real.disabled = $fast.disabled = !!running;
    $writeBtn.disabled = !server || !trained || busy;
    $devs.forEach(b => { b.disabled = !server || busy || (b.dataset.dev === 'gpu' && !gpuName); });
  }
  function stopReplay() { clearInterval(replayTimer); replayTimer = 0; }

  async function startLive() {
    stopReplay();
    out = ''; source = 'live'; picked = -1; writing = null; setMode('sample');
    t0 = performance.now();
    running = new AbortController();
    setButtons();
    say(`Training on ${where()}: the real program is running. The table rows and the writing appear as it prints them.`);
    try {
      const r = await fetch(`api/train?steps=1000&device=${device}`, { signal: running.signal, cache: 'no-store' });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const reader = r.body.getReader(), dec = new TextDecoder();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        out += dec.decode(value, { stream: true });
      }
      const { rows, saved } = parse(out), last = rows[rows.length - 1];
      if (saved) {
        trained = true;
        say(`Done on ${where()}: 1,000 steps in ${last[3]} s, loss ${last[1].toFixed(2)} / ${last[2].toFixed(2)}. Click a step to compare, or type a start below and press Write.`);
      } else say('The run stopped before the end.');
    } catch (e) {
      say(e.name === 'AbortError' ? 'Stopped. Press Start training to begin again from step 0.' : 'Could not run the trainer: ' + e.message);
    }
    running = null;
    setButtons();
  }
  function stop() {
    if (running) { running.abort(); fetch('api/stop', { cache: 'no-store' }).catch(() => {}); }
    if (replayTimer) { stopReplay(); say('Replay stopped.'); }
    setButtons();
  }

  // the rehearsal, cut at each table row: each piece appears at that row's second (the program's own clock)
  const PIECES = (() => {
    const res = [];
    let from = 0, t = 0;
    for (const m of REC.matchAll(/^ +\d+ +\d+\.\d+ +\d+\.\d+ +(\d+) s$/gm)) { res.push([t, REC.slice(from, m.index)]); from = m.index; t = +m[1]; }
    res.push([t, REC.slice(from)]);
    return res;
  })();
  const END = PIECES[PIECES.length - 1][0];
  function replay(speed) {
    stop();
    source = 'replay'; picked = -1; writing = null; setMode('sample');
    clock = 0;
    const show = () => { out = PIECES.filter(([t]) => t <= clock).map(([, s]) => s).join(''); };
    show();
    say(`Replaying the rehearsal${speed > 1 ? ' at 10× speed' : ' at real speed'}: the real output of an earlier run, at the second each line appeared. A live run prints exactly the same.`);
    replayTimer = setInterval(() => {
      clock = Math.min(END, clock + 0.1 * speed);
      show();
      if (clock >= END) { stopReplay(); say(`Rehearsal replayed: 1,000 steps in ${END} s on the day it was recorded. Click a step to compare.`); setButtons(); }
    }, 100);
    setButtons();
  }

  async function writeWith(prompt) {
    if (!trained || running) return;
    writing = { prompt, text: '', done: false, n: (writing?.n || 0) + 1 };
    setMode('write');
    running = new AbortController();
    setButtons();
    try {
      const q = new URLSearchParams({ prompt, length: 300, temperature: 0.8, device });
      const r = await fetch('api/write?' + q, { signal: running.signal, cache: 'no-store' });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const reader = r.body.getReader(), dec = new TextDecoder();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        writing.text += dec.decode(value, { stream: true });
      }
      writing.text = writing.text.replace(/\n$/, '');
      say('Written with the model this run just trained (temperature 0.8, so a different text every time). Click a step to go back to the samples.');
    } catch (e) { say('Could not write: ' + e.message); }
    writing.done = true;
    running = null;
    setButtons();
  }

  $start.addEventListener('click', startLive);
  $stop.addEventListener('click', stop);
  $real.addEventListener('click', () => replay(1));
  $fast.addEventListener('click', () => replay(10));
  $write.addEventListener('submit', e => {
    e.preventDefault();
    const p = $prompt.value.replace(/[^\x20-\x7e]/g, '').slice(0, 60);
    if (p) writeWith(p);
  });

  /* 6. is the trainer here? (only when the deck is served by serve.py) */
  (async () => {
    try {
      if (!location.protocol.startsWith('http')) throw 0;
      const r = await fetch('api/ping', { cache: 'no-store' });
      const j = await r.json();
      server = !!(j.ok && j.trainer && j.book);
      trained = !!j.trained;
      gpuName = j.gpu || null;
    } catch { server = false; }
    $('#ltDevName').textContent = server ? (gpuName ? gpuName : 'no graphics chip found: training uses the processor') : '';
    setDevice(server && gpuName ? 'gpu' : 'cpu');
    if (server) {
      say(gpuName ? 'Ready. Press Start training: 1,000 steps from random weights, on the graphics chip (or pick the processor).'
                  : 'Ready. Press Start training: it runs demo_cpp\\tiny_gpt.exe on this laptop\'s processor, 1,000 steps from random weights.');
    } else {
      out = REC; source = 'replay';   // show the finished rehearsal, so every expected number is on screen
      say('Live training needs the deck opened with start_deck.cmd (it runs the program on this laptop). Shown: the rehearsal. Replay it at real speed or 10× faster.');
    }
    setButtons();
  })();
  requestAnimationFrame(frame);
});
