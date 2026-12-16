/* Builder A · slides 1-7 (top, guess, loop, tokens, model, tables, sum). Every number is copied from the data files
   named in the comments (rounded as shown). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, reduced, sleep, isActive, setBars, hbars, growOn, chain, nf, sv, player } = D;

  /* ------------------------------------------------------------------ data */
  // tools/line.json step1000.places[k]: [character read, real next character, probability given to it, top 5]
  const LINE = [["T","r",0.0721,[["h",0.64854],["r",0.0721],["e",0.06454],["a",0.05114],["o",0.04369]]],["r","a",0.69417,[["a",0.69417],["e",0.12003],["o",0.09996],["i",0.0568],["y",0.00736]]],["a","n",0.84116,[["n",0.84116],["l",0.02598],["d",0.02585],["i",0.01907],["t",0.01327]]],["n","e",0.84756,[["e",0.84756],["i",0.03157],[" ",0.01936],["g",0.0168],["a",0.01538]]],["e"," ",0.51602,[[" ",0.51602],[",",0.18096],["s",0.11106],[".",0.07379],["\n",0.03876]]],[" ","T",0.01993,[["a",0.11386],["o",0.09419],["i",0.07899],["t",0.06884],["s",0.05433]]],["T","e",0.05318,[["r",0.67658],["h",0.08676],["e",0.05318],["o",0.04789],["u",0.04233]]],["e","c",0.49375,[["c",0.49375],["n",0.13956],["r",0.08092],["x",0.07844],["g",0.04446]]],["c","h",0.75486,[["h",0.75486],["o",0.13015],["a",0.02904],["e",0.02383],["i",0.01871]]],["h","n",0.95335,[["n",0.95335],["i",0.00768],["r",0.00663],["o",0.00451],[" ",0.00433]]],["n","o",0.46842,[["o",0.46842],["i",0.28527],["e",0.09559],[" ",0.05686],["a",0.05017]]],["o","l",0.87837,[["l",0.87837],["m",0.03089],["u",0.01662],["o",0.01335],[" ",0.00831]]],["l","o",0.63711,[["o",0.63711],["e",0.10279],["a",0.0551],["u",0.04249],["l",0.04106]]],["o","g",0.95809,[["g",0.95809],["w",0.00843],["n",0.00252],["x",0.00229],["m",0.00215]]],["g","i",0.55985,[["i",0.55985],["y",0.31976],["e",0.04993],["a",0.01529],[" ",0.00675]]],["i","e",0.60421,[["e",0.60421],["a",0.24573],["o",0.08097],["i",0.02595],["u",0.01416]]],["e","s",0.89934,[["s",0.89934],["t",0.01837],[" ",0.01537],["n",0.01452],["d",0.01321]]],["s"," ",0.46459,[[" ",0.46459],[",",0.29101],[".",0.11745],["\n",0.0787],["s",0.01163]]],[" ","p",0.01687,[["a",0.20534],["o",0.14059],["i",0.12838],["t",0.0525],["w",0.0427]]],["p","l",0.07306,[["r",0.34739],["o",0.25114],["a",0.09431],["e",0.08355],["l",0.07306]]],["l","c",0.0012,[["a",0.6075],["i",0.10474],["o",0.09921],["u",0.0824],["e",0.07059]]],["c"," ",0.00147,[["o",0.52415],["i",0.26163],["e",0.12362],["h",0.02767],["a",0.02304]]],[" ","i",0.09523,[["a",0.12471],["o",0.11932],["i",0.09523],["c",0.06696],["t",0.06487]]],["i","s",0.28316,[["n",0.5213],["s",0.28316],["t",0.11297],["m",0.03228],["c",0.00949]]],["s"," ",0.83941,[[" ",0.83941],["s",0.04534],["c",0.03708],["t",0.01933],["e",0.01519]]],[" ","a",0.18782,[["a",0.18782],["o",0.08518],["t",0.07386],["c",0.07001],["i",0.06338]]],["a","n",0.13166,[[" ",0.48746],["n",0.13166],["r",0.06378],["l",0.06108],["s",0.05653]]],["n"," ",0.45918,[["d",0.48604],[" ",0.45918],["s",0.01324],["-",0.0055],["n",0.0053]]],[" ","A",0.01058,[["a",0.12701],["t",0.07433],["o",0.05246],["s",0.04789],["c",0.04765]]],["A","m",0.24337,[["m",0.24337],["C",0.09629],["u",0.09498],["S",0.09125],["l",0.06828]]],["m","e",0.83858,[["e",0.83858],["i",0.05096],["o",0.03811],["a",0.01956],["m",0.01394]]],["e","r",0.95032,[["r",0.95032],["n",0.02339],["u",0.00363],["t",0.00236],["i",0.00234]]],["r","i",0.78726,[["i",0.78726],["y",0.03103],["n",0.02623],[" ",0.02328],["t",0.01865]]],["i","c",0.70264,[["c",0.70264],["a",0.08437],["s",0.03982],["n",0.03786],["l",0.02814]]],["c","a",0.83058,[["a",0.83058],["i",0.05253],["e",0.03317],["u",0.02754],["t",0.01324]]],["a","n",0.79675,[["n",0.79675],["l",0.10543],["t",0.04058],["s",0.00955],["p",0.00593]]],["n"," ",0.87124,[[" ",0.87124],["c",0.02349],["s",0.01932],[".",0.01366],[",",0.01329]]],[" ","c",0.04794,[["a",0.14943],["o",0.06671],["i",0.06371],["t",0.05331],["c",0.04794]]],["c","o",0.69947,[["o",0.69947],["a",0.08922],["h",0.05937],["e",0.04321],["r",0.03163]]],["o","m",0.14951,[["n",0.62891],["m",0.14951],["o",0.05433],["s",0.04364],["u",0.02618]]],["m","p",0.51566,[["p",0.51566],["m",0.40261],["b",0.03047],["t",0.00809],["r",0.00659]]],["p","a",0.29094,[["r",0.57767],["a",0.29094],["o",0.0415],["l",0.03585],["e",0.01526]]],["a","n",0.85309,[["n",0.85309],["c",0.07284],["r",0.03679],["s",0.00516],["x",0.0044]]],["n","y",0.93995,[["y",0.93995],["u",0.01091],["c",0.00649],["i",0.00489],["e",0.00477]]],["y"," ",0.7582,[[" ",0.7582],[",",0.07194],[".",0.04481],["\n",0.03963],["'",0.01931]]],[" ","d",0.01686,[["a",0.14148],["o",0.09308],["i",0.09035],["c",0.06191],["t",0.05272]]],["d","o",0.08595,[["e",0.42297],["i",0.22091],["r",0.12031],["o",0.08595],["u",0.07039]]],["o","m",0.22329,[["m",0.22329],["o",0.19081],["u",0.14532],["n",0.09969],["w",0.07533]]],["m","i",0.06546,[["e",0.8958],["i",0.06546],["a",0.01154],["o",0.00641],[" ",0.00383]]],["i","c",0.14648,[["n",0.32374],["c",0.14648],["g",0.12431],["m",0.09033],["s",0.07264]]],["c","i",0.06024,[["a",0.55179],[" ",0.26987],["i",0.06024],["e",0.02631],["s",0.01832]]],["i","l",0.02614,[["a",0.18027],["p",0.15483],["e",0.14606],["r",0.13645],["u",0.1309]]],["l","e",0.03184,[["a",0.33959],["i",0.18683],["l",0.17264],[" ",0.14671],["u",0.04963]]],["e","d",0.49757,[["d",0.49757],["s",0.14825],[" ",0.14495],["r",0.06651],["t",0.04847]]],["d"," ",0.95152,[[" ",0.95152],[".",0.01911],[",",0.01007],["-",0.00377],["\n",0.00225]]],[" ","i",0.13363,[["a",0.13786],["i",0.13363],["t",0.09686],["c",0.07741],["o",0.0741]]],["i","n",0.79124,[["n",0.79124],["s",0.08623],["t",0.05986],["m",0.02625],["c",0.00566]]],["n"," ",0.58833,[[" ",0.58833],["c",0.14907],["s",0.0753],["t",0.05764],["d",0.05647]]],[" ","I",0.00278,[["t",0.15059],["a",0.09427],["i",0.05639],["o",0.0533],["p",0.04278]]],["I","r",0.03626,[["n",0.5328],["t",0.07081],["S",0.0551],["r",0.03626],["m",0.0233]]],["r","e",0.88763,[["e",0.88763],["o",0.05703],["a",0.03098],["i",0.01096],["u",0.00617]]],["e","l",0.18148,[["f",0.27692],["l",0.18148],["p",0.1101],["q",0.07586],["c",0.06562]]],["l","a",0.32637,[["y",0.35924],["a",0.32637],["i",0.1088],["u",0.08554],["e",0.04451]]],["a","n",0.12369,[["t",0.56395],["s",0.14039],["n",0.12369],["c",0.03724],["d",0.03087]]]];
  // tools/numbers.json models.step1000.top10 (after "Trane Technologie")
  const TOP10 = [["s",0.89934],["t",0.01837],[" ",0.01537],["n",0.01452],["d",0.01321],[",",0.00586],["i",0.0035],["r",0.00338],["e",0.00334],["a",0.00257]];
  // tools/numbers.json vocab (token k = VOCAB[k]; plain ASCII, one character per token) and example.ids
  const VOCAB = ["\n"," ","!","\"","#","$","%","&","'","(",")","*","+",",","-",".","/","0","1","2","3","4","5","6","7","8","9",":",";","<","=",">","?","A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z","[","]","a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z","{","|","~"];
  const EX = [52,78,61,74,65,1,52,65,63,68,74,75,72,75,67,69,65], ANSWER = 79, LAST = EX.length - 1;
  // tools/numbers.json book
  const BOOK = { all: 816082, learn: 734473, test: 81609 };
  // tools/numbers.json train_loss_per_step at steps 1, 50, 100 … 1,000 (the loss of that single step)
  const LAPS = [[1,4.559],[50,2.959],[100,2.602],[150,2.466],[200,2.488],[250,2.348],[300,2.153],[350,2.156],[400,2.052],[450,1.998],[500,1.824],[550,1.866],[600,1.662],[650,1.688],[700,1.698],[750,1.763],[800,1.567],[850,1.477],[900,1.553],[950,1.559],[1000,1.456]];
  // tools/numbers.json weights
  const WT = { letters: 11520, positions: 8192, layer: 198272, norm: 256, output: 11610, total: 1022938 };
  // tools/numbers.json models.step0.embed / models.step1000.embed ("e" at place 16, first 8 of 128)
  const EMBED = {
    0: { l: [-0.0066,-0.022,-0.0176,-0.0145,0.0314,-0.0133,0.0278,-0.023], p: [-0.0052,-0.0036,0.0317,0.0199,0.0003,-0.0242,0.0056,0.0077], s: [-0.0118,-0.0256,0.0141,0.0054,0.0316,-0.0375,0.0334,-0.0153] },
    1000: { l: [-0.0068,-0.0183,-0.0198,-0.0447,0.0531,-0.0066,0.0395,-0.0161], p: [-0.0034,0.0133,0.0148,0.0227,0.0038,-0.0407,-0.0009,0.0399], s: [-0.0102,-0.005,-0.005,-0.022,0.0569,-0.0474,0.0386,0.0238] },
  };
  // tools/numbers.json models.step1000.score_answer (score for "s": first 8 inputs and weights, bias, total)
  const SCORE = { x: [0.2718,-0.9297,0.2945,1.0406,1.2505,-0.1339,-2.6697,-0.3952], w: [-0.0268,-0.0947,0.0015,0.0772,0.0669,0.1107,-0.089,0.0417], bias: 0.03805, total: 7.42843 };

  /* ------------------------------------------------------------------ helpers */
  const show = c => (c === ' ' ? '␣' : c === '\n' ? '⏎' : c);
  const q = c => `“${show(c)}”`;
  const pct = p => (p >= 0.001 ? (p * 100).toFixed(1) : '<0.1') + '%';
  const f4 = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(4);
  const gate = async (id, paused) => { while (paused() || !isActive(id) || document.hidden) await sleep(150); };
  // Runs body(ok) over and over while slide `id` is on screen; re-entering the slide restarts it from the top.
  function loopOn(id, paused, body) {
    let ep = 0;
    chain(id, prev => { prev?.(); ep++; });
    (async () => {
      for (;;) {
        await gate(id, paused);
        const mine = ep;
        await body(async ms => { await sleep(ms); await gate(id, paused); return ep === mine; });
      }
    })();
  }
  function pauseBtn(btn, onChange) {
    let p = false;
    btn.addEventListener('click', () => {
      p = !p;
      btn.textContent = p ? 'Play' : 'Pause';
      btn.setAttribute('aria-pressed', String(p));
      onChange?.(p);
    });
    return () => p;
  }
  // absolutely placed piece of a player stage
  const put = (n, x, y, w, h) => { Object.assign(n.style, { left: x + 'px', top: y + 'px', width: w + 'px' }); if (h != null) n.style.height = h + 'px'; return n; };
  const piece = (stage, cls, text, x, y, w, h) => { const n = put(el('div', cls, text), x, y, w, h); stage.append(n); return n; };
  const on = (nodes, yes = true) => [].concat(nodes).forEach(n => n.classList.toggle('in', yes));

  /* ------------------------------------------------------------------ 1 · title: the trained model reading */
  {
    const out = $('#p1ReadOut'), bars = $('#p1ReadBars'), real = $('#p1ReadReal'), btn = $('#p1ReadPause');
    const items = k => LINE[k][3].map(([c, p]) => ({ label: show(c), p }));
    const hit = k => LINE[k][3].findIndex(([c]) => c === LINE[k][1]);
    const tell = k => {
      const [, nx, p] = LINE[k];
      real.replaceChildren(`The text has `, el('b', null, q(nx)), hit(k) < 0 ? ` (not in its top 5): the model gave it ${pct(p)}` : `: the model gave it ${pct(p)}`);
    };
    const upTo = k => out.replaceChildren(LINE.slice(0, k + 1).map(r => r[0]).join(''));
    if (reduced) {
      upTo(LAST); setBars(bars, items(LAST), hit(LAST)); tell(LAST); btn.hidden = true;
    } else {
      const paused = pauseBtn(btn);
      upTo(0); setBars(bars, items(0));
      loopOn('top', paused, async ok => {
        upTo(0);
        for (let k = 0; k < LINE.length; k++) {
          setBars(bars, items(k).map(it => ({ ...it, p: 0 })));
          real.innerHTML = '&nbsp;';
          await sleep(30);
          setBars(bars, items(k));
          if (!await ok(900)) return;
          setBars(bars, items(k), hit(k));
          tell(k);
          if (!await ok(700)) return;
          out.append(el('span', 'new', LINE[k][1]));
          if (!await ok(350)) return;
        }
        await ok(3200);
      });
    }
  }

  /* ------------------------------------------------------------------ 2 · guess: stop reading earlier */
  {
    const chips = $('#p1GuessChips'), box = $('#p1GuessBars'), cap = $('#p1GuessCap'), foot = $('#p1GuessFoot'), msg = $('#p1GuessMsg');
    const text = EX.map(i => VOCAB[i]).join('');
    const btns = EX.map((id, k) => {
      const b = el('button', null, show(VOCAB[id]));
      b.type = 'button';
      b.setAttribute('aria-label', `Stop after character ${k + 1}, ${VOCAB[id] === ' ' ? 'a space' : VOCAB[id]}`);
      b.addEventListener('click', () => render(k, true));
      chips.append(b);
      return b;
    });
    function render(k, animate) {
      const nx = LINE[k][1], rows = k === LAST ? TOP10 : LINE[k][3];
      btns.forEach((b, j) => b.setAttribute('aria-pressed', String(j === k)));
      hbars(box, rows.map(([c, p]) => ({ label: q(c), value: p, shown: pct(p), ours: c === nx })), { max: 1 });
      if (!animate) $$('.hb-f', box).forEach(f => f.style.setProperty('--w', f.dataset.w));
      cap.textContent = `After “${text.slice(0, k + 1)}”: the trained model's top ${rows.length} guesses`;
      const inTop = rows.some(([c]) => c === nx);
      foot.textContent = `Green: ${q(nx)}, the character the text really has next` +
        (inTop ? '.' : ` (not in the top ${rows.length}: ${pct(LINE[k][2])}).`) +
        (k === LAST ? ` The other 80 characters share the last ${pct(1 - TOP10.reduce((a, [, p]) => a + p, 0))}.` : '');
      msg.textContent = k === LAST ? 'Our example: the whole of “Trane Technologie”.' : `Stopped after character ${k + 1}. The text's next character is ${q(nx)}.`;
    }
    render(LAST, false);
    growOn('guess', box);
  }

  /* ------------------------------------------------------------------ 3 · loop: the four moves, going round */
  {
    const nodes = $$('#loop .p1-node'), stepEl = $('#p1LoopStep'), lossEl = $('#p1LoopLoss');
    const hot = k => nodes.forEach(n => n.classList.toggle('p1-hot', +n.dataset.k === k));
    if (reduced) {
      stepEl.textContent = 'step 1,000'; lossEl.textContent = `loss ${LAPS.at(-1)[1].toFixed(2)}`;
    } else {
      loopOn('loop', () => false, async ok => {
        lossEl.textContent = 'loss …';
        for (let i = 0; i < LAPS.length; i++) {
          stepEl.textContent = `step ${nf(LAPS[i][0])}`;
          for (const k of [0, 1, 2, 3]) {
            hot(k);
            if (k === 1) lossEl.textContent = `loss ${LAPS[i][1].toFixed(2)}`;
            if (!await ok(i === 0 ? 1100 : 380)) return;
          }
        }
        hot(-1);
        await ok(3000);
      });
    }
  }

  /* ------------------------------------------------------------------ 4 · tokens: player + a live tokenizer */
  {
    const stage = $('#tkStage');
    // the example in two lines, "Trane " and "Technologie": the character it reads, its token, the answer (the next token)
    const cx = k => 62 + (k < 6 ? k : k - 6) * 38, ly = k => (k < 6 ? 0 : 92);
    [0, 92].forEach(y => [['reads', 4], ['token', 34], ['answer', 60]].forEach(([t, dy]) => piece(stage, 'tk-lab', t, 0, y + dy, 58)));
    const chars = EX.map((id, k) => piece(stage, 'tk-c', show(VOCAB[id]), cx(k), ly(k), 35, 30));
    const toks = EX.map((id, k) => piece(stage, 'tk-n', String(id), cx(k), ly(k) + 33, 35, 22));
    const answers = EX.map((id, k) => piece(stage, 'tk-a' + (k === LAST ? ' ours' : ''), String(k < LAST ? EX[k + 1] : ANSWER), cx(k), ly(k) + 58, 35, 24));
    chars.forEach((n, k) => { n.style.transitionDelay = k * 40 + 'ms'; });
    answers.forEach((n, k) => { n.style.transitionDelay = k * 70 + 'ms'; });
    // the bottom of the stage shows one panel at a time
    const panels = {};
    const panel = (name, html) => { panels[name] = piece(stage, 'tk-panel', null, 0, 196, 480, 254); panels[name].innerHTML = html; return panels[name]; };
    const vocab = panel('vocab', '<p class="tk-cap">The vocabulary: 90 tokens, each with its number (␣ is a space, ⏎ a line break)</p><div class="tk-vgrid"></div>');
    const cells = VOCAB.map((v, i) => {
      const c = el('div', 'tk-v');
      c.append(el('b', null, show(v)), el('i', null, String(i)));
      $('.tk-vgrid', vocab).append(c);
      return c;
    });
    panel('qa', '<p class="tk-cap">At every place: what comes next?</p><p class="tk-big">reads <b>“e”</b> 65 <span>→</span> answer <b class="g">“s”</b> 79</p><p class="tk-small">The answer row is the token row moved one place to the left. No one has to label anything: the text is its own answer key.</p>');
    const batch = panel('batch', '<p class="tk-cap">One snippet = 64 places = 64 questions</p><div class="tk-rows"></div><p class="tk-small"><b>32 snippets × 64 = 2,048 guesses</b> in every step. Green: our 17 places.</p>');
    const rows = Array.from({ length: 32 }, (_, i) => { const r = el('div', 'tk-row' + (i === 0 ? ' first' : '')); r.style.transitionDelay = i * 30 + 'ms'; $('.tk-rows', batch).append(r); return r; });
    panel('split', `<p class="tk-cap">The text: ${nf(BOOK.all)} characters, drawn to scale</p><div class="tk-bar"><span class="tk-learn">the text it learns from · ${nf(BOOK.learn)} · 90%</span><span class="tk-test"></span></div><p class="tk-small">Grey: the last 10%, ${nf(BOOK.test)} characters, the <b>text it never saw</b>. Kept aside to test it fairly: snippets come only from the green part.</p>`);
    const show1 = name => Object.entries(panels).forEach(([k, p]) => p.classList.toggle('in', k === name));
    const lit = (n, yes = true) => cells.forEach((c, i) => c.classList.toggle('hit', yes && EX.slice(0, n).includes(i)));
    player($('#tokens .tk-anim'), [
      { cap: '<b>The characters.</b> Our example, 17 characters. The model cannot read letters: it only does sums.',
        to: () => on(chars), ms: 1600 },
      { cap: '<b>Each gets its token.</b> Look each character up in the vocabulary; its number there is its token. “e” is 65.',
        to: () => { show1('vocab'); on(toks); lit(EX.length); cells.forEach(c => c.classList.remove('now')); },
        run: async ({ ok }) => {
          show1('vocab');
          for (let k = 0; k < EX.length; k++) {
            cells.forEach((c, i) => c.classList.toggle('now', i === EX[k]));
            lit(k + 1); on(toks[k]);
            if (!await ok(170)) return;
          }
          if (!await ok(500)) return;
          cells.forEach(c => c.classList.remove('now'));
        } },
      { cap: '<b>The answer: one place later.</b> At every place the question is “what comes next?”. The answer is the next token: after “e” (65) comes “s” (79).',
        to: () => { show1('qa'); lit(0); on(answers); }, ms: 2600 },
      { cap: '<b>A snippet: 64 questions.</b> A snippet is 64 characters in a row from the text. Each step cuts 32 of them: 2,048 guesses.',
        to: () => { show1('batch'); on(rows); }, ms: 2200 },
      { cap: '<b>Learn on 90%, test 10%.</b> Snippets come only from the first 90% of the text. The last 10% is never trained on.',
        to: () => show1('split'), ms: 2000 },
    ], { reset: () => { on([...chars, ...toks, ...answers, ...rows], false); show1(''); lit(0); cells.forEach(c => c.classList.remove('now')); } });

    // Try it: type anything
    const inp = $('#p1TokIn'), outBox = $('#p1TokOut'), msg = $('#p1TokMsg');
    const ID = new Map(VOCAB.map((v, i) => [v, i]));
    const chip = (label, id) => {
      const t = el('span', 'p1-t' + (id == null ? ' x' : ''));
      t.append(el('b', null, label), el('i', null, id == null ? '?' : String(id)));
      return t;
    };
    function tokenize() {
      const chs = [...inp.value.replace(/\r?\n/g, '\n')];
      const missing = new Set();
      outBox.replaceChildren(...chs.map(ch => { const id = ID.get(ch); if (id == null) missing.add(ch); return chip(show(ch), id); }));
      const known = chs.filter(ch => ID.has(ch)).length;
      msg.replaceChildren(`${chs.length} characters → ${known} tokens, one each.`);
      if (missing.size) msg.append(' Not in the text: ', el('b', null, [...missing].join(' ')), ' (red: no token).');
    }
    inp.addEventListener('input', tokenize);
    tokenize();
  }

  /* ------------------------------------------------------------------ 5 · the whole model: pulse + to-scale weight bar */
  {
    const svg = $('#p1WSvg'), boxes = $$('#p1Flow .p1-box'), lnEl = $('#p1LayerN');
    // the bar: 340 units tall for 1,022,938 weights, every part at its true height
    const X = 40, BW = 52, Y0 = 48, H = 340, k = H / WT.total;
    const parts = [['letters', WT.letters, 'var(--hl1)'], ['positions', WT.positions, 'var(--hl3)'],
      ...[1, 2, 3, 4, 5].map(n => ['layer' + n, WT.layer, 'var(--hl2)']), ['norm', WT.norm, 'var(--hl4)'], ['output', WT.output, 'var(--hl5)']];
    const segs = {};
    let y = Y0;
    const mid = {};
    for (const [id, n, fill] of parts) {
      const h = n * k;
      segs[id] = sv('rect', { class: 'p1-seg', x: X, y: y.toFixed(2), width: BW, height: h.toFixed(3), style: `fill:${fill}` });
      svg.append(segs[id]);
      mid[id] = y + h / 2;
      y += h;
    }
    const share = n => (n / WT.total * 100).toFixed(n < 1000 ? 2 : 1) + '%';
    const label = (id, ty, name, n) => {
      svg.append(sv('polyline', { class: 'p1-wlead', points: `${X + BW},${mid[id].toFixed(2)} ${X + BW + 14},${mid[id].toFixed(2)} ${X + BW + 26},${ty - 4}`, fill: 'none' }));
      const t = sv('text', { class: 'p1-wl', x: X + BW + 32, y: ty });
      t.append(sv('tspan', { class: 'n' }, name), sv('tspan', {}, `  ${nf(n)} · ${share(n)}`));
      svg.append(t);
    };
    label('letters', 18, 'Letters table', WT.letters);
    label('positions', 38, 'Positions table', WT.positions);
    for (let n = 1; n <= 5; n++) label('layer' + n, mid['layer' + n] + 5, `Layer ${n}`, WT.layer);
    label('norm', Y0 + H + 34, 'Last LayerNorm', WT.norm);
    label('output', Y0 + H + 56, 'Output', WT.output);
    // bracket for the 5 layers
    const ly0 = mid.layer1 - WT.layer * k / 2, ly1 = mid.layer5 + WT.layer * k / 2;
    svg.append(sv('polyline', { class: 'p1-wbr', points: `${X - 6},${ly0.toFixed(1)} ${X - 12},${ly0.toFixed(1)} ${X - 12},${ly1.toFixed(1)} ${X - 6},${ly1.toFixed(1)}` }));
    const bt = sv('text', { class: 'p1-wl', x: 0, y: 0, transform: `translate(${X - 20},${((ly0 + ly1) / 2).toFixed(1)}) rotate(-90)`, 'text-anchor': 'middle' });
    bt.append(sv('tspan', { class: 'n' }, '5 layers'), sv('tspan', {}, `  ${nf(5 * WT.layer)} · ${share(5 * WT.layer)}`));
    svg.append(bt);

    const lit = ids => Object.entries(segs).forEach(([id, r]) => r.classList.toggle('p1-lit', ids.includes(id)));
    const segFor = (b, layer) => ({ tables: ['letters', 'positions'], layer: ['layer' + layer], norm: ['norm'], output: ['output'] })[b.dataset.seg] || [];
    const hot = (b, layer) => { boxes.forEach(x => x.classList.toggle('p1-hot', x === b)); lit(b ? segFor(b, layer) : []); };
    const byNo = n => boxes.find(b => +b.dataset.b === n);
    const btn = $('#p1FlowPause');
    if (reduced) {
      btn.hidden = true;
    } else {
      const paused = pauseBtn(btn);
      loopOn('model', paused, async ok => {
        lnEl.textContent = '× 5';
        for (const n of [1, 2, 3]) { hot(byNo(n)); if (!await ok(n === 1 ? 1400 : 750)) return; }
        for (let layer = 1; layer <= 5; layer++) {
          lnEl.textContent = `${layer} of 5`;
          for (let n = 4; n <= 9; n++) { hot(byNo(n), layer); if (!await ok(layer === 1 ? 600 : 300)) return; }
        }
        lnEl.textContent = '× 5';
        for (let n = 10; n <= 14; n++) { hot(byNo(n)); if (!await ok(n === 14 ? 2600 : 750)) return; }
        hot(null);
        await ok(1200);
      });
    }
  }

  /* ------------------------------------------------------------------ 6 · tables: player + step 0 / step 1,000 */
  {
    const stage = $('#tbStage');
    let step = 1000;
    // left: the two tables, every row 2 px tall (90 and 64 rows)
    const TW = 168;
    const tagL = piece(stage, 'tb-tag', '“e” → token 65', 0, 0, TW, 26);
    piece(stage, 'tb-table', null, 0, 30, TW, 90 * 2);
    const rowL = piece(stage, 'tb-row', null, -4, 30 + 65 * 2 - 1, TW + 8, 4);
    piece(stage, 'tb-tlab', 'letters table · 90 rows × 128 weights', 0, 213, TW);
    const tagP = piece(stage, 'tb-tag', 'place 16', 0, 252, TW, 26);
    piece(stage, 'tb-table', null, 0, 282, TW, 64 * 2);
    const rowP = piece(stage, 'tb-row', null, -4, 282 + 16 * 2 - 1, TW + 8, 4);
    piece(stage, 'tb-tlab', 'positions table · 64 rows × 128 weights', 0, 413, TW);
    // right: the first 8 numbers of each row, added line by line
    const COL = { l: 192, p: 286, s: 384 }, NY = i => 36 + i * 30;
    const sumBox = piece(stage, 'tb-sumbox', null, COL.s - 4, 28, 80, 8 * 30 + 6);
    const heads = { l: piece(stage, 'tb-h', 'row 65', COL.l, 0, 72), p: piece(stage, 'tb-h', 'row 16', COL.p, 0, 72), s: piece(stage, 'tb-h', 'sum', COL.s, 0, 72) };
    const cols = {}, plus = [], eq = [];
    for (const key of 'lps') cols[key] = Array.from({ length: 8 }, (_, i) => piece(stage, 'tb-n', '', COL[key], NY(i), 72, 26));
    for (let i = 0; i < 8; i++) { plus.push(piece(stage, 'tb-op', '+', COL.l + 72, NY(i), 22, 26)); eq.push(piece(stage, 'tb-op', '=', COL.p + 72, NY(i), 26, 26)); }
    cols.l.forEach((n, i) => { n.style.transitionDelay = i * 60 + 'ms'; });
    cols.p.forEach((n, i) => { n.style.transitionDelay = i * 60 + 'ms'; });
    const more = piece(stage, 'tb-more', '… 120 more in each row', COL.l, NY(8) + 4, 280, 22);
    const result = piece(stage, 'tb-result', null, COL.l, 318, 284);
    result.innerHTML = 'The sum column: the first 8 <b>running numbers</b> of “e”. All 128 go on into layer 1.';
    const fill = () => { for (const key of 'lps') cols[key].forEach((n, i) => { n.textContent = f4(EMBED[step][key][i]); }); };
    fill();
    const hiHead = key => Object.entries(heads).forEach(([k, h]) => h.classList.toggle('now', k === key));
    player($('#tables .tb-anim'), [
      { cap: '<b>Token 65 picks a row.</b> “e” is token 65, so it takes row 65 of the letters table: 128 weights. Here are the first 8.',
        to: () => { on([tagL, rowL, heads.l, ...cols.l]); rowL.classList.add('now'); hiHead('l'); }, ms: 2000 },
      { cap: '<b>Place 16 picks a row.</b> “e” sits at place 16 of the snippet (counting from 0), so it also takes row 16 of the positions table.',
        to: () => { on([tagP, rowP, heads.p, ...cols.p, more]); rowL.classList.remove('now'); rowP.classList.add('now'); hiHead('p'); }, ms: 2000 },
      { cap: '<b>Add them, number by number.</b> First with first, second with second, all 128. Trained, fifth: 0.0531 + 0.0038 = 0.0569.',
        to: () => { rowP.classList.remove('now'); hiHead('s'); on([heads.s, ...cols.s, ...plus, ...eq]); stage.querySelectorAll('.tb-n.line').forEach(n => n.classList.remove('line')); },
        run: async ({ ok }) => {
          rowP.classList.remove('now'); hiHead('s'); on(heads.s);
          for (let i = 0; i < 8; i++) {
            [cols.l[i], cols.p[i], cols.s[i]].forEach(n => n.classList.add('line'));
            on([plus[i], eq[i], cols.s[i]]);
            if (!await ok(380)) return;
            [cols.l[i], cols.p[i], cols.s[i]].forEach(n => n.classList.remove('line'));
          }
        } },
      { cap: '<b>The running numbers.</b> These 128 sums are where “e” starts its trip. Every layer will read them and add to them.',
        to: () => { hiHead(''); on([sumBox, result]); }, ms: 2000 },
    ], { reset: () => { on([tagL, tagP, rowL, rowP, more, sumBox, result, ...Object.values(heads), ...cols.l, ...cols.p, ...cols.s, ...plus, ...eq], false); rowL.classList.remove('now'); rowP.classList.remove('now'); hiHead(''); stage.querySelectorAll('.tb-n.line').forEach(n => n.classList.remove('line')); } });

    const cap = $('#p1NumsCap');
    const say = () => { cap.textContent = step ? 'Trained: the rows have been nudged 1,000 times.' : 'Untrained: small random numbers (spread 0.02). Training starts from these.'; };
    $$('#tables [data-p1tab]').forEach(b => b.addEventListener('click', () => {
      $$('#tables [data-p1tab]').forEach(x => x.setAttribute('aria-checked', String(x === b)));
      step = +b.dataset.p1tab;
      fill(); say();
      $$('.tb-n', stage).forEach(n => { n.classList.remove('flash'); void n.offsetWidth; n.classList.add('flash'); });
    }));
    say();
  }

  /* ------------------------------------------------------------------ 7 · the weighted sum, one multiply-add at a time */
  {
    const stage = $('#smStage');
    const C = { x: 0, t: 74, w: 92, e: 164, p: 182, r: 290 }, RY = i => 30 + i * 28, SCALE = 8, BARW = 470;
    const heads = [['input', C.x, 72], ['weight', C.w, 72], ['product', C.p, 80], ['running total', C.r, 110]].map(([t, x, w]) => piece(stage, 'sm-h', t, x, 0, w));
    let run = 0;
    const totals = [];
    const lines = SCORE.x.map((x, i) => {
      const p = x * SCORE.w[i];
      run += +p.toFixed(4); totals.push(run);   // add the products as shown, so the column adds up on screen
      return {
        x: piece(stage, 'sm-n', f4(x), C.x, RY(i), 72, 24), t: piece(stage, 'sm-op', '×', C.t, RY(i), 18, 24),
        w: piece(stage, 'sm-n', f4(SCORE.w[i]), C.w, RY(i), 72, 24), e: piece(stage, 'sm-op', '=', C.e, RY(i), 18, 24),
        p: piece(stage, 'sm-n sm-p', (p >= 0 ? '+' : '') + f4(p), C.p, RY(i), 80, 24), r: piece(stage, 'sm-n sm-r', f4(run), C.r, RY(i), 110, 24),
      };
    });
    const before = SCORE.total - SCORE.bias;   // all 128 products added up, without the bias
    const more = piece(stage, 'sm-line', '', C.x, RY(8) + 4, 400, 26);
    more.innerHTML = `<span>… 120 more pairs</span><span class="sm-r">${f4(before)}</span>`;
    const bias = piece(stage, 'sm-line', '', C.x, RY(9) + 8, 400, 26);
    bias.innerHTML = `<span>+ bias ${SCORE.bias.toFixed(5)}</span><span class="sm-r">${f4(SCORE.total)}</span>`;
    const score = piece(stage, 'sm-score', '', C.x, RY(10) + 18, 400, 34);
    score.innerHTML = `<span>= the score for “s”</span><span class="sm-r">${SCORE.total.toFixed(4)}</span>`;
    // the running total as a bar, 0 to 8
    piece(stage, 'sm-track', null, 0, 396, BARW, 18);
    const bar = piece(stage, 'sm-bar', null, 0, 396, 0, 18);
    for (let v = 0; v <= SCALE; v++) piece(stage, 'sm-tick', String(v), v / SCALE * BARW - 10, 418, 20);
    const setBar = v => { bar.style.width = Math.max(0, v) / SCALE * BARW + 'px'; };
    const all = k => lines.flatMap(l => k.map(key => l[key]));
    player($('#sum .sm-anim'), [
      { cap: '<b>Inputs and weights.</b> 128 inputs: the running numbers of “e” after the last LayerNorm. 128 weights: the ones that belong to “s”. The first 8 shown.',
        to: () => on([...heads, ...all(['x', 't', 'w'])]), ms: 2000 },
      { cap: '<b>Multiply each pair.</b> A big weight makes its input count. Minus times minus gives plus: −2.6697 × −0.0890 = +0.2376.',
        to: () => on(all(['e', 'p'])),
        run: async ({ ok }) => { for (const l of lines) { on([l.e, l.p]); if (!await ok(260)) return; } } },
      { cap: '<b>Add as you go.</b> Keep a running total. After 8 pairs it is only 0.45; the other 120 pairs bring it to 7.3904.',
        to: () => { on([...all(['r']), more]); setBar(before); },
        run: async ({ ok }) => {
          for (let i = 0; i < 8; i++) { on(lines[i].r); setBar(totals[i]); if (!await ok(320)) return; }
          on(more); setBar(before);
          if (!await ok(1300)) return;
        } },
      { cap: '<b>Add the bias.</b> One extra weight, added at the end: 7.3904 + 0.03805 = 7.4284.',
        to: () => { on(bias); setBar(SCORE.total); }, ms: 1600 },
      { cap: '<b>The score for “s”.</b> 7.4284, the highest of the 90 scores. Softmax will turn it into 89.9%.',
        to: () => on(score), ms: 1600 },
    ], { reset: () => { on([...heads, ...all(['x', 't', 'w', 'e', 'p', 'r']), more, bias, score], false); setBar(0); } });
  }
});
