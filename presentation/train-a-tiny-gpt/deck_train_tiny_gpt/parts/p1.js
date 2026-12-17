/* Builder A · slides 1-8 (top, guess, loop, tokens, model, tables, sum). Every number is copied from the data files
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
  // tools/story.json step1000.stages / step0.stages: chance of "s" and the top guess if the model stopped after each
  // stage (start numbers, then look back and think of layers 1-5)
  const TRIP = {
    trained: [[0.01945,"a"],[0.0733,"m"],[0.16833,"n"],[0.12952,"d"],[0.12587,"d"],[0.20932,"s"],[0.67859,"s"],[0.62814,"s"],[0.79538,"s"],[0.80366,"s"],[0.89934,"s"]],
    untrained: [[0.01025,"f"],[0.01161,"L"],[0.01128,"j"],[0.01139,"L"],[0.00995,"L"],[0.00816,"L"],[0.00958,"L"],[0.00947,"L"],[0.01139,"L"],[0.01134,"L"],[0.01049,"L"]],
  };
  // tools/story.json step0.start / step1000.start: "e" at place 16, first 8 of 128 (5 digits): letters row 65,
  // positions row 16. Their sum is added on screen from these, so every line adds up on a calculator (the stored sums
  // can differ in the 5th digit).
  const START = {
    0: { l: [-0.00661,-0.02199,-0.01758,-0.01452,0.03136,-0.0133,0.02781,-0.02304], p: [-0.00522,-0.00357,0.03171,0.01994,0.00028,-0.02418,0.00557,0.0077] },
    1000: { l: [-0.00685,-0.01834,-0.01979,-0.0447,0.05311,-0.00664,0.03949,-0.01606], p: [-0.00338,0.0133,0.0148,0.02273,0.00378,-0.04075,-0.00088,0.03991] },
  };
  for (const m of Object.values(START)) m.s = m.l.map((v, i) => +(v + m.p[i]).toFixed(5));
  // tools/story.json step0.weighted_sum / step1000.weighted_sum: layer 1, head 2, the first of the e's 32 question numbers.
  // First 8 of 128: t = tidied inputs (4 digits, = tools/numbers.json models.*.layernorm output_first8), w = weights
  // (5 digits); then the bias and the model's own output. Products are worked from the shown t and w.
  const SUM = {
    0: { t: [-0.4574,-0.9587,0.4898,0.1723,1.1292,-1.3938,1.1926,-0.5856], w: [0.01637,0.01159,-0.01825,-0.02051,-0.00928,0.00018,0.02226,0.01], bias: 0, out: -0.12899 },
    1000: { t: [-0.2749,-0.1711,-0.1633,-0.5495,1.3084,-1.1215,0.8818,0.5604], w: [0.03399,0.08254,-0.0691,0.00077,-0.05173,0.05372,0.01245,0.02634], bias: -0.1328, out: -1.99739 },
  };

  /* ------------------------------------------------------------------ helpers */
  const show = c => (c === ' ' ? '␣' : c === '\n' ? '⏎' : c);
  const q = c => `“${show(c)}”`;
  const pct = p => (p >= 0.001 ? (p * 100).toFixed(1) : '<0.1') + '%';
  const f4 = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(4);
  const f5 = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(5);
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
  // a step 0 / step 1,000 switch: radio buttons whose data value (0 or 1000) is handed to pick()
  const seg = (sel, pick) => $$(sel).forEach(b => b.addEventListener('click', () => {
    $$(sel).forEach(x => x.setAttribute('aria-checked', String(x === b)));
    pick(+Object.values(b.dataset)[0]);
  }));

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


  // a player caption list whose details depend on the picked model: steps = [[title, {0: detail, 1000: detail}], ...]
  const capsOf = (steps, m) => steps.map(([t, d]) => `<b>${t}</b> ${typeof d === 'string' ? d : d[m]}`);
  const recap = (root, steps, m) => $$('.anim-d', root).forEach((n, k) => { const d = steps[k][1]; n.innerHTML = typeof d === 'string' ? d : d[m]; });

  /* ------------------------------------------------------------------ 5 · the plan: the e's trip, and how likely "s" is after each stage */
  {
    const stage = $('#plStage'), boxes = $$('#plRoute .pl-box'), lnEl = $('#plLayerN');
    const N = TRIP.trained.length, X0 = 120, CW = 66, TOP = 34, PH = 150, BASE = TOP + PH;
    // grid lines and the axis
    for (const v of [0, 0.5, 1]) {
      piece(stage, 'pl-gl' + (v ? '' : ' zero'), null, X0 - 6, BASE - v * PH, N * CW + 6, 1);
      piece(stage, 'pl-ax', v * 100 + '%', X0 - 62, BASE - v * PH - 10, 50);
    }
    // same colours as slide 12: grey bar = trained, green bar = trained with "s" on top, dashed line = untrained
    piece(stage, 'pl-legend', null, X0, 0, N * CW).innerHTML = '<span></span>trained (step 1,000) <span class="g"></span>“s” on top <span class="u"></span>untrained (step 0): about 1% at every stage';
    // under the bars: which stage, which layer, and two rows of facts
    [['top guess', 'trained'], ['“s”', 'untrained']].forEach(([a, b], r) => { piece(stage, 'pl-rowk', null, 0, BASE + 50 + r * 26, X0 - 10).innerHTML = `${a} <i>${b}</i>`; });
    for (let L = 1; L <= 5; L++) piece(stage, 'pl-lay', `layer ${L}`, X0 + (2 * L - 1) * CW, BASE + 26, 2 * CW - 4);
    const cx = i => X0 + i * CW + 30;
    const cols = TRIP.trained.map(([p, c], i) => {
      const x = X0 + i * CW, top = c === 's' ? ' s' : '';
      piece(stage, 'pl-name', i ? (i % 2 ? 'look back' : 'think') : 'start', x, BASE + 4, CW - 4);
      return {
        bar: piece(stage, 'pl-bar' + top, null, x + 16, BASE - p * PH, 28, p * PH),
        val: piece(stage, 'pl-val' + top, pct(p), x + 8, BASE - p * PH - 22, 44),
        top: piece(stage, 'pl-top' + top, q(c), x, BASE + 50, CW - 4),
        un: piece(stage, 'pl-un', pct(TRIP.untrained[i][0]), x, BASE + 76, CW - 4),
      };
    });
    // the untrained line: one point per stage, at its real height
    const svg = sv('svg', { class: 'pl-usvg', width: N * CW + X0, height: BASE + 4 });
    const uy = i => (BASE - TRIP.untrained[i][0] * PH).toFixed(1);
    svg.append(sv('polyline', { class: 'pl-uline', points: TRIP.untrained.map((_, i) => `${cx(i)},${uy(i)}`).join(' ') }),
      ...TRIP.untrained.map((_, i) => sv('circle', { class: 'pl-udot', cx: cx(i), cy: uy(i), r: 3 })));
    stage.append(svg);
    const upTo = n => cols.forEach((c, i) => on(Object.values(c), i < n));
    const hot = (...ks) => boxes.forEach(b => b.classList.toggle('p1-hot', ks.includes(b.dataset.k)));
    const kOf = i => (i ? (i % 2 ? 'look' : 'think') : 'start');
    const layerOf = i => Math.ceil(i / 2);
    // walks stages a..b one at a time, lighting the box it belongs to
    const walk = (a, b) => async ({ ok }) => {
      for (let i = a; i <= b; i++) {
        hot(kOf(i)); lnEl.textContent = i ? `layer ${layerOf(i)} of 5` : '× 5 layers';
        upTo(i + 1);
        if (!await ok(i === a ? 900 : 550)) return;
      }
      await ok(600);
    };
    const end = (a, b) => () => { hot(kOf(b), ...(a < b ? [kOf(b - 1)] : [])); lnEl.textContent = b ? `layer ${layerOf(b)} of 5` : '× 5 layers'; upTo(b + 1); };
    player($('#model .pl-anim'), [
      { cap: '<b>The goal.</b> 17 characters in; the right next character is “s”. Trained, the model gives it 89.9%; untrained, 1.0%. Where does that come from?',
        to: () => { hot('in', 'out'); upTo(0); lnEl.textContent = '× 5 layers'; }, ms: 2600 },
      { cap: '<b>Start numbers: 1.9%.</b> The e gets its 128 numbers. Scored right away they give “s” 1.9%; the top guess is “a”.',
        to: end(0, 0), run: walk(0, 0) },
      { cap: '<b>Layer 3: “s” on top.</b> Look back and think, layer after layer. In layer 3 “s” becomes the top guess for the first time (green bars). Slide 12 goes stage by stage.',
        to: end(1, 6), run: walk(1, 6) },
      { cap: '<b>After 5 layers: 89.9%.</b> Layers 4 and 5 lift “s” to 89.9%, and the score stage hands that on.',
        to: () => { upTo(N); hot('score', 'out'); lnEl.textContent = '× 5 layers'; },
        run: async c => { await walk(7, 10)(c); hot('score', 'out'); lnEl.textContent = '× 5 layers'; } },
      { cap: '<b>Untrained: flat.</b> The same stages with the random starting weights (dashed line): “s” stays at about 1% (0.8% to 1.2%) at every stage.',
        to: () => { hot('out'); lnEl.textContent = '× 5 layers'; upTo(N); stage.classList.add('pl-unhot'); }, ms: 2600 },
    ], { reset: () => { hot(); upTo(0); lnEl.textContent = '× 5 layers'; stage.classList.remove('pl-unhot'); } });
  }

  /* ------------------------------------------------------------------ 6 · start numbers: player + step 0 / step 1,000 */
  {
    const stage = $('#tbStage'), fig = $('#tables .tb-anim');
    let step = 1000;
    // left: the two tables, every row 2 px tall (90 and 64 rows)
    const TW = 160;
    const tagL = piece(stage, 'tb-tag', '“e” → token 65', 0, 0, TW, 26);
    piece(stage, 'tb-table', null, 0, 30, TW, 90 * 2);
    const rowL = piece(stage, 'tb-row', null, -4, 30 + 65 * 2 - 1, TW + 8, 4);
    piece(stage, 'tb-tlab', 'letters table · 90 rows × 128 weights', 0, 213, TW);
    const tagP = piece(stage, 'tb-tag', 'place 16', 0, 252, TW, 26);
    piece(stage, 'tb-table', null, 0, 282, TW, 64 * 2);
    const rowP = piece(stage, 'tb-row', null, -4, 282 + 16 * 2 - 1, TW + 8, 4);
    piece(stage, 'tb-tlab', 'positions table · 64 rows × 128 weights', 0, 413, TW);
    // right: the first 8 numbers of each row, added line by line
    const COL = { l: 176, p: 280, s: 388 }, CWD = 82, NY = i => 36 + i * 30;
    const sumBox = piece(stage, 'tb-sumbox', null, COL.s - 6, 28, CWD + 14, 8 * 30 + 6);
    const heads = { l: piece(stage, 'tb-h', 'row 65', COL.l, 0, CWD), p: piece(stage, 'tb-h', 'row 16', COL.p, 0, CWD), s: piece(stage, 'tb-h', 'start', COL.s, 0, CWD) };
    const cols = {}, plus = [], eq = [];
    for (const key of 'lps') cols[key] = Array.from({ length: 8 }, (_, i) => piece(stage, 'tb-n', '', COL[key], NY(i), CWD, 26));
    for (let i = 0; i < 8; i++) { plus.push(piece(stage, 'tb-op', '+', COL.l + CWD, NY(i), 22, 26)); eq.push(piece(stage, 'tb-op', '=', COL.p + CWD, NY(i), 26, 26)); }
    cols.l.forEach((n, i) => { n.style.transitionDelay = i * 60 + 'ms'; });
    cols.p.forEach((n, i) => { n.style.transitionDelay = i * 60 + 'ms'; });
    const more = piece(stage, 'tb-more', '… 120 more in each row', COL.l, NY(8) + 4, 290, 22);
    const result = piece(stage, 'tb-result', null, COL.l, 318, 296);
    result.innerHTML = 'The <b>start</b> column: the first 8 of the <b>e\'s numbers</b>. All 128 go on into layer 1.';
    const fill = () => { for (const key of 'lps') cols[key].forEach((n, i) => { n.textContent = f5(START[step][key][i]); }); };
    fill();
    const hiHead = key => Object.entries(heads).forEach(([k, h]) => h.classList.toggle('now', k === key));
    const CAPS = [
      ['Token 65 picks a row.', '“e” is token 65, so it takes row 65 of the letters table: 128 weights. The first 8 are shown.'],
      ['Place 16 picks a row.', 'It sits at place 16, so it also takes row 16 of the positions table. The “e” at place 7 takes row 7 instead.'],
      ['Add them, number by number.', { 1000: 'First with first, second with second, all 128. Trained, the fifth: 0.05311 + 0.00378 = 0.05689.',
        0: 'First with first, second with second, all 128. Untrained, the fifth: 0.03136 + 0.00028 = 0.03164.' }],
      ['The e\'s start numbers.', { 1000: '128 numbers saying “an e, at place 16”. Every later step reads them and adds to them; they are never replaced.',
        0: 'Untrained they are random: they say nothing yet about “e” or place 16. Training will shape them.' }],
    ];
    const caps = capsOf(CAPS, step);
    player(fig, [
      { cap: caps[0], to: () => { on([tagL, rowL, heads.l, ...cols.l]); rowL.classList.add('now'); hiHead('l'); }, ms: 2000 },
      { cap: caps[1], to: () => { on([tagP, rowP, heads.p, ...cols.p, more]); rowL.classList.remove('now'); rowP.classList.add('now'); hiHead('p'); }, ms: 2400 },
      { cap: caps[2],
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
      { cap: caps[3], to: () => { hiHead(''); on([sumBox, result]); }, ms: 2000 },
    ], { reset: () => { on([tagL, tagP, rowL, rowP, more, sumBox, result, ...Object.values(heads), ...cols.l, ...cols.p, ...cols.s, ...plus, ...eq], false); rowL.classList.remove('now'); rowP.classList.remove('now'); hiHead(''); stage.querySelectorAll('.tb-n.line').forEach(n => n.classList.remove('line')); } });

    seg('#tables [data-p1tab]', v => { step = v; fill(); recap(fig, CAPS, v); $$('.tb-n', stage).forEach(n => { n.classList.remove('flash'); void n.offsetWidth; n.classList.add('flash'); }); });
  }

  /* ------------------------------------------------------------------ 7 · the tidy-up: start numbers become inputs */
  {
    const stage = $('#tdStage'), fig = $('#tidy .td-anim');
    // tools/story.json <step>.weighted_sum.start_numbers (all 128, 5 digits) and tidied_inputs (the model's own, 4 digits);
    // the first 8 inputs from tools/numbers.json models.<step>.layernorm.output_first8, as on slide 8
    const RAW = {"t":{"x":[-0.01023,-0.00503,-0.00498,-0.02197,0.05689,-0.04739,0.03861,0.02385,-0.02655,-0.05864,-0.02609,0.04955,-0.06338,0.12719,0.02687,-0.00364,-0.01441,0.02038,-0.04024,-0.07177,-0.04187,0.02264,0.04269,0.00293,-0.04519,-0.01642,-0.00454,-0.05384,-0.01329,0.07666,-0.01903,0.03738,0.07745,-0.03277,0.05787,0.04683,-0.00109,0.06588,0.0347,0.01697,0.01156,-0.03641,-0.0413,0.05397,-0.01054,-0.00253,-0.00881,-0.08297,-0.02241,0.03167,-0.01667,0.04115,-0.01337,-0.01916,-0.02324,0.03354,-0.06438,0.00339,-0.01631,-0.0602,-0.04678,0.01476,0.03257,-0.08349,-0.02895,-0.07955,0.00584,0.07465,0.04392,0.00702,0.05435,-0.00298,0.03879,0.02521,0.07243,-0.02683,0.07798,-0.00477,-0.01905,-0.00687,-0.05353,-0.06375,0.07089,0.01334,-0.05151,-0.03972,0.02597,0.00466,-0.02504,-0.00242,0.03623,0.01512,0.0194,0.09769,0.04547,0.00261,-0.0042,0.00489,-0.03778,-0.01872,0.00216,-0.00278,-0.05995,0.0451,-0.02504,0.03212,-0.05189,0.02058,-0.05708,0.041,0.05368,0.02584,0.0171,-0.02777,-0.0281,0.01269,0.00981,0.0539,0.02617,-0.08887,0.01711,0.02192,0.00218,-0.01099,-0.00374,-0.03847,0.0771,-0.08],"t":[-0.2749,-0.1711,-0.1633,-0.5495,1.3084,-1.1215,0.8818,0.5604,-0.6486,-1.4089,-0.6919,1.1377,-1.5579,3.0318,0.6233,-0.1312,-0.3931,0.4747,-1.0083,-1.7893,-1.0292,0.5341,0.9874,0.0228,-1.0949,-0.4106,-0.1284,-1.3279,-0.3433,1.7819,-0.498,0.893,1.7941,-0.7913,1.3725,1.1181,-0.0597,1.5537,0.8013,0.3728,0.2517,-0.8979,-1.0209,1.3921,-0.2768,-0.1262,-0.257,-2.176,-0.587,0.7524,-0.4518,0.9476,-0.337,-0.4694,-0.5529,0.7899,-1.6583,0.0517,-0.4609,-1.4449,-1.1235,0.3383,0.7954,-2.0013,-0.6995,-1.9791,0.1357,1.9005,1.0226,0.147,1.3063,-0.093,0.9087,0.5652,1.7338,-0.6458,1.9423,-0.1166,-0.4893,-0.1702,-1.3234,-1.5352,1.6447,0.2753,-1.2534,-0.971,0.583,0.0483,-0.6179,-0.0744,0.8942,0.3417,0.4685,2.4918,1.0255,0.0336,-0.1375,0.1066,-0.9175,-0.4576,0.0361,-0.0761,-1.4866,1.0621,-0.659,0.7872,-1.3263,0.4645,-1.3978,0.9541,1.2162,0.5938,0.3964,-0.6844,-0.6706,0.2811,0.1864,1.2691,0.6035,-2.2758,0.3829,0.4552,0.027,-0.2795,-0.123,-1.0435,1.8287,-1.9374]},"u":{"x":[-0.01183,-0.02556,0.01412,0.00542,0.03164,-0.03748,0.03338,-0.01534,-0.02606,-0.03833,-0.01942,0.03369,-0.02628,0.06918,0.03129,-0.00822,-0.01664,0.0181,-0.0204,-0.03758,0.00648,0.00541,0.02838,-0.01088,-0.01527,-0.02264,0.0111,-0.02374,-0.00822,0.05963,-0.00965,0.02511,0.04528,-0.00348,0.01562,0.00968,-0.00046,0.03471,0.00644,0.01311,0.01015,-0.00082,-0.04566,0.02232,0.01719,-0.01478,-0.01236,-0.01583,-0.01323,0.03808,0.00675,0.03341,-0.00593,-0.01608,-0.00786,0.02306,-0.05807,-0.04699,-0.0005,-0.03244,-0.05417,-0.03914,0.01404,-0.03421,-0.01363,-0.06048,0.01707,0.03652,0.03177,0.00888,0.01554,-0.01853,0.02265,0.00587,0.04909,-0.02212,0.02898,-0.0168,-0.02674,0.00774,-0.02552,-0.03889,0.03326,-0.00683,-0.03196,-0.02213,0.0221,0.01057,-0.02382,0.00686,0.01394,-0.01577,0.01524,0.04748,0.02423,-0.00635,-0.00302,0.00702,0.0189,-0.04509,0.00392,-0.00247,-0.0294,0.03929,-0.00885,-0.00015,-0.02892,0.01777,-0.03275,0.00682,0.03645,0.02536,0.00402,-0.00768,-0.02157,0.02977,0.01819,0.01737,0.04782,-0.03479,0.0263,0.05348,0.01618,0.01218,-0.01866,-0.03657,0.05861,-0.03469],"t":[-0.4574,-0.9587,0.4898,0.1723,1.1292,-1.3938,1.1926,-0.5856,-0.9769,-1.4247,-0.7344,1.2038,-0.9852,2.4995,1.1164,-0.3256,-0.6331,0.635,-0.7705,-1.3974,0.2107,0.1719,1.0101,-0.4229,-0.5831,-0.852,0.3794,-0.8922,-0.3258,2.1507,-0.3781,0.8906,1.6269,-0.1528,0.5445,0.3276,-0.0426,1.2413,0.2092,0.4527,0.3448,-0.0556,-1.6924,0.7888,0.6016,-0.5653,-0.4769,-0.6036,-0.5087,1.3642,0.2205,1.1938,-0.2422,-0.6127,-0.3127,0.8161,-2.1453,-1.7408,-0.0438,-1.2098,-2.003,-1.4544,0.4866,-1.2744,-0.5231,-2.2334,0.5974,1.3072,1.1337,0.2983,0.5413,-0.7021,0.8011,0.1885,1.7662,-0.833,1.0321,-0.639,-1.0019,0.2569,-0.9571,-1.4454,1.1884,-0.2749,-1.1923,-0.8334,0.7808,0.3602,-0.8953,0.2245,0.483,-0.6015,0.5305,1.7074,0.8586,-0.2574,-0.1361,0.2306,0.6642,-1.6717,0.1175,-0.1158,-1.0987,1.4082,-0.3489,-0.0313,-1.0814,0.623,-1.221,0.223,1.3046,0.8999,0.121,-0.306,-0.8129,1.0609,0.6382,0.6084,1.7196,-1.2955,0.9342,1.9264,0.5649,0.4187,-0.707,-1.3607,2.1136,-1.2919]}};
    const MODEL = {};
    for (const [k, key] of [[1000, 't'], [0, 'u']]) {
      const x = RAW[key].x, n = x.length;
      const total = x.reduce((a, b) => a + b, 0), avg = total / n;
      const sq = x.reduce((a, v) => a + (v - avg) ** 2, 0) / n, sd = Math.sqrt(sq + 1e-5);
      // untrained: w = 1 and b = 0, so the model's own inputs are the divided numbers
      const nrm = key === 'u' ? RAW.u.t : x.map(v => (v - avg) / sd);
      MODEL[k] = { x, m: x.map(v => v - avg), nrm, t: RAW[key].t, total, avg, sd };
    }
    let step = 1000;
    const X = v => 240 + v * 70, AX = 112;
    const say = piece(stage, 'td-say', '', 0, 0, 480);
    const axis = piece(stage, 'td-axis', '', 8, AX, 464);
    const ticks = [-3, -2, -1, 0, 1, 2, 3].map(v => piece(stage, 'td-tick', v < 0 ? '−' + -v : String(v), X(v) - 15, AX + 4, 30));
    const dots = MODEL[1000].x.map((_, i) => piece(stage, 'td-dot' + (i === 4 ? ' five' : ''), '', 0, 42 + ((i * 37) % 9) * 5, 8, 8));
    const lab5 = piece(stage, 'td-lab5', '', 0, 22, 90);
    const span = piece(stage, 'td-span', '', X(-1), AX - 8, 140, 8);
    const spanT = piece(stage, 'td-spanT', 'spread is now 1', X(-1), AX - 24, 140);
    const calc = piece(stage, 'td-calc', '', 0, 140, 480);
    const COLS = [['start', 0, 76], ['', 96, 84], ['', 196, 80], ['', 300, 150]];
    const heads = COLS.map(([t, x, w]) => piece(stage, 'td-h', t, x, 172, w));
    const arrows = [80, 182, 280].map(x => piece(stage, 'td-op', '→', x, 172, 14));
    const rows = Array.from({ length: 8 }, (_, i) => COLS.map(([, x, w]) => piece(stage, 'td-n' + (i === 4 ? ' r5' : ''), '', x, 196 + i * 25, w, 24)));
    const work = piece(stage, 'td-work', '', 0, 400, 480);
    const posDots = vals => dots.forEach((d, i) => { d.style.left = (X(vals[i]) - 4) + 'px'; });
    const fill = () => {
      const M = MODEL[step];
      heads[1].textContent = '− ' + f5(M.avg).replace('−', '');
      heads[2].textContent = '÷ ' + M.sd.toFixed(5);
      heads[3].textContent = step ? '× w + b = input' : '× 1 + 0 = input';
      rows.forEach((r, i) => { r[0].textContent = f5(M.x[i]); r[1].textContent = f5(M.m[i]); r[2].textContent = f4(M.nrm[i]); r[3].textContent = f4(M.t[i]); });
      work.innerHTML = step
        ? 'row 5: (0.05689 − 0.00103) ÷ 0.04243 = 1.3165<br>       × 0.98846 + 0.00706 = <b>1.3084</b>'
        : 'row 5: (0.03164 − 0.00071) ÷ 0.02740 = 1.129<br>       × 1 + 0 = <b>1.129</b> (1.1292 before rounding)';
    };
    const CALC = {
      1000: ['', 'average: all 128 added = 0.13159; ÷ 128 = <b>0.00103</b>', 'each number − 0.00103: their average is now 0',
        'spread: √(average square 0.00179 + 0.00001) = <b>0.04243</b>', 'each number ÷ 0.04243: their spread is now 1',
        'each number × its own w + b (learned)'],
      0: ['', 'average: all 128 added = 0.09028; ÷ 128 = <b>0.00071</b>', 'each number − 0.00071: their average is now 0',
        'spread: √(average square 0.000741 + 0.00001) = <b>0.02740</b>', 'each number ÷ 0.02740: their spread is now 1',
        'each number × 1 + 0 (the learned weights’ start)'],
    };
    let at = 0;
    const paint = () => {
      const M = MODEL[step];
      posDots(at >= 6 ? M.t : at >= 5 ? M.nrm : at >= 3 ? M.m : M.x);
      const v5 = at >= 6 ? M.t[4] : at >= 5 ? M.nrm[4] : at >= 3 ? M.m[4] : M.x[4];
      lab5.textContent = '5th: ' + (at >= 5 ? f4(v5) : f5(v5));
      lab5.style.left = (X(v5) - 45) + 'px';
      calc.innerHTML = CALC[step][Math.max(0, at - 1)] || '';
      say.textContent = ['', 'one dot for each of the 128 start numbers', 'their average', 'minus the average', 'their spread', 'divided by the spread', 'the 128 inputs'][at];
    };
    fill();
    const show = k => () => { at = k; paint(); };
    const CAPS = [
      ['The 128 start numbers.', { 1000: 'One dot for each of the e\'s 128 start numbers (slide 6); the first 8 are in the table. All sit between −0.09 and 0.13: a tight bunch around 0.',
        0: 'One dot for each of the e\'s 128 start numbers (slide 6), with the random starting weights. All sit between −0.06 and 0.07: a tight bunch around 0.' }],
      ['Their average.', { 1000: 'Add up all 128: 0.13159. Divide by 128: the average is 0.00103.', 0: 'Add up all 128: 0.09028. Divide by 128: the average is 0.00071.' }],
      ['Subtract it.', { 1000: 'Every number − 0.00103. Now their average is exactly 0. The average was tiny, so the dots barely move.',
        0: 'Every number − 0.00071. Now their average is exactly 0. The average was tiny, so the dots barely move.' }],
      ['Their spread.', { 1000: 'How far they typically sit from 0 now: square each one, average the 128 squares (0.00179), take the square root. The program adds 0.00001 first so it never divides by 0: √0.00180 = 0.04243.',
        0: 'How far they typically sit from 0 now: square each one, average the 128 squares (0.000741), take the square root. The program adds 0.00001 first so it never divides by 0: √0.000751 = 0.02740.' }],
      ['Divide by it.', { 1000: 'Every number ÷ 0.04243. Now they typically sit 1 from 0: the bunch opens up, from −2.1 to 3.0. The 5th: 0.05586 ÷ 0.04243 = 1.3165.',
        0: 'Every number ÷ 0.02740. Now they typically sit 1 from 0: the bunch opens up, from −2.2 to 2.5. The 5th: 0.03093 ÷ 0.02740 = 1.129.' }],
      ['Two learned weights each.', { 1000: 'Every number has its own pair, × w + b, set by training (here w from 0.97 to 1.13, b from −0.05 to 0.06). The 5th: 1.3165 × 0.98846 + 0.00706 = 1.3084. These 128 are the inputs of slide 8.',
        0: 'At step 0 every pair is × 1 + 0, so nothing changes: the 5th input stays 1.129. These 128 are the inputs of slide 8.' }],
    ];
    const caps = capsOf(CAPS, step);
    player(fig, [
      { cap: caps[0], to: () => { on([say, axis, ...ticks, ...dots, lab5, heads[0], ...rows.map(r => r[0])]); show(1)(); }, ms: 2600 },
      { cap: caps[1], to: () => { on(calc); show(2)(); }, ms: 2400 },
      { cap: caps[2], to: () => { on([heads[1], arrows[0], ...rows.map(r => r[1])]); show(3)(); }, ms: 2400 },
      { cap: caps[3], to: () => { show(4)(); }, ms: 3000 },
      { cap: caps[4], to: () => { on([heads[2], arrows[1], ...rows.map(r => r[2]), span, spanT]); show(5)(); }, ms: 3000 },
      { cap: caps[5], to: () => { on([heads[3], arrows[2], ...rows.map(r => r[3]), work]); on([span, spanT], false); show(6)(); }, ms: 3000 },
    ], { reset: () => { on([say, axis, ...ticks, ...dots, lab5, calc, span, spanT, work, ...heads, ...arrows, ...rows.flat()], false); show(0)(); } });

    seg('#tidy [data-p1tidy]', v => { step = v; fill(); paint(); recap(fig, CAPS, v); });
  }

  /* ------------------------------------------------------------------ 7 · the weighted sum: the e's first question number */
  {
    const stage = $('#smStage'), fig = $('#sum .sm-anim');
    let step = 1000;
    const C = { s: 0, a: 74, x: 90, t: 162, w: 178, e: 254, p: 268, r: 350 }, RY = i => 30 + i * 25;
    const hs = [['start', C.s, 72], ['input', C.x, 72], ['weight', C.w, 76], ['product', C.p, 80], ['total', C.r, 112]].map(([t, x, w]) => piece(stage, 'sm-h', t, x, 0, w));
    const rows = Array.from({ length: 8 }, (_, i) => ({
      s: piece(stage, 'sm-n sm-s', '', C.s, RY(i), 72, 24), a: piece(stage, 'sm-op', '→', C.a, RY(i), 16, 24),
      x: piece(stage, 'sm-n', '', C.x, RY(i), 72, 24), t: piece(stage, 'sm-op', '×', C.t, RY(i), 16, 24),
      w: piece(stage, 'sm-n', '', C.w, RY(i), 76, 24), e: piece(stage, 'sm-op', '=', C.e, RY(i), 14, 24),
      p: piece(stage, 'sm-n sm-p', '', C.p, RY(i), 80, 24), r: piece(stage, 'sm-n sm-r', '', C.r, RY(i), 112, 24),
    }));
    const W = 462;
    const more = piece(stage, 'sm-line', '', 0, RY(8) + 4, W, 26);
    const bias = piece(stage, 'sm-line', '', 0, RY(9) + 6, W, 26);
    const out = piece(stage, 'sm-score', '', 0, RY(10) + 12, W, 34);
    const fill = () => {
      const d = SUM[step], st = START[step].s;
      let run = 0;
      rows.forEach((r, i) => {
        const p = +(d.t[i] * d.w[i]).toFixed(4);
        run += p;   // add the products as shown, so the column adds up on screen
        r.s.textContent = f5(st[i]); r.x.textContent = f4(d.t[i]); r.w.textContent = f5(d.w[i]);
        r.p.textContent = (p >= 0 ? '+' : '') + f4(p); r.r.textContent = f4(run);
      });
      more.innerHTML = `<span>… 120 more pairs: all 128 added</span><span class="sm-r">${f4(d.out - d.bias)}</span>`;
      bias.innerHTML = `<span>+ bias ${f4(d.bias)}</span><span class="sm-r">${f4(d.out)}</span>`;
      out.innerHTML = `<span>= output</span><span class="sm-r">${f4(d.out)}</span>`;
    };
    fill();
    const all = ks => rows.flatMap(r => ks.map(k => r[k]));
    const CAPS = [
      ['The inputs.', 'The 128 inputs from the tidy-up (slide 7), each next to the start number it came from; the first 8 shown.'],
      ['A weight for each input.', { 1000: '128 weights that belong to this one output, set by 1,000 training steps. Nobody chose them by hand.',
        0: '128 weights that belong to this one output. At step 0 they are the random starting weights, and the bias is 0.' }],
      ['Multiply each pair.', { 1000: 'Input × its weight. The fifth pair: 1.3084 × −0.05173 = −0.0677, a big input counted against.',
        0: 'Input × its weight. The fifth pair: 1.1292 × −0.00928 = −0.0105. Random weights, so small random products.' }],
      ['Add them up.', { 1000: 'Keep a running total. The 8 pairs shown give −0.1146; all 128 pairs give −1.8646.',
        0: 'Keep a running total. The 8 pairs shown give −0.0212; all 128 pairs give −0.1290.' }],
      ['Add the bias.', { 1000: 'One extra weight, added at the end: −1.8646 + (−0.1328) = −1.9974.',
        0: 'One extra weight, added at the end. At step 0 every bias is 0: −0.1290 + 0 = −0.1290.' }],
      ['One number out.', { 1000: '−1.997, the first number of the e\'s question: what it looks for in earlier characters (slide 9 rounds it to −2.00). 31 other rows of weights make the other 31.',
        0: '−0.129: a small number that means nothing yet. Training turns the same calculation into −1.997.' }],
    ];
    const caps = capsOf(CAPS, step);
    player(fig, [
      { cap: caps[0], to: () => on([hs[0], hs[1], ...all(['s', 'a', 'x'])]), ms: 2400 },
      { cap: caps[1], to: () => on([hs[2], ...all(['t', 'w'])]), ms: 2400 },
      { cap: caps[2], to: () => on([hs[3], ...all(['e', 'p'])]),
        run: async ({ ok }) => { on(hs[3]); for (const r of rows) { on([r.e, r.p]); if (!await ok(280)) return; } await ok(600); } },
      { cap: caps[3], to: () => on([hs[4], ...all(['r']), more]),
        run: async ({ ok }) => { on(hs[4]); for (const r of rows) { on(r.r); if (!await ok(300)) return; } on(more); await ok(1400); } },
      { cap: caps[4], to: () => on(bias), ms: 1800 },
      { cap: caps[5], to: () => on(out), ms: 2000 },
    ], { reset: () => { on([...hs, ...all(['s', 'a', 'x', 't', 'w', 'e', 'p', 'r']), more, bias, out], false); } });

    seg('#sum [data-p1sum]', v => { step = v; fill(); recap(fig, CAPS, v); $$('.sm-n, .sm-line .sm-r, .sm-score .sm-r', stage).forEach(n => { n.classList.remove('flash'); void n.offsetWidth; n.classList.add('flash'); }); });
  }
});
