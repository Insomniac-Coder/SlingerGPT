/* Builder A · slides 1-8. Every number is copied from the data files named in the comments (rounded as shown). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, reduced, sleep, isActive, setBars, hbars, growOn, chain, nf, sv } = D;

  /* ------------------------------------------------------------------ data */
  // tools/line.json step1000.places[k]: [character read, real next character, probability given to it, top 5]
  const LINE = [["I","t",0.07219,[[" ",0.68286],["t",0.07219],["-",0.05656],["s",0.035],["\n",0.02501]]],["t"," ",0.81723,[[" ",0.81723],["\n",0.05005],["h",0.03123],[",",0.02261],["-",0.01581]]],[" ","w",0.13693,[["w",0.13693],["a",0.121],["t",0.11589],["o",0.10527],["h",0.08921]]],["w","a",0.32957,[["a",0.32957],["h",0.21029],["i",0.1894],["o",0.13349],["e",0.11104]]],["a","s",0.78855,[["s",0.78855],["y",0.09837],["r",0.01999],["m",0.0187],["l",0.01815]]],["s"," ",0.74874,[[" ",0.74874],["\n",0.12186],[",",0.02627],["t",0.02029],[".",0.01569]]],[" ","t",0.14855,[["t",0.14855],["a",0.12231],["s",0.0742],["i",0.06832],["h",0.06438]]],["t","h",0.53202,[["h",0.53202],["o",0.35211],["r",0.02937],["i",0.01946],["e",0.0193]]],["h","e",0.48912,[["e",0.48912],["a",0.31324],["i",0.08014],["o",0.05935],["r",0.04365]]],["e"," ",0.72201,[[" ",0.72201],["\n",0.10191],["y",0.05337],["r",0.02599],["m",0.02233]]],[" ","b",0.0446,[["w",0.09399],["s",0.08865],["p",0.08812],["h",0.07563],["c",0.06325]]],["b","e",0.24729,[["e",0.24729],["r",0.21785],["o",0.15217],["u",0.12748],["a",0.12745]]],["e","s",0.2103,[["s",0.2103],["e",0.1142],["f",0.09957],["t",0.08011],["n",0.0748]]],["s","t",0.65407,[["t",0.65407],["s",0.07959],["e",0.07312],["i",0.05855],["o",0.0235]]],["t"," ",0.6213,[[" ",0.6213],["\n",0.08265],[",",0.07072],["i",0.06919],["e",0.02968]]],[" ","o",0.17944,[["o",0.17944],["t",0.11247],["w",0.09092],["a",0.0864],["h",0.0667]]],["o","f",0.7192,[["f",0.7192],["n",0.13807],["u",0.0345],["w",0.0178],["t",0.01714]]],["f"," ",0.9057,[[" ",0.9057],["\n",0.06025],["f",0.01534],["t",0.00586],[",",0.00241]]],[" ","t",0.25438,[["t",0.25438],["h",0.10765],["a",0.08294],["s",0.06189],["m",0.04853]]],["t","i",0.02034,[["h",0.86298],["o",0.04258],["i",0.02034],["w",0.02002],["e",0.01353]]],["i","m",0.79822,[["m",0.79822],["l",0.06636],["s",0.03375],["g",0.02785],["r",0.01431]]],["m","e",0.86094,[["e",0.86094],["i",0.03669],["m",0.02008],["a",0.01824],["s",0.0102]]],["e","s",0.02853,[[" ",0.51964],[",",0.16651],[".",0.11957],["\n",0.03552],["-",0.0293]]],["s",",",0.16348,[[" ",0.49684],[",",0.16348],["s",0.0889],["t",0.07117],[".",0.06669]]],[","," ",0.87951,[[" ",0.87951],["\n",0.08348],["<E2>",0.02366],[",",0.0036],["-",0.00181]]],[" ","i",0.05646,[["a",0.30471],["w",0.11783],["t",0.108],["i",0.05646],["h",0.05011]]],["i","t",0.10396,[["n",0.72031],["f",0.1081],["t",0.10396],["s",0.02573],["m",0.0084]]],["t"," ",0.81896,[[" ",0.81896],["\n",0.06271],[",",0.04323],["s",0.02066],["<E2>",0.01265]]],[" ","w",0.20943,[["w",0.20943],["a",0.12125],["h",0.09789],["s",0.07358],["t",0.06846]]],["w","a",0.24989,[["i",0.25702],["a",0.24989],["h",0.2214],["e",0.12558],["o",0.12516]]],["a","s",0.84561,[["s",0.84561],["y",0.04289],["l",0.02581],["t",0.0218],["r",0.01509]]],["s"," ",0.7966,[[" ",0.7966],["\n",0.11523],[",",0.01674],["t",0.01217],[".",0.01017]]],[" ","t",0.1497,[["t",0.1497],["a",0.13513],["s",0.09355],["n",0.07737],["i",0.07345]]],["t","h",0.72774,[["h",0.72774],["o",0.17403],["r",0.02365],["e",0.01878],["i",0.01823]]],["h","e",0.68157,[["e",0.68157],["a",0.17701],["i",0.08143],["o",0.02735],["r",0.02065]]],["e"," ",0.71464,[[" ",0.71464],["\n",0.11475],["y",0.05348],["m",0.02841],["i",0.0201]]],[" ","w",0.07535,[["s",0.11136],["p",0.09628],["w",0.07535],["c",0.06966],["l",0.06932]]],["w","o",0.15688,[["a",0.35429],["i",0.27475],["o",0.15688],["e",0.12364],["h",0.06039]]],["o","r",0.39579,[["r",0.39579],["u",0.21705],["m",0.18925],["o",0.05709],["n",0.03574]]],["r","s",0.07523,[["d",0.52273],["l",0.12443],["k",0.10035],["s",0.07523],["t",0.03701]]],["s","t",0.41689,[["e",0.44045],["t",0.41689],["i",0.04912],["a",0.0153],["h",0.014]]],["t"," ",0.55456,[[" ",0.55456],["\n",0.1039],[",",0.085],["i",0.05913],[".",0.03174]]],[" ","o",0.13956,[["o",0.13956],["t",0.09983],["w",0.08584],["a",0.07132],["s",0.05943]]],["o","f",0.65968,[["f",0.65968],["n",0.13858],["u",0.04978],["t",0.02334],["r",0.02081]]],["f"," ",0.84041,[[" ",0.84041],["\n",0.12394],["f",0.01291],["t",0.00655],[",",0.00356]]],[" ","t",0.26258,[["t",0.26258],["h",0.10424],["a",0.0895],["s",0.06078],["i",0.04617]]],["t","i",0.01127,[["h",0.90427],["o",0.03914],["w",0.01389],["i",0.01127],["e",0.00769]]],["i","m",0.66699,[["m",0.66699],["l",0.17032],["r",0.04459],["s",0.02197],["g",0.01531]]],["m","e",0.73299,[["e",0.73299],["i",0.04433],["p",0.04248],["m",0.03904],["a",0.03313]]],["e","s",0.11123,[[" ",0.3641],[",",0.15209],["s",0.11123],[".",0.10604],["r",0.06395]]],["s",",",0.17425,[[" ",0.45082],[",",0.17425],["\n",0.08499],["t",0.08041],[".",0.07172]]],[","," ",0.6854,[[" ",0.6854],["\n",0.27962],["<E2>",0.02849],[",",0.00132],["-",0.00057]]],[" ","i",0.04719,[["a",0.28865],["t",0.13163],["w",0.12293],["s",0.04865],["i",0.04719]]],["i","t",0.14373,[["n",0.61669],["f",0.15628],["t",0.14373],["s",0.03006],["r",0.0102]]],["t"," ",0.75267,[[" ",0.75267],["\n",0.14336],[",",0.03719],["s",0.02439],[".",0.01074]]],[" ","w",0.17841,[["a",0.20079],["w",0.17841],["s",0.09072],["t",0.06482],["h",0.0614]]],["w","a",0.28197,[["a",0.28197],["i",0.25204],["h",0.15629],["e",0.14732],["o",0.1436]]],["a","s",0.82743,[["s",0.82743],["y",0.05531],["t",0.02504],["l",0.02212],["r",0.01587]]],["s"," ",0.45708,[[" ",0.45708],["\n",0.3392],["t",0.06198],[",",0.02546],["e",0.01818]]],[" ","t",0.17117,[["t",0.17117],["a",0.14615],["s",0.1003],["n",0.06779],["i",0.06263]]],["t","h",0.69999,[["h",0.69999],["o",0.21156],["r",0.02122],["i",0.01694],["e",0.01603]]],["h","e",0.7157,[["e",0.7157],["a",0.16691],["i",0.07065],["o",0.01939],["r",0.01663]]],["e"," ",0.56408,[[" ",0.56408],["\n",0.3124],["y",0.03226],["m",0.02244],["r",0.02093]]],[" ","a",0.02906,[["w",0.10142],["s",0.09723],["p",0.09283],["c",0.08498],["h",0.07701]]]];
  // tools/line.json step0.places[k].p_next: the untrained model's probability for the same answers
  const P0 = [0.01676,0.01389,0.0142,0.01135,0.00872,0.01384,0.01159,0.01138,0.00977,0.01316,0.01677,0.01177,0.00781,0.01708,0.01238,0.01295,0.01812,0.01156,0.00875,0.00935,0.01771,0.00937,0.00828,0.01158,0.01316,0.01396,0.016,0.01195,0.01422,0.01149,0.01103,0.01171,0.01233,0.01295,0.00842,0.00993,0.01443,0.01426,0.01165,0.00928,0.01304,0.01037,0.01417,0.01715,0.00959,0.00942,0.0096,0.01915,0.00991,0.00984,0.01062,0.01084,0.01541,0.01433,0.01052,0.01271,0.01052,0.01028,0.01215,0.00929,0.01346,0.00805,0.01151,0.01312];
  const MEAN_LOSS = { 0: 4.4308, 1000: 1.2585 };   // tools/line.json step0/step1000.mean_loss_64
  // tools/numbers.json models.step1000.top10 (after "It was the best of tim")
  const TOP10 = [["e",0.86094],["i",0.03669],["m",0.02008],["a",0.01824],["s",0.0102],["p",0.00921],["b",0.00527],["o",0.0049],["n",0.00415],[" ",0.0037]];
  // tools/numbers.json vocab (token k = VOCAB[k]; "<E2>" is a single byte) and example.ids
  const VOCAB = ["\n"," ","!","(",")","*",",","-",".","1","2","5","6","7","9",":",";","?","A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","_","a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z","<80>","<98>","<99>","<9C>","<9D>","<A8>","<A9>","<C3>","<E2>"];
  const EX = [26,63,1,66,44,62,1,63,51,48,1,45,48,62,63,1,58,49,1,63,52,56];
  // tools/numbers.json train_loss_per_step at steps 1, 50, 100 … 1,000 (the loss of that single step)
  const LAPS = [[1,4.421],[50,2.836],[100,2.488],[150,2.346],[200,2.265],[250,2.204],[300,2.051],[350,2.04],[400,1.913],[450,1.907],[500,1.887],[550,1.747],[600,1.807],[650,1.757],[700,1.7],[750,1.763],[800,1.671],[850,1.683],[900,1.675],[950,1.626],[1000,1.65]];
  // tools/numbers.json weights
  const WT = { letters: 10112, positions: 8192, layer: 198272, norm: 256, output: 10191, total: 1020111 };
  // tools/numbers.json models.step0.embed / models.step1000.embed ("m" at place 21, first 8 of 128)
  const EMBED = {
    0: { l: [0.0065,-0.0053,-0.0285,-0.0174,-0.0067,0.003,-0.0308,0.0003], p: [0.0291,-0.0227,0.0344,-0.0023,0.0185,0.0003,0.0162,0.0209], s: [0.0356,-0.028,0.0059,-0.0197,0.0118,0.0033,-0.0145,0.0212] },
    1000: { l: [-0.0099,-0.0094,-0.0614,-0.0407,-0.0057,0.0008,-0.046,0.0066], p: [0.045,-0.0784,0.063,-0.0078,0.0256,-0.0022,0.0193,0.017], s: [0.0351,-0.0878,0.0016,-0.0485,0.0198,-0.0013,-0.0267,0.0236] },
  };
  // tools/numbers.json models.step1000.score_answer (score for "e": first 4 inputs and weights, bias, total)
  const SCORE = { x: [0.6588,-0.5515,-1.2603,-2.462], w: [0.0061,0.0494,-0.0223,-0.0707], bias: 0.04595, total: 6.89579 };

  /* ------------------------------------------------------------------ helpers */
  const show = c => (c === ' ' ? '␣' : c === '\n' ? '⏎' : /^<..>$/.test(c) ? c.slice(1, 3) : c);
  const q = c => `“${show(c)}”`;
  const pct = p => (p >= 0.1 ? Math.round(p * 100) : p >= 0.001 ? (p * 100).toFixed(1) : '<0.1') + '%';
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

  /* ------------------------------------------------------------------ 1 · title: the trained model reading */
  {
    const out = $('#p1ReadOut'), bars = $('#p1ReadBars'), real = $('#p1ReadReal'), btn = $('#p1ReadPause');
    const items = k => LINE[k][3].map(([c, p]) => ({ label: show(c), p }));
    const hit = k => LINE[k][3].findIndex(([c]) => c === LINE[k][1]);
    const tell = k => {
      const [, nx, p] = LINE[k];
      real.replaceChildren(`The book has `, el('b', null, q(nx)), hit(k) < 0 ? ` (not in its top 5): the model gave it ${pct(p)}` : `: the model gave it ${pct(p)}`);
    };
    const upTo = k => out.replaceChildren(LINE.slice(0, k + 1).map(r => r[0]).join(''));
    if (reduced) {
      upTo(21); setBars(bars, items(21), hit(21)); tell(21); btn.hidden = true;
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
      const nx = LINE[k][1], rows = k === 21 ? TOP10 : LINE[k][3];
      btns.forEach((b, j) => b.setAttribute('aria-pressed', String(j === k)));
      hbars(box, rows.map(([c, p]) => ({ label: q(c), value: p, shown: pct(p), ours: c === nx })), { max: 1 });
      if (!animate) $$('.hb-f', box).forEach(f => f.style.setProperty('--w', f.dataset.w));
      cap.textContent = `After “${text.slice(0, k + 1)}”: the trained model's top ${rows.length} guesses for the next character`;
      const inTop = rows.some(([c]) => c === nx);
      foot.textContent = `Probability of each next character (0–100%), trained model, step 1,000. Green: ${q(nx)}, the book's real next character` +
        (inTop ? '.' : ` (not in the top ${rows.length}: ${pct(LINE[k][2])}).`) +
        (k === 21 ? ' The other 69 characters share the last 2.7%.' : ' Source: tools/line.json.');
      msg.textContent = k === 21 ? 'Our example: the whole of “It was the best of tim”.' : `Stopped after character ${k + 1}. The book's next character is ${q(nx)}.`;
    }
    render(21, false);
    growOn('guess', box);
  }

  /* ------------------------------------------------------------------ 3 · loop: the four moves, going round */
  {
    const nodes = $$('#loop .p1-node'), stepEl = $('#p1LoopStep'), lossEl = $('#p1LoopLoss');
    const hot = k => nodes.forEach(n => n.classList.toggle('p1-hot', +n.dataset.k === k));
    if (reduced) {
      stepEl.textContent = 'step 1,000'; lossEl.textContent = 'loss 1.65';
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

  /* ------------------------------------------------------------------ 4 · tokens: the vocabulary and a live tokenizer */
  {
    const grid = $('#p1Vocab'), exBox = $('#p1ExToks'), inp = $('#p1TokIn'), outBox = $('#p1TokOut'), msg = $('#p1TokMsg');
    const isByte = v => /^<..>$/.test(v);
    const cells = VOCAB.map((v, i) => {
      const c = el('div', 'p1-v' + (isByte(v) ? ' byte' : ''));
      c.append(el('b', null, show(v)), el('i', null, String(i)));
      c.title = isByte(v) ? `byte ${v.slice(1, 3)}, token ${i}` : `token ${i}`;
      grid.append(c);
      return c;
    });
    const BYTE = new Map(VOCAB.map((v, i) => [isByte(v) ? parseInt(v.slice(1, 3), 16) : v.charCodeAt(0), i]));
    const chip = (label, id, byte) => {
      const t = el('span', 'p1-t' + (byte ? ' byte' : '') + (id == null ? ' x' : ''));
      t.append(el('b', null, label), el('i', null, id == null ? '?' : String(id)));
      return t;
    };
    exBox.append(...EX.map(id => chip(show(VOCAB[id]), id)));
    const enc = new TextEncoder();
    function tokenize() {
      const chars = [...inp.value.replace(/\r?\n/g, '\n')];
      const toks = [], missing = new Set();
      for (const ch of chars) {
        const bytes = [...enc.encode(ch)];
        for (const b of bytes) {
          const id = BYTE.get(b);
          if (id == null) missing.add(ch);
          toks.push(chip(bytes.length > 1 ? b.toString(16).toUpperCase() : show(ch), id, bytes.length > 1));
        }
      }
      outBox.replaceChildren(...toks);
      const used = new Set(toks.map(t => t.lastChild.textContent));
      cells.forEach((c, i) => c.classList.toggle('hit', used.has(String(i))));
      msg.replaceChildren(`${chars.length} characters → ${toks.length} tokens.`);
      if (missing.size) msg.append(' Not in the book: ', el('b', null, [...missing].map(c => `“${c}”`).join(' ')), ' (red: the model has no token for it).');
      else if (toks.length > chars.length) msg.append(' Some characters take 2 or 3 tokens (one per byte).');
    }
    inp.addEventListener('input', tokenize);
    tokenize();
  }

  /* ------------------------------------------------------------------ 5 · snippets: 64 questions, one heat strip */
  {
    const cols = $('#p1Cols'), read = $('#p1StripRead'), avg = $('#p1StripAvg');
    let step = 1000, sel = 21;
    const btns = LINE.map(([c, nx], k) => {
      const b = el('button', 'p1-sc');
      b.type = 'button';
      b.append(el('span', 'r', show(c)), el('span', 'a', show(nx)), el('span', 'h'));
      b.setAttribute('aria-label', `Place ${k}: reads ${c === ' ' ? 'a space' : c}, answer ${nx === ' ' ? 'a space' : nx}`);
      const pick = () => { sel = k; paint(); };
      b.addEventListener('click', pick);
      b.addEventListener('pointerenter', pick);
      b.addEventListener('focus', pick);
      cols.append(b);
      return b;
    });
    function paint() {
      btns.forEach((b, k) => {
        b.lastChild.style.setProperty('--p', step ? LINE[k][2] : P0[k]);
        b.classList.toggle('sel', k === sel);
      });
      const [c, nx, p, top] = LINE[sel];
      read.replaceChildren(`Place ${sel}: reads ${q(c)}, answer ${q(nx)}. `, el('b', null, `${step ? 'Trained' : 'Untrained'}: ${pct(step ? p : P0[sel])}`), ` for ${q(nx)}` +
        (step && top[0][0] !== nx ? `; its top guess was ${q(top[0][0])} (${pct(top[0][1])}).` : '.'));
      avg.textContent = `Average loss over these 64 answers: ${MEAN_LOSS[0].toFixed(2)} at step 0, ${MEAN_LOSS[1000].toFixed(2)} at step 1,000 (now showing step ${nf(step)}). Lower is better; blind guessing among 79 is 4.37.`;
    }
    $$('#snippets [data-p1step]').forEach(b => b.addEventListener('click', () => {
      step = +b.dataset.p1step;
      $$('#snippets [data-p1step]').forEach(x => x.setAttribute('aria-checked', String(x === b)));
      paint();
    }));
    paint();
  }

  /* ------------------------------------------------------------------ 6 · the whole model: pulse + to-scale weight bar */
  {
    const svg = $('#p1WSvg'), boxes = $$('#p1Flow .p1-box'), lnEl = $('#p1LayerN');
    // the bar: 340 units tall for 1,020,111 weights, every part at its true height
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

  /* ------------------------------------------------------------------ 7 · tables: step 0 vs step 1,000 */
  {
    const body = $('#p1Nums'), cap = $('#p1NumsCap');
    const ROWS = [['l', 'Letters table, row 56 (“m”)'], ['p', '+ positions table, row 21'], ['s', '= running numbers, start']];
    function paint(step, animate) {
      const E = EMBED[step];
      body.replaceChildren(...ROWS.map(([key, name]) => {
        const tr = el('tr', key === 's' ? 'sum' : '');
        tr.append(el('td', null, name), ...E[key].map(v => el('td', animate ? 'new' : '', f4(v))), el('td', null, '… 120 more'));
        return tr;
      }));
      cap.textContent = step
        ? 'Step 1,000 (trained): the rows have been nudged 1,000 times. Source: tools/numbers.json models.step1000.embed.'
        : 'Step 0 (untrained): small random numbers, spread 0.02, from seed 1234 (tiny_gpt.cpp line 106). Source: tools/numbers.json models.step0.embed.';
    }
    $$('#tables [data-p1tab]').forEach(b => b.addEventListener('click', () => {
      $$('#tables [data-p1tab]').forEach(x => x.setAttribute('aria-checked', String(x === b)));
      paint(+b.dataset.p1tab, !reduced);
    }));
    paint(1000, false);
  }

  /* ------------------------------------------------------------------ 8 · the weighted sum, one multiply-add at a time */
  {
    const list = $('#p1Terms');
    let run = 0;
    const rows = SCORE.x.map((x, i) => {
      run += x * SCORE.w[i];
      return [`${f4(x)} × ${f4(SCORE.w[i])} = ${f4(x * SCORE.w[i])}`, `total ${f4(run)}`];
    });
    const before = SCORE.total - SCORE.bias;   // the sum of all 128 products, without the bias
    rows.push(['… 124 more multiply-adds', `total ${f4(before)}`]);
    rows.push([`+ bias ${SCORE.bias.toFixed(5)}`, `total ${f4(SCORE.total)}`]);
    const lis = rows.map(([a, t]) => { const li = el('li'); li.append(el('span', null, a), el('span', 't', t)); return li; });
    const last = el('li', 'total');
    last.append(el('span', null, `= score for “e”: ${SCORE.total.toFixed(4)}`), el('span', 't', 'top of all 79'));
    lis.push(last);
    list.replaceChildren(...lis);
    const next = $('#p1SumNext');
    let n = 0;
    const paint = () => { lis.forEach((li, i) => li.classList.toggle('on', i < n)); next.disabled = n >= lis.length; };
    next.addEventListener('click', () => { n++; paint(); });
    $('#p1SumAll').addEventListener('click', () => { n = lis.length; paint(); });
    $('#p1SumReset').addEventListener('click', () => { n = 0; paint(); });
    n = reduced ? lis.length : 0;
    paint();

    // multiply-adds per character, forward pass, from the code's sizes (5 layers); total = numbers.json work
    const box = $('#p1Work');
    hbars(box, [
      { label: 'Feed-forward 1', sub: '128 → 512 · 5 × 65,536', value: 327680, shown: '327,680', ours: true },
      { label: 'Feed-forward 2', sub: '512 → 128 · 5 × 65,536', value: 327680, shown: '327,680', ours: true },
      { label: 'q, k, v', sub: 'query, key, value · 5 × 49,152', value: 245760, shown: '245,760', ours: true },
      { label: 'o', sub: 'mixes the heads · 5 × 16,384', value: 81920, shown: '81,920', ours: true },
      { label: 'Output', sub: '128 → 79 scores · 10,112', value: 10112, shown: '10,112', ours: true },
      { label: 'Attention matching', sub: 'not weighted sums', value: 41600, shown: '41,600' },
    ]);
    growOn('sum', box);
  }
});
