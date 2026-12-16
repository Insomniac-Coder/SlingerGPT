/* Part 2: slides 9-16 (norm, attention, heads, ff, probs, loss, gradient, backward).
   Every number is copied from tools/numbers.json or tools/line.json (key named beside it), or computed from those
   by a rule the slide states (softmax, -ln, GELU). */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, sv, clamp, chain, motionOn } = D;
  const EX = 'It was the best of tim';                       // tools/numbers.json: example.text
  const show = c => (c === ' ' ? '␣' : c === '\n' ? '⏎' : c);
  const minus = s => String(s).replace(/-/g, '−');
  const pct = (p, d = 1) => (p * 100).toFixed(d) + '%';
  const sig = (x, n = 4) => minus(Number(x.toPrecision(n)).toString());
  const radio = (box, attr, pick) => $$('.seg-b', box).forEach(b => b.setAttribute('aria-checked', String(b.dataset[attr] === pick)));
  // a fresh SVG: clear it, then append children
  const draw = (svg, ...kids) => { svg.replaceChildren(...kids); return svg; };
  const T = (x, y, text, cls, extra = {}) => sv('text', { x, y, class: cls, ...extra }, text);

  /* ================================================================ 9 · LayerNorm: 8 numbers in, 8 out, one scale */
  // tools/numbers.json: models.step1000.layernorm.input_first8 / output_first8
  const NM_IN = [0.0351, -0.0878, 0.0016, -0.0485, 0.0198, -0.0013, -0.0267, 0.0236];
  const NM_OUT = [0.7727, -1.9968, 0.0881, -1.0099, 0.4821, 0.0157, -0.5701, 0.579];
  {
    const svg = $('#nmChart'), L = 80, R = 680, lo = -2.3, hi = 1.3, yIn = 46, yOut = 132, yAx = 172;
    const X = v => L + (v - lo) / (hi - lo) * (R - L);
    const kids = [];
    [-2, -1, 0, 1].forEach(v => {
      kids.push(sv('line', { class: 'p2-grid', x1: X(v), x2: X(v), y1: 24, y2: yAx }));
      kids.push(T(X(v), yAx + 18, minus(v), 'p2-lbl', { 'text-anchor': 'middle' }));
    });
    kids.push(sv('line', { class: 'p2-axis', x1: L, x2: R, y1: yAx, y2: yAx }));
    kids.push(T((L + R) / 2, yAx + 42, 'value of the number (both rows on the same scale)', 'p2-axt', { 'text-anchor': 'middle' }));
    kids.push(T(0, yIn + 5, 'in', 'p2-axt'), T(0, yOut + 5, 'out', 'p2-axt'));
    NM_IN.forEach((v, i) => kids.push(sv('line', { class: 'nm-link', x1: X(v), y1: yIn, x2: X(NM_OUT[i]), y2: yOut })));
    NM_IN.forEach(v => kids.push(sv('circle', { class: 'nm-in', cx: X(v), cy: yIn, r: 7 })));
    const outs = NM_OUT.map(v => sv('circle', { class: 'nm-out', cx: X(v), cy: yOut, r: 7 }));
    kids.push(...outs);
    draw(svg, ...kids);
    // on arrival the 8 outputs start where their inputs are and spread out to where LayerNorm puts them
    chain('norm', prev => {
      prev?.();
      if (!motionOn()) return;
      outs.forEach((c, i) => { c.style.transition = 'none'; c.style.transform = `translate(${X(NM_IN[i]) - X(NM_OUT[i])}px, ${yIn - yOut}px)`; });
      void svg.getBoundingClientRect();
      setTimeout(() => outs.forEach(c => { c.style.transition = ''; c.style.transform = ''; }), 700);
    });
  }

  /* ================================================================ 10 · Attention: where "m" looks */
  // tools/numbers.json: models.step1000.attention (t) and models.step0.attention (u), [layer][head] at the last place
  const ATT = {
    t: { scores: [[[-3.434,-4.281,-3.663,-2.818,-4.018,-3.109,-3.227,-3.211,-2.134,-2.502,-2.403,-2.536,-2.327,-2.267,-2.327,-1.867,-2.101,-0.654,-0.699,-0.632,0.014,-0.464],[-1.226,-2.763,-1.329,-0.672,-1.901,-0.798,-0.432,-2.263,-0.995,-0.795,-0.687,0.235,-1.126,-2.65,-2.149,-1.138,-2.409,-1.745,0.001,1.852,3.073,1.778],[-3.185,-2.948,-2.231,-1.86,-2.264,-1.86,-2.109,-1.945,-1.655,-2.026,-1.303,-1.398,-1.857,-1.486,-1.909,-1.493,-1.774,0.223,0.234,0.895,0.6,0.432],[-1.828,-2.659,-2.198,-2.623,-2.254,-2.456,-1.711,-1.949,-1.044,-1.629,-0.7,-0.717,-1.983,-1.986,-1.34,-0.468,0.471,-0.405,0.848,0.604,0.931,0.465]],
        [[-2.469,-1.417,-1.771,-2.298,-1.887,-1.58,-1.665,-1.32,-4.533,-3.513,-0.966,-4.243,-1.973,-1.122,-1.129,-0.407,-2.212,-2.305,0.203,0.279,-2.324,-0.031],[-3.884,-3.783,-4.233,-2.947,-2.84,-3.537,-3.65,-2.052,-4.318,-3.324,-3.423,-4.325,-0.277,-2.047,-2.661,-1.582,0.761,-0.818,-0.937,0.588,-1.972,-0.108],[-6.966,-7.948,-3.156,-5.436,-4.96,-5.83,-1.22,-4.789,-4.017,-3.027,0.723,-5.369,-1.084,-4.989,-3.353,1.052,-1.694,-2.693,2.182,-1.012,-1.689,0.739],[-2.283,-1.636,-1.248,-2.95,-2.679,-1.336,-1.165,-0.855,-1.109,-2.437,-0.324,-1.387,-1.032,-0.049,-0.231,0.591,0.798,0.397,0.609,1.008,-0.192,0.623]],
        [[-7.132,-8.853,-5.44,-3.83,-6.379,-6.67,-3.459,-5.843,-4.275,-4.28,-2.172,-1.443,-0.622,-2.369,-4.754,-2.509,-2.203,-3.423,-1.624,-3.537,-1.452,1.941],[-6.613,-6.525,-7.466,-6.803,-6.515,-6.33,-6.033,-5.251,-6.449,-4.268,-4.272,-5.138,-1.853,-3.691,-2.346,-3.643,0.38,-0.802,-3.989,-1.445,-2.893,1.009],[-4.53,-4.424,-2.997,-3.547,-2.902,-2.331,-1.701,-2.389,-3.561,-3.088,-1.189,-2.519,-0.309,0.368,-2.016,-0.778,-0.057,-0.739,-0.001,-0.39,-0.587,1.27],[-4.857,-4.592,-4.606,-4.323,-6.044,-5.264,-3.659,-3.925,-4.361,-2.955,-2.297,-3.292,-2.74,-3.832,-2.499,-1.964,-2.121,-2.304,-2.9,-1.725,-2.662,-1.556]],
        [[-5.646,-4.352,-5.181,-3.582,-6.323,-3.76,-4.767,-1.147,-1.474,-3.048,-3.665,-0.356,-1.892,-0.212,-3.559,-3.337,-3.505,-2.928,-2.513,0.698,-3.646,-1.996],[-7.27,-7.509,-7.124,-5.787,-5.187,-6.021,-4.659,-7.738,-1.621,-4.146,-3.857,-1.196,-2.428,-0.601,-0.787,-3.561,-5.558,-4.674,-3.089,-6.245,-2.391,2.96],[-5.609,-3.642,-5.113,-4.646,-5.669,-3.544,-4.619,-1.984,-4.08,-2.772,-2.956,-3.862,-2.438,-2.308,-2.225,-2.792,-3.417,-2.947,-2.339,0.594,-3.082,-1.037],[-10.624,-9.845,-10.157,-8.316,-7.301,-7.367,-8.405,-7.071,-3.888,-5.089,-6.591,-3.293,-3.215,-3.22,-5.152,-6.975,-4.068,-3.946,-4.376,-3.163,-4.922,-1.385]],
        [[-3.943,-5.614,-4.033,-3.287,-0.563,-4.041,-3.469,-6.821,0.92,-0.567,-2.115,0.06,-0.977,-2.059,-2.388,-3.778,-0.568,-2.459,-3.351,-6.09,0.319,3.487],[-4.673,-5.467,-7.58,-8.417,-4.676,-3.697,-6.436,-7.871,-3.901,-3.099,-5.703,-5.381,-4.71,-3.412,-2.514,-6.589,-4.21,0.093,-4.794,-5.56,-0.718,0.25],[-1.018,-1.131,0.208,0.214,-0.367,-0.756,0.466,0.293,0.671,0.046,0.426,1.107,0.506,0.811,-0.046,0.705,0.335,-0.624,0.54,0.51,-0.101,0.292],[-2.772,-1.442,-6.526,-2.333,-0.37,-0.822,-6.406,-3.067,-1.19,-1.04,-4.332,-1.514,0.267,-0.073,-1.024,-6.246,-4.053,-1.099,-4.598,-1.189,-3.79,0.919]]],
      shares: [[[0.0073,0.0031,0.0058,0.0135,0.0041,0.0101,0.009,0.0091,0.0268,0.0186,0.0205,0.0179,0.0221,0.0235,0.0221,0.0351,0.0277,0.1179,0.1127,0.1205,0.2299,0.1426],[0.0072,0.0015,0.0064,0.0124,0.0036,0.011,0.0158,0.0025,0.009,0.011,0.0123,0.0308,0.0079,0.0017,0.0028,0.0078,0.0022,0.0043,0.0244,0.1551,0.526,0.1442],[0.0038,0.0048,0.0098,0.0142,0.0095,0.0142,0.0111,0.013,0.0174,0.012,0.0248,0.0225,0.0142,0.0206,0.0135,0.0205,0.0155,0.1139,0.1151,0.2231,0.1661,0.1404],[0.0113,0.0049,0.0078,0.0051,0.0074,0.006,0.0127,0.01,0.0248,0.0138,0.035,0.0344,0.0097,0.0097,0.0185,0.0441,0.1129,0.047,0.1646,0.129,0.1788,0.1123]],
        [[0.0119,0.034,0.0239,0.0141,0.0213,0.0289,0.0266,0.0375,0.0015,0.0042,0.0534,0.002,0.0195,0.0457,0.0454,0.0935,0.0154,0.014,0.172,0.1856,0.0137,0.136],[0.0028,0.0031,0.002,0.0071,0.0079,0.0039,0.0035,0.0173,0.0018,0.0049,0.0044,0.0018,0.1022,0.0174,0.0094,0.0277,0.2884,0.0595,0.0528,0.2426,0.0188,0.1209],[0.0001,0,0.0024,0.0002,0.0004,0.0002,0.0169,0.0005,0.001,0.0028,0.1178,0.0003,0.0193,0.0004,0.002,0.1637,0.0105,0.0039,0.5067,0.0208,0.0106,0.1197],[0.0057,0.0108,0.016,0.0029,0.0038,0.0146,0.0174,0.0237,0.0184,0.0049,0.0402,0.0139,0.0198,0.0529,0.0442,0.1004,0.1236,0.0827,0.1023,0.1524,0.0459,0.1037]],
        [[0.0001,0,0.0005,0.0025,0.0002,0.0001,0.0036,0.0003,0.0016,0.0016,0.0131,0.0271,0.0615,0.0107,0.001,0.0093,0.0127,0.0037,0.0226,0.0033,0.0268,0.7977],[0.0003,0.0003,0.0001,0.0002,0.0003,0.0003,0.0005,0.001,0.0003,0.0026,0.0026,0.0011,0.0295,0.0047,0.018,0.0049,0.2749,0.0843,0.0035,0.0443,0.0104,0.5159],[0.001,0.0011,0.0046,0.0026,0.005,0.0089,0.0166,0.0084,0.0026,0.0042,0.0277,0.0073,0.0669,0.1317,0.0121,0.0418,0.086,0.0435,0.0911,0.0617,0.0507,0.3245],[0.0058,0.0076,0.0075,0.0099,0.0018,0.0039,0.0192,0.0147,0.0095,0.0389,0.0751,0.0278,0.0482,0.0162,0.0614,0.1047,0.0895,0.0746,0.0411,0.1331,0.0521,0.1576]],
        [[0.0007,0.0027,0.0012,0.0058,0.0004,0.0049,0.0018,0.0667,0.0481,0.01,0.0054,0.147,0.0317,0.1697,0.006,0.0075,0.0063,0.0112,0.017,0.422,0.0055,0.0285],[0,0,0,0.0001,0.0003,0.0001,0.0004,0,0.0094,0.0007,0.001,0.0143,0.0042,0.0259,0.0215,0.0013,0.0002,0.0004,0.0022,0.0001,0.0043,0.9133],[0.0012,0.0084,0.0019,0.0031,0.0011,0.0092,0.0032,0.044,0.0054,0.02,0.0166,0.0067,0.0279,0.0318,0.0346,0.0196,0.0105,0.0168,0.0308,0.5791,0.0147,0.1134],[0,0.0001,0.0001,0.0005,0.0013,0.0013,0.0004,0.0017,0.0407,0.0122,0.0027,0.0738,0.0797,0.0793,0.0115,0.0019,0.034,0.0384,0.025,0.084,0.0145,0.497]],
        [[0.0005,0.0001,0.0004,0.0009,0.0141,0.0004,0.0008,0,0.0622,0.0141,0.003,0.0263,0.0093,0.0032,0.0023,0.0006,0.014,0.0021,0.0009,0.0001,0.0341,0.8106],[0.003,0.0013,0.0002,0.0001,0.003,0.0079,0.0005,0.0001,0.0064,0.0143,0.0011,0.0015,0.0029,0.0105,0.0258,0.0004,0.0047,0.349,0.0026,0.0012,0.1551,0.4084],[0.0124,0.011,0.0421,0.0424,0.0237,0.016,0.0544,0.0458,0.0668,0.0358,0.0523,0.1035,0.0567,0.0769,0.0327,0.0692,0.0478,0.0183,0.0587,0.0569,0.0309,0.0458],[0.0076,0.0286,0.0002,0.0117,0.0836,0.0533,0.0002,0.0056,0.0368,0.0428,0.0016,0.0267,0.1582,0.1126,0.0435,0.0002,0.0021,0.0404,0.0012,0.0369,0.0027,0.3035]]] },
    u: { scores: [[[0.036,-0.072,0.018,0.004,-0.102,-0.051,0.018,-0.068,-0.017,-0.045,-0.039,-0.02,-0.109,-0.047,-0.053,0.01,0.003,-0.037,0.076,-0.068,0.014,-0.003],[-0.003,-0.037,0.006,0.06,-0.067,0.03,0.074,-0.122,-0.032,-0.017,0.057,-0.014,-0.065,0.004,-0.054,0.037,-0.024,0.024,0.08,-0.034,-0.033,-0.021],[0.043,0.02,-0.009,-0.012,0.079,0.046,0.065,-0.014,-0.034,0.04,-0.063,0.03,-0.041,0.105,0.01,-0.055,-0.074,0.046,-0.02,0.071,0.026,-0.109],[0.01,0.096,-0.025,0.005,0.021,-0.002,0.02,0.03,-0.066,0.001,-0.028,0.062,-0.037,-0.072,0.046,-0.022,-0.039,-0.01,-0.054,0.036,0.069,0.051]],
        [[-0.048,0.015,0.002,-0.038,0.078,-0.031,-0.036,0.012,0.019,-0.034,-0.061,-0.009,-0.036,0.012,0.085,-0,0.013,-0,-0.036,-0.016,0.042,0.015],[0.06,-0.004,-0.046,-0.034,0.06,-0.087,0.013,-0.009,-0.007,-0.048,0.028,-0.071,0.002,-0.029,-0.03,-0.022,-0.021,-0.011,-0.041,-0.103,0.051,0.003],[0.022,-0.02,-0.009,-0.026,0.051,0.019,-0.006,-0.08,-0.079,-0.086,0.038,-0.019,-0.022,0.057,-0.004,0.001,-0.113,-0.041,-0.029,-0.003,-0.009,-0.05],[-0.001,0.005,0.052,0.019,-0.008,0.025,0.009,-0.03,0.018,-0.013,-0.042,-0.045,0.009,-0.02,-0.012,-0,0.021,-0.043,-0.01,0.001,-0.068,0.003]],
        [[-0.03,0.004,-0.005,0.012,-0.034,-0.001,-0.077,-0.062,-0.069,-0.05,-0.053,-0.027,-0.068,0.009,-0.058,-0.004,-0.051,-0.045,-0.06,-0.033,0.006,-0.059],[-0.019,-0.019,-0.01,0.021,0.033,0.002,0.004,-0.043,-0.032,-0.019,-0.017,-0.025,-0.048,0.005,-0.001,0.033,-0.021,-0.021,-0.014,-0.051,0.015,-0.013],[0.024,0.11,0.039,0.054,0.097,0.051,-0.047,0.054,0.009,0.147,-0.012,0.058,0.022,0.041,0.101,0.046,0.048,0.075,-0.007,0.117,0.097,0.016],[0.076,0.036,0.006,-0.014,0.005,-0.017,0.042,0.047,-0.058,-0.028,-0.044,0.012,0.014,0.04,-0.032,0.004,0.046,0.066,0.012,0.038,0.006,0.062]],
        [[-0.01,0.014,-0.053,-0.047,0.082,0.009,-0.053,0.059,-0.047,-0.048,-0.012,0.129,-0.031,0.007,0.091,0.024,0.049,0.008,-0.068,0.128,0.004,0.035],[0.015,0.031,0.025,-0.008,0.043,0.01,-0.005,-0.043,-0.024,-0.059,-0.014,0.034,-0.006,-0.008,-0.042,-0.059,-0.061,-0.112,-0.019,0.029,0.023,-0.039],[0.03,0.038,0.022,0.005,0.032,-0.025,0.044,-0.016,0.021,0.051,0.046,0.063,0.059,0.034,0.078,0.04,0.047,-0.012,0.036,0.035,0.037,-0.015],[0.021,0.005,-0.029,0.017,-0.051,-0.062,-0.087,-0.054,-0.041,-0.005,-0.075,-0.02,0.004,-0.012,-0.043,-0.044,-0.058,-0.05,-0.092,-0.095,-0.034,0.001]],
        [[0.047,0.045,0.09,0.028,0.117,0.102,0.105,0.061,0.108,0.04,0.112,0.081,0.044,0.009,0.084,0.044,0.105,0.058,0.113,0.07,0.063,-0.014],[-0.043,0.018,0.015,-0.013,0.026,0.067,0.053,-0.015,-0.03,0.005,0.022,0.095,0.006,-0.066,0.034,-0.002,0.026,-0.028,0.036,0.02,-0.048,-0.017],[0.005,0.004,-0.018,-0.054,0.009,-0.035,-0.026,-0.024,-0.021,-0.006,-0.056,-0.023,-0.047,-0.022,0.003,-0.038,0.037,0.022,-0.041,0.003,-0.018,-0.02],[-0.094,-0.072,-0.146,-0.109,-0.091,-0.028,-0.104,-0.047,-0.125,-0.075,-0.081,-0.053,-0.102,-0.021,-0.038,-0.072,-0.03,-0.036,-0.107,-0.055,-0.05,-0.012]]],
      shares: [[[0.0483,0.0433,0.0474,0.0467,0.0421,0.0443,0.0474,0.0435,0.0458,0.0445,0.0448,0.0456,0.0418,0.0444,0.0442,0.047,0.0467,0.0449,0.0502,0.0435,0.0472,0.0464],[0.0456,0.044,0.046,0.0485,0.0427,0.0471,0.0492,0.0404,0.0443,0.0449,0.0484,0.0451,0.0428,0.0459,0.0433,0.0474,0.0446,0.0468,0.0495,0.0442,0.0442,0.0448],[0.0471,0.046,0.0447,0.0445,0.0488,0.0472,0.0481,0.0444,0.0436,0.0469,0.0423,0.0465,0.0433,0.0501,0.0456,0.0427,0.0419,0.0472,0.0442,0.0484,0.0463,0.0404],[0.0457,0.0498,0.0441,0.0455,0.0462,0.0451,0.0461,0.0466,0.0423,0.0453,0.044,0.0481,0.0436,0.0421,0.0473,0.0442,0.0435,0.0448,0.0428,0.0469,0.0485,0.0476]],
        [[0.0434,0.0462,0.0456,0.0438,0.0492,0.0441,0.0439,0.0461,0.0464,0.044,0.0428,0.0451,0.0439,0.0461,0.0496,0.0455,0.0461,0.0455,0.0439,0.0448,0.0475,0.0462],[0.049,0.046,0.0441,0.0446,0.049,0.0423,0.0467,0.0457,0.0458,0.044,0.0474,0.043,0.0462,0.0448,0.0448,0.0451,0.0452,0.0457,0.0443,0.0416,0.0485,0.0463],[0.0473,0.0453,0.0458,0.0451,0.0487,0.0471,0.046,0.0427,0.0427,0.0425,0.0481,0.0454,0.0452,0.049,0.0461,0.0463,0.0413,0.0444,0.0449,0.0461,0.0458,0.044],[0.0456,0.0459,0.0482,0.0466,0.0453,0.0469,0.0461,0.0443,0.0465,0.0451,0.0438,0.0437,0.0461,0.0448,0.0452,0.0457,0.0467,0.0438,0.0452,0.0458,0.0427,0.0459]],
        [[0.0456,0.0472,0.0468,0.0476,0.0454,0.047,0.0435,0.0442,0.0439,0.0447,0.0446,0.0458,0.0439,0.0475,0.0444,0.0468,0.0447,0.045,0.0443,0.0455,0.0473,0.0443],[0.0451,0.0451,0.0455,0.0469,0.0475,0.046,0.0461,0.044,0.0445,0.0451,0.0452,0.0448,0.0438,0.0462,0.0459,0.0475,0.045,0.045,0.0453,0.0436,0.0467,0.0454],[0.0442,0.0481,0.0448,0.0455,0.0475,0.0454,0.0411,0.0455,0.0435,0.0499,0.0426,0.0457,0.0441,0.0449,0.0477,0.0451,0.0452,0.0465,0.0428,0.0485,0.0475,0.0438],[0.0483,0.0464,0.045,0.0442,0.045,0.044,0.0467,0.0469,0.0422,0.0435,0.0429,0.0453,0.0454,0.0466,0.0434,0.0449,0.0469,0.0478,0.0453,0.0465,0.045,0.0477]],
        [[0.0444,0.0455,0.0425,0.0428,0.0487,0.0452,0.0425,0.0475,0.0428,0.0427,0.0443,0.051,0.0435,0.0451,0.0491,0.0459,0.0471,0.0452,0.0419,0.051,0.045,0.0464],[0.0467,0.0475,0.0472,0.0456,0.0481,0.0465,0.0458,0.0441,0.0449,0.0434,0.0454,0.0476,0.0458,0.0457,0.0441,0.0434,0.0433,0.0411,0.0452,0.0474,0.0471,0.0443],[0.0455,0.0458,0.0451,0.0443,0.0455,0.043,0.0461,0.0434,0.045,0.0464,0.0462,0.047,0.0468,0.0456,0.0477,0.0459,0.0463,0.0436,0.0457,0.0457,0.0458,0.0434],[0.0481,0.0473,0.0458,0.0479,0.0448,0.0443,0.0432,0.0447,0.0452,0.0469,0.0437,0.0462,0.0473,0.0465,0.0451,0.0451,0.0445,0.0448,0.043,0.0428,0.0456,0.0472]],
        [[0.0444,0.0444,0.0464,0.0436,0.0477,0.047,0.0471,0.0451,0.0473,0.0441,0.0475,0.046,0.0443,0.0428,0.0461,0.0443,0.0471,0.0449,0.0475,0.0455,0.0452,0.0418],[0.0432,0.0459,0.0457,0.0445,0.0463,0.0482,0.0476,0.0444,0.0438,0.0453,0.0461,0.0496,0.0454,0.0422,0.0466,0.045,0.0463,0.0438,0.0468,0.046,0.043,0.0443],[0.0464,0.0464,0.0454,0.0438,0.0466,0.0446,0.045,0.0451,0.0452,0.0459,0.0437,0.0452,0.0441,0.0452,0.0463,0.0445,0.0479,0.0472,0.0443,0.0464,0.0454,0.0453],[0.0444,0.0453,0.0421,0.0437,0.0445,0.0474,0.0439,0.0465,0.043,0.0452,0.0449,0.0462,0.044,0.0477,0.0469,0.0453,0.0473,0.047,0.0438,0.0461,0.0464,0.0482]]] },
  };
  {
    const svg = $('#attention #atChart'), work = $('#atWork');
    const L = 60, R = 890, top = 24, bot = 196, n = EX.length, cw = (R - L) / n;
    const Y = p => bot - p * (bot - top);
    const st = { layer: 0, head: 1, m: 't' };   // starts at layer 1, head 2: the clearest pattern at "m"
    const kids = [sv('rect', { class: 'at-self', x: L + (n - 1) * cw, y: top - 4, width: cw, height: bot - top + 4 })];
    [0, 0.5, 1].forEach(v => {
      kids.push(sv('line', { class: 'p2-grid', x1: L, x2: R, y1: Y(v), y2: Y(v) }));
      kids.push(T(L - 8, Y(v) + 4, (v * 100) + '%', 'p2-lbl', { 'text-anchor': 'end' }));
    });
    kids.push(T(14, (top + bot) / 2, 'share of attention', 'p2-axt', { 'text-anchor': 'middle', transform: `rotate(-90 14 ${(top + bot) / 2})` }));
    const bars = [], pcts = [];
    for (let i = 0; i < n; i++) {
      const x = L + i * cw;
      const b = sv('rect', { class: 'at-bar', x: x + 5, y: bot, width: cw - 10, height: 0, rx: 3 });
      const t = T(x + cw / 2, bot - 4, '', 'at-pct', { 'text-anchor': 'middle' });
      bars.push(b); pcts.push(t);
      kids.push(b, t, T(x + cw / 2, bot + 22, show(EX[i]), 'at-ch', { 'text-anchor': 'middle' }));
    }
    kids.push(sv('line', { class: 'p2-axis', x1: L, x2: R, y1: bot, y2: bot }));
    kids.push(T((L + R) / 2, bot + 48, 'the 22 characters of “It was the best of tim” (the shaded last column is “m” looking at itself)', 'p2-axt', { 'text-anchor': 'middle' }));
    draw(svg, ...kids);

    function render(from0 = false) {
      const { scores, shares } = ATT[st.m];
      const sh = shares[st.layer][st.head], sc = scores[st.layer][st.head];
      const k = sh.indexOf(Math.max(...sh));
      sh.forEach((p, i) => {
        const b = bars[i];
        if (from0) { b.style.transition = 'none'; b.style.y = bot + 'px'; b.style.height = '0px'; void b.getBoundingClientRect(); b.style.transition = ''; }
        b.style.y = Y(p) + 'px'; b.style.height = (bot - Y(p)) + 'px';
        b.classList.toggle('is-top', i === k);
        pcts[i].setAttribute('y', Y(p) - 5);
        pcts[i].textContent = p < 0.005 ? '<1%' : Math.round(p * 100) + '%';
      });
      const e = sc.map(Math.exp), sum = e.reduce((a, b) => a + b, 0);
      const who = st.m === 't' ? 'trained model' : 'step 0, random weights';
      work.innerHTML = `Layer ${st.layer + 1}, head ${st.head + 1} (${who}): the biggest share goes to “${show(EX[k])}” (place ${k}). ` +
        `Its score ${minus(sc[k].toFixed(3))} → e<sup>score</sup> = ${sig(e[k])}. All 22 e<sup>score</sup> add up to ${sig(sum)}. ` +
        `${sig(e[k])} ÷ ${sig(sum)} ≈ <b>${pct(sh[k])}</b>`;
      radio($('#atLayer'), 'l', String(st.layer));
      radio($('#atHead'), 'h', String(st.head));
      radio($('#atModel'), 'm', st.m);
    }
    const mk = (box, attr, count, label) => {
      for (let i = 0; i < count; i++) {
        const b = el('button', 'seg-b', String(i + 1));
        b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset[attr] = String(i);
        b.setAttribute('aria-label', `${label} ${i + 1}`);
        box.append(b);
      }
    };
    mk($('#atLayer'), 'l', 5, 'Layer'); mk($('#atHead'), 'h', 4, 'Head');
    $('#atLayer').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { st.layer = +b.dataset.l; render(); } });
    $('#atHead').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { st.head = +b.dataset.h; render(); } });
    $('#atModel').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { st.m = b.dataset.m; render(); } });
    render();
    chain('attention', prev => { prev?.(); if (motionOn()) render(true); });
  }

  /* ================================================================ 11 · Heads: the no-peeking triangle */
  // tools/line.json: example_attention[0][1] (layer 1, head 2), row = place doing the looking
  const TRI_L1H2 = [[1],
    [0.914,0.086],
    [0.153,0.735,0.112],
    [0.1,0.166,0.615,0.118],
    [0.072,0.094,0.107,0.641,0.085],
    [0.073,0.022,0.058,0.14,0.547,0.16],
    [0.043,0.024,0.037,0.092,0.132,0.539,0.133],
    [0.018,0.01,0.018,0.049,0.034,0.107,0.639,0.124],
    [0.007,0.02,0.023,0.015,0.022,0.043,0.135,0.625,0.11],
    [0.006,0.007,0.018,0.036,0.021,0.032,0.042,0.109,0.561,0.167],
    [0.005,0.009,0.011,0.021,0.01,0.006,0.017,0.022,0.198,0.498,0.204],
    [0.014,0.012,0.016,0.021,0.014,0.012,0.014,0.013,0.035,0.128,0.535,0.185],
    [0.006,0.002,0.005,0.012,0.005,0.02,0.01,0.005,0.006,0.015,0.095,0.699,0.12],
    [0.008,0.002,0.004,0.021,0.009,0.007,0.014,0.003,0.016,0.008,0.028,0.176,0.577,0.126],
    [0.012,0.005,0.002,0.005,0.006,0.004,0.004,0.008,0.005,0.004,0.006,0.021,0.137,0.652,0.13],
    [0.005,0.004,0.005,0.003,0.007,0.003,0.006,0.005,0.013,0.002,0.004,0.021,0.026,0.079,0.591,0.225],
    [0.001,0.001,0.001,0.002,0.001,0.002,0.004,0.011,0.009,0.003,0.001,0.01,0.007,0.023,0.127,0.734,0.063],
    [0.003,0.006,0.003,0.008,0.003,0.002,0.009,0.025,0.025,0.012,0.008,0.005,0.005,0.008,0.018,0.118,0.573,0.168],
    [0,0.001,0.001,0.001,0.001,0.001,0.002,0.004,0.018,0.005,0.012,0.005,0.005,0.008,0.005,0.049,0.094,0.51,0.279],
    [0,0,0.002,0.001,0,0.001,0.001,0.004,0.014,0.017,0.009,0.005,0.002,0.003,0.003,0.011,0.01,0.075,0.678,0.162],
    [0,0,0.001,0.002,0.001,0.001,0.001,0.001,0.004,0.004,0.01,0.018,0.002,0.001,0.002,0.003,0.002,0.02,0.092,0.759,0.076],
    [0.007,0.002,0.006,0.012,0.004,0.011,0.016,0.003,0.009,0.011,0.012,0.031,0.008,0.002,0.003,0.008,0.002,0.004,0.024,0.155,0.526,0.144]];
  // tools/line.json: example_attention[1][2] (layer 2, head 3), row = place doing the looking
  const TRI_L2H3 = [[1],
    [0.617,0.383],
    [0.018,0.009,0.972],
    [0.006,0.002,0.91,0.082],
    [0.013,0.007,0.701,0.103,0.177],
    [0.054,0.033,0.524,0.128,0.142,0.118],
    [0.006,0.003,0.151,0.019,0.037,0.019,0.766],
    [0,0,0.056,0.004,0.006,0.001,0.912,0.02],
    [0.001,0,0.079,0.006,0.01,0.002,0.849,0.026,0.027],
    [0,0,0.101,0.005,0.01,0.002,0.692,0.029,0.02,0.141],
    [0.001,0,0.028,0.002,0.005,0.002,0.119,0.009,0.009,0.034,0.79],
    [0,0,0.01,0,0.001,0,0.127,0.005,0.003,0.007,0.843,0.003],
    [0,0,0.004,0,0.001,0,0.065,0.002,0.001,0.008,0.862,0.001,0.056],
    [0.001,0,0.025,0.004,0.004,0.003,0.161,0.008,0.01,0.018,0.626,0.002,0.129,0.009],
    [0.001,0.001,0.017,0.004,0.004,0.003,0.146,0.007,0.011,0.013,0.583,0.006,0.121,0.013,0.071],
    [0,0,0.007,0.001,0.002,0.001,0.057,0.004,0.005,0.012,0.389,0.005,0.103,0.003,0.018,0.392],
    [0,0,0.001,0,0,0,0.024,0.001,0,0.001,0.239,0.001,0.034,0,0.004,0.544,0.152],
    [0,0,0.006,0.001,0.001,0,0.049,0.004,0.004,0.005,0.214,0.006,0.058,0.002,0.017,0.408,0.204,0.022],
    [0,0,0.004,0.001,0.001,0.001,0.023,0.002,0.003,0.008,0.163,0.002,0.04,0.001,0.004,0.139,0.04,0.014,0.555],
    [0,0,0.001,0,0,0,0.01,0,0,0.001,0.118,0,0.006,0,0.001,0.121,0.01,0.001,0.707,0.025],
    [0,0,0.001,0,0,0,0.014,0.001,0.001,0.001,0.082,0.001,0.017,0,0.004,0.112,0.059,0.005,0.557,0.047,0.097],
    [0,0,0.002,0,0,0,0.017,0,0.001,0.003,0.118,0,0.019,0,0.002,0.164,0.011,0.004,0.507,0.021,0.011,0.12]];
  {
    const svg = $('#hdChart'), read = $('#hdRead');
    const L = 44, top = 46, c = 20, n = EX.length;
    const HEADS = {
      a: { grid: TRI_L1H2, name: 'Layer 1, head 2', note: 'Look just left of the diagonal: every row from place 1 on gives its biggest share to the character just before it.' },
      b: { grid: TRI_L2H3, name: 'Layer 2, head 3', note: 'Look at the columns under the spaces (␣): from place 2 on, every row gives more than half its share to spaces.' },
    };
    const cells = [];
    const kids = [];
    for (let i = 0; i < n; i++) {
      kids.push(T(L - 8, top + i * c + 14, show(EX[i]), 'hd-ch', { 'text-anchor': 'end' }));
      kids.push(T(L + i * c + c / 2, top - 8, show(EX[i]), 'hd-ch', { 'text-anchor': 'middle' }));
      for (let j = 0; j <= i; j++) {
        const r = sv('rect', { class: 'hd-cell', x: L + j * c, y: top + i * c, width: c, height: c, fill: 'var(--ours)' });
        r.dataset.i = i; r.dataset.j = j;
        cells.push(r); kids.push(r);
      }
    }
    kids.push(T(L, 14, 'character looked at →', 'p2-axt'));
    kids.push(T(12, top + 4, 'character doing the looking ↓', 'p2-axt', { transform: `rotate(90 12 ${top + 4})` }));
    // the empty upper triangle: no peeking; the colour key sits there
    const kx = L + 12 * c, ky = top + 2 * c;
    kids.push(T(kx, ky, 'empty: no peeking', 'p2-axt'), T(kx, ky + 18, 'at later characters', 'p2-axt'));
    [0.1, 0.25, 0.5, 1].forEach((v, k) => {
      kids.push(sv('rect', { x: kx + k * 50, y: ky + 34, width: 18, height: 18, fill: 'var(--ours)', 'fill-opacity': v, stroke: 'var(--line)' }));
      kids.push(T(kx + k * 50 + 9, ky + 70, (v * 100) + '%', 'p2-lbl', { 'text-anchor': 'middle' }));
    });
    kids.push(T(kx, ky + 92, 'colour = share;', 'p2-lbl'), T(kx, ky + 108, 'each row adds up to 100%', 'p2-lbl'));
    draw(svg, ...kids);
    let pick = 'a';
    const def = () => { read.textContent = `${HEADS[pick].name}, trained model. ${HEADS[pick].note} Hover a square to read it.`; };
    function render() {
      const g = HEADS[pick].grid;
      cells.forEach(r => r.setAttribute('fill-opacity', g[+r.dataset.i][+r.dataset.j]));
      radio($('#hdPick'), 'h', pick);
      def();
    }
    $('#hdPick').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { pick = b.dataset.h; render(); } });
    let last = null;
    svg.addEventListener('pointermove', e => {
      const r = e.target.closest?.('.hd-cell');
      if (r === last) return;
      last?.classList.remove('is-hover');
      last = r;
      if (!r) { def(); return; }
      r.classList.add('is-hover');
      const i = +r.dataset.i, j = +r.dataset.j;
      read.textContent = `${HEADS[pick].name}: “${show(EX[i])}” at place ${i} gives ${pct(HEADS[pick].grid[i][j])} of its share to “${show(EX[j])}” at place ${j}${i === j ? ' (itself)' : ''}.`;
    });
    svg.addEventListener('pointerleave', () => { last?.classList.remove('is-hover'); last = null; def(); });
    render();
  }

  /* ================================================================ 12 · Feed-forward: switched on per layer, GELU */
  {
    // tools/numbers.json: models.step1000.ff_on_of_512 (GELU output above 0.1, for "m")
    const ON = [101, 53, 32, 82, 115];
    const box = $('#ffOn');
    D.hbars(box, ON.map((v, i) => ({ label: `layer ${i + 1}`, value: v, shown: `${v} of 512`, ours: true })), { max: 512 });
    D.growOn('ff', box);

    // GELU drawn from its formula; erf by Abramowitz and Stegun 7.1.26 (error below 0.0000002)
    const erf = x => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
      return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
    const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
    // tools/numbers.json: models.step1000.ff_pre_first8_layer1 -> ff_act_first8_layer1
    const PRE = [-0.1089, 0.5069, -0.6574, -0.8628, -0.1654, -0.0568, -0.9044, -0.5154];
    const ACT = [-0.0497, 0.3517, -0.1679, -0.1675, -0.0719, -0.0271, -0.1654, -0.1562];
    const svg = $('#ffChart'), W = 640, H = 330, pad = { l: 60, r: 16, t: 14, b: 56 };
    const x0 = -2.5, x1 = 2.5, y0 = -0.5, y1 = 2.5;
    const X = v => pad.l + (v - x0) / (x1 - x0) * (W - pad.l - pad.r);
    const Y = v => H - pad.b - (v - y0) / (y1 - y0) * (H - pad.t - pad.b);
    const kids = [];
    [-2, -1, 0, 1, 2].forEach(v => { kids.push(sv('line', { class: 'p2-grid', x1: X(v), x2: X(v), y1: pad.t, y2: H - pad.b }), T(X(v), H - pad.b + 18, minus(v), 'p2-lbl', { 'text-anchor': 'middle' })); });
    [0, 1, 2].forEach(v => { kids.push(sv('line', { class: 'p2-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), T(pad.l - 8, Y(v) + 4, String(v), 'p2-lbl', { 'text-anchor': 'end' })); });
    kids.push(sv('line', { class: 'p2-axis', x1: X(0), x2: X(0), y1: pad.t, y2: H - pad.b }), sv('line', { class: 'p2-axis', x1: pad.l, x2: W - pad.r, y1: Y(0), y2: Y(0) }));
    kids.push(T((pad.l + W - pad.r) / 2, H - 12, 'number going in (before GELU)', 'p2-axt', { 'text-anchor': 'middle' }));
    kids.push(T(16, (pad.t + H - pad.b) / 2, 'number coming out', 'p2-axt', { 'text-anchor': 'middle', transform: `rotate(-90 16 ${(pad.t + H - pad.b) / 2})` }));
    const pts = [];
    for (let v = x0; v <= x1 + 1e-9; v += 0.05) pts.push(`${X(v).toFixed(1)},${Y(gelu(v)).toFixed(1)}`);
    kids.push(sv('polyline', { class: 'ff-curve', points: pts.join(' ') }));
    PRE.forEach((v, i) => kids.push(sv('circle', { class: 'ff-dot', cx: X(v), cy: Y(ACT[i]), r: 6 })));
    kids.push(T(X(0.1), Y(2.2), 'big positive: passes', 'p2-lbl'), T(X(-2.4), Y(0.35), 'negative: mostly off', 'p2-lbl'));
    draw(svg, ...kids);
    const read = $('#ffRead');
    D.hoverChart(svg, W, H, pad, X, v => Y(gelu(v)), x => {
      const v = Math.round(clamp(x0 + (x - pad.l) / (W - pad.l - pad.r) * (x1 - x0), x0, x1) * 100) / 100;
      read.innerHTML = `GELU(${minus(v.toFixed(2))}) = <b>${minus(gelu(v).toFixed(3))}</b>${v < -0.5 ? ': mostly switched off' : v > 1 ? ': passes almost unchanged' : ''}`;
      return v;
    });
  }

  /* ================================================================ 13 · Scores to probabilities */
  {
    // tools/numbers.json: models.<step>.all_scores_top10 (scores) and models.<step>.top10 (probabilities)
    const PR = {
      t: [['e', 6.8958, 0.86094], ['i', 3.7402, 0.03669], ['m', 3.1377, 0.02008], ['a', 3.0414, 0.01824], ['s', 2.4597, 0.0102],
        ['p', 2.3581, 0.00921], ['b', 1.7991, 0.00527], ['o', 1.7279, 0.0049], ['n', 1.5605, 0.00415], [' ', 1.4466, 0.0037]],
      u: [['<98>', 0.4247, 0.01905], ['f', 0.3956, 0.01851], ['<A8>', 0.3938, 0.01847], ['D', 0.3476, 0.01764], ['R', 0.3355, 0.01743],
        ['m', 0.2961, 0.01675], ['L', 0.2893, 0.01664], ['l', 0.263, 0.01621], ['\n', 0.2547, 0.01608], ['b', 0.2541, 0.01607]],
    };
    const CAP = {
      t: 'The top 10 of 79 after training. Green: “e”, the right next character. Bars run from 0% to 100%.',
      u: 'The top 10 of 79 at step 0 (random weights): all about the same, and tiny. “e” is not here: 0.9%, rank 74 of 79. &lt;98&gt; is a single byte of the curly quote ‘, &lt;A8&gt; a single byte of è. Bars run from 0% to 100%.',
    };
    const rows = $('#prRows');
    const lis = PR.t.map(() => {
      const li = el('li');
      const t = el('span', 'pr-t'); t.append(el('span', 'pr-f'));
      li.append(el('span', 'pr-c'), el('span', 'pr-s'), t, el('span', 'pr-p'));
      rows.append(li);
      return li;
    });
    let which = 't';
    function render(from0 = false) {
      PR[which].forEach(([c, s, p], i) => {
        const li = lis[i], f = li.children[2].firstChild;
        li.children[0].textContent = `“${show(c)}”`;
        li.children[1].textContent = minus(s.toFixed(2));
        li.children[3].textContent = pct(p);
        li.classList.toggle('is-ans', c === 'e');
        if (from0) { f.style.transition = 'none'; f.style.setProperty('--w', 0); void f.offsetWidth; f.style.transition = ''; }
        requestAnimationFrame(() => f.style.setProperty('--w', p));
      });
      $('#prCap').innerHTML = CAP[which];
      radio($('#prPick'), 's', which);
    }
    $('#prPick').addEventListener('click', e => { const b = e.target.closest('.seg-b'); if (b) { which = b.dataset.s; render(true); } });
    render();
    chain('probs', prev => { prev?.(); if (motionOn()) render(true); });
  }

  /* ================================================================ 14 · Loss = -ln(p) */
  {
    const svg = $('#lsChart'), W = 640, H = 300, pad = { l: 56, r: 20, t: 12, b: 52 };
    const X = p => pad.l + p * (W - pad.l - pad.r);
    const Y = v => H - pad.b - v / 5.5 * (H - pad.t - pad.b);
    const kids = [];
    [0, 0.25, 0.5, 0.75, 1].forEach(p => kids.push(sv('line', { class: 'p2-grid', x1: X(p), x2: X(p), y1: pad.t, y2: H - pad.b }), T(X(p), H - pad.b + 18, (p * 100) + '%', 'p2-lbl', { 'text-anchor': 'middle' })));
    [0, 1, 2, 3, 4, 5].forEach(v => kids.push(sv('line', { class: 'p2-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), T(pad.l - 8, Y(v) + 4, String(v), 'p2-lbl', { 'text-anchor': 'end' })));
    kids.push(sv('line', { class: 'p2-axis', x1: pad.l, x2: W - pad.r, y1: Y(0), y2: Y(0) }), sv('line', { class: 'p2-axis', x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b }));
    kids.push(T((pad.l + W - pad.r) / 2, H - 10, 'probability given to the right character', 'p2-axt', { 'text-anchor': 'middle' }));
    kids.push(T(16, (pad.t + H - pad.b) / 2, 'loss', 'p2-axt', { 'text-anchor': 'middle', transform: `rotate(-90 16 ${(pad.t + H - pad.b) / 2})` }));
    const pts = [];
    for (let p = 0.005; p <= 1.00001; p += 0.0025) pts.push(`${X(p).toFixed(1)},${Y(-Math.log(p)).toFixed(1)}`);
    kids.push(sv('polyline', { class: 'ls-curve', points: pts.join(' ') }));
    // the table's five rows: 100%, 50%, 1/79, and p("e") at step 0 / 1,000 (tools/numbers.json: models.step0/step1000.p_answer)
    [[1, '100% → 0', 'end', 18], [0.5, '50% → 0.69', 'end', 20], [1 / 79, '1.3% → 4.37, blind guessing', 'start', 16],
      [0.009371, '0.9% → 4.67, “e” at step 0', 'start', -8], [0.860939, '86% → 0.15, step 1,000', 'end', -40]]
      .forEach(([p, t, a, dy]) => {
        kids.push(sv('circle', { class: 'ls-ref', cx: X(p), cy: Y(-Math.log(p)), r: 5 }));
        kids.push(T(X(p) + (a === 'start' ? 12 : -4), Y(-Math.log(p)) + dy, t, 'ls-ref-t', { 'text-anchor': a }));
      });
    const gx = sv('line', { class: 'ls-guide' }), gy = sv('line', { class: 'ls-guide' }), me = sv('circle', { class: 'ls-me', r: 8 });
    kids.push(gx, gy, me);
    draw(svg, ...kids);
    const slider = $('#lsSlider'), out = $('#lsVal'), read = $('#lsRead');
    function render() {
      const p = slider.value / 1000, v = -Math.log(p), x = X(p), y = Y(v);
      me.setAttribute('cx', x); me.setAttribute('cy', y);
      gx.setAttribute('x1', x); gx.setAttribute('x2', x); gx.setAttribute('y1', y); gx.setAttribute('y2', Y(0));
      gy.setAttribute('x1', pad.l); gy.setAttribute('x2', x); gy.setAttribute('y1', y); gy.setAttribute('y2', y);
      const ps = p < 0.1 ? (p * 100).toFixed(1) + '%' : Math.round(p * 100) + '%';
      out.textContent = ps;
      read.innerHTML = `p = ${ps} → loss = −ln(${p.toFixed(3)}) = <b>${v.toFixed(2)}</b>`;
    }
    slider.addEventListener('input', render);
    render();
  }

  /* ================================================================ 15 · Gradient: one weight, four measured nudges */
  {
    // tools/numbers.json: one_weight (the output bias for "e", trained model, on the running example)
    const W0 = 0.04595, LOSS0 = 0.14973, GRAD = -0.13906;
    const NUDGES = [{ move: -0.5, p: 0.7897, loss: 0.2361 }, { move: -0.1, p: 0.84853, loss: 0.16425 },
      { move: 0.1, p: 0.87248, loss: 0.13641 }, { move: 0.5, p: 0.91077, loss: 0.09346 }];
    const svg = $('#grChart'), W = 640, H = 380, pad = { l: 66, r: 20, t: 14, b: 56 };
    const xa = -0.6, xb = 0.7, ya = 0.05, yb = 0.3;
    const X = v => pad.l + (v - xa) / (xb - xa) * (W - pad.l - pad.r);
    const Y = v => H - pad.b - (v - ya) / (yb - ya) * (H - pad.t - pad.b);
    const kids = [];
    [-0.4, -0.2, 0, 0.2, 0.4, 0.6].forEach(v => kids.push(sv('line', { class: 'p2-grid', x1: X(v), x2: X(v), y1: pad.t, y2: H - pad.b }), T(X(v), H - pad.b + 18, minus(v.toFixed(1)), 'p2-lbl', { 'text-anchor': 'middle' })));
    [0.05, 0.1, 0.15, 0.2, 0.25, 0.3].forEach(v => kids.push(sv('line', { class: 'p2-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), T(pad.l - 8, Y(v) + 4, v.toFixed(2), 'p2-lbl', { 'text-anchor': 'end' })));
    kids.push(sv('line', { class: 'p2-axis', x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }), sv('line', { class: 'p2-axis', x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b }));
    kids.push(T((pad.l + W - pad.r) / 2, H - 10, 'value of the weight (the bias of “e”)', 'p2-axt', { 'text-anchor': 'middle' }));
    kids.push(T(16, (pad.t + H - pad.b) / 2, 'loss on “e”', 'p2-axt', { 'text-anchor': 'middle', transform: `rotate(-90 16 ${(pad.t + H - pad.b) / 2})` }));
    const tan = v => LOSS0 + GRAD * (v - W0);
    kids.push(sv('line', { class: 'gr-tan', x1: X(-0.55), y1: Y(tan(-0.55)), x2: X(0.65), y2: Y(tan(0.65)) }));
    const gap = sv('line', { class: 'gr-gap' });
    kids.push(gap);
    const dots = NUDGES.map(n => {
      const x = X(W0 + n.move), y = Y(n.loss);
      kids.push(T(x, y + (n.move === 0.1 ? 24 : -14), (n.move > 0 ? '+' : '−') + Math.abs(n.move), 'gr-pt-t', { 'text-anchor': 'middle' }));
      const c = sv('circle', { class: 'gr-pt', cx: x, cy: y, r: 7 });
      kids.push(c);
      return c;
    });
    kids.push(sv('circle', { class: 'gr-pt is-now', cx: X(W0), cy: Y(LOSS0), r: 7 }), T(X(W0) + 12, Y(LOSS0) - 10, 'now: 0.04595 → loss 0.1497', 'gr-pt-t'));
    draw(svg, ...kids);
    const out = $('#grOut');
    function pick(k) {
      const n = NUDGES[k], meas = n.loss - LOSS0, pred = GRAD * n.move;
      const row = (label, val, note, ours) => { const li = el('li', ours ? 'ours' : ''); li.append(label, el('b', null, val), el('i', null, note)); return li; };
      const sgn = v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(4);
      out.replaceChildren(
        row('new value', minus((W0 + n.move).toFixed(5)), `0.04595 ${n.move > 0 ? '+' : '−'} ${Math.abs(n.move)}`),
        row('p(“e”)', pct(n.p, 2), `was 86.09%`),
        row('loss, measured', n.loss.toFixed(4), 'was 0.1497'),
        row('change, measured', sgn(meas), 'the model run again', true),
        row('change, predicted', sgn(pred), `−0.139 × ${n.move > 0 ? '' : '−'}${Math.abs(n.move)}`));
      dots.forEach((c, i) => c.classList.toggle('is-pick', i === k));
      const x = X(W0 + n.move);
      gap.setAttribute('x1', x); gap.setAttribute('x2', x); gap.setAttribute('y1', Y(n.loss)); gap.setAttribute('y2', Y(tan(W0 + n.move)));
      $$('#grBtns .btn').forEach(b => b.classList.toggle('btn-primary', +b.dataset.k === k));
    }
    $('#grBtns').addEventListener('click', e => { const b = e.target.closest('.btn'); if (b) pick(+b.dataset.k); });
    pick(2);
  }

  /* ================================================================ 16 · Backward pass: the pulse runs from the loss back */
  {
    const wrap = $('#backward .bk-flowwrap'), btn = $('#bkReplay');
    const run = () => { wrap.classList.remove('bk-run'); void wrap.offsetWidth; if (motionOn()) wrap.classList.add('bk-run'); };
    btn.hidden = D.reduced;
    btn.addEventListener('click', run);
    chain('backward', prev => { prev?.(); run(); });
  }
});
