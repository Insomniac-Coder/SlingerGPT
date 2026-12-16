/* Part 3 (slides 13-21): loss, gradient, backward pass, the nudge, one step, writing (+ live in p3_live.js).
   Every number is copied from tools/numbers.json, tools/line.json or demo_cpp/expected_output.txt (named beside it),
   or computed from those by a rule the slide states (-ln, softmax). The valley on the nudge slide is a drawing. */
(window.DECK_PARTS ||= []).push(D => {
  const { $, $$, el, sv, player, hoverChart, clamp, nf, setBars } = D;
  // tools/numbers.json: train_loss_per_step and learning_rate_per_step (index 0 = step 1)
  const LOSS = [4.559,4.533,4.487,4.431,4.361,4.282,4.209,4.155,4.103,4.071,4.029,3.97,3.949,3.93,3.922,3.877,3.851,3.837,3.806,3.801,3.759,3.75,3.731,3.694,3.672,3.618,3.611,3.535,3.506,3.474,3.441,3.442,3.348,3.34,3.288,3.257,3.225,3.234,3.225,3.143,3.13,3.108,3.054,3.111,3.06,3.002,2.992,2.973,2.979,2.959,2.915,2.871,2.943,2.872,2.856,2.834,2.768,2.813,2.843,2.845,2.71,2.73,2.761,2.763,2.67,2.755,2.708,2.694,2.653,2.739,2.698,2.704,2.618,2.633,2.692,2.611,2.617,2.611,2.629,2.662,2.666,2.65,2.611,2.627,2.6,2.623,2.635,2.557,2.553,2.602,2.582,2.606,2.587,2.525,2.569,2.543,2.607,2.616,2.56,2.602,2.57,2.541,2.521,2.569,2.543,2.532,2.491,2.544,2.497,2.583,2.534,2.505,2.558,2.526,2.488,2.429,2.525,2.564,2.537,2.619,2.585,2.567,2.557,2.502,2.504,2.454,2.534,2.517,2.491,2.562,2.445,2.617,2.488,2.584,2.46,2.55,2.543,2.506,2.55,2.564,2.437,2.447,2.417,2.483,2.503,2.431,2.531,2.471,2.486,2.466,2.447,2.544,2.431,2.477,2.506,2.455,2.406,2.526,2.451,2.505,2.442,2.458,2.493,2.507,2.457,2.427,2.363,2.414,2.484,2.434,2.414,2.44,2.517,2.385,2.455,2.399,2.395,2.481,2.448,2.459,2.468,2.418,2.428,2.515,2.428,2.516,2.456,2.457,2.545,2.477,2.452,2.478,2.48,2.52,2.393,2.346,2.368,2.381,2.544,2.488,2.443,2.432,2.501,2.397,2.467,2.458,2.407,2.409,2.389,2.392,2.404,2.455,2.365,2.462,2.373,2.369,2.468,2.44,2.464,2.385,2.402,2.514,2.349,2.324,2.396,2.436,2.417,2.368,2.293,2.392,2.355,2.39,2.5,2.344,2.294,2.412,2.369,2.318,2.423,2.348,2.278,2.331,2.311,2.267,2.307,2.396,2.249,2.366,2.229,2.348,2.288,2.21,2.313,2.283,2.37,2.369,2.264,2.241,2.334,2.272,2.305,2.311,2.248,2.237,2.34,2.253,2.285,2.23,2.292,2.227,2.263,2.229,2.368,2.185,2.251,2.268,2.235,2.277,2.314,2.313,2.222,2.277,2.178,2.163,2.254,2.142,2.267,2.272,2.28,2.245,2.181,2.164,2.226,2.177,2.305,2.16,2.19,2.136,2.155,2.153,2.164,2.125,2.192,2.209,2.268,2.159,2.119,2.238,2.2,2.276,2.124,2.118,2.123,2.185,2.212,2.068,2.223,2.124,2.128,2.202,2.201,2.177,2.117,2.07,2.156,2.191,2.068,2.12,2.125,2.099,2.135,2.11,2.067,2.098,2.073,2.046,2.056,2.139,2.064,2.068,2.113,2.165,2.029,2.068,2.053,2.105,2.022,2.146,2.074,2.156,2.09,2.173,2.045,2.17,2.121,2.012,2.128,2.029,2.133,2.171,2.049,2.072,2.043,2.08,2.013,2.064,2.099,2.048,2.057,1.966,1.993,2.134,2.04,1.981,2.036,2.075,2.044,1.983,2.044,2.106,2.027,1.979,2.003,1.978,1.952,2.034,1.981,1.987,1.94,2.086,2.025,1.962,2.071,1.982,1.978,2.048,2.024,1.956,1.915,2.052,2.038,1.869,1.907,2.062,2.041,1.946,1.924,1.997,1.986,1.959,2.026,1.935,2.0,1.989,1.959,2.046,1.981,1.956,1.964,1.953,1.982,1.896,1.894,1.998,1.932,2.035,1.892,1.97,2.019,1.965,1.908,1.927,1.862,1.909,1.928,1.941,1.892,1.869,1.955,1.985,1.936,1.944,1.865,1.936,2.027,1.885,1.944,1.925,1.877,1.998,1.878,1.986,1.932,1.834,1.867,2.059,1.956,2.002,1.934,1.918,1.887,1.965,1.982,1.963,1.949,1.929,1.829,1.884,1.886,1.918,1.879,1.932,1.872,1.867,1.897,1.793,1.799,1.898,1.844,1.873,1.913,1.906,1.889,1.868,1.858,1.785,1.869,1.951,1.869,1.857,1.834,1.925,1.864,1.918,1.827,1.826,1.845,1.903,1.924,1.824,1.908,1.817,1.75,1.812,1.866,1.903,1.824,1.82,1.818,1.835,1.857,1.822,1.872,1.896,1.842,1.873,1.791,1.972,1.861,1.985,1.84,1.797,1.844,1.837,1.929,1.787,1.826,1.897,1.801,1.859,1.769,1.792,1.928,1.864,1.818,1.781,1.758,1.783,1.828,1.803,1.917,1.858,1.858,1.824,1.869,1.712,1.88,1.721,1.838,1.866,1.747,1.904,1.892,1.783,1.787,1.861,1.929,1.857,1.757,1.742,1.743,1.877,1.856,1.76,1.68,1.738,1.66,1.768,1.811,1.863,1.83,1.743,1.635,1.686,1.847,1.77,1.801,1.93,1.745,1.843,1.798,1.853,1.788,1.752,1.75,1.733,1.795,1.79,1.823,1.713,1.749,1.754,1.745,1.72,1.719,1.719,1.729,1.798,1.706,1.662,1.826,1.732,1.667,1.778,1.676,1.716,1.777,1.828,1.702,1.796,1.738,1.684,1.696,1.827,1.679,1.642,1.817,1.678,1.787,1.766,1.656,1.651,1.808,1.773,1.735,1.731,1.735,1.783,1.818,1.767,1.723,1.871,1.799,1.716,1.709,1.768,1.659,1.64,1.783,1.828,1.68,1.713,1.669,1.796,1.633,1.821,1.744,1.808,1.779,1.688,1.844,1.705,1.768,1.69,1.681,1.708,1.787,1.852,1.622,1.834,1.649,1.646,1.635,1.567,1.733,1.56,1.691,1.767,1.68,1.647,1.743,1.669,1.664,1.626,1.651,1.701,1.691,1.641,1.784,1.638,1.658,1.599,1.643,1.751,1.791,1.596,1.655,1.716,1.715,1.671,1.657,1.711,1.577,1.739,1.653,1.748,1.594,1.697,1.697,1.698,1.661,1.752,1.688,1.645,1.56,1.743,1.64,1.79,1.732,1.694,1.701,1.633,1.724,1.612,1.641,1.644,1.532,1.551,1.564,1.595,1.662,1.65,1.733,1.776,1.691,1.72,1.638,1.643,1.739,1.586,1.653,1.582,1.656,1.68,1.577,1.614,1.651,1.518,1.679,1.614,1.73,1.548,1.624,1.688,1.817,1.654,1.634,1.643,1.615,1.763,1.712,1.612,1.585,1.532,1.664,1.65,1.691,1.624,1.646,1.635,1.783,1.579,1.651,1.716,1.615,1.572,1.634,1.548,1.561,1.681,1.68,1.63,1.561,1.584,1.618,1.646,1.64,1.62,1.553,1.626,1.67,1.619,1.665,1.703,1.531,1.64,1.582,1.572,1.672,1.756,1.742,1.594,1.578,1.662,1.678,1.727,1.653,1.645,1.586,1.567,1.659,1.646,1.53,1.568,1.606,1.543,1.731,1.566,1.622,1.622,1.698,1.559,1.568,1.582,1.629,1.643,1.518,1.569,1.64,1.601,1.699,1.608,1.59,1.502,1.602,1.675,1.544,1.585,1.685,1.579,1.568,1.708,1.525,1.528,1.615,1.514,1.655,1.684,1.64,1.589,1.595,1.604,1.612,1.547,1.584,1.556,1.604,1.595,1.534,1.477,1.524,1.554,1.658,1.476,1.63,1.523,1.618,1.498,1.497,1.562,1.542,1.43,1.492,1.621,1.484,1.596,1.484,1.612,1.494,1.499,1.615,1.657,1.641,1.56,1.437,1.553,1.489,1.498,1.554,1.563,1.587,1.692,1.557,1.527,1.455,1.472,1.522,1.529,1.555,1.596,1.646,1.534,1.585,1.589,1.572,1.596,1.56,1.746,1.578,1.553,1.759,1.52,1.656,1.595,1.536,1.482,1.556,1.59,1.573,1.593,1.621,1.588,1.617,1.505,1.53,1.54,1.642,1.42,1.629,1.629,1.56,1.566,1.571,1.595,1.57,1.574,1.527,1.701,1.579,1.545,1.644,1.434,1.506,1.659,1.462,1.55,1.56,1.564,1.562,1.686,1.525,1.56,1.587,1.703,1.659,1.622,1.565,1.577,1.619,1.559,1.534,1.566,1.529,1.599,1.555,1.47,1.594,1.414,1.546,1.56,1.549,1.479,1.491,1.505,1.596,1.499,1.645,1.587,1.419,1.591,1.436,1.566,1.486,1.641,1.521,1.575,1.617,1.494,1.479,1.523,1.523,1.574,1.644,1.463,1.475,1.628,1.557,1.565,1.564,1.381,1.569,1.551,1.53,1.523,1.536,1.523,1.557,1.567,1.56,1.456];
  const RATE = [1e-05,2e-05,3e-05,4e-05,5e-05,6e-05,7e-05,8e-05,9e-05,0.0001,0.00011,0.00012,0.00013,0.00014,0.00015,0.00016,0.00017,0.00018,0.00019,0.0002,0.00021,0.00022,0.00023,0.00024,0.00025,0.00026,0.00027,0.00028,0.00029,0.0003,0.00031,0.00032,0.00033,0.00034,0.00035,0.00036,0.00037,0.00038,0.00039,0.0004,0.00041,0.00042,0.00043,0.00044,0.00045,0.00046,0.00047,0.00048,0.00049,0.0005,0.00051,0.00052,0.00053,0.00054,0.00055,0.00056,0.00057,0.00058,0.00059,0.0006,0.00061,0.00062,0.00063,0.00064,0.00065,0.00066,0.00067,0.00068,0.00069,0.0007,0.00071,0.00072,0.00073,0.00074,0.00075,0.00076,0.00077,0.00078,0.00079,0.0008,0.00081,0.00082,0.00083,0.00084,0.00085,0.00086,0.00087,0.00088,0.00089,0.0009,0.00091,0.00092,0.00093,0.00094,0.00095,0.00096,0.00097,0.00098,0.00099,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.000999,0.000999,0.000999,0.000999,0.000999,0.000999,0.000999,0.000999,0.000999,0.000999,0.000998,0.000998,0.000998,0.000998,0.000998,0.000998,0.000998,0.000997,0.000997,0.000997,0.000997,0.000997,0.000996,0.000996,0.000996,0.000996,0.000996,0.000995,0.000995,0.000995,0.000995,0.000994,0.000994,0.000994,0.000994,0.000993,0.000993,0.000993,0.000993,0.000992,0.000992,0.000992,0.000991,0.000991,0.000991,0.00099,0.00099,0.00099,0.00099,0.000989,0.000989,0.000988,0.000988,0.000988,0.000987,0.000987,0.000987,0.000986,0.000986,0.000985,0.000985,0.000985,0.000984,0.000984,0.000983,0.000983,0.000983,0.000982,0.000982,0.000981,0.000981,0.00098,0.00098,0.000979,0.000979,0.000978,0.000978,0.000977,0.000977,0.000976,0.000976,0.000975,0.000975,0.000974,0.000974,0.000973,0.000973,0.000972,0.000972,0.000971,0.000971,0.00097,0.00097,0.000969,0.000968,0.000968,0.000967,0.000967,0.000966,0.000965,0.000965,0.000964,0.000964,0.000963,0.000962,0.000962,0.000961,0.00096,0.00096,0.000959,0.000958,0.000958,0.000957,0.000957,0.000956,0.000955,0.000954,0.000954,0.000953,0.000952,0.000952,0.000951,0.00095,0.00095,0.000949,0.000948,0.000947,0.000947,0.000946,0.000945,0.000944,0.000944,0.000943,0.000942,0.000941,0.00094,0.00094,0.000939,0.000938,0.000937,0.000937,0.000936,0.000935,0.000934,0.000933,0.000932,0.000932,0.000931,0.00093,0.000929,0.000928,0.000927,0.000927,0.000926,0.000925,0.000924,0.000923,0.000922,0.000921,0.00092,0.00092,0.000919,0.000918,0.000917,0.000916,0.000915,0.000914,0.000913,0.000912,0.000911,0.00091,0.000909,0.000908,0.000907,0.000907,0.000906,0.000905,0.000904,0.000903,0.000902,0.000901,0.0009,0.000899,0.000898,0.000897,0.000896,0.000895,0.000894,0.000893,0.000892,0.000891,0.00089,0.000889,0.000888,0.000887,0.000885,0.000884,0.000883,0.000882,0.000881,0.00088,0.000879,0.000878,0.000877,0.000876,0.000875,0.000874,0.000873,0.000872,0.00087,0.000869,0.000868,0.000867,0.000866,0.000865,0.000864,0.000863,0.000861,0.00086,0.000859,0.000858,0.000857,0.000856,0.000855,0.000853,0.000852,0.000851,0.00085,0.000849,0.000848,0.000846,0.000845,0.000844,0.000843,0.000842,0.00084,0.000839,0.000838,0.000837,0.000836,0.000834,0.000833,0.000832,0.000831,0.00083,0.000828,0.000827,0.000826,0.000825,0.000823,0.000822,0.000821,0.00082,0.000818,0.000817,0.000816,0.000815,0.000813,0.000812,0.000811,0.000809,0.000808,0.000807,0.000806,0.000804,0.000803,0.000802,0.0008,0.000799,0.000798,0.000796,0.000795,0.000794,0.000792,0.000791,0.00079,0.000788,0.000787,0.000786,0.000784,0.000783,0.000782,0.00078,0.000779,0.000778,0.000776,0.000775,0.000774,0.000772,0.000771,0.00077,0.000768,0.000767,0.000765,0.000764,0.000763,0.000761,0.00076,0.000758,0.000757,0.000756,0.000754,0.000753,0.000751,0.00075,0.000749,0.000747,0.000746,0.000744,0.000743,0.000742,0.00074,0.000739,0.000737,0.000736,0.000734,0.000733,0.000732,0.00073,0.000729,0.000727,0.000726,0.000724,0.000723,0.000721,0.00072,0.000719,0.000717,0.000716,0.000714,0.000713,0.000711,0.00071,0.000708,0.000707,0.000705,0.000704,0.000702,0.000701,0.000699,0.000698,0.000697,0.000695,0.000694,0.000692,0.000691,0.000689,0.000688,0.000686,0.000685,0.000683,0.000682,0.00068,0.000679,0.000677,0.000676,0.000674,0.000673,0.000671,0.00067,0.000668,0.000666,0.000665,0.000663,0.000662,0.00066,0.000659,0.000657,0.000656,0.000654,0.000653,0.000651,0.00065,0.000648,0.000647,0.000645,0.000644,0.000642,0.00064,0.000639,0.000637,0.000636,0.000634,0.000633,0.000631,0.00063,0.000628,0.000627,0.000625,0.000623,0.000622,0.00062,0.000619,0.000617,0.000616,0.000614,0.000613,0.000611,0.00061,0.000608,0.000606,0.000605,0.000603,0.000602,0.0006,0.000599,0.000597,0.000595,0.000594,0.000592,0.000591,0.000589,0.000588,0.000586,0.000585,0.000583,0.000581,0.00058,0.000578,0.000577,0.000575,0.000574,0.000572,0.00057,0.000569,0.000567,0.000566,0.000564,0.000563,0.000561,0.000559,0.000558,0.000556,0.000555,0.000553,0.000552,0.00055,0.000548,0.000547,0.000545,0.000544,0.000542,0.000541,0.000539,0.000537,0.000536,0.000534,0.000533,0.000531,0.00053,0.000528,0.000526,0.000525,0.000523,0.000522,0.00052,0.000519,0.000517,0.000515,0.000514,0.000512,0.000511,0.000509,0.000508,0.000506,0.000505,0.000503,0.000501,0.0005,0.000498,0.000497,0.000495,0.000494,0.000492,0.00049,0.000489,0.000487,0.000486,0.000484,0.000483,0.000481,0.00048,0.000478,0.000477,0.000475,0.000473,0.000472,0.00047,0.000469,0.000467,0.000466,0.000464,0.000463,0.000461,0.00046,0.000458,0.000456,0.000455,0.000453,0.000452,0.00045,0.000449,0.000447,0.000446,0.000444,0.000443,0.000441,0.00044,0.000438,0.000437,0.000435,0.000434,0.000432,0.00043,0.000429,0.000427,0.000426,0.000424,0.000423,0.000421,0.00042,0.000418,0.000417,0.000415,0.000414,0.000412,0.000411,0.000409,0.000408,0.000406,0.000405,0.000403,0.000402,0.000401,0.000399,0.000398,0.000396,0.000395,0.000393,0.000392,0.00039,0.000389,0.000387,0.000386,0.000384,0.000383,0.000381,0.00038,0.000379,0.000377,0.000376,0.000374,0.000373,0.000371,0.00037,0.000368,0.000367,0.000366,0.000364,0.000363,0.000361,0.00036,0.000358,0.000357,0.000356,0.000354,0.000353,0.000351,0.00035,0.000349,0.000347,0.000346,0.000344,0.000343,0.000342,0.00034,0.000339,0.000337,0.000336,0.000335,0.000333,0.000332,0.00033,0.000329,0.000328,0.000326,0.000325,0.000324,0.000322,0.000321,0.00032,0.000318,0.000317,0.000316,0.000314,0.000313,0.000312,0.00031,0.000309,0.000308,0.000306,0.000305,0.000304,0.000302,0.000301,0.0003,0.000298,0.000297,0.000296,0.000294,0.000293,0.000292,0.000291,0.000289,0.000288,0.000287,0.000285,0.000284,0.000283,0.000282,0.00028,0.000279,0.000278,0.000277,0.000275,0.000274,0.000273,0.000272,0.00027,0.000269,0.000268,0.000267,0.000266,0.000264,0.000263,0.000262,0.000261,0.00026,0.000258,0.000257,0.000256,0.000255,0.000254,0.000252,0.000251,0.00025,0.000249,0.000248,0.000247,0.000245,0.000244,0.000243,0.000242,0.000241,0.00024,0.000239,0.000237,0.000236,0.000235,0.000234,0.000233,0.000232,0.000231,0.00023,0.000228,0.000227,0.000226,0.000225,0.000224,0.000223,0.000222,0.000221,0.00022,0.000219,0.000218,0.000217,0.000216,0.000215,0.000213,0.000212,0.000211,0.00021,0.000209,0.000208,0.000207,0.000206,0.000205,0.000204,0.000203,0.000202,0.000201,0.0002,0.000199,0.000198,0.000197,0.000196,0.000195,0.000194,0.000193,0.000193,0.000192,0.000191,0.00019,0.000189,0.000188,0.000187,0.000186,0.000185,0.000184,0.000183,0.000182,0.000181,0.00018,0.00018,0.000179,0.000178,0.000177,0.000176,0.000175,0.000174,0.000173,0.000173,0.000172,0.000171,0.00017,0.000169,0.000168,0.000168,0.000167,0.000166,0.000165,0.000164,0.000163,0.000163,0.000162,0.000161,0.00016,0.00016,0.000159,0.000158,0.000157,0.000156,0.000156,0.000155,0.000154,0.000153,0.000153,0.000152,0.000151,0.00015,0.00015,0.000149,0.000148,0.000148,0.000147,0.000146,0.000146,0.000145,0.000144,0.000143,0.000143,0.000142,0.000142,0.000141,0.00014,0.00014,0.000139,0.000138,0.000138,0.000137,0.000136,0.000136,0.000135,0.000135,0.000134,0.000133,0.000133,0.000132,0.000132,0.000131,0.00013,0.00013,0.000129,0.000129,0.000128,0.000128,0.000127,0.000127,0.000126,0.000126,0.000125,0.000125,0.000124,0.000124,0.000123,0.000123,0.000122,0.000122,0.000121,0.000121,0.00012,0.00012,0.000119,0.000119,0.000118,0.000118,0.000117,0.000117,0.000117,0.000116,0.000116,0.000115,0.000115,0.000115,0.000114,0.000114,0.000113,0.000113,0.000113,0.000112,0.000112,0.000112,0.000111,0.000111,0.00011,0.00011,0.00011,0.00011,0.000109,0.000109,0.000109,0.000108,0.000108,0.000108,0.000107,0.000107,0.000107,0.000107,0.000106,0.000106,0.000106,0.000106,0.000105,0.000105,0.000105,0.000105,0.000104,0.000104,0.000104,0.000104,0.000104,0.000103,0.000103,0.000103,0.000103,0.000103,0.000102,0.000102,0.000102,0.000102,0.000102,0.000102,0.000102,0.000101,0.000101,0.000101,0.000101,0.000101,0.000101,0.000101,0.000101,0.000101,0.000101,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001];
  // demo_cpp/expected_output.txt: step, loss on text it learns from, loss on text it never saw, seconds
  const CK = [[50,3.64,2.86,6],[100,2.68,2.51,13],[150,2.52,2.44,20],[200,2.46,2.39,26],[250,2.38,2.28,32],[300,2.25,2.15,38],[350,2.13,2.07,44],[400,2.04,1.97,51],[450,1.95,1.91,57],[500,1.89,1.86,63],[550,1.84,1.82,70],[600,1.78,1.78,76],[650,1.74,1.73,83],[700,1.69,1.71,90],[750,1.66,1.68,97],[800,1.63,1.65,103],[850,1.6,1.63,111],[900,1.56,1.61,118],[950,1.58,1.6,124],[1000,1.54,1.59,131]];
  // demo_cpp/expected_output.txt: three of the samples (200 characters after the text's first 5, “Trane”, temperature 0.6), exactly as printed
  const SAMPLES = {"0": "Tranep$NJP3[xIw1t\"SMFW8z(imq;+a$e[1!qP[F|6+W:egd2bH<jq0t+ibX2|mvn<N,uow~>Ty(h2r\"Uokf2G20 !(;EW>6axydM;FTNO'XUTZ;>f :s&704=KGmz+\"n~LV'MTJyS:6>*YNSO*-\n~6|tZn?#It]dt1NM)\"k]hd?jQ0|Ll0jJ|vdDb i]A ;%1DZm1|F#Tn~l", "300": "Trane the in in sine indig the be is nefforwement is thas asere en thaie con that in endat irair aittuinion ir to the peand to of belte in the the the the the seis is the the the the complor of is the a o ", "1000": "Trane. The deversick the the company some of compressors are the spities and heating of the pump to compression by the demicause relacipritic in lose in a revanical in refrigeration to and fits made be the"};
  // tools/numbers.json: temperature -> top 8 [character, probability] after "Trane Technologie"
  const TEMP = {"0.5":[["s",0.99869],["t",0.00042],[" ",0.00029],["n",0.00026],["d",0.00022],[",",4e-05],["i",2e-05],["r",1e-05]],"0.8":[["s",0.96681],["t",0.00747],[" ",0.00597],["n",0.00557],["d",0.00495],[",",0.00179],["i",0.00094],["r",0.0009]],"1.0":[["s",0.89934],["t",0.01837],[" ",0.01537],["n",0.01452],["d",0.01321],[",",0.00586],["i",0.0035],["r",0.00338]],"1.2":[["s",0.79441],["t",0.03104],[" ",0.02675],["n",0.02552],["d",0.02358],[",",0.01198],["i",0.0078],["r",0.00757]]};
  // tools/line.json: step1000.places[].p_next, the probability the trained model gave each right character along one line
  const LINE64 = [0.0721, 0.69417, 0.84116, 0.84756, 0.51602, 0.01993, 0.05318, 0.49375, 0.75486, 0.95335, 0.46842, 0.87837, 0.63711, 0.95809, 0.55985, 0.60421, 0.89934, 0.46459, 0.01687, 0.07306, 0.0012, 0.00147, 0.09523, 0.28316, 0.83941, 0.18782, 0.13166, 0.45918, 0.01058, 0.24337, 0.83858, 0.95032, 0.78726, 0.70264, 0.83058, 0.79675, 0.87124, 0.04794, 0.69947, 0.14951, 0.51566, 0.29094, 0.85309, 0.93995, 0.7582, 0.01686, 0.08595, 0.22329, 0.06546, 0.14648, 0.06024, 0.02614, 0.03184, 0.49757, 0.95152, 0.13363, 0.79124, 0.58833, 0.00278, 0.03626, 0.88763, 0.18148, 0.32637, 0.12369];
  const minus = s => String(s).replace(/-/g, '−');
  const pctS = p => (p >= 0.1 ? Math.round(p * 100) : (p * 100).toFixed(1)) + '%';
  const T = (x, y, text, cls, extra = {}) => sv('text', { x, y, class: cls, ...extra }, text);
  const show = (n, on) => n.setAttribute('opacity', on ? 1 : 0);
  const at = (n, attrs) => { for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };
  // a chart frame: grid lines with values on both axes, axis names; returns the scales
  function frame(svg, W, H, pad, [xa, xb], [ya, yb], xt, yt, fx, fy, xName, yName) {
    const X = v => pad.l + (v - xa) / (xb - xa) * (W - pad.l - pad.r);
    const Y = v => H - pad.b - (v - ya) / (yb - ya) * (H - pad.t - pad.b);
    const kids = [];
    xt.forEach(v => kids.push(sv('line', { class: 'c-grid', x1: X(v), x2: X(v), y1: pad.t, y2: H - pad.b }), T(X(v), H - pad.b + 19, fx(v), 'p3-lbl', { 'text-anchor': 'middle' })));
    yt.forEach(v => kids.push(sv('line', { class: 'c-grid', x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v) }), T(pad.l - 8, Y(v) + 4, fy(v), 'p3-lbl', { 'text-anchor': 'end' })));
    kids.push(sv('line', { class: 'c-axis', x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }), sv('line', { class: 'c-axis', x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b }));
    if (xName) kids.push(T(W - pad.r, H - 6, xName, 'p3-axt', { 'text-anchor': 'end' }));
    if (yName) kids.push(T(pad.l - 8, pad.t - 12, yName, 'p3-axt'));
    svg.replaceChildren(...kids);
    return { X, Y };
  }
  const pts = list => list.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

  /* ================================================================ 13 · Loss: a dot on the −ln(p) curve */
  const lsChart = $('#lsChart');
  if (lsChart) {
    const W = 466, H = 420, pad = { l: 50, r: 16, t: 34, b: 50 };
    const { X, Y } = frame(lsChart, W, H, pad, [0, 1], [0, 7], [0, 0.25, 0.5, 0.75, 1], [0, 1, 2, 3, 4, 5, 6, 7], p => p * 100 + '%', String,
      'probability for the right character →', '↑ loss');
    const L = p => -Math.log(p);
    const curve = [];
    for (let p = 0.001; p <= 1.00001; p += 0.0025) curve.push([X(p), Y(L(p))]);
    lsChart.append(sv('polyline', { class: 'ls-curve', points: pts(curve) }));
    // the 64 guesses along the opening line of the Trane text, trained model (tools/line.json step1000.places[].p_next; mean_loss_64 1.5438)
    const g64 = LINE64.map(p => sv('circle', { class: 'ls-g', cx: X(p), cy: Y(L(p)), r: 3.6, opacity: 0 }));
    const avg = sv('line', { class: 'ls-avg', x1: pad.l, x2: W - pad.r, y1: Y(1.5438), y2: Y(1.5438), opacity: 0 });
    const avgT = T(W - pad.r, Y(1.5438) - 8, 'average of these 64: 1.54', 'p3-note ours p3-fade', { 'text-anchor': 'end', opacity: 0 });
    lsChart.append(...g64, avg, avgT);
    // reference points: 100%, 50%, 1/90, and "s" at step 0 / step 1,000 (tools/numbers.json models.step0/step1000.p_answer)
    const ref = (p, text, anchor, dx, dy, cls = '') => {
      const c = sv('circle', { class: 'ls-ref p3-fade ' + cls, cx: X(p), cy: Y(L(p)), r: 6, opacity: 0 });
      const t = T(X(p) + dx, Y(L(p)) + dy, text, 'p3-note p3-fade' + (cls ? ' ours' : ''), { 'text-anchor': anchor, opacity: 0 });
      lsChart.append(c, t);
      return [c, t];
    };
    const R = [ref(1, '100% → 0', 'end', -8, -14), ref(0.5, '50% → 0.69', 'start', 10, -12),
      ref(1 / 90, 'blind guess 1.1% → 4.50', 'start', 12, 18), ref(0.010494, 'untrained “s” 1.0% → 4.56', 'start', 12, -10),
      ref(0.899339, '“s” 90% → 0.11', 'end', -8, -40, 'ours')];
    const gx = sv('line', { class: 'ls-guide' }), gy = sv('line', { class: 'ls-guide' }), me = sv('circle', { class: 'ls-me', r: 9 });
    const you = sv('circle', { class: 'ls-you', r: 8, opacity: 0 });
    lsChart.append(gx, gy, me, you);
    let cur = 1;
    const dot = p => {
      cur = p; const x = X(p), y = Y(L(p));
      at(me, { cx: x, cy: y }); at(gx, { x1: x, x2: x, y1: y, y2: Y(0) }); at(gy, { x1: pad.l, x2: x, y1: y, y2: y });
    };
    const dotOn = on => [me, gx, gy].forEach(n => show(n, on));
    // every point reached stays; only the newest ones (lab) keep their label, so the corner near 100% stays readable
    const refs = (ks, lab = ks) => R.forEach(([c, t], k) => { show(c, ks.includes(k)); show(t, lab.includes(k)); });
    const many = on => { g64.forEach(c => show(c, on)); show(avg, on); show(avgT, on); };
    const go = (p, ks, lab, ms = 1500) => ({
      to: () => { dotOn(true); dot(p); refs(ks, lab); many(false); },
      run: async ({ ok, tween }) => {
        dotOn(true); many(false); const from = cur;
        await tween(900, k => dot(from * Math.pow(p / from, k)));
        refs(ks, lab);
        await ok(ms);
      },
    });
    const all = [0, 1, 2, 3, 4];
    player($('#loss .ls-anim'), [
      { cap: '<b>Sure and right: 0.</b> The model gave the right character 100%. No surprise at all, so the loss is 0.', ...go(1, [0], [0]) },
      { cap: '<b>A coin toss: 0.69.</b> Give the right character 50% and the loss is −ln(0.5) = 0.69.', ...go(0.5, [0, 1], [1]) },
      { cap: '<b>Blind guessing: 4.50.</b> One chance in 90 characters is 1.1%. The untrained model gave “s” about the same: 1.0%, loss 4.56.', ...go(1 / 90, [0, 1, 2, 3], [2, 3], 2200) },
      { cap: '<b>Trained: “s” costs 0.11.</b> After 1,000 steps the model gives “s” 90%. Little surprise, a small loss.', ...go(0.899339, all, [4]) },
      { cap: '<b>A step: the average.</b> The Trane text\'s opening line has 64 guesses; their losses average 1.54. A step averages 2,048 guesses like these.',
        to: () => { dotOn(false); refs(all, [4]); many(true); }, ms: 2200 },
    ], { reset: () => { dotOn(false); dot(1); refs([]); many(false); } });

    const slider = $('#lsSlider'), out = $('#lsVal'), read = $('#lsRead');
    const paint = first => {
      const p = slider.value / 1000, v = L(p), ps = pctS(p);
      out.textContent = ps;
      read.innerHTML = `${ps} → loss = −ln(${p.toFixed(3)}) = <b>${v.toFixed(2)}</b>` + (first ? '' : ' · the red ring on the chart');
      if (!first) { show(you, true); at(you, { cx: X(p), cy: Y(v) }); }
    };
    slider.addEventListener('input', () => paint(false));
    paint(true);
  }

  /* ================================================================ 14 · Gradient: one real weight in the fog */
  const grChart = $('#grChart');
  if (grChart) {
    // tools/numbers.json one_weight: the output bias for "s", trained model, on the running example
    const W0 = 0.03805, P0 = 0.89934, LOSS0 = 0.1061, GRAD = -0.10066;
    const NUDGES = [{ move: -0.5, p: 0.84421, loss: 0.16935 }, { move: -0.1, p: 0.88992, loss: 0.11663 },
      { move: 0.1, p: 0.90804, loss: 0.09647 }, { move: 0.5, p: 0.93643, loss: 0.06568 }];
    // the curve between the measured dots: softmax with only this bias changed (passes through every measured dot)
    const f = v => Math.log(1 + (1 - P0) / P0 * Math.exp(-(v - W0)));
    const W = 466, H = 420, pad = { l: 58, r: 16, t: 34, b: 50 };
    const { X, Y } = frame(grChart, W, H, pad, [-0.6, 0.7], [0, 0.2], [-0.4, -0.2, 0, 0.2, 0.4, 0.6], [0, 0.05, 0.1, 0.15, 0.2],
      v => minus(v.toFixed(1)), v => v.toFixed(2), 'value of the weight →', '↑ loss on “s”');
    const curve = [];
    for (let v = -0.58; v <= 0.68; v += 0.01) curve.push([X(v), Y(f(v))]);
    const cv = sv('polyline', { class: 'gr-curve p3-fade', points: pts(curve) });
    const tan = v => LOSS0 + GRAD * (v - W0);
    const tl = sv('line', { class: 'gr-tan p3-fade', x1: X(-0.55), y1: Y(tan(-0.55)), x2: X(0.68), y2: Y(tan(0.68)) });
    const dots = NUDGES.map(n => sv('circle', { class: 'gr-pt p3-fade', cx: X(W0 + n.move), cy: Y(n.loss), r: 6 }));
    // the fog: covers the plot except a soft window around where the weight stands
    const defs = sv('defs');
    const grad = sv('radialGradient', { id: 'grHole' });
    grad.append(sv('stop', { offset: '0.45', 'stop-color': '#000' }), sv('stop', { offset: '1', 'stop-color': '#fff' }));
    const mask = sv('mask', { id: 'grFogMask' });
    mask.append(sv('rect', { x: 0, y: 0, width: W, height: H, fill: '#fff' }), sv('circle', { cx: X(W0), cy: Y(LOSS0), r: 62, fill: 'url(#grHole)' }));
    defs.append(grad, mask);
    const fog = sv('rect', { class: 'gr-fog', x: pad.l + 1, y: pad.t - 10, width: W - pad.l - pad.r, height: H - pad.t - pad.b + 9, mask: 'url(#grFogMask)' });
    const fogT = T((pad.l + W - pad.r) / 2, pad.t + 30, 'fog: the model cannot see the curve', 'p3-note p3-fade', { 'text-anchor': 'middle' });
    // feeling the slope: a short thick piece of the slope line with an arrow pointing downhill
    const a = W0 - 0.09, b = W0 + 0.09;
    const feel = sv('line', { class: 'gr-feel p3-fade', x1: X(a), y1: Y(tan(a)), x2: X(b), y2: Y(tan(b)) });
    const ang = Math.atan2(Y(tan(b)) - Y(tan(a)), X(b) - X(a)) * 180 / Math.PI;
    const arrow = sv('path', { class: 'gr-arrow p3-fade', d: 'M0,-7 L12,0 L0,7 Z', transform: `translate(${X(b)},${Y(tan(b))}) rotate(${ang})` });
    const feelT = T(X(W0), Y(LOSS0) + 44, 'slope −0.101: downhill →', 'p3-note ours p3-fade', { 'text-anchor': 'middle' });
    const gap = sv('line', { class: 'gr-gap p3-fade' });
    const now = sv('circle', { class: 'gr-now', cx: X(W0), cy: Y(LOSS0), r: 6 });
    const ball = sv('circle', { class: 'gr-ball', r: 9, cx: X(W0), cy: Y(LOSS0) });
    const note = T(W - pad.r, pad.t - 12, '', 'p3-note ours', { 'text-anchor': 'end' });
    grChart.append(defs, cv, tl, ...dots, fog, fogT, gap, feel, arrow, feelT, now, ball, note);
    let curV = W0;
    const put = v => { curV = v; at(ball, { cx: X(v), cy: Y(f(v)) }); };
    const gapAt = n => { const x = X(W0 + n.move); at(gap, { x1: x, x2: x, y1: Y(n.loss), y2: Y(tan(W0 + n.move)) }); };
    const say = t => { note.textContent = t; };
    const state = ({ fogOn = false, feelOn = false, open = true, gapN = null }) => {
      show(fog, fogOn); show(fogT, fogOn); [feel, arrow, feelT].forEach(n => show(n, feelOn));
      [tl, ...dots].forEach(n => show(n, open)); show(gap, gapN != null);   // the curve itself is always drawn: the fog hides all but the ground underfoot
      if (gapN != null) gapAt(NUDGES[gapN]);
    };
    const nudge = (k, msg) => ({
      to: () => { state({ gapN: k }); put(W0 + NUDGES[k].move); say(msg); },
      run: async ({ ok, tween }) => {
        state({}); say(''); const from = curV;
        $$('#grBtns .btn').forEach(b => b.classList.remove('btn-primary'));
        $('#grRead').textContent = 'Each button runs the model again with the weight changed.';
        await tween(1000, t => put(from + (W0 + NUDGES[k].move - from) * t));
        state({ gapN: k }); say(msg);
        await ok(2000);
      },
    });
    const pl = player($('#gradient .gr-anim'), [
      { cap: '<b>Stand in the fog.</b> The weight is 0.03805 and the loss on “s” is 0.1061. Nobody can see the whole curve.',
        to: () => { state({ fogOn: true, open: false }); put(W0); say('weight 0.03805 · loss 0.1061'); } },
      { cap: '<b>Feel the slope: −0.101.</b> The ground falls to the right: make the weight bigger and the loss drops. That slope is the gradient.',
        to: () => { state({ fogOn: true, feelOn: true, open: false }); put(W0); say('gradient −0.101'); }, ms: 1800 },
      { cap: '<b>Lift the fog.</b> For this slide we measured the real curve: the model run again with this weight at four other values.',
        to: () => { state({}); put(W0); say('dots: measured · dashed: the slope'); }, ms: 1800 },
      { cap: '<b>A small nudge: as predicted.</b> +0.1: the loss falls by 0.0096. The slope predicted 0.0101 (−0.101 × 0.1).', ...nudge(2, '+0.1: measured −0.0096 · slope said −0.0101') },
      { cap: '<b>A big nudge: it bends.</b> +0.5: the loss falls 0.0404, not the predicted 0.0503. Far away the slope is wrong, so training takes small nudges.', ...nudge(3, '+0.5: measured −0.0404 · slope said −0.0503') },
    ], { reset: () => {
      state({ fogOn: true, open: false }); put(W0); say('');
      $$('#grBtns .btn').forEach(btn => btn.classList.remove('btn-primary'));
      $('#grRead').textContent = 'Each button runs the model again with the weight changed.';
    } });

    const read = $('#grRead');
    const sgn = v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(4);
    function pick(k) {
      const n = NUDGES[k], mv = (n.move > 0 ? '+' : '−') + Math.abs(n.move);
      pl.stop(); pl.jump(2);
      state({ gapN: k }); put(W0 + n.move); say(`${mv}: measured ${sgn(n.loss - LOSS0)}`);
      read.innerHTML = `Weight ${mv} → “s” ${(n.p * 100).toFixed(2)}%, loss ${n.loss.toFixed(4)}. Change: measured <b>${sgn(n.loss - LOSS0)}</b>, predicted ${sgn(GRAD * n.move)} (−0.101 × ${minus(n.move)}).`;
      $$('#grBtns .btn').forEach(btn => btn.classList.toggle('btn-primary', +btn.dataset.k === k));
    }
    $('#grBtns').addEventListener('click', e => { const btn = e.target.closest('.btn'); if (btn) pick(+btn.dataset.k); });
  }

  /* ================================================================ 15 · Backward pass: the blame flows back down the trip */
  const bkFlow = $('#bkFlow');
  if (bkFlow) {
    const chips = $$('li', bkFlow), pulse = $('#backward .bk-pulse'), panel = $('#bkPanel');
    const ROW = 39;   // chip height 33 + gap 6 (p3.css)
    const PANEL = [
      '<p class="bk-k">At the loss</p><p>loss = −ln(0.899) = <b>0.11</b></p><p>Blame flows down from here, one stop at a time.</p>',
      // tools/numbers.json one_weight.score_slopes_top5
      '<p class="bk-k">Link 1 · the scores</p><p>probability, − 1 for the right one:</p><table><tbody><tr class="ours"><td>“s”</td><td>0.899 − 1</td><td>−0.101</td></tr><tr><td>“t”</td><td>0.0184</td><td>+0.0184</td></tr><tr><td>space</td><td>0.0154</td><td>+0.0154</td></tr><tr><td>“n”</td><td>0.0145</td><td>+0.0145</td></tr></tbody></table><p>“s” must rise; the rest fall.</p>',
      // one_weight.output_weight_gradients_first4_for_answer; inputs: models.step1000.score_answer.inputs_first8
      '<p class="bk-k">Link 2 · the weights for “s”</p><p>blame × the input it multiplied:</p><table><tbody><tr><td>−0.10066 × 0.2718</td><td>−0.0274</td></tr><tr><td>−0.10066 × −0.9297</td><td>+0.0936</td></tr><tr><td>−0.10066 × 0.2945</td><td>−0.0296</td></tr><tr><td>−0.10066 × 1.0406</td><td>−0.1047</td></tr></tbody></table><p>first 4 of its 128 weights</p>',
      '<p class="bk-k">Every stop</p><p>blame × input → its weights\' gradients</p><p>blame × weight → blame for the stop before</p><p>Each layer\'s add-back passes the blame straight through too.</p>',
      '<p class="bk-k">At the tables</p><p>All <b>1,022,938</b> weights now have a gradient, ready for the nudge.</p>',
    ];
    let cur = 0;
    const to = k => {
      cur = k;
      pulse.style.transform = `translateY(${k * ROW}px)`;
      chips.forEach((c, i) => { c.classList.toggle('lit', i <= k); c.classList.toggle('now', i === k); });
    };
    const text = i => { panel.innerHTML = PANEL[i]; panel.style.opacity = 1; };
    const walk = (k, i, ms = 1600) => ({
      to: () => { to(k); text(i); },
      run: async ({ ok }) => {
        panel.style.opacity = 0;
        for (let j = cur + 1; j <= k; j++) { to(j); if (!await ok(j === k ? 900 : 420)) return; }
        text(i);
        await ok(ms);
      },
    });
    player($('#backward .bk-anim'), [
      { cap: '<b>Start at the loss.</b> “s” got 90%, so the loss is 0.11. The blame starts here and flows back down the trip.', ...walk(0, 0) },
      { cap: '<b>Link 1: the 90 scores.</b> Each score\'s blame is its probability, minus 1 for the right character.', ...walk(2, 1, 2400) },
      { cap: '<b>Link 2: the output weights.</b> Each weight\'s gradient is its score\'s blame × the input it multiplied on the way forward.', ...walk(3, 2, 2400) },
      { cap: '<b>Back through 5 layers.</b> The same two rules at every stop: blame × input for its weights, blame × weight for the stop before.', ...walk(9, 3, 1800) },
      { cap: '<b>Down to the two tables.</b> Now every weight has a gradient. Next: the nudge.', ...walk(10, 4) },
    ], { reset: () => { to(0); chips.forEach(c => c.classList.remove('lit', 'now')); panel.style.opacity = 0; } });
  }

  /* ================================================================ 16 · The nudge: a ball in a valley (a drawing), and the real learning rate */
  const awValley = $('#awValley'), awRate = $('#awRate');
  if (awValley && awRate) {
    // the drawing: a bowl; one step moves x by -(rate x slope), which multiplies the distance to the bottom (x - C) by a fixed factor
    const W = 466, C = 233, TOP = 44, BOT = 214, HALF = 223, BR = 10;
    const vy = x => BOT - (BOT - TOP) * ((x - C) / HALF) ** 2;   // the valley floor at x (y grows downwards)
    const line = [];
    for (let x = C - HALF; x <= C + HALF + 0.1; x += 3) line.push([x, vy(x)]);
    const ground = sv('path', { class: 'aw-ground', d: `M${line.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' L')} L${C + HALF},${BOT + 4} L${C - HALF},${BOT + 4} Z` });
    const valley = sv('polyline', { class: 'aw-valley', points: pts(line) });
    const hops = sv('g'), ball = sv('circle', { class: 'aw-ball', r: BR });
    const goal = T(C, BOT + 20, 'lowest loss', 'p3-lbl', { 'text-anchor': 'middle' });
    const cap = T(0, 14, 'DRAWING OF THE IDEA, NOT DATA', 'p3-caption');
    const note = T(W, 14, '', 'p3-note ours', { 'text-anchor': 'end' });
    awValley.replaceChildren(ground, valley, goal, hops, ball, cap, note);
    const X0 = C - 170;
    const RUNS = { small: [0.95, 10], big: [-1.08, 3], right: [0.4, 5] };
    const path = ([f, n]) => { const xs = [X0]; for (let i = 0; i < n; i++) xs.push(C + (xs[i] - C) * f); return xs; };
    const place = (x, lift = 0) => at(ball, { cx: x, cy: vy(x) - BR - lift });
    const landings = xs => hops.replaceChildren(...xs.slice(0, -1).map(x => sv('circle', { class: 'aw-hop', cx: x, cy: vy(x) - BR, r: 5 })));
    const say = t => { note.textContent = t; };
    const rateOn = on => awRate.classList.toggle('dim', !on);
    const go = (key, msg) => {
      const xs = path(RUNS[key]);
      return {
        to: () => { landings(xs); place(xs[xs.length - 1]); say(msg); rateOn(false); },
        run: async ({ ok, tween }) => {
          rateOn(false); say(''); hops.replaceChildren(); place(xs[0]);
          if (!await ok(300)) return;
          for (let i = 1; i < xs.length; i++) {
            const a = xs[i - 1], b = xs[i], hgt = 14 + Math.abs(b - a) * 0.25;
            await tween(key === 'small' ? 260 : 650, t => place(a + (b - a) * t, Math.sin(Math.PI * t) * hgt));
            landings(xs.slice(0, i + 1));
            if (!await ok(120)) return;
          }
          say(msg);
          await ok(1600);
        },
      };
    };
    // the real learning rate at each step (tools/numbers.json learning_rate_per_step)
    const RW = 466, RH = 176, rp = { l: 62, r: 14, t: 34, b: 34 };
    const r = frame(awRate, RW, RH, rp, [1, 1000], [0, 0.0011], [1, 100, 500, 1000], [0, 0.0005, 0.001], nf, v => String(v), '', '');
    awRate.append(T(rp.l - 8, RH - rp.b + 19, 'step', 'p3-lbl', { 'text-anchor': 'end' }));
    awRate.append(T(0, 14, 'REAL: THE RUN\'S LEARNING RATE AT EACH STEP', 'p3-caption'));
    awRate.append(sv('polyline', { class: 'aw-rate', points: pts(RATE.map((v, i) => [r.X(i + 1), r.Y(v)])) }));
    awRate.append(T(r.X(118), r.Y(0.0003), '← warm-up: 100 steps', 'p3-note', {}));
    awRate.append(T(r.X(1000), r.Y(0.0008), 'then down to 0.0001', 'p3-note', { 'text-anchor': 'end' }));
    awRate.classList.add('aw-rate-card');
    player($('#adamw .aw-anim'), [
      { cap: '<b>Too small: it crawls.</b> Ten tiny steps and the ball is still high on the slope. Training would take forever.', ...go('small', '10 steps, still high up') },
      { cap: '<b>Too big: it overshoots.</b> Each step jumps past the bottom and lands higher on the other side. The loss gets worse.', ...go('big', '3 steps, climbing out') },
      { cap: '<b>Just right: it settles.</b> Each step lands closer to the bottom, and it stays there.', ...go('right', '5 steps, at the bottom') },
      { cap: '<b>The real run\'s step size.</b> Up from 0.00001 to 0.001 over the first 100 steps (warm-up), then slowly down to 0.0001.',
        to: () => { rateOn(true); }, ms: 2000 },
    ], { reset: () => { hops.replaceChildren(); place(X0); say(''); rateOn(false); } });
  }

  /* ================================================================ 17 · One step, then 1,000: the real loss curve, drawn by a player */
  const stChart = $('#stChart');
  if (stChart) {
    const W = 820, H = 330, pad = { l: 58, r: 16, t: 34, b: 42 };
    const c = frame(stChart, W, H, pad, [0, 1000], [1.3, 4.7], [1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], [1.5, 2, 2.5, 3, 3.5, 4, 4.5],
      nf, v => v.toFixed(1), 'step →', '↑ loss (lower is better)');
    const blind = sv('line', { class: 'p3-limit', x1: pad.l, x2: W - pad.r, y1: c.Y(Math.log(90)), y2: c.Y(Math.log(90)) });
    const blindT = T(W - pad.r, c.Y(Math.log(90)) - 8, 'blind guessing among 90: 4.50', 'p3-note', { 'text-anchor': 'end' });
    const thin = sv('polyline', { class: 'p3-thin' });
    const learn = sv('polyline', { class: 'p3-learn p3-fade' }), never = sv('polyline', { class: 'p3-never p3-fade' });
    const ldots = CK.map(([s, a]) => sv('circle', { class: 'p3-dot p3-fade', cx: c.X(s), cy: c.Y(a), r: 4 }));
    const ndots = CK.map(([s, , b]) => sv('circle', { class: 'p3-ndot p3-fade', cx: c.X(s), cy: c.Y(b), r: 4 }));
    at(learn, { points: pts(CK.map(([s, a]) => [c.X(s), c.Y(a)])) });
    at(never, { points: pts(CK.map(([s, , b]) => [c.X(s), c.Y(b)])) });
    const n1 = T(c.X(1) + 12, c.Y(4.559) + 20, 'step 1: 4.56', 'p3-note p3-fade');
    const n50 = T(c.X(62), c.Y(2.83), '← step 50: 2.96', 'p3-note p3-fade');
    const nEnd = T(c.X(1000), c.Y(1.59) - 28, 'step 1,000: 1.54 learns from · 1.59 never saw', 'p3-note ours p3-fade', { 'text-anchor': 'end' });
    stChart.append(blind, blindT, thin, learn, never, ...ldots, ...ndots, n1, n50, nEnd);
    const upTo = n => at(thin, { points: pts(LOSS.slice(0, n).map((v, i) => [c.X(i + 1), c.Y(v)])) });
    const vis = (lOn, nOn, notes) => {
      [learn, ...ldots].forEach(e => show(e, lOn)); [never, ...ndots].forEach(e => show(e, nOn));
      [n1, n50, nEnd].forEach((e, i) => show(e, notes.includes(i)));
    };
    const draw = (from, n, ms) => async ({ ok, tween }) => { await tween(ms, t => upTo(Math.round(from + (n - from) * t))); return ok(0); };
    player($('#step .st-anim'), [
      { cap: '<b>Step 1: blind guessing.</b> Random weights: the loss is 4.56, just above blind guessing among 90 characters (4.50).',
        to: () => { upTo(1); vis(false, false, [0]); } },
      { cap: '<b>A fast fall: 50 steps.</b> The easy patterns come first. By step 50 a step\'s loss is 2.96.',
        to: () => { upTo(50); vis(false, false, [0, 1]); },
        run: async ctx => { vis(false, false, [0]); if (!await draw(1, 50, 1300)(ctx)) return; vis(false, false, [0, 1]); await ctx.ok(1400); } },
      { cap: '<b>Then slower, to 1,000.</b> Each step helps a little less. The green line, every 50 steps, ends at 1.54.',
        to: () => { upTo(1000); vis(true, false, [0, 1, 2]); },
        run: async ctx => { vis(false, false, [0, 1]); if (!await draw(50, 1000, 2600)(ctx)) return; vis(true, false, [0, 1, 2]); await ctx.ok(1600); } },
      { cap: '<b>Text it never saw: close behind.</b> 1.59 against 1.54, a small gap. The learning text repeats the Trane articles 12 times.',
        to: () => { upTo(1000); vis(true, true, [0, 1, 2]); }, ms: 2000 },
    ], { reset: () => { upTo(0); vis(false, false, []); } });
    const read = $('#stRead');
    hoverChart(stChart, W, H, pad, k => c.X(k + 1), k => c.Y(LOSS[k]), x => {
      const k = clamp(Math.round((x - pad.l) / (W - pad.l - pad.r) * 1000) - 1, 0, 999);
      const near = CK[clamp(Math.round((k + 1) / 50) - 1, 0, CK.length - 1)];
      read.textContent = `Step ${nf(k + 1)}: loss ${LOSS[k].toFixed(3)} · step ${nf(near[0])}: learns from ${near[1].toFixed(2)}, never saw ${near[2].toFixed(2)}`;
      return k;
    });
    $('#step .anim-side').append(el('p', 'st-key', 'Grey: each step\'s own loss. Green: text it learns from (average of 50 steps). Dashed: text it never saw. Red: blind guessing.'));
  }

  /* ================================================================ 18 · Writing: pick, add, repeat */
  const tpStage = $('#tpStage');
  if (tpStage) {
    // tools/line.json step1000.places[16] (after "…Technologie") and [17] (after "…Technologies"): top 5, the rest lumped together
    const SETS = [
      [['“s”', 0.89934], ['“t”', 0.01837], ['space', 0.01537], ['“n”', 0.01452], ['“d”', 0.01321]],
      [['space', 0.46459], ['“,”', 0.29101], ['“.”', 0.11745], ['line break', 0.0787], ['“s”', 0.01163]],
    ].map(s => [...s, ['the other 85', 1 - s.reduce((a, [, p]) => a + p, 0)]]);
    const ROLLS = [0.42, 0.31];   // one example roll each: where the pin lands along the line (both inside the top piece)
    const text = el('div', 'tp-text'), add = el('span', 'add'), curs = el('span', 'cur');
    text.append('Trane Technologie', add, curs);
    const k1 = el('div', 'tp-k', 'probabilities for the next character');
    k1.style.top = '44px';
    const rows = SETS[0].map((_, i) => { const r = el('div', 'tp-row'); r.append(el('span'), el('i'), el('b')); r.style.top = 72 + i * 31 + 'px'; return r; });
    const strip = el('div', 'tp-strip'), parts = SETS[0].map(() => el('span'));
    strip.append(...parts);
    const needle = el('div', 'tp-needle'), say = el('div', 'tp-say');
    tpStage.append(text, k1, ...rows, strip, needle, say);
    const set = (s, win = -1) => {
      SETS[s].forEach(([lab, p], i) => {
        rows[i].children[0].textContent = lab; rows[i].children[2].textContent = pctS(p);
        rows[i].children[1].style.setProperty('--w', p / SETS[s][0][1]);
        rows[i].classList.toggle('win', i === win);
        parts[i].style.flexBasis = p * 100 + '%'; parts[i].classList.toggle('win', i === win);
      });
    };
    const pin = (s, on, msg = '') => {
      needle.style.opacity = on ? 1 : 0; strip.style.opacity = s >= 0 ? 1 : 0;
      if (on) needle.style.left = ROLLS[s] * 466 + 'px';
      say.textContent = msg; say.style.opacity = msg ? 1 : 0;
    };
    const added = t => { add.textContent = t; add.style.opacity = t ? 1 : 0; };
    player($('#temperature .tp-anim'), [
      { cap: '<b>Probabilities after “Technologie”.</b> The trained model\'s top 5 for the next character. “s” leads with 90%.',
        to: () => { set(0); pin(-1, false); added(''); } },
      { cap: '<b>Pick at random.</b> Lay the probabilities end to end and drop a pin anywhere: “s” covers 90% of the line, so it wins most of the time.',
        to: () => { set(0, 0); pin(0, true, 'one example roll: the pin lands at 42% → “s”'); added(''); }, ms: 2000 },
      { cap: '<b>Add it.</b> The pick joins the text, one character longer.',
        to: () => { set(0, 0); pin(0, true, 'one example roll: the pin lands at 42% → “s”'); added('s'); } },
      { cap: '<b>Run the model again.</b> New probabilities, now after “Technologies”: a space 46%, a comma 29%, a full stop 12%.',
        to: () => { set(1); pin(1, false); added('s'); }, ms: 1800 },
      { cap: '<b>Pick again, and repeat.</b> This roll lands on a space. Repeat 200 times and you get a sample like those below.',
        to: () => { set(1, 0); pin(1, true, 'one example roll: the pin lands at 31% → space'); added('s␣'); }, ms: 2000 },
    ], { reset: () => { set(0); pin(-1, false); added(''); } });

    // Try it: temperature + pick (tools/numbers.json temperature: top 8 at each temperature; shown: top 5 + the rest).
    // The file rounds to 5 decimals, so the rest is kept above 0.
    const TS = ['0.5', '0.8', '1.0', '1.2'];
    const MSG = { '0.5': 'Scores ÷ 0.5: “s” 7.43 → 14.86, “t” 3.54 → 7.08. The gap doubles: safer.', '0.8': 'A little safer than 1.0. The run\'s samples use 0.6.',
      '1.0': 'The model\'s own probabilities.', '1.2': 'Scores ÷ 1.2: the gaps shrink, the others get more chance: bolder.' };
    let t = '1.0', chosen = -1;
    const nm = ch => (ch === ' ' ? 'space' : `“${ch}”`);
    const pc = p => (p >= 0.01 ? (p * 100).toFixed(p > 0.999 ? 2 : 1) : p >= 0.0001 ? (p * 100).toFixed(2) : p > 0 ? '<0.01' : '0') + '%';
    const items = () => {
      const top = TEMP[t].slice(0, 5);
      return [...top.map(([ch, p]) => ({ label: nm(ch), p })), { label: 'the other 85', p: Math.max(0.00001, 1 - top.reduce((a, [, p]) => a + p, 0)) }];   // never 0: the file rounds to 5 decimals
    };
    const bars = $('#tpBars'), seg = $('#tpSeg'), msg = $('#tpMsg'), blank = $('#tpPick');
    const draw = () => { const it = items(); setBars(bars, it, chosen); [...bars.children].forEach((r, i) => { r.children[2].textContent = pc(it[i].p); }); };
    seg.replaceChildren(...TS.map(v => { const b = el('button', 'seg-b', `temp ${v}`); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.t = v; return b; }));
    const setT = v => { t = v; chosen = -1; blank.textContent = '_'; $$('.seg-b', seg).forEach(b => b.setAttribute('aria-checked', String(b.dataset.t === v))); msg.textContent = `Temperature ${v}: “s” ${pc(TEMP[v][0][1])}. ${MSG[v]}`; draw(); };
    const once = () => { const it = items(); let u = Math.random(), i = 0; while (i < it.length - 1 && u >= it[i].p) { u -= it[i].p; i++; } return i; };
    $$('.seg-b', seg).forEach(b => b.addEventListener('click', () => setT(b.dataset.t)));
    $('#tpOne').addEventListener('click', () => {
      chosen = once(); const last = chosen === 5;
      blank.textContent = last ? '?' : TEMP[t][chosen][0].replace(' ', '␣');
      msg.textContent = last ? 'Picked one of the 85 rarer characters.' : `Picked ${nm(TEMP[t][chosen][0])}: it joins the text, and the model runs again.`;
      draw();
    });
    $('#tpMany').addEventListener('click', () => {
      const n = Array(6).fill(0);
      for (let k = 0; k < 100; k++) n[once()]++;
      const parts2 = n.map((c, i) => [c, i === 5 ? 'other' : nm(TEMP[t][i][0])]).filter(([c]) => c).sort((a, b) => b[0] - a[0]);
      msg.textContent = `100 picks at ${t}: ` + parts2.map(([c, l]) => `${l} ${c}`).join(', ') + '.';
      chosen = -1; blank.textContent = '_'; draw();
    });
    setT('1.0');
    // the run's real samples (demo_cpp/expected_output.txt), one line each (step 1,000: two): line breaks shown as spaces, the rest cut off by CSS
    ['0', '300', '1000'].forEach(k => { const pre = $('#tpS' + k); pre.textContent = SAMPLES[k].replace(/\n/g, ' '); pre.title = SAMPLES[k]; });
  }
});
