// SlingerGPT nano: the list of Hugging Face files to download on the server (research/nano/TEXT_NOTES.md).
// Same sources and folders as the 150M's list (work/scratch/tools/hf_pick150.js), sized for 15B pieces trained x 1.25
// spare (18.75B prepared) from the yields measured on the laptop (work/scratch/tools/measure_yield_nano.py), with
// FineWeb-Edu from SmolLM-Corpus fineweb-edu-dedup (data_mix's choice) and the 97M's own files (Cosmopedia v2,
// FineMath 4+, Orca-Math, GSM8K, SODA) fetched from their repositories into the laptop's layout.
//   node research/nano/hf_pick_nano.js > research/nano/download_nano.tsv
// Lines: URL <TAB> path under NANO_RAW <TAB> bytes. Public listing API only (no token). Listings are cached in
// work/scratch/nano_hf_listing.json (delete it to list again).
const fs = require("fs");
const CACHE = "work/scratch/nano_hf_listing.json";
const LANGS = "work/scratch/stack_edu_langs.txt";   // Stack-Edu file -> language (the files are sorted by language)

// [folder under NANO_RAW, repo, path prefix, files (spread evenly over the sorted listing; 999 = all), name prefix]
const PICK = [
  ["raw128", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup/", 22, "fineweb_edu_"],
  ["raw128", "allenai/soda", "train.parquet", 999, "soda_"],
  ["raw_slinger/cosmopedia-v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", 8],
  ["raw_slinger/finemath", "HuggingFaceTB/finemath", "finemath-4plus/", 6],
  ["raw_slinger/orca-math", "microsoft/orca-math-word-problems-200k", "data/", 999],
  ["raw_slinger/gsm8k", "openai/gsm8k", "main/", 999],
  ["raw150/dclm-edu", "HuggingFaceTB/dclm-edu", "data/", 15],
  ["raw150/stack-html", "common-pile/stackv2_html_filtered", "", 1],
  ["raw150/kaggle", "HuggingFaceTB/issues-kaggle-notebooks", "kaggle/", 2],
  ["raw150/opencoder", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_qa/", 1],
  ["raw150/opencoder", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet/", 1],
  ["raw150/essential-web-code", "EssentialAI/eai-taxonomy-code-w-dclm-100b-sample", "data/", 13],   // ew_cs 521M (owner 2 Dec: pdf_cs dropped, its share here)
  ["raw150/libretexts", "common-pile/libretexts_filtered", "", 999],
  ["raw150/pressbooks", "common-pile/pressbooks_filtered", "", 999],
  ["raw150/peps", "common-pile/python_enhancement_proposals_filtered", "", 999],
  ["raw150/archwiki", "hannah-eee/arch-wiki-docs", "", 999],
  ["raw150/finemath-3plus", "HuggingFaceTB/finemath", "finemath-3plus/", 2],
  ["raw150/infiwebmath-3plus", "HuggingFaceTB/finemath", "infiwebmath-3plus/", 1],
  ["raw150/metamathqa", "meta-math/MetaMathQA", "", 999],
  ["raw150/openmathinstruct-2", "nvidia/OpenMathInstruct-2", "data/", 1],
  ["raw150/numinamath-cot", "AI-MO/NuminaMath-CoT", "data/train", 999],
  ["raw150/tinygsm", "TinyGSM/TinyGSM", "data/", 1],
  ["raw150/finewiki-en", "HuggingFaceFW/finewiki", "data/enwiki/", 4],
  ["raw150/finewiki-simple", "HuggingFaceFW/finewiki", "data/simplewiki/", 999],
  ["raw150/gutenberg", "common-pile/project_gutenberg_filtered", "", 2],
  ["raw150/doab", "common-pile/doab_filtered", "", 2],
  ["raw150/arxiv-abstracts", "common-pile/arxiv_abstracts_filtered", "", 2],
  ["raw150/pes2o", "common-pile/peS2o_filtered", "", 1],
  ["raw150/smoltalk", "HuggingFaceTB/smoltalk", "data/all/train", 999],
  ["raw150/ultrachat", "HuggingFaceH4/ultrachat_200k", "data/train_sft", 999],
  ["raw150/wildchat", "allenai/WildChat-1M", "data/train", 5],
];
// Stack-Edu (common-pile/stackv2_edu_filtered): files per language (prepare_150m.STACK_OTHER's languages + Python)
const STACK_EDU = { Python: 2, JavaScript: 1, TypeScript: 1, C: 1, "C++": 1, Java: 1, "C#": 1, Shell: 1, Go: 1,
  Rust: 1, PHP: 1, Ruby: 1, Swift: 1, Markdown: 1 };
// Stack Exchange (HuggingFaceH4/stack-exchange-preferences): every file of data_mix's 33 sites, Stack Overflow spread
const SE_SITES = ["superuser.com", "askubuntu.com", "unix.stackexchange.com", "serverfault.com", "cs.stackexchange.com",
  "softwareengineering.stackexchange.com", "security.stackexchange.com", "networkengineering.stackexchange.com",
  "dba.stackexchange.com", "codereview.stackexchange.com", "datascience.stackexchange.com", "math.stackexchange.com",
  "physics.stackexchange.com", "chemistry.stackexchange.com", "biology.stackexchange.com", "astronomy.stackexchange.com",
  "earthscience.stackexchange.com", "history.stackexchange.com", "english.stackexchange.com", "ell.stackexchange.com",
  "linguistics.stackexchange.com", "philosophy.stackexchange.com", "economics.stackexchange.com",
  "cooking.stackexchange.com", "diy.stackexchange.com", "travel.stackexchange.com", "outdoors.stackexchange.com",
  "skeptics.stackexchange.com", "law.stackexchange.com", "health.stackexchange.com", "gardening.stackexchange.com",
  "bicycles.stackexchange.com", "money.stackexchange.com"];
const SO_FILES = 45;   // of Stack Overflow's 335
// (owner 2 Dec: 30B pieces, laptop) NANO_SCALE=2 doubles every count but the 999s ("all"): spread(n) is a subset of
// spread(2n), so the 30B list holds the 15B list. node research/nano/hf_pick_nano.js > research/nano/download_nano_30b.tsv
const SCALE = Number(process.env.NANO_SCALE || 1), times = n => n >= 999 ? n : Math.ceil(n * SCALE);
// Documentation from outside Hugging Face (owner 2 Dec; prepare_nano.py docs_extra), pinned; bytes measured 2 Dec.
// OpenStax Introduction to Computer Science is not here: CC BY-NC-SA 4.0 (non-commercial).
const DOCS_EXTRA = [
  ["https://www.python.org/ftp/python/doc/3.14.10/python-3.14.10-docs-text.tar.bz2", "python-3.14.10-docs-text.tar.bz2", 3355562],   // PSF licence
  ["https://github.com/tldr-pages/tldr/releases/download/v2.3/tldr-pages.en.zip", "tldr-v2.3-pages.en.zip", 3430419],   // CC BY 4.0
  ["https://codeload.github.com/mdn/content/tar.gz/3dea3457d8e85790f075dd0c06c5af6d30e5e39f", "mdn-content-3dea3457d8e85790f075dd0c06c5af6d30e5e39f.tar.gz", 59911349],   // prose CC BY-SA 2.5, code CC0 / MIT
  ["https://codeload.github.com/patmorin/ods/tar.gz/9d22c44906dda2017b2ef0c762025bee644b58aa", "ods-9d22c44906dda2017b2ef0c762025bee644b58aa.tar.gz", 471864],   // CC BY
  // owner 2 Dec ~21:00: open books (Composing Programs and MIT's Mathematics for Computer Science left out: TEXT_NOTES.md)
  ["https://codeload.github.com/rust-lang/book/tar.gz/c976903459e37407cfa6964530ea3469957b3549", "rust-book-c976903459e37407cfa6964530ea3469957b3549.tar.gz", 5973429],   // MIT / Apache-2.0 (COPYRIGHT, LICENSE-*)
  ["https://jeffe.cs.illinois.edu/teaching/algorithms/book/Algorithms-JeffE.pdf", "Algorithms-JeffE.pdf", 25055430],   // CC BY 4.0 (front matter), 1st paperback edition 2019
];
// The public tests (as work/scratch/tools/fetch_tests150.js): parquet copies made by the datasets server
const TESTS = [["cais/mmlu", c => c === "all"], ["Rowan/hellaswag"], ["allenai/ai2_arc"], ["EleutherAI/hendrycks_math"],
  ["allenai/openbookqa", c => c === "main"], ["tau/commonsense_qa"], ["allenai/winogrande", c => c === "winogrande_xl"],
  ["openai/openai_humaneval"], ["google-research-datasets/mbpp", c => c === "full"]];

const DATA = /\.(parquet|jsonl?|json\.gz|jsonl\.gz|jsonl\.zst)$/;
async function list(repo) {
  const out = [];
  let url = `https://huggingface.co/api/datasets/${repo}/tree/main?recursive=true`;
  while (url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${repo}: ${r.status}`);
    out.push(...(await r.json()));
    const m = (r.headers.get("link") || "").match(/<([^>]+)>;\s*rel="next"/);
    url = m ? m[1] : null;
  }
  return out.filter(f => f.type === "file" && DATA.test(f.path)).map(f => ({ path: f.path, size: f.size }));
}
const sorted = fs => fs.slice().sort((a, b) => a.path.localeCompare(b.path, "en", { numeric: true }));
const spread = (fs, n) => n >= fs.length ? fs : Array.from({ length: n }, (_, i) => fs[Math.floor(i * fs.length / n)]);
const resolve = (repo, p) => `https://huggingface.co/datasets/${repo}/resolve/main/${p}`;

(async () => {
  const cache = fs.existsSync(CACHE) ? JSON.parse(fs.readFileSync(CACHE, "utf8")) : {};
  const get = async repo => cache[repo] || (cache[repo] = await list(repo));
  const out = [];
  const add = (url, dest, size) => out.push(`${url}\t${dest}\t${size}`);
  for (const [dir, repo, prefix, n, name] of PICK) {
    const files = sorted((await get(repo)).filter(f => f.path.startsWith(prefix)));
    if (!files.length) throw new Error(`nothing in ${repo}/${prefix}`);
    for (const f of spread(files, times(n))) {
      // raw150 keeps the 150M's names (path with / -> __; prepare_150m reads the Stack Exchange site from them);
      // the others keep the file's own name (the 97M's folders), with a prefix where prepare_150m globs for one
      const base = dir.startsWith("raw150") ? f.path.replace(/\//g, "__") : f.path.split("/").pop();
      add(resolve(repo, f.path), `${dir}/${name || ""}${base}`, f.size);
    }
  }
  const lang = Object.fromEntries(fs.readFileSync(LANGS, "utf8").trim().split("\n").map(l => l.split(" ")).map(([f, l]) => [f, JSON.parse(l)]));
  const edu = sorted(await get("common-pile/stackv2_edu_filtered"));
  for (const [l, n] of Object.entries(STACK_EDU)) {
    const files = edu.filter(f => lang[f.path] === l);
    if (files.length < 1) throw new Error(`no Stack-Edu files for ${l}`);
    for (const f of spread(files, times(n))) add(resolve("common-pile/stackv2_edu_filtered", f.path), `raw150/stack-edu/${f.path}`, f.size);
  }
  const se = sorted(await get("HuggingFaceH4/stack-exchange-preferences"));
  const seLine = f => add(resolve("HuggingFaceH4/stack-exchange-preferences", f.path), `raw150/stack-exchange/${f.path.replace(/\//g, "__")}`, f.size);
  for (const site of SE_SITES) se.filter(f => f.path.startsWith(`data/${site}/`)).forEach(seLine);
  spread(se.filter(f => f.path.startsWith("data/Stackoverflow.com/")), times(SO_FILES)).forEach(seLine);
  for (const [url, name, size] of DOCS_EXTRA) add(url, `raw150/docs-extra/${name}`, size);
  for (const [ds, cfgOk] of TESTS) {
    const key = `tests:${ds}`;
    if (!cache[key]) {
      const j = await (await fetch(`https://datasets-server.huggingface.co/parquet?dataset=${ds}`)).json();
      cache[key] = (j.parquet_files || []).map(f => ({ split: f.split, config: f.config, url: f.url, filename: f.filename, size: f.size }));
    }
    for (const f of cache[key]) {
      if (/train|auxiliary/.test(f.split) || (cfgOk && !cfgOk(f.config))) continue;
      add(f.url, `raw150/tests/${ds.replace("/", "__")}__${f.config}__${f.split}__${f.filename}`, f.size);
    }
  }
  fs.writeFileSync(CACHE, JSON.stringify(cache));
  const dests = out.map(l => l.split("\t")[1]);
  if (new Set(dests).size !== dests.length) throw new Error("two files map to one path");
  console.log(out.join("\n"));
})().catch(e => { console.error(e.message); process.exit(1); });
