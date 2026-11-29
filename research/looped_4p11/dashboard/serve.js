// Optional: serves the dashboard at http://localhost:8150 (opening index.html directly in a browser works too).
//   node dashboard/serve.js
const http = require("http"), fs = require("fs"), path = require("path");
const DIR = __dirname, TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
http.createServer((req, res) => {
  const p = path.normalize(path.join(DIR, decodeURIComponent(req.url.split("?")[0]) === "/" ? "index.html" : decodeURIComponent(req.url.split("?")[0])));
  if (!p.startsWith(DIR)) { res.writeHead(403); return res.end(); }
  fs.readFile(p, (err, data) => {
    if (err) { res.writeHead(404); return res.end("not found"); }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(p)] || "application/octet-stream", "Cache-Control": "no-store" });
    res.end(data);
  });
}).listen(8150, "127.0.0.1", () => console.log("dashboard on http://localhost:8150"));
