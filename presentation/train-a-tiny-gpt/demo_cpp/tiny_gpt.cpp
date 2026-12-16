// tiny_gpt.cpp - train a 1-million-weight GPT on a text, in plain C++. One file, no libraries.
//
//   build:   build.cmd
//   train:   tiny_gpt train ..\data\hvac\trane_hvac.txt 1000   (1,000 steps, a few minutes on a laptop processor)
//   write:   tiny_gpt write "Trane" 400                     (uses the model that train saved)
//   check:   tiny_gpt check                                 (proves the hand-written maths is right)
//
// The whole idea: show the model some text and make it guess every next character. Measure how wrong
// it was (the "loss"). Work out which way to nudge each of its 1 million numbers so it would have been a
// little less wrong (the "backward pass"). Nudge them (AdamW). Repeat.

#define _CRT_SECURE_NO_WARNINGS
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32   // only to let the Windows console print any non-English characters a text uses
extern "C" __declspec(dllimport) int __stdcall SetConsoleOutputCP(unsigned int code_page);
#endif

// ===== 1. The numbers that define the model and the training =====
constexpr int LAYERS = 5;              // layers stacked on top of each other
constexpr int HEADS = 4;               // attention heads per layer: each looks back for something different
constexpr int WIDTH = 128;             // every character becomes a list of 128 numbers
constexpr int HS = WIDTH / HEADS;      // 32 of those numbers per head
constexpr int FF = 4 * WIDTH;          // size of the feed-forward middle (512)
constexpr int CONTEXT = 64;            // how many characters it can look back at
constexpr int ROWS = 32;               // text snippets per training step (32 x 64 = 2,048 characters)
constexpr float PEAK_RATE = 1e-3f;     // learning rate: how big each nudge is, at its peak
constexpr int WARMUP = 100;            // steps to ramp the learning rate up from zero
constexpr const char* MODEL_FILE = "tiny_gpt.bin";

// ===== 2. Text -> numbers =====
// Every different character in the text gets a number (its "token"). The model only ever sees numbers.
// (Characters outside plain English, like curly quotes, are stored as 2-3 bytes; each byte counts as one here.)
int V = 0;                    // how many different characters: the vocabulary size
unsigned char chars[256];     // number -> character
int id_of[256];               // character -> number (-1 if the text never uses it)
std::vector<int> book;        // the whole training text, as numbers

void read_book(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("can't open %s\n", path); exit(1); }
    std::vector<unsigned char> bytes;
    for (int c; (c = fgetc(f)) != EOF;)
        if (c != '\r') bytes.push_back((unsigned char)c);   // Windows line ends -> plain line breaks
    fclose(f);
    bool used[256] = {};
    for (unsigned char b : bytes) used[b] = true;
    for (int b = 0; b < 256; b++) {
        id_of[b] = -1;
        if (used[b]) { id_of[b] = V; chars[V++] = (unsigned char)b; }
    }
    for (unsigned char b : bytes) book.push_back(id_of[b]);
}

// ===== 3. The weights: one long list of numbers, with a name for each part =====
struct Layer {
    float *ln1_w, *ln1_b;     // LayerNorm before attention (keeps the numbers at a steady size)
    float *qkv_w, *qkv_b;     // makes a query, key and value for every character
    float *o_w, *o_b;         // mixes the heads' findings back together
    float *ln2_w, *ln2_b;     // LayerNorm before the feed-forward
    float *ff1_w, *ff1_b;     // feed-forward: 128 -> 512 numbers
    float *ff2_w, *ff2_b;     //               512 -> 128 numbers
};
struct Weights {
    float* tok;               // letters table: 128 numbers per character
    float* pos;               // positions table: 128 numbers per place in the snippet
    Layer layer[LAYERS];
    float *lnf_w, *lnf_b;     // the last LayerNorm
    float *out_w, *out_b;     // turns 128 numbers into one score per possible next character
};

// Point every named part at its slice of one long array. Returns how many numbers there are in total.
size_t carve(Weights& w, float* base) {
    size_t used = 0;
    auto take = [&](size_t n) { float* p = base ? base + used : nullptr; used += n; return p; };
    w.tok = take(V * WIDTH);
    w.pos = take(CONTEXT * WIDTH);
    for (Layer& l : w.layer) {
        l.ln1_w = take(WIDTH);          l.ln1_b = take(WIDTH);
        l.qkv_w = take(3 * WIDTH * WIDTH); l.qkv_b = take(3 * WIDTH);
        l.o_w = take(WIDTH * WIDTH);    l.o_b = take(WIDTH);
        l.ln2_w = take(WIDTH);          l.ln2_b = take(WIDTH);
        l.ff1_w = take(FF * WIDTH);     l.ff1_b = take(FF);
        l.ff2_w = take(WIDTH * FF);     l.ff2_b = take(WIDTH);
    }
    w.lnf_w = take(WIDTH); w.lnf_b = take(WIDTH);
    w.out_w = take(V * WIDTH); w.out_b = take(V);
    return used;
}

std::vector<float> params, grads, adam_m, adam_v;   // the weights, their gradients, AdamW's two running averages
Weights W, G;                                        // named views into params and grads

void make_weights(unsigned seed) {
    size_t n = carve(W, nullptr);
    params.assign(n, 0); grads.assign(n, 0); adam_m.assign(n, 0); adam_v.assign(n, 0);
    carve(W, params.data());
    carve(G, grads.data());
    // Start from small random numbers, as GPT-2 does. LayerNorm scales start at 1, every bias at 0.
    std::mt19937 rng(seed);
    std::normal_distribution<float> small(0.0f, 0.02f);
    for (float& p : params) p = small(rng);
    auto set = [](float* p, int count, float value) { for (int i = 0; i < count; i++) p[i] = value; };
    for (Layer& l : W.layer) {
        set(l.ln1_w, WIDTH, 1); set(l.ln1_b, WIDTH, 0); set(l.qkv_b, 3 * WIDTH, 0); set(l.o_b, WIDTH, 0);
        set(l.ln2_w, WIDTH, 1); set(l.ln2_b, WIDTH, 0); set(l.ff1_b, FF, 0); set(l.ff2_b, WIDTH, 0);
    }
    set(W.lnf_w, WIDTH, 1); set(W.lnf_b, WIDTH, 0); set(W.out_b, V, 0);
}

// ===== 4. The building blocks. Each has a forward half (compute) and a backward half (share out the blame). =====

// Linear layer: every output number is a weighted sum of the input numbers, plus a bias.
// in: N rows of IN numbers. w: OUT rows of IN weights. out: N rows of OUT numbers. Most of the work is here.
void linear_forward(float* out, const float* in, const float* w, const float* b, int N, int IN, int OUT) {
#pragma omp parallel for
    for (int n = 0; n < N; n++)
        for (int o = 0; o < OUT; o++) {
            const float* x = in + n * IN;
            const float* wo = w + o * IN;
            float s = b[o];
            for (int i = 0; i < IN; i++) s += x[i] * wo[i];
            out[n * OUT + o] = s;
        }
}

// Given d_out (how much the loss moves per output number), find d_in (per input number; overwritten)
// and add to dw and db (per weight). This is the chain rule, written out by hand.
void linear_backward(float* d_in, float* dw, float* db, const float* d_out, const float* in, const float* w,
                     int N, int IN, int OUT) {
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        float* dx = d_in + n * IN;
        for (int i = 0; i < IN; i++) dx[i] = 0;
        for (int o = 0; o < OUT; o++) {
            float g = d_out[n * OUT + o];
            const float* wo = w + o * IN;
            for (int i = 0; i < IN; i++) dx[i] += g * wo[i];
        }
    }
#pragma omp parallel for
    for (int o = 0; o < OUT; o++) {
        float* dwo = dw + o * IN;
        float sum = 0;
        for (int n = 0; n < N; n++) {
            float g = d_out[n * OUT + o];
            const float* x = in + n * IN;
            for (int i = 0; i < IN; i++) dwo[i] += g * x[i];
            sum += g;
        }
        db[o] += sum;
    }
}

// LayerNorm: shift and scale each row of 128 numbers to average 0 and spread 1, then apply learned scale w and shift b.
void layernorm_forward(float* out, float* mean, float* rstd, const float* x, const float* w, const float* b, int N) {
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const float* xr = x + n * WIDTH;
        float m = 0, var = 0;
        for (int c = 0; c < WIDTH; c++) m += xr[c];
        m /= WIDTH;
        for (int c = 0; c < WIDTH; c++) var += (xr[c] - m) * (xr[c] - m);
        float r = 1.0f / sqrtf(var / WIDTH + 1e-5f);
        for (int c = 0; c < WIDTH; c++) out[n * WIDTH + c] = (xr[c] - m) * r * w[c] + b[c];
        mean[n] = m;
        rstd[n] = r;
    }
}

// Note: ADDS to dx, because the running numbers also reach the loss directly (the "skip" path).
void layernorm_backward(float* dx, float* dw, float* db, const float* d_out, const float* x, const float* mean,
                        const float* rstd, const float* w, int N) {
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const float* g = d_out + n * WIDTH;
        const float* xr = x + n * WIDTH;
        float avg_d = 0, avg_dx = 0;
        for (int c = 0; c < WIDTH; c++) {
            float xhat = (xr[c] - mean[n]) * rstd[n];
            avg_d += g[c] * w[c];
            avg_dx += g[c] * w[c] * xhat;
        }
        avg_d /= WIDTH;
        avg_dx /= WIDTH;
        for (int c = 0; c < WIDTH; c++) {
            float xhat = (xr[c] - mean[n]) * rstd[n];
            dx[n * WIDTH + c] += rstd[n] * (g[c] * w[c] - avg_d - xhat * avg_dx);
        }
    }
#pragma omp parallel for
    for (int c = 0; c < WIDTH; c++)
        for (int n = 0; n < N; n++) {
            float g = d_out[n * WIDTH + c];
            dw[c] += g * (x[n * WIDTH + c] - mean[n]) * rstd[n];
            db[c] += g;
        }
}

// Attention: each character asks a question (query); every earlier character offers a label (key) and
// some content (value). Matching question to label gives a score; softmax turns the scores into shares that
// add up to 1; the character takes that share of each earlier character's content. Never later ones:
// it may not peek at the answer. qkv holds query, key and value side by side for every character.
void attention_forward(float* out, float* att, const float* qkv, int B, int T) {
    const float scale = 1.0f / sqrtf((float)HS);
#pragma omp parallel for
    for (int bh = 0; bh < B * HEADS; bh++) {
        int b = bh / HEADS, h = bh % HEADS;
        for (int t = 0; t < T; t++) {
            const float* q = qkv + (b * T + t) * 3 * WIDTH + h * HS;
            float* a = att + (bh * T + t) * T;   // this character's shares of attention
            float top = -1e30f;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* k = qkv + (b * T + t2) * 3 * WIDTH + WIDTH + h * HS;
                float s = 0;
                for (int i = 0; i < HS; i++) s += q[i] * k[i];
                a[t2] = s * scale;
                if (a[t2] > top) top = a[t2];
            }
            float sum = 0;
            for (int t2 = 0; t2 <= t; t2++) { a[t2] = expf(a[t2] - top); sum += a[t2]; }
            for (int t2 = 0; t2 <= t; t2++) a[t2] /= sum;
            float* o = out + (b * T + t) * WIDTH + h * HS;
            for (int i = 0; i < HS; i++) o[i] = 0;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* v = qkv + (b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS;
                for (int i = 0; i < HS; i++) o[i] += a[t2] * v[i];
            }
        }
    }
}

void attention_backward(float* d_qkv, const float* d_out, const float* qkv, const float* att, int B, int T) {
    const float scale = 1.0f / sqrtf((float)HS);
    for (int i = 0; i < B * T * 3 * WIDTH; i++) d_qkv[i] = 0;
#pragma omp parallel for
    for (int bh = 0; bh < B * HEADS; bh++) {
        int b = bh / HEADS, h = bh % HEADS;
        float d_share[CONTEXT];
        for (int t = 0; t < T; t++) {
            const float* a = att + (bh * T + t) * T;
            const float* g = d_out + (b * T + t) * WIDTH + h * HS;
            const float* q = qkv + (b * T + t) * 3 * WIDTH + h * HS;
            float* dq = d_qkv + (b * T + t) * 3 * WIDTH + h * HS;
            float avg = 0;   // back through "take a share of each value"
            for (int t2 = 0; t2 <= t; t2++) {
                const float* v = qkv + (b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS;
                float* dv = d_qkv + (b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS;
                float d = 0;
                for (int i = 0; i < HS; i++) { d += g[i] * v[i]; dv[i] += a[t2] * g[i]; }
                d_share[t2] = d;
                avg += a[t2] * d;
            }
            for (int t2 = 0; t2 <= t; t2++) {   // back through softmax, then through "match query to key"
                float d_score = a[t2] * (d_share[t2] - avg) * scale;
                const float* k = qkv + (b * T + t2) * 3 * WIDTH + WIDTH + h * HS;
                float* dk = d_qkv + (b * T + t2) * 3 * WIDTH + WIDTH + h * HS;
                for (int i = 0; i < HS; i++) { dq[i] += d_score * k[i]; dk[i] += d_score * q[i]; }
            }
        }
    }
}

// GELU: a smooth switch. Big positive numbers pass through, negative ones are mostly turned off.
void gelu_forward(float* out, const float* x, int count) {
#pragma omp parallel for
    for (int i = 0; i < count; i++) out[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678f));
}

void gelu_backward(float* d, const float* x, int count) {   // in place: d *= slope of GELU at x
#pragma omp parallel for
    for (int i = 0; i < count; i++) {
        float below = 0.5f * (1.0f + erff(x[i] * 0.70710678f));
        float bump = 0.39894228f * expf(-0.5f * x[i] * x[i]);
        d[i] *= below + x[i] * bump;
    }
}

// The loss: turn each row of scores into probabilities (softmax) and take -log(probability it gave the
// right next character). 0 = certain and right. ln(90) = 4.50 = guessing evenly among 90 characters.
double loss_of(const float* logits, const int* target, int N) {
    std::vector<double> each(N);
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const float* s = logits + n * V;
        float top = s[0];
        for (int j = 1; j < V; j++) if (s[j] > top) top = s[j];
        double sum = 0;
        for (int j = 0; j < V; j++) sum += exp((double)(s[j] - top));
        each[n] = log(sum) - (s[target[n]] - top);
    }
    double total = 0;
    for (double e : each) total += e;   // added in one fixed order, so every run gives exactly the same result
    return total / N;
}

// ===== 5. Forward pass: characters in, a score for every possible next character out =====
// Everything the backward pass will need is kept here.
constexpr int MAXN = ROWS * CONTEXT;   // most characters handled at once (2,048)
struct LayerActs {
    std::vector<float> x, ln1, ln1_mean, ln1_rstd, qkv, att, atty, x2, ln2, ln2_mean, ln2_rstd, ff_pre, ff_act;
};
LayerActs act[LAYERS];
std::vector<float> x_out, lnf, lnf_mean, lnf_rstd, logits, tmp;   // after the last layer, plus scratch
std::vector<float> d_x, d_ln, d_ff, d_atty, d_qkv, d_logits;      // scratch for the backward pass

void make_buffers() {
    auto size = [](std::vector<float>& v, int n) { v.assign(n, 0.0f); };
    for (LayerActs& a : act) {
        size(a.x, MAXN * WIDTH); size(a.ln1, MAXN * WIDTH); size(a.ln1_mean, MAXN); size(a.ln1_rstd, MAXN);
        size(a.qkv, MAXN * 3 * WIDTH); size(a.att, ROWS * HEADS * CONTEXT * CONTEXT); size(a.atty, MAXN * WIDTH);
        size(a.x2, MAXN * WIDTH); size(a.ln2, MAXN * WIDTH); size(a.ln2_mean, MAXN); size(a.ln2_rstd, MAXN);
        size(a.ff_pre, MAXN * FF); size(a.ff_act, MAXN * FF);
    }
    size(x_out, MAXN * WIDTH); size(lnf, MAXN * WIDTH); size(lnf_mean, MAXN); size(lnf_rstd, MAXN);
    size(logits, MAXN * V); size(tmp, MAXN * WIDTH);
    size(d_x, MAXN * WIDTH); size(d_ln, MAXN * WIDTH); size(d_ff, MAXN * FF); size(d_atty, MAXN * WIDTH);
    size(d_qkv, MAXN * 3 * WIDTH); size(d_logits, MAXN * V);
}

// in: B snippets of T characters. target: the character that really comes next at each place (or null).
double forward(const int* in, const int* target, int B, int T) {
    const int N = B * T;
    // 1. Each character becomes its row of the letters table plus the row for its place in the snippet.
    float* x = act[0].x.data();
    for (int n = 0; n < N; n++)
        for (int c = 0; c < WIDTH; c++)
            x[n * WIDTH + c] = W.tok[in[n] * WIDTH + c] + W.pos[(n % T) * WIDTH + c];
    // 2. The layers. Each one reads the running numbers and ADDS what it found to them.
    for (int l = 0; l < LAYERS; l++) {
        LayerActs& a = act[l];
        Layer& p = W.layer[l];
        float* next = l + 1 < LAYERS ? act[l + 1].x.data() : x_out.data();
        // attention: look back at earlier characters and gather what is useful
        layernorm_forward(a.ln1.data(), a.ln1_mean.data(), a.ln1_rstd.data(), a.x.data(), p.ln1_w, p.ln1_b, N);
        linear_forward(a.qkv.data(), a.ln1.data(), p.qkv_w, p.qkv_b, N, WIDTH, 3 * WIDTH);
        attention_forward(a.atty.data(), a.att.data(), a.qkv.data(), B, T);
        linear_forward(tmp.data(), a.atty.data(), p.o_w, p.o_b, N, WIDTH, WIDTH);
        for (int i = 0; i < N * WIDTH; i++) a.x2[i] = a.x[i] + tmp[i];
        // feed-forward: each character, on its own, works on what it gathered
        layernorm_forward(a.ln2.data(), a.ln2_mean.data(), a.ln2_rstd.data(), a.x2.data(), p.ln2_w, p.ln2_b, N);
        linear_forward(a.ff_pre.data(), a.ln2.data(), p.ff1_w, p.ff1_b, N, WIDTH, FF);
        gelu_forward(a.ff_act.data(), a.ff_pre.data(), N * FF);
        linear_forward(tmp.data(), a.ff_act.data(), p.ff2_w, p.ff2_b, N, FF, WIDTH);
        for (int i = 0; i < N * WIDTH; i++) next[i] = a.x2[i] + tmp[i];
    }
    // 3. Turn each character's final 128 numbers into one score per possible next character.
    layernorm_forward(lnf.data(), lnf_mean.data(), lnf_rstd.data(), x_out.data(), W.lnf_w, W.lnf_b, N);
    linear_forward(logits.data(), lnf.data(), W.out_w, W.out_b, N, WIDTH, V);
    return target ? loss_of(logits.data(), target, N) : 0.0;
}

// ===== 6. Backward pass: how much does each weight add to the loss? (PyTorch's loss.backward()) =====
// It walks the forward pass in reverse, handing each step's share of the blame to the step before it.
void backward(const int* in, const int* target, int B, int T) {
    const int N = B * T;
    for (float& g : grads) g = 0;
    // The loss's slope for each score is simply: probability it gave - (1 if it is the right character, else 0).
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const float* s = logits.data() + n * V;
        float* d = d_logits.data() + n * V;
        float top = s[0], sum = 0;
        for (int j = 1; j < V; j++) if (s[j] > top) top = s[j];
        for (int j = 0; j < V; j++) { d[j] = expf(s[j] - top); sum += d[j]; }
        for (int j = 0; j < V; j++) d[j] = (d[j] / sum - (j == target[n] ? 1.0f : 0.0f)) / N;
    }
    linear_backward(d_ln.data(), G.out_w, G.out_b, d_logits.data(), lnf.data(), W.out_w, N, WIDTH, V);
    for (float& g : d_x) g = 0;
    layernorm_backward(d_x.data(), G.lnf_w, G.lnf_b, d_ln.data(), x_out.data(), lnf_mean.data(), lnf_rstd.data(),
                       W.lnf_w, N);
    // d_x now holds the blame for the running numbers. Walk the layers from last to first.
    for (int l = LAYERS - 1; l >= 0; l--) {
        LayerActs& a = act[l];
        Layer& p = W.layer[l];
        Layer& g = G.layer[l];
        // back through the feed-forward
        linear_backward(d_ff.data(), g.ff2_w, g.ff2_b, d_x.data(), a.ff_act.data(), p.ff2_w, N, FF, WIDTH);
        gelu_backward(d_ff.data(), a.ff_pre.data(), N * FF);
        linear_backward(d_ln.data(), g.ff1_w, g.ff1_b, d_ff.data(), a.ln2.data(), p.ff1_w, N, WIDTH, FF);
        layernorm_backward(d_x.data(), g.ln2_w, g.ln2_b, d_ln.data(), a.x2.data(), a.ln2_mean.data(),
                           a.ln2_rstd.data(), p.ln2_w, N);
        // back through the attention
        linear_backward(d_atty.data(), g.o_w, g.o_b, d_x.data(), a.atty.data(), p.o_w, N, WIDTH, WIDTH);
        attention_backward(d_qkv.data(), d_atty.data(), a.qkv.data(), a.att.data(), B, T);
        linear_backward(d_ln.data(), g.qkv_w, g.qkv_b, d_qkv.data(), a.ln1.data(), p.qkv_w, N, WIDTH, 3 * WIDTH);
        layernorm_backward(d_x.data(), g.ln1_w, g.ln1_b, d_ln.data(), a.x.data(), a.ln1_mean.data(),
                           a.ln1_rstd.data(), p.ln1_w, N);
    }
    // finally the letters table and the positions table
    for (int n = 0; n < N; n++)
        for (int c = 0; c < WIDTH; c++) {
            G.tok[in[n] * WIDTH + c] += d_x[n * WIDTH + c];
            G.pos[(n % T) * WIDTH + c] += d_x[n * WIDTH + c];
        }
}

// ===== 7. The update: nudge every weight against its gradient (AdamW) =====
float clip_gradients(float limit) {   // if the total gradient is huge, shrink it so one step can't wreck the model
    double sum = 0;
    const int n = (int)grads.size();
#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < n; i++) sum += (double)grads[i] * grads[i];
    float norm = (float)sqrt(sum);
    if (norm > limit)
        for (float& g : grads) g *= limit / norm;
    return norm;
}

// AdamW keeps two running averages per weight: of its gradient (which way to go) and of the gradient squared
// (how jumpy it is). Each weight steps by "which way / how jumpy", times the learning rate. Weight decay pulls
// every weight slightly towards zero.
void adamw(int step, float rate) {   // step counts from 1
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, decay = 0.01f;
    const float fix1 = 1 - powf(b1, (float)step), fix2 = 1 - powf(b2, (float)step);   // the averages start at 0
    const int n = (int)params.size();
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        adam_m[i] = b1 * adam_m[i] + (1 - b1) * grads[i];
        adam_v[i] = b2 * adam_v[i] + (1 - b2) * grads[i] * grads[i];
        params[i] -= rate * ((adam_m[i] / fix1) / (sqrtf(adam_v[i] / fix2) + eps) + decay * params[i]);
    }
}

float learning_rate(int step, int steps) {   // ramp up for 100 steps, then ease down to a tenth along a cosine
    if (step < WARMUP) return PEAK_RATE * (step + 1) / WARMUP;
    float progress = (float)(step - WARMUP) / (float)(steps > WARMUP ? steps - WARMUP : 1);
    return PEAK_RATE / 10 + 0.5f * (PEAK_RATE - PEAK_RATE / 10) * (1 + cosf(3.14159265f * progress));
}

// ===== 8. Writing: pick the next character, add it, repeat =====
// temperature < 1 makes it pick likely characters more often; > 1 makes it more adventurous.
void write_text(std::vector<int> text, int count, float temperature, std::mt19937& pen) {
    for (int k = 0; k < count; k++) {
        int T = (int)text.size() < CONTEXT ? (int)text.size() : CONTEXT;   // it can only look back 64 characters
        forward(text.data() + text.size() - T, nullptr, 1, T);
        const float* s = logits.data() + (T - 1) * V;   // scores for what comes after the last character
        std::vector<double> chance(V);
        float top = s[0];
        for (int j = 1; j < V; j++) if (s[j] > top) top = s[j];
        for (int j = 0; j < V; j++) chance[j] = exp((s[j] - top) / temperature);
        int next = std::discrete_distribution<int>(chance.begin(), chance.end())(pen);
        text.push_back(next);
        putchar(chars[next]);
        if (chars[next] < 0x80) fflush(stdout);   // show it now (but don't split a curly quote's bytes)
    }
    fflush(stdout);
}

// ===== 9. Saving and loading =====
void save_model() {
    FILE* f = fopen(MODEL_FILE, "wb");
    if (!f) return;
    fwrite("TGPT", 1, 4, f);
    fwrite(&V, sizeof V, 1, f);
    fwrite(chars, 1, V, f);
    fwrite(params.data(), sizeof(float), params.size(), f);
    fclose(f);
}

void load_model() {
    FILE* f = fopen(MODEL_FILE, "rb");
    char magic[4];
    if (!f || fread(magic, 1, 4, f) != 4 || fread(&V, sizeof V, 1, f) != 1 || V < 1 || V > 256) {
        printf("no trained model in %s yet: run  tiny_gpt train <book.txt>  first\n", MODEL_FILE);
        exit(1);
    }
    fread(chars, 1, V, f);
    for (int b = 0; b < 256; b++) id_of[b] = -1;
    for (int i = 0; i < V; i++) id_of[chars[i]] = i;
    make_weights(0);
    fread(params.data(), sizeof(float), params.size(), f);
    fclose(f);
}

// ===== 10. Training =====
std::string commas(long long n) {   // 1022938 -> "1,022,938"
    std::string s = std::to_string(n);
    for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(i, ",");
    return s;
}

void make_batch(std::vector<int>& in, std::vector<int>& target, const int* starts) {
    for (int r = 0; r < ROWS; r++)
        for (int t = 0; t < CONTEXT; t++) {
            in[r * CONTEXT + t] = book[starts[r] + t];
            target[r * CONTEXT + t] = book[starts[r] + t + 1];   // the answer: the character one place later
        }
}

void train(const char* path, int steps) {
    read_book(path);
    const int split = (int)(book.size() * 0.9);   // learn from the first 90%; the last 10% is never trained on
    make_weights(1234);
    make_buffers();
    printf("Text: %s characters, %d different ones. Learning from the first 90%%, testing on the last 10%%.\n",
           commas(book.size()).c_str(), V);
    printf("Model: %d layers, %d heads, width %d, looks back %d characters = %s weights.\n", LAYERS, HEADS, WIDTH,
           CONTEXT, commas(params.size()).c_str());
    printf("Each step reads %d snippets of %d characters. Loss = how surprised it is by each next character\n"
           "(%.2f = blind guessing, lower is better).\n\n", ROWS, CONTEXT, log((double)V));

    std::vector<int> in(MAXN), target(MAXN), starts(ROWS);
    std::mt19937 dice(42), pen(61);   // dice picks the snippets; pen makes the choices when it writes
    std::uniform_int_distribution<int> anywhere(0, split - CONTEXT - 1);
    // The test snippets are fixed, so every check measures the same thing.
    std::vector<int> test_starts(4 * ROWS);
    for (int i = 0; i < (int)test_starts.size(); i++)
        test_starts[i] = split + (int)((long long)i * ((int)book.size() - split - CONTEXT - 1) / test_starts.size());
    auto test_loss = [&]() {
        double sum = 0;
        for (int k = 0; k < 4; k++) {
            make_batch(in, target, test_starts.data() + k * ROWS);
            sum += forward(in.data(), target.data(), ROWS, CONTEXT);
        }
        return sum / 4;
    };
    auto show_writing = [&](int step) {
        printf("\n--- what it writes after %d steps ---\n", step);
        for (int k = 0; k < 5; k++) putchar(chars[book[k]]);   write_text({book.begin(), book.begin() + 5}, 200, 0.6f, pen);   // start from the text's first 5 characters
        printf("\n-------------------------------------\n\n");
        fflush(stdout);   // show it at once, also when the deck reads the output through a pipe
    };

    show_writing(0);
    printf("  step   loss on text it learns from   loss on text it never saw   time\n");
    fflush(stdout);
    auto began = std::chrono::steady_clock::now();
    double recent = 0;
    int recent_steps = 0;
    for (int step = 0; step < steps; step++) {
        for (int& s : starts) s = anywhere(dice);
        make_batch(in, target, starts.data());
        double loss = forward(in.data(), target.data(), ROWS, CONTEXT);   // 1-2. guess, and measure the loss
        backward(in.data(), target.data(), ROWS, CONTEXT);                // 3. share out the blame
        clip_gradients(1.0f);                                             // 4. nudge: cap the total size first,
        adamw(step + 1, learning_rate(step, steps));                      //    then nudge every weight
        recent += loss;
        recent_steps++;
        int done = step + 1;
        if (done % 50 == 0 || done == steps) {
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            printf("%6d   %18.2f   %26.2f   %6.0f s\n", done, recent / recent_steps, test_loss(), seconds);
            fflush(stdout);
            recent = 0;
            recent_steps = 0;
            save_model();   // so stopping early (Ctrl+C) still leaves a usable model
        }
        if (done % 100 == 0 || done == steps) show_writing(done);   // every 100 steps: see what it writes now
    }
    printf("Saved to %s. Try:  tiny_gpt write \"Trane\" 400\n", MODEL_FILE);
}

void write(const char* prompt, int count, float temperature) {
    load_model();
    make_buffers();
    std::vector<int> text;
    for (const char* p = prompt; *p; p++)
        if (id_of[(unsigned char)*p] >= 0) text.push_back(id_of[(unsigned char)*p]);
    if (text.empty()) text.push_back(id_of['\n'] >= 0 ? id_of['\n'] : 0);
    std::mt19937 pen(std::random_device{}());
    printf("%s", prompt);
    write_text(text, count, temperature, pen);
    printf("\n");
}

// ===== 11. Check: does the backward pass tell the truth? =====
// For each part of the model: the backward pass says how fast the loss changes if we move the weights along
// their gradient. Measure it directly instead: move them a tiny bit each way and run the model again.
bool check() {
    V = 79;
    make_weights(1);
    make_buffers();
    const int B = 4, T = CONTEXT;
    std::mt19937 rng(3);
    std::vector<int> in(B * T), target(B * T);
    for (int i = 0; i < B * T; i++) { in[i] = rng() % V; target[i] = rng() % V; }
    forward(in.data(), target.data(), B, T);
    backward(in.data(), target.data(), B, T);
    struct Part { const char* name; float* w; float* g; int n; };
    Layer &w0 = W.layer[0], &g0 = G.layer[0], &w4 = W.layer[LAYERS - 1], &g4 = G.layer[LAYERS - 1];
    std::vector<Part> parts = {
        {"letters table", W.tok, G.tok, V * WIDTH},          {"positions table", W.pos, G.pos, CONTEXT * WIDTH},
        {"layer 1 norm 1 scale", w0.ln1_w, g0.ln1_w, WIDTH}, {"layer 1 norm 1 shift", w0.ln1_b, g0.ln1_b, WIDTH},
        {"layer 1 q,k,v", w0.qkv_w, g0.qkv_w, 3 * WIDTH * WIDTH}, {"layer 1 q,k,v bias", w0.qkv_b, g0.qkv_b, 3 * WIDTH},
        {"layer 1 o", w0.o_w, g0.o_w, WIDTH * WIDTH},        {"layer 1 o bias", w0.o_b, g0.o_b, WIDTH},
        {"layer 1 norm 2 scale", w0.ln2_w, g0.ln2_w, WIDTH}, {"layer 1 norm 2 shift", w0.ln2_b, g0.ln2_b, WIDTH},
        {"layer 1 ff 1", w0.ff1_w, g0.ff1_w, FF * WIDTH},    {"layer 1 ff 1 bias", w0.ff1_b, g0.ff1_b, FF},
        {"layer 1 ff 2", w0.ff2_w, g0.ff2_w, WIDTH * FF},    {"layer 1 ff 2 bias", w0.ff2_b, g0.ff2_b, WIDTH},
        {"layer 5 q,k,v", w4.qkv_w, g4.qkv_w, 3 * WIDTH * WIDTH}, {"layer 5 ff 2", w4.ff2_w, g4.ff2_w, WIDTH * FF},
        {"last norm scale", W.lnf_w, G.lnf_w, WIDTH},        {"output", W.out_w, G.out_w, V * WIDTH},
        {"output bias", W.out_b, G.out_b, V},
    };
    printf("%-22s %14s %14s %10s\n", "part", "backward pass", "measured", "differ");
    bool ok = true;
    for (Part& p : parts) {
        double length = 0;
        for (int i = 0; i < p.n; i++) length += (double)p.g[i] * p.g[i];
        length = sqrt(length);
        std::vector<float> keep(p.w, p.w + p.n);
        const double step = 1e-2;
        auto loss_at = [&](double amount) {
            for (int i = 0; i < p.n; i++) p.w[i] = keep[i] + (float)(amount * p.g[i] / length);
            return forward(in.data(), target.data(), B, T);
        };
        double measured = (loss_at(step) - loss_at(-step)) / (2 * step);
        for (int i = 0; i < p.n; i++) p.w[i] = keep[i];
        double differ = fabs(measured - length) / length;
        ok &= differ < 0.01;
        printf("%-22s %14.6f %14.6f %9.3f%%%s\n", p.name, length, measured, 100 * differ, differ < 0.01 ? "" : "  <-- WRONG");
    }
    printf(ok ? "\nAll parts agree: the backward pass is right.\n" : "\nSome parts disagree: the backward pass has a bug.\n");
    return ok;
}

// ===== 12. Main =====
int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);   // UTF-8
#endif
    std::string command = argc > 1 ? argv[1] : "";
    if (command == "train" && argc >= 3) train(argv[2], argc > 3 ? atoi(argv[3]) : 1000);
    else if (command == "write" && argc >= 3) write(argv[2], argc > 3 ? atoi(argv[3]) : 400, argc > 4 ? (float)atof(argv[4]) : 0.6f);
    else if (command == "check") return check() ? 0 : 1;
    else {
        printf("tiny_gpt train <book.txt> [steps]                     learn from a text file (default 1000 steps)\n"
               "tiny_gpt write \"<start>\" [characters] [temperature]   write with the trained model\n"
               "tiny_gpt check                                        prove the backward pass is right\n");
        return 1;
    }
    return 0;
}
