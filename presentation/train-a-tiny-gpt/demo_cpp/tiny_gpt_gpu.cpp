// tiny_gpt_gpu.cpp - the same tiny GPT, trained on the graphics chip (OpenCL).
//
// It includes tiny_gpt.cpp, so the model, the maths, the seeds, the files and the printed output are the same. Only
// the heavy part moves: the forward pass, the backward pass, clipping and AdamW run as small GPU programs
// ("kernels") that the graphics driver compiles when the program starts. Nothing extra to install: OpenCL comes with
// the Intel, AMD and NVIDIA graphics drivers. The numbers are added in a different order on the GPU, so the losses
// match the processor version to about 2 decimals but the writing samples come out different.
//
//   build:   build.cmd
//   train:   tiny_gpt_gpu train ..\data\hvac\trane_hvac.txt 1000
//   write:   tiny_gpt_gpu write "Trane" 400
//   check:   tiny_gpt_gpu check      (the GPU's results against the processor's, on the same numbers)
//   device:  tiny_gpt_gpu device     (which graphics chip it would use; TINY_GPT_DEVICE=<part of a name> picks one)
#define main tiny_gpt_cpu_main
#include "tiny_gpt.cpp"
#undef main
#include <algorithm>
#include <cstdint>
#include <map>

// ===== 1. OpenCL, loaded from the graphics driver at run time (no SDK needed to build) =====
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryA(const char* name);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void* module, const char* name);
typedef void* cl_id;   // every OpenCL handle (platform, device, buffer, kernel ...) is a pointer
typedef int cl_int;
typedef unsigned int cl_uint;
typedef unsigned long long cl_ulong;
#define CL_FN(ret, name, args) typedef ret(__stdcall* name##_t) args; static name##_t name;
CL_FN(cl_int, clGetPlatformIDs, (cl_uint, cl_id*, cl_uint*))
CL_FN(cl_int, clGetPlatformInfo, (cl_id, cl_uint, size_t, void*, size_t*))
CL_FN(cl_int, clGetDeviceIDs, (cl_id, cl_ulong, cl_uint, cl_id*, cl_uint*))
CL_FN(cl_int, clGetDeviceInfo, (cl_id, cl_uint, size_t, void*, size_t*))
CL_FN(cl_id, clCreateContext, (const intptr_t*, cl_uint, const cl_id*, void*, void*, cl_int*))
CL_FN(cl_id, clCreateCommandQueue, (cl_id, cl_id, cl_ulong, cl_int*))
CL_FN(cl_id, clCreateBuffer, (cl_id, cl_ulong, size_t, void*, cl_int*))
CL_FN(cl_id, clCreateProgramWithSource, (cl_id, cl_uint, const char**, const size_t*, cl_int*))
CL_FN(cl_int, clBuildProgram, (cl_id, cl_uint, const cl_id*, const char*, void*, void*))
CL_FN(cl_int, clGetProgramBuildInfo, (cl_id, cl_id, cl_uint, size_t, void*, size_t*))
CL_FN(cl_id, clCreateKernel, (cl_id, const char*, cl_int*))
CL_FN(cl_int, clSetKernelArg, (cl_id, cl_uint, size_t, const void*))
CL_FN(cl_int, clEnqueueNDRangeKernel, (cl_id, cl_id, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_id*, cl_id*))
CL_FN(cl_int, clEnqueueWriteBuffer, (cl_id, cl_id, cl_uint, size_t, size_t, const void*, cl_uint, const cl_id*, cl_id*))
CL_FN(cl_int, clEnqueueReadBuffer, (cl_id, cl_id, cl_uint, size_t, size_t, void*, cl_uint, const cl_id*, cl_id*))
CL_FN(cl_int, clEnqueueFillBuffer, (cl_id, cl_id, const void*, size_t, size_t, size_t, cl_uint, const cl_id*, cl_id*))
CL_FN(cl_int, clFinish, (cl_id))

static void need(bool good, const char* what) {
    if (!good) { printf("Graphics chip problem: %s\n", what); fflush(stdout); exit(1); }
}
static void need(cl_int err, const char* what) {
    if (err) { printf("Graphics chip problem: %s (OpenCL error %d)\n", what, err); fflush(stdout); exit(1); }
}

// ===== 2. The GPU programs (OpenCL C). One work item usually makes one output number. =====
static const char* KERNELS = R"CL(
#define BM 64
#define BN 64
#define BK 16
// Weighted sums for every layer, forward and backward: C[m][n] (+)= sum over k of A(m,k) * B(k,n) (+ bias[n]).
// A(m,k) = A[ao + m*sam + k*sak] and B(k,n) = B[bo + k*sbk + n*sbn]: the strides let one program read either matrix
// the right way round. A work group of 16 x 16 work items makes a 64 x 64 block of C, each work item 4 x 4 of it:
// tiles of A and B are copied into the chip's fast local memory, and every number read is used 4 times from there.
// Each output still adds its products in order of k, as the processor does.
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void gemm(__global float* C, int co, int ldc, __global const float* A, int ao, int sam, int sak,
          __global const float* B, int bo, int sbk, int sbn, int M, int N, int K, int accumulate,
          __global const float* bias, int bias_o) {
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx;
    int n0 = get_group_id(0) * BN, m0 = get_group_id(1) * BM;
    __local float As[BK][BM + 4], Bs[BK][BN + 4];
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int r = 0; r < 4; r++) {
            int idx = tid + r * 256, mm, nn, kk;
            if (sak == 1) { mm = idx / BK; kk = idx % BK; } else { kk = idx / BM; mm = idx % BM; }   // read along memory
            As[kk][mm] = (m0 + mm < M && k0 + kk < K) ? A[ao + (m0 + mm) * sam + (k0 + kk) * sak] : 0.0f;
            if (sbk == 1) { nn = idx / BK; kk = idx % BK; } else { kk = idx / BN; nn = idx % BN; }
            Bs[kk][nn] = (n0 + nn < N && k0 + kk < K) ? B[bo + (k0 + kk) * sbk + (n0 + nn) * sbn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < BK; k++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) a[i] = As[k][ly + 16 * i];
            for (int j = 0; j < 4; j++) b[j] = Bs[k][lx + 16 * j];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int m = m0 + ly + 16 * i, n = n0 + lx + 16 * j;
            if (m < M && n < N) {
                float s = acc[i][j];
                if (bias_o >= 0) s += bias[bias_o + n];
                if (accumulate) s += C[co + m * ldc + n];
                C[co + m * ldc + n] = s;
            }
        }
}
__kernel void colsum(__global float* G, int go, __global const float* D, int N, int OUT) {   // bias gradients
    int o = get_global_id(0), n = 0;
    float s = 0.0f;
    for (; n + 8 <= N; n += 8) {   // fetch 8 at a time (the chip waits on memory less), still add them in order
        float v0 = D[n * OUT + o], v1 = D[(n + 1) * OUT + o], v2 = D[(n + 2) * OUT + o], v3 = D[(n + 3) * OUT + o];
        float v4 = D[(n + 4) * OUT + o], v5 = D[(n + 5) * OUT + o], v6 = D[(n + 6) * OUT + o], v7 = D[(n + 7) * OUT + o];
        s += v0; s += v1; s += v2; s += v3; s += v4; s += v5; s += v6; s += v7;
    }
    for (; n < N; n++) s += D[n * OUT + o];
    G[go + o] += s;
}
__kernel void embed_fwd(__global float* x, __global const int* in, __global const float* P, int tok_o, int pos_o, int T) {
    int c = get_global_id(0), n = get_global_id(1);
    x[n * WIDTH + c] = P[tok_o + in[n] * WIDTH + c] + P[pos_o + (n % T) * WIDTH + c];
}
__kernel void embed_bwd_tok(__global float* G, int tok_o, __global const float* dx, __global const int* in, int N) {
    int c = get_global_id(0), v = get_global_id(1);
    float s = 0.0f;
    for (int n = 0; n < N; n++) if (in[n] == v) s += dx[n * WIDTH + c];
    G[tok_o + v * WIDTH + c] += s;
}
__kernel void embed_bwd_pos(__global float* G, int pos_o, __global const float* dx, int B, int T) {
    int c = get_global_id(0), t = get_global_id(1);
    float s = 0.0f;
    for (int b = 0; b < B; b++) s += dx[(b * T + t) * WIDTH + c];
    G[pos_o + t * WIDTH + c] += s;
}
__kernel void ln_fwd(__global float* out, __global float* mean, __global float* rstd, __global const float* x,
                     __global const float* P, int w_o, int b_o) {
    int n = get_global_id(0);
    __global const float* xr = x + n * WIDTH;
    float m = 0.0f, var = 0.0f;
    for (int c = 0; c < WIDTH; c++) m += xr[c];
    m /= WIDTH;
    for (int c = 0; c < WIDTH; c++) var += (xr[c] - m) * (xr[c] - m);
    float r = 1.0f / sqrt(var / WIDTH + 1e-5f);
    for (int c = 0; c < WIDTH; c++) out[n * WIDTH + c] = (xr[c] - m) * r * P[w_o + c] + P[b_o + c];
    mean[n] = m;
    rstd[n] = r;
}
__kernel void ln_bwd_dx(__global float* dx, __global const float* g, __global const float* x, __global const float* mean,
                        __global const float* rstd, __global const float* P, int w_o) {
    int n = get_global_id(0);
    float avg_d = 0.0f, avg_dx = 0.0f;
    for (int c = 0; c < WIDTH; c++) {
        float xhat = (x[n * WIDTH + c] - mean[n]) * rstd[n];
        avg_d += g[n * WIDTH + c] * P[w_o + c];
        avg_dx += g[n * WIDTH + c] * P[w_o + c] * xhat;
    }
    avg_d /= WIDTH;
    avg_dx /= WIDTH;
    for (int c = 0; c < WIDTH; c++) {
        float xhat = (x[n * WIDTH + c] - mean[n]) * rstd[n];
        dx[n * WIDTH + c] += rstd[n] * (g[n * WIDTH + c] * P[w_o + c] - avg_d - xhat * avg_dx);
    }
}
__kernel void ln_bwd_w(__global float* G, int dw_o, int db_o, __global const float* g, __global const float* x,
                       __global const float* mean, __global const float* rstd, int N) {
    int c = get_global_id(0), n = 0;
    float sw = 0.0f, sb = 0.0f;
    for (; n + 4 <= N; n += 4) {   // fetch 4 rows at a time, still add them in order
        float g0 = g[n * WIDTH + c], g1 = g[(n + 1) * WIDTH + c], g2 = g[(n + 2) * WIDTH + c], g3 = g[(n + 3) * WIDTH + c];
        float x0 = x[n * WIDTH + c], x1 = x[(n + 1) * WIDTH + c], x2 = x[(n + 2) * WIDTH + c], x3 = x[(n + 3) * WIDTH + c];
        sw += g0 * (x0 - mean[n]) * rstd[n]; sb += g0;
        sw += g1 * (x1 - mean[n + 1]) * rstd[n + 1]; sb += g1;
        sw += g2 * (x2 - mean[n + 2]) * rstd[n + 2]; sb += g2;
        sw += g3 * (x3 - mean[n + 3]) * rstd[n + 3]; sb += g3;
    }
    for (; n < N; n++) {
        float gg = g[n * WIDTH + c];
        sw += gg * (x[n * WIDTH + c] - mean[n]) * rstd[n];
        sb += gg;
    }
    G[dw_o + c] += sw;
    G[db_o + c] += sb;
}
__kernel void att_fwd(__global float* out, __global float* att, __global const float* qkv, int T) {
    int t = get_global_id(0), bh = get_global_id(1), b = bh / HEADS, h = bh % HEADS;
    const float scale = 1.0f / sqrt((float)HS);
    __global const float* q = qkv + (b * T + t) * 3 * WIDTH + h * HS;
    __global float* a = att + (bh * T + t) * T;
    float top = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        __global const float* k = qkv + (b * T + t2) * 3 * WIDTH + WIDTH + h * HS;
        float s = 0.0f;
        for (int i = 0; i < HS; i++) s += q[i] * k[i];
        a[t2] = s * scale;
        top = fmax(top, a[t2]);
    }
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) { a[t2] = exp(a[t2] - top); sum += a[t2]; }
    for (int t2 = 0; t2 <= t; t2++) a[t2] /= sum;
    float o[HS];
    for (int i = 0; i < HS; i++) o[i] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        float w = a[t2];
        __global const float* v = qkv + (b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS;
        for (int i = 0; i < HS; i++) o[i] += w * v[i];
    }
    for (int i = 0; i < HS; i++) out[(b * T + t) * WIDTH + h * HS + i] = o[i];
}
// Backward through attention in two passes, so no two work items ever add into the same number:
// 1) per character t: the blame on its shares and scores (kept in dscore), and on its query
__kernel void att_bwd1(__global float* dqkv, __global float* dscore, __global const float* dout, __global const float* qkv,
                       __global const float* att, int T) {
    int t = get_global_id(0), bh = get_global_id(1), b = bh / HEADS, h = bh % HEADS;
    const float scale = 1.0f / sqrt((float)HS);
    __global const float* a = att + (bh * T + t) * T;
    __global const float* g = dout + (b * T + t) * WIDTH + h * HS;
    __global float* ds = dscore + (bh * T + t) * T;
    float avg = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        __global const float* v = qkv + (b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS;
        float d = 0.0f;
        for (int i = 0; i < HS; i++) d += g[i] * v[i];
        ds[t2] = d;
        avg += a[t2] * d;
    }
    float dq[HS];
    for (int i = 0; i < HS; i++) dq[i] = 0.0f;
    __global const float* q = qkv + (b * T + t) * 3 * WIDTH + h * HS;
    for (int t2 = 0; t2 <= t; t2++) {
        float d_score = a[t2] * (ds[t2] - avg) * scale;
        ds[t2] = d_score;
        __global const float* k = qkv + (b * T + t2) * 3 * WIDTH + WIDTH + h * HS;
        for (int i = 0; i < HS; i++) dq[i] += d_score * k[i];
    }
    for (int i = 0; i < HS; i++) dqkv[(b * T + t) * 3 * WIDTH + h * HS + i] = dq[i];
}
// 2) per earlier character t2: the blame on its key and value, gathered from every later character t
__kernel void att_bwd2(__global float* dqkv, __global const float* dscore, __global const float* dout, __global const float* qkv,
                       __global const float* att, int T) {
    int t2 = get_global_id(0), bh = get_global_id(1), b = bh / HEADS, h = bh % HEADS;
    float dk[HS], dv[HS];
    for (int i = 0; i < HS; i++) { dk[i] = 0.0f; dv[i] = 0.0f; }
    for (int t = t2; t < T; t++) {
        float ds = dscore[(bh * T + t) * T + t2], a = att[(bh * T + t) * T + t2];
        __global const float* q = qkv + (b * T + t) * 3 * WIDTH + h * HS;
        __global const float* g = dout + (b * T + t) * WIDTH + h * HS;
        for (int i = 0; i < HS; i++) { dk[i] += ds * q[i]; dv[i] += a * g[i]; }
    }
    for (int i = 0; i < HS; i++) {
        dqkv[(b * T + t2) * 3 * WIDTH + WIDTH + h * HS + i] = dk[i];
        dqkv[(b * T + t2) * 3 * WIDTH + 2 * WIDTH + h * HS + i] = dv[i];
    }
}
__kernel void gelu_fwd(__global float* out, __global const float* x) {
    int i = get_global_id(0);
    out[i] = 0.5f * x[i] * (1.0f + erf(x[i] * 0.70710678f));
}
__kernel void gelu_bwd(__global float* d, __global const float* x) {
    int i = get_global_id(0);
    float below = 0.5f * (1.0f + erf(x[i] * 0.70710678f));
    float bump = 0.39894228f * exp(-0.5f * x[i] * x[i]);
    d[i] *= below + x[i] * bump;
}
__kernel void vadd(__global float* out, __global const float* a, __global const float* b) {
    int i = get_global_id(0);
    out[i] = a[i] + b[i];
}
// Loss for each place, and the slope of the loss for each score (probability - 1 for the right character)
__kernel void loss_grad(__global float* loss, __global float* dlogits, __global const float* logits, __global const int* target,
                        int N, int V) {
    int n = get_global_id(0);
    __global const float* s = logits + n * V;
    float top = s[0];
    for (int j = 1; j < V; j++) top = fmax(top, s[j]);
    float sum = 0.0f;
    for (int j = 0; j < V; j++) sum += exp(s[j] - top);
    loss[n] = log(sum) - (s[target[n]] - top);
    for (int j = 0; j < V; j++) dlogits[n * V + j] = (exp(s[j] - top) / sum - (j == target[n] ? 1.0f : 0.0f)) / N;
}
__kernel void sumsq(__global float* part, __global const float* G, int n) {   // the gradients' size, in 1,024 pieces
    int k = get_global_id(0), step = get_global_size(0);
    float s = 0.0f;
    for (int i = k; i < n; i += step) s += G[i] * G[i];
    part[k] = s;
}
__kernel void adamw(__global float* P, __global const float* G, __global float* m, __global float* v, int n,
                    float rate, float scale, float fix1, float fix2) {
    int i = get_global_id(0);
    if (i >= n) return;
    const float b1 = 0.9f, b2 = 0.999f;
    float g = G[i] * scale;   // scale < 1 when clipping shrinks the gradients
    m[i] = b1 * m[i] + (1.0f - b1) * g;
    v[i] = b2 * v[i] + (1.0f - b2) * g * g;
    P[i] -= rate * ((m[i] / fix1) / (sqrt(v[i] / fix2) + 1e-8f) + 0.01f * P[i]);
}
)CL";

// ===== 3. Talking to the chip =====
struct Gpu {
    cl_id device = nullptr, ctx = nullptr, queue = nullptr, program = nullptr;
    std::string name;
    std::map<std::string, cl_id> kernels;
    cl_id P, Gr, Mm, Vv, part, loss, in, target;   // weights, gradients, AdamW's two averages, scratch
    struct LayerBufs { cl_id x, ln1, ln1_mean, ln1_rstd, qkv, att, atty, x2, ln2, ln2_mean, ln2_rstd, ff_pre, ff_act; } layer[LAYERS];
    cl_id x_out, lnf, lnf_mean, lnf_rstd, logits, tmp, d_x, d_ln, d_ff, d_atty, d_qkv, d_logits, dscore;
} gpu;
constexpr int PARTS = 1024;   // pieces of the gradient-size sum

static std::string info_text(bool platform, cl_id obj, cl_uint key) {
    char buf[512] = {};
    if (platform) clGetPlatformInfo(obj, key, sizeof buf - 1, buf, nullptr);
    else clGetDeviceInfo(obj, key, sizeof buf - 1, buf, nullptr);
    return buf;
}

// Pick a graphics chip: an Intel one first (the laptop's own), else the first GPU found; TINY_GPT_DEVICE overrides.
void gpu_pick() {
    void* lib = LoadLibraryA("OpenCL.dll");
    need(lib != nullptr, "OpenCL.dll not found: update the graphics driver");
#define LOAD(fn) fn = (fn##_t)GetProcAddress(lib, #fn); need(fn != nullptr, "the graphics driver's OpenCL is too old (" #fn ")");
    LOAD(clGetPlatformIDs) LOAD(clGetPlatformInfo) LOAD(clGetDeviceIDs) LOAD(clGetDeviceInfo) LOAD(clCreateContext)
    LOAD(clCreateCommandQueue) LOAD(clCreateBuffer) LOAD(clCreateProgramWithSource) LOAD(clBuildProgram)
    LOAD(clGetProgramBuildInfo) LOAD(clCreateKernel) LOAD(clSetKernelArg) LOAD(clEnqueueNDRangeKernel)
    LOAD(clEnqueueWriteBuffer) LOAD(clEnqueueReadBuffer) LOAD(clEnqueueFillBuffer) LOAD(clFinish)
    cl_uint np = 0;
    clGetPlatformIDs(0, nullptr, &np);
    need(np > 0, "no OpenCL graphics driver found");
    std::vector<cl_id> plats(np);
    clGetPlatformIDs(np, plats.data(), nullptr);
    const char* want = getenv("TINY_GPT_DEVICE");
    int best = -1;
    for (cl_id p : plats) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, 4 /* GPU */, 0, nullptr, &nd) || nd == 0) continue;
        std::vector<cl_id> devs(nd);
        clGetDeviceIDs(p, 4, nd, devs.data(), nullptr);
        for (cl_id d : devs) {
            std::string name = info_text(false, d, 0x102B);
            int score = want ? (name.find(want) != std::string::npos ? 3 : 0) : name.find("Intel") != std::string::npos ? 2 : 1;
            if (score > best && score > 0) { best = score; gpu.device = d; gpu.name = name; }
        }
    }
    need(gpu.device != nullptr, want ? "no graphics chip matches TINY_GPT_DEVICE" : "no graphics chip with OpenCL found");
}

static cl_id kernel(const char* name) {
    auto it = gpu.kernels.find(name);
    if (it != gpu.kernels.end()) return it->second;
    cl_int err;
    cl_id k = clCreateKernel(gpu.program, name, &err);
    need(err, name);
    return gpu.kernels[name] = k;
}
static void arg(cl_id k, cl_uint i, cl_id m) { clSetKernelArg(k, i, sizeof m, &m); }
static void arg(cl_id k, cl_uint i, int v) { clSetKernelArg(k, i, sizeof v, &v); }
static void arg(cl_id k, cl_uint i, float v) { clSetKernelArg(k, i, sizeof v, &v); }
// Run a kernel over a gx (x gy) grid of work items; lx, ly = work-group size (0 = let the driver choose)
static bool profiling = false;                 // "profile" command: time every kernel (waits after each one)
static std::map<std::string, std::pair<double, int>> kernel_time;
template <typename... A>
static void launch(const char* name, size_t gx, size_t gy, size_t lx, size_t ly, A... args) {
    cl_id k = kernel(name);
    cl_uint i = 0;
    (arg(k, i++, args), ...);
    size_t g[2] = {gx, gy ? gy : 1}, l[2] = {lx, ly ? ly : 1};
    auto t0 = std::chrono::steady_clock::now();
    need(clEnqueueNDRangeKernel(gpu.queue, k, gy ? 2 : 1, nullptr, g, lx ? l : nullptr, 0, nullptr, nullptr), name);
    if (profiling) {
        clFinish(gpu.queue);
        auto& e = kernel_time[name];
        e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        e.second++;
    }
}
static cl_id buffer(size_t floats) {
    cl_int err;
    cl_id b = clCreateBuffer(gpu.ctx, 1 /* read-write */, floats * 4, nullptr, &err);
    need(err, "out of graphics memory");
    return b;
}
static void upload(cl_id b, const void* src, size_t bytes) { need(clEnqueueWriteBuffer(gpu.queue, b, 1, 0, bytes, src, 0, nullptr, nullptr), "upload"); }
static void download(cl_id b, void* dst, size_t bytes) { need(clEnqueueReadBuffer(gpu.queue, b, 1, 0, bytes, dst, 0, nullptr, nullptr), "download"); }
static void zero(cl_id b, size_t floats) {
    float z = 0;
    need(clEnqueueFillBuffer(gpu.queue, b, &z, sizeof z, 0, floats * 4, 0, nullptr, nullptr), "zero");
}
static int off(const float* p) { return (int)(p - W.tok); }   // where a weight sits in the one long list (W.tok is first)

// Start the chip: compile the kernels for it, make every buffer, copy the weights over. Call after make_weights().
void gpu_start() {
    if (!gpu.device) gpu_pick();
    cl_int err;
    gpu.ctx = clCreateContext(nullptr, 1, &gpu.device, nullptr, nullptr, &err);
    need(err, "cannot open the graphics chip");
    gpu.queue = clCreateCommandQueue(gpu.ctx, gpu.device, 0, &err);
    need(err, "cannot make a command queue");
    gpu.program = clCreateProgramWithSource(gpu.ctx, 1, &KERNELS, nullptr, &err);
    need(err, "cannot load the kernels");
    char opts[200];
    snprintf(opts, sizeof opts, "-D WIDTH=%d -D HS=%d -D HEADS=%d", WIDTH, HS, HEADS);
    if (clBuildProgram(gpu.program, 1, &gpu.device, opts, nullptr, nullptr)) {
        static char log[20000];
        clGetProgramBuildInfo(gpu.program, gpu.device, 0x1183 /* build log */, sizeof log - 1, log, nullptr);
        printf("%s\n", log);
        need(false, "the kernels did not compile");
    }
    const size_t n = params.size();
    gpu.P = buffer(n); gpu.Gr = buffer(n); gpu.Mm = buffer(n); gpu.Vv = buffer(n);
    gpu.part = buffer(PARTS); gpu.loss = buffer(MAXN); gpu.in = buffer(MAXN); gpu.target = buffer(MAXN);
    for (auto& a : gpu.layer) {
        a.x = buffer(MAXN * WIDTH); a.ln1 = buffer(MAXN * WIDTH); a.ln1_mean = buffer(MAXN); a.ln1_rstd = buffer(MAXN);
        a.qkv = buffer(MAXN * 3 * WIDTH); a.att = buffer(ROWS * HEADS * CONTEXT * CONTEXT); a.atty = buffer(MAXN * WIDTH);
        a.x2 = buffer(MAXN * WIDTH); a.ln2 = buffer(MAXN * WIDTH); a.ln2_mean = buffer(MAXN); a.ln2_rstd = buffer(MAXN);
        a.ff_pre = buffer(MAXN * FF); a.ff_act = buffer(MAXN * FF);
    }
    gpu.x_out = buffer(MAXN * WIDTH); gpu.lnf = buffer(MAXN * WIDTH); gpu.lnf_mean = buffer(MAXN); gpu.lnf_rstd = buffer(MAXN);
    gpu.logits = buffer(MAXN * V); gpu.tmp = buffer(MAXN * WIDTH); gpu.d_x = buffer(MAXN * WIDTH); gpu.d_ln = buffer(MAXN * WIDTH);
    gpu.d_ff = buffer(MAXN * FF); gpu.d_atty = buffer(MAXN * WIDTH); gpu.d_qkv = buffer(MAXN * 3 * WIDTH);
    gpu.d_logits = buffer(MAXN * V); gpu.dscore = buffer(ROWS * HEADS * CONTEXT * CONTEXT);
    upload(gpu.P, params.data(), n * 4);
    zero(gpu.Gr, n); zero(gpu.Mm, n); zero(gpu.Vv, n);
    clFinish(gpu.queue);
}
static void weights_to_cpu() { download(gpu.P, params.data(), params.size() * 4); }

// ===== 4. Forward and backward on the chip: the same steps as forward() and backward() in tiny_gpt.cpp =====
static size_t up16(int x) { return (size_t)((x + 15) / 16 * 16); }
static size_t tiles(int x) { return (size_t)((x + 63) / 64 * 16); }   // gemm grid: 16 work items per 64 outputs
// out = in x w(transposed) + b
static void g_linear_fwd(cl_id out, cl_id in, const float* w, const float* b, int N, int IN, int OUT) {
    launch("gemm", tiles(OUT), tiles(N), 16, 16, out, 0, OUT, in, 0, IN, 1, gpu.P, off(w), 1, IN, N, OUT, IN, 0, gpu.P, off(b));
}
// d_in = d_out x w;  dw += d_out(transposed) x in;  db += column sums of d_out
static void g_linear_bwd(cl_id d_in, const float* w, const float* b, cl_id d_out, cl_id in, int N, int IN, int OUT) {
    launch("gemm", tiles(IN), tiles(N), 16, 16, d_in, 0, IN, d_out, 0, OUT, 1, gpu.P, off(w), IN, 1, N, IN, OUT, 0, gpu.P, -1);
    launch("gemm", tiles(IN), tiles(OUT), 16, 16, gpu.Gr, off(w), IN, d_out, 0, 1, OUT, in, 0, IN, 1, OUT, IN, N, 1, gpu.P, -1);
    launch("colsum", (size_t)OUT, 0, 0, 0, gpu.Gr, off(b), d_out, N, OUT);
}

// Upload B snippets of T characters (and their answers, if given) and run the model. With answers, it also
// computes each place's loss and the slopes the backward pass starts from.
static void g_forward(const int* in, const int* target, int B, int T) {
    const int N = B * T;
    upload(gpu.in, in, N * 4);
    launch("embed_fwd", WIDTH, N, 0, 0, gpu.layer[0].x, gpu.in, gpu.P, off(W.tok), off(W.pos), T);
    for (int l = 0; l < LAYERS; l++) {
        auto& a = gpu.layer[l];
        Layer& p = W.layer[l];
        cl_id next = l + 1 < LAYERS ? gpu.layer[l + 1].x : gpu.x_out;
        launch("ln_fwd", N, 0, 0, 0, a.ln1, a.ln1_mean, a.ln1_rstd, a.x, gpu.P, off(p.ln1_w), off(p.ln1_b));
        g_linear_fwd(a.qkv, a.ln1, p.qkv_w, p.qkv_b, N, WIDTH, 3 * WIDTH);
        launch("att_fwd", T, B * HEADS, 0, 0, a.atty, a.att, a.qkv, T);
        g_linear_fwd(gpu.tmp, a.atty, p.o_w, p.o_b, N, WIDTH, WIDTH);
        launch("vadd", N * WIDTH, 0, 0, 0, a.x2, a.x, gpu.tmp);
        launch("ln_fwd", N, 0, 0, 0, a.ln2, a.ln2_mean, a.ln2_rstd, a.x2, gpu.P, off(p.ln2_w), off(p.ln2_b));
        g_linear_fwd(a.ff_pre, a.ln2, p.ff1_w, p.ff1_b, N, WIDTH, FF);
        launch("gelu_fwd", N * FF, 0, 0, 0, a.ff_act, a.ff_pre);
        g_linear_fwd(gpu.tmp, a.ff_act, p.ff2_w, p.ff2_b, N, FF, WIDTH);
        launch("vadd", N * WIDTH, 0, 0, 0, next, a.x2, gpu.tmp);
    }
    launch("ln_fwd", N, 0, 0, 0, gpu.lnf, gpu.lnf_mean, gpu.lnf_rstd, gpu.x_out, gpu.P, off(W.lnf_w), off(W.lnf_b));
    g_linear_fwd(gpu.logits, gpu.lnf, W.out_w, W.out_b, N, WIDTH, V);
    if (target) {
        upload(gpu.target, target, N * 4);
        launch("loss_grad", N, 0, 0, 0, gpu.loss, gpu.d_logits, gpu.logits, gpu.target, N, V);
    }
}
static double g_loss(int N) {   // the average loss of the last forward pass with answers
    std::vector<float> each(N);
    download(gpu.loss, each.data(), N * 4);
    double total = 0;
    for (float e : each) total += e;
    return total / N;
}

static void g_backward(int B, int T) {
    const int N = B * T;
    zero(gpu.Gr, params.size());
    g_linear_bwd(gpu.d_ln, W.out_w, W.out_b, gpu.d_logits, gpu.lnf, N, WIDTH, V);
    zero(gpu.d_x, N * WIDTH);
    launch("ln_bwd_dx", N, 0, 0, 0, gpu.d_x, gpu.d_ln, gpu.x_out, gpu.lnf_mean, gpu.lnf_rstd, gpu.P, off(W.lnf_w));
    launch("ln_bwd_w", WIDTH, 0, 0, 0, gpu.Gr, off(W.lnf_w), off(W.lnf_b), gpu.d_ln, gpu.x_out, gpu.lnf_mean, gpu.lnf_rstd, N);
    for (int l = LAYERS - 1; l >= 0; l--) {
        auto& a = gpu.layer[l];
        Layer& p = W.layer[l];
        g_linear_bwd(gpu.d_ff, p.ff2_w, p.ff2_b, gpu.d_x, a.ff_act, N, FF, WIDTH);
        launch("gelu_bwd", N * FF, 0, 0, 0, gpu.d_ff, a.ff_pre);
        g_linear_bwd(gpu.d_ln, p.ff1_w, p.ff1_b, gpu.d_ff, a.ln2, N, WIDTH, FF);
        launch("ln_bwd_dx", N, 0, 0, 0, gpu.d_x, gpu.d_ln, a.x2, a.ln2_mean, a.ln2_rstd, gpu.P, off(p.ln2_w));
        launch("ln_bwd_w", WIDTH, 0, 0, 0, gpu.Gr, off(p.ln2_w), off(p.ln2_b), gpu.d_ln, a.x2, a.ln2_mean, a.ln2_rstd, N);
        g_linear_bwd(gpu.d_atty, p.o_w, p.o_b, gpu.d_x, a.atty, N, WIDTH, WIDTH);
        launch("att_bwd1", T, B * HEADS, 0, 0, gpu.d_qkv, gpu.dscore, gpu.d_atty, a.qkv, a.att, T);
        launch("att_bwd2", T, B * HEADS, 0, 0, gpu.d_qkv, gpu.dscore, gpu.d_atty, a.qkv, a.att, T);
        g_linear_bwd(gpu.d_ln, p.qkv_w, p.qkv_b, gpu.d_qkv, a.ln1, N, WIDTH, 3 * WIDTH);
        launch("ln_bwd_dx", N, 0, 0, 0, gpu.d_x, gpu.d_ln, a.x, a.ln1_mean, a.ln1_rstd, gpu.P, off(p.ln1_w));
        launch("ln_bwd_w", WIDTH, 0, 0, 0, gpu.Gr, off(p.ln1_w), off(p.ln1_b), gpu.d_ln, a.x, a.ln1_mean, a.ln1_rstd, N);
    }
    launch("embed_bwd_tok", WIDTH, V, 0, 0, gpu.Gr, off(W.tok), gpu.d_x, gpu.in, N);
    launch("embed_bwd_pos", WIDTH, T, 0, 0, gpu.Gr, off(W.pos), gpu.d_x, B, T);
}

// Clip (as clip_gradients) and nudge (as adamw), on the chip. Returns the gradients' size before clipping.
static float g_update(int step, float rate, float limit) {
    const int n = (int)params.size();
    launch("sumsq", PARTS, 0, 0, 0, gpu.part, gpu.Gr, n);
    std::vector<float> part(PARTS);
    download(gpu.part, part.data(), PARTS * 4);
    double sum = 0;
    for (float s : part) sum += s;
    float norm = (float)sqrt(sum);
    float scale = norm > limit ? limit / norm : 1.0f;
    const float fix1 = 1 - powf(0.9f, (float)step), fix2 = 1 - powf(0.999f, (float)step);
    launch("adamw", up16(n), 0, 0, 0, gpu.P, gpu.Gr, gpu.Mm, gpu.Vv, n, rate, scale, fix1, fix2);
    return norm;
}

// ===== 5. Writing on the chip: the same as write_text() in tiny_gpt.cpp, with the model run on the GPU =====
void g_write_text(std::vector<int> text, int count, float temperature, std::mt19937& pen) {
    std::vector<float> s(V);
    for (int k = 0; k < count; k++) {
        int T = (int)text.size() < CONTEXT ? (int)text.size() : CONTEXT;
        g_forward(text.data() + text.size() - T, nullptr, 1, T);
        need(clEnqueueReadBuffer(gpu.queue, gpu.logits, 1, (size_t)(T - 1) * V * 4, V * 4, s.data(), 0, nullptr, nullptr), "read the scores");
        std::vector<double> chance(V);
        float top = s[0];
        for (int j = 1; j < V; j++) if (s[j] > top) top = s[j];
        for (int j = 0; j < V; j++) chance[j] = exp((s[j] - top) / temperature);
        int next = std::discrete_distribution<int>(chance.begin(), chance.end())(pen);
        text.push_back(next);
        putchar(chars[next]);
        if (chars[next] < 0x80) fflush(stdout);
    }
    fflush(stdout);
}

// ===== 6. Training on the chip: train() from tiny_gpt.cpp, step for step =====
void g_train(const char* path, int steps) {
    read_book(path);
    const int split = (int)(book.size() * 0.9);
    make_weights(1234);
    gpu_start();
    printf("Running on the graphics chip: %s\n", gpu.name.c_str());
    printf("Text: %s characters, %d different ones. Learning from the first 90%%, testing on the last 10%%.\n",
           commas(book.size()).c_str(), V);
    printf("Model: %d layers, %d heads, width %d, looks back %d characters = %s weights.\n", LAYERS, HEADS, WIDTH,
           CONTEXT, commas(params.size()).c_str());
    printf("Each step reads %d snippets of %d characters. Loss = how surprised it is by each next character\n"
           "(%.2f = blind guessing, lower is better).\n\n", ROWS, CONTEXT, log((double)V));

    std::vector<int> in(MAXN), target(MAXN), starts(ROWS);
    std::mt19937 dice(42), pen(61);
    std::uniform_int_distribution<int> anywhere(0, split - CONTEXT - 1);
    std::vector<int> test_starts(4 * ROWS);
    for (int i = 0; i < (int)test_starts.size(); i++)
        test_starts[i] = split + (int)((long long)i * ((int)book.size() - split - CONTEXT - 1) / test_starts.size());
    auto test_loss = [&]() {
        double sum = 0;
        for (int k = 0; k < 4; k++) {
            make_batch(in, target, test_starts.data() + k * ROWS);
            g_forward(in.data(), target.data(), ROWS, CONTEXT);
            sum += g_loss(MAXN);
        }
        return sum / 4;
    };
    auto show_writing = [&](int step) {
        printf("\n--- what it writes after %d steps ---\n", step);
        for (int k = 0; k < 5; k++) putchar(chars[book[k]]);   g_write_text({book.begin(), book.begin() + 5}, 200, 0.6f, pen);   // start from the text's first 5 characters
        printf("\n-------------------------------------\n\n");
        fflush(stdout);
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
        g_forward(in.data(), target.data(), ROWS, CONTEXT);   // 1-2. guess, and measure the loss
        g_backward(ROWS, CONTEXT);                            // 3. share out the blame
        g_update(step + 1, learning_rate(step, steps), 1.0f); // 4. nudge: cap the total size, then nudge every weight
        recent += g_loss(MAXN);
        recent_steps++;
        int done = step + 1;
        if (done % 50 == 0 || done == steps) {
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            printf("%6d   %18.2f   %26.2f   %6.0f s\n", done, recent / recent_steps, test_loss(), seconds);
            fflush(stdout);
            recent = 0;
            recent_steps = 0;
            weights_to_cpu();
            save_model();
        }
        if (done % 100 == 0 || done == steps) show_writing(done);
    }
    printf("Saved to %s. Try:  tiny_gpt_gpu write \"Trane\" 400\n", MODEL_FILE);
}

void g_write(const char* prompt, int count, float temperature) {
    load_model();
    gpu_start();
    std::vector<int> text;
    for (const char* p = prompt; *p; p++)
        if (id_of[(unsigned char)*p] >= 0) text.push_back(id_of[(unsigned char)*p]);
    if (text.empty()) text.push_back(id_of['\n'] >= 0 ? id_of['\n'] : 0);
    std::mt19937 pen(std::random_device{}());
    printf("%s", prompt);
    g_write_text(text, count, temperature, pen);
    printf("\n");
}

// ===== 7. Check: the chip against the processor, on the same random model and the same characters =====
bool g_check() {
    V = 79;
    make_weights(1);
    make_buffers();
    const int B = 4, T = CONTEXT;
    std::mt19937 rng(3);
    std::vector<int> in(B * T), target(B * T);
    for (int i = 0; i < B * T; i++) { in[i] = rng() % V; target[i] = rng() % V; }
    gpu_start();
    printf("Graphics chip: %s\n\n", gpu.name.c_str());
    // the processor's answers
    double cpu_loss = forward(in.data(), target.data(), B, T);
    backward(in.data(), target.data(), B, T);
    std::vector<float> cpu_grads = grads;
    // the chip's answers
    g_forward(in.data(), target.data(), B, T);
    double gpu_loss = g_loss(B * T);
    g_backward(B, T);
    std::vector<float> gpu_grads(params.size());
    download(gpu.Gr, gpu_grads.data(), params.size() * 4);
    printf("loss: processor %.6f, graphics chip %.6f\n\n", cpu_loss, gpu_loss);
    // every part of the model: the biggest difference in its gradients, relative to the biggest gradient
    struct Part { const char* name; const float* w; int n; };
    std::vector<Part> parts = {{"letters table", W.tok, V * WIDTH}, {"positions table", W.pos, CONTEXT * WIDTH}};
    const char* names[] = {"norm 1 scale", "norm 1 shift", "q,k,v", "q,k,v bias", "o", "o bias", "norm 2 scale", "norm 2 shift", "ff 1", "ff 1 bias", "ff 2", "ff 2 bias"};
    static char labels[LAYERS][12][40];
    for (int l = 0; l < LAYERS; l++) {
        Layer& p = W.layer[l];
        const float* ptr[] = {p.ln1_w, p.ln1_b, p.qkv_w, p.qkv_b, p.o_w, p.o_b, p.ln2_w, p.ln2_b, p.ff1_w, p.ff1_b, p.ff2_w, p.ff2_b};
        int len[] = {WIDTH, WIDTH, 3 * WIDTH * WIDTH, 3 * WIDTH, WIDTH * WIDTH, WIDTH, WIDTH, WIDTH, FF * WIDTH, FF, WIDTH * FF, WIDTH};
        for (int k = 0; k < 12; k++) {
            snprintf(labels[l][k], 40, "layer %d %s", l + 1, names[k]);
            parts.push_back({labels[l][k], ptr[k], len[k]});
        }
    }
    parts.push_back({"last norm scale", W.lnf_w, WIDTH});
    parts.push_back({"last norm shift", W.lnf_b, WIDTH});
    parts.push_back({"output", W.out_w, V * WIDTH});
    parts.push_back({"output bias", W.out_b, V});
    printf("%-24s %14s %14s %10s\n", "part", "processor", "graphics chip", "differ");
    bool ok = fabs(cpu_loss - gpu_loss) < 1e-4;
    for (Part& p : parts) {
        int o = off(p.w);
        double big = 0, diff = 0, lc = 0, lg = 0;
        for (int i = 0; i < p.n; i++) {
            big = std::max(big, (double)fabs(cpu_grads[o + i]));
            diff = std::max(diff, (double)fabs(cpu_grads[o + i] - gpu_grads[o + i]));
            lc += (double)cpu_grads[o + i] * cpu_grads[o + i];
            lg += (double)gpu_grads[o + i] * gpu_grads[o + i];
        }
        double rel = big > 0 ? diff / big : diff;
        ok &= rel < 1e-3;
        printf("%-24s %14.6f %14.6f %9.4f%%%s\n", p.name, sqrt(lc), sqrt(lg), 100 * rel, rel < 1e-3 ? "" : "  <-- WRONG");
    }
    // one nudge on each side, then compare the weights
    clip_gradients(1.0f);
    adamw(1, 0.001f);
    g_update(1, 0.001f, 1.0f);
    std::vector<float> gpu_params(params.size());
    download(gpu.P, gpu_params.data(), params.size() * 4);
    // At step 1 AdamW moves every weight by about the learning rate times the sign of its gradient, so a weight whose
    // gradient is almost exactly 0 (under 1e-6) can move differently on the two sides from a rounding-sized difference.
    // Those are counted apart; every other weight must land within 1e-6 (0.1% of the 0.001 step).
    double worst = 0, worst_tiny = 0;
    int tiny = 0;
    for (size_t i = 0; i < params.size(); i++) {
        double d = fabs(gpu_params[i] - params[i]);
        if (fabs(cpu_grads[i]) < 1e-6) { tiny++; worst_tiny = std::max(worst_tiny, d); }
        else worst = std::max(worst, d);
    }
    ok &= worst < 1e-6;
    printf("\nafter one AdamW nudge, the biggest weight difference: %.2g (weights whose gradient is under 1e-6: %d, up to %.2g)\n",
           worst, tiny, worst_tiny);
    printf(ok ? "\nThe graphics chip agrees with the processor.\n" : "\nThe graphics chip disagrees with the processor: a kernel has a bug.\n");
    return ok;
}

// Where the time goes: 20 training steps with every kernel timed on its own.
void g_profile(const char* path) {
    read_book(path);
    make_weights(1234);
    gpu_start();
    std::vector<int> in(MAXN), target(MAXN), starts(ROWS);
    std::mt19937 dice(42);
    std::uniform_int_distribution<int> anywhere(0, (int)(book.size() * 0.9) - CONTEXT - 1);
    auto one_step = [&](int step) {
        for (int& s : starts) s = anywhere(dice);
        make_batch(in, target, starts.data());
        g_forward(in.data(), target.data(), ROWS, CONTEXT);
        g_backward(ROWS, CONTEXT);
        g_update(step + 1, learning_rate(step, 1000), 1.0f);
        g_loss(MAXN);
    };
    one_step(0);   // the first step also compiles and warms up
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 1; k <= 20; k++) one_step(k);
    double plain = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20;
    profiling = true;
    for (int k = 21; k <= 40; k++) one_step(k);
    std::vector<std::pair<double, std::string>> rows;
    double total = 0;
    for (auto& [name, e] : kernel_time) { rows.push_back({e.first / 20, name}); total += e.first / 20; }
    std::sort(rows.rbegin(), rows.rend());
    printf("%s: %.1f ms a step (kernels timed one by one: %.1f ms)\n", gpu.name.c_str(), plain * 1000, total * 1000);
    for (auto& [t, name] : rows) printf("  %-14s %7.2f ms a step  %5.1f%%  (%d calls)\n", name.c_str(), t * 1000, 100 * t / total, kernel_time[name].second / 20);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);   // UTF-8
#endif
    std::string command = argc > 1 ? argv[1] : "";
    if (command == "train" && argc >= 3) g_train(argv[2], argc > 3 ? atoi(argv[3]) : 1000);
    else if (command == "write" && argc >= 3) g_write(argv[2], argc > 3 ? atoi(argv[3]) : 400, argc > 4 ? (float)atof(argv[4]) : 0.6f);
    else if (command == "check") return g_check() ? 0 : 1;
    else if (command == "device") { gpu_pick(); printf("%s\n", gpu.name.c_str()); }
    else if (command == "profile" && argc >= 3) g_profile(argv[2]);
    else {
        printf("tiny_gpt_gpu train <book.txt> [steps]                     learn from a text file on the graphics chip\n"
               "tiny_gpt_gpu write \"<start>\" [characters] [temperature]   write with the trained model\n"
               "tiny_gpt_gpu check                                        the chip's results against the processor's\n"
               "tiny_gpt_gpu device                                       which graphics chip it uses\n");
        return 1;
    }
    return 0;
}
