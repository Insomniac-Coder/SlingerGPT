// numbers.cpp - every number the slides show, taken from the demo's own code and model (writes numbers.json).
// It includes demo_cpp/tiny_gpt.cpp itself, replays the 1,000-step run exactly (same seeds), records snapshots
// along the way, and measures how far the replay ends from the weights saved in demo_cpp/tiny_gpt.bin
// (numbers about the finished model come from that saved file).
//   build + run: tools\make_numbers.cmd
#define main tiny_gpt_main
#include "../../demo_cpp/tiny_gpt.cpp"
#undef main
#include <algorithm>
#include <cstring>

static FILE* J;
static const char ANSWER = 's';
static const char* EX = "Trane Technologie";   // the running example; the right next character is 's'

std::string label(int id) {   // a character as JSON text; bytes of curly quotes etc. shown as <E2>
    unsigned char c = chars[id];
    if (c == '\n') return "\\n";
    if (c == '"') return "\\\"";
    if (c == '\\') return "\\\\";
    if (c < 0x80) return std::string(1, (char)c);
    char b[8];
    snprintf(b, sizeof b, "<%02X>", c);
    return b;
}
void arr(const float* p, int n, const char* f = "%.4f") {
    fputc('[', J);
    for (int i = 0; i < n; i++) { if (i) fputc(',', J); fprintf(J, f, p[i]); }
    fputc(']', J);
}
std::vector<int> example_ids() {
    std::vector<int> v;
    for (const char* p = EX; *p; p++) v.push_back(id_of[(unsigned char)*p]);
    return v;
}
std::vector<double> probs_last(int T, double temperature = 1.0) {
    const float* s = logits.data() + (T - 1) * V;
    double top = s[0];
    for (int j = 1; j < V; j++) top = std::max(top, (double)s[j]);
    std::vector<double> p(V);
    double sum = 0;
    for (int j = 0; j < V; j++) sum += p[j] = exp((s[j] - top) / temperature);
    for (double& x : p) x /= sum;
    return p;
}
void top_list(const std::vector<double>& p, int k) {
    std::vector<int> idx(V);
    for (int i = 0; i < V; i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
    fputc('[', J);
    for (int i = 0; i < k; i++) fprintf(J, "%s[\"%s\",%.5f]", i ? "," : "", label(idx[i]).c_str(), p[idx[i]]);
    fputc(']', J);
}
int rank_of(const std::vector<double>& p, int id) {
    int r = 1;
    for (int j = 0; j < V; j++) r += p[j] > p[id];
    return r;
}

// Everything about one model on the running example.
void model_section(const char* name) {
    auto ids = example_ids();
    const int T = (int)ids.size(), last = T - 1, ans = id_of[(unsigned char)ANSWER];
    forward(ids.data(), nullptr, 1, T);
    auto p = probs_last(T);
    fprintf(J, "\"%s\":{\"p_answer\":%.6f,\"loss_answer\":%.4f,\"rank_answer\":%d,\"top10\":", name, p[ans], -log(p[ans]),
            rank_of(p, ans));
    top_list(p, 10);
    // 1. letters table + positions table for the last character
    fprintf(J, ",\"embed\":{\"char\":\"%s\",\"place\":%d,\"letters_row_first8\":", label(ids[last]).c_str(), last);
    arr(W.tok + ids[last] * WIDTH, 8);
    fprintf(J, ",\"positions_row_first8\":");
    arr(W.pos + last * WIDTH, 8);
    fprintf(J, ",\"sum_first8\":");
    arr(act[0].x.data() + last * WIDTH, 8);
    fputc('}', J);
    // 2. LayerNorm (layer 1, before attention) on the last character
    {
        const float* x = act[0].x.data() + last * WIDTH;
        fprintf(J, ",\"layernorm\":{\"input_first8\":");
        arr(x, 8);
        fprintf(J, ",\"mean\":%.5f,\"spread\":%.5f,\"output_first8\":", act[0].ln1_mean[last], 1.0f / act[0].ln1_rstd[last]);
        arr(act[0].ln1.data() + last * WIDTH, 8);
        fprintf(J, ",\"scale_first8\":");
        arr(W.layer[0].ln1_w, 8);
        fprintf(J, ",\"shift_first8\":");
        arr(W.layer[0].ln1_b, 8);
        fputc('}', J);
    }
    // 3. attention at the last character: scores (query.key / sqrt 32) and shares, every layer and head
    fprintf(J, ",\"attention\":[");
    for (int l = 0; l < LAYERS; l++) {
        fprintf(J, "%s[", l ? "," : "");
        for (int h = 0; h < HEADS; h++) {
            const float* q = act[l].qkv.data() + last * 3 * WIDTH + h * HS;
            std::vector<float> score(T);
            for (int t2 = 0; t2 < T; t2++) {
                const float* k = act[l].qkv.data() + t2 * 3 * WIDTH + WIDTH + h * HS;
                float s = 0;
                for (int i = 0; i < HS; i++) s += q[i] * k[i];
                score[t2] = s / sqrtf((float)HS);
            }
            fprintf(J, "%s{\"scores\":", h ? "," : "");
            arr(score.data(), T, "%.3f");
            fprintf(J, ",\"shares\":");
            arr(act[l].att.data() + (h * T + last) * T, T, "%.4f");
            fputc('}', J);
        }
        fputc(']', J);
    }
    fputc(']', J);
    // 4. feed-forward: how many of the 512 middle numbers are switched on (GELU output > 0.1) per layer
    fprintf(J, ",\"ff_on_of_512\":[");
    for (int l = 0; l < LAYERS; l++) {
        int on = 0;
        for (int i = 0; i < FF; i++) on += act[l].ff_act[last * FF + i] > 0.1f;
        fprintf(J, "%s%d", l ? "," : "", on);
    }
    fprintf(J, "],\"ff_pre_first8_layer1\":");
    arr(act[0].ff_pre.data() + last * FF, 8);
    fprintf(J, ",\"ff_act_first8_layer1\":");
    arr(act[0].ff_act.data() + last * FF, 8);
    // 5. the score for the answer is a weighted sum of the last LayerNorm's 128 numbers
    fprintf(J, ",\"score_answer\":{\"inputs_first8\":");
    arr(lnf.data() + last * WIDTH, 8);
    fprintf(J, ",\"weights_first8\":");
    arr(W.out_w + ans * WIDTH, 8);
    fprintf(J, ",\"bias\":%.5f,\"total\":%.5f}", W.out_b[ans], logits[last * V + ans]);
    fprintf(J, ",\"all_scores_top10\":");
    {
        std::vector<int> idx(V);
        for (int i = 0; i < V; i++) idx[i] = i;
        const float* s = logits.data() + last * V;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });
        fputc('[', J);
        for (int i = 0; i < 10; i++) fprintf(J, "%s[\"%s\",%.4f]", i ? "," : "", label(idx[i]).c_str(), s[idx[i]]);
        fputc(']', J);
    }
    fputc('}', J);
}

int main() {
    J = fopen("numbers.json", "wb");
    read_book("../../data/hvac/trane_hvac.txt");
    const int split = (int)(book.size() * 0.9);
    make_weights(1234);
    make_buffers();
    auto ids = example_ids();
    const int ans = id_of[(unsigned char)ANSWER];
    fprintf(J, "{\"book\":{\"characters\":%zu,\"different\":%d,\"learn_from\":%d,\"never_seen\":%zu},\n", book.size(), V,
            split, book.size() - split);
    fprintf(J, "\"vocab\":[");
    for (int i = 0; i < V; i++) fprintf(J, "%s\"%s\"", i ? "," : "", label(i).c_str());
    fprintf(J, "],\n\"example\":{\"text\":\"%s\",\"answer\":\"%c\",\"answer_id\":%d,\"ids\":[", EX, ANSWER, ans);
    for (size_t i = 0; i < ids.size(); i++) fprintf(J, "%s%d", i ? "," : "", ids[i]);
    fprintf(J, "]},\n\"book_start_ids\":[");   // the first 64 characters as numbers (the first snippet of the book)
    for (int i = 0; i < 64; i++) fprintf(J, "%s%d", i ? "," : "", book[i]);
    const int L1 = 2 * WIDTH + 3 * WIDTH * WIDTH + 3 * WIDTH + WIDTH * WIDTH + WIDTH + 2 * WIDTH + FF * WIDTH + FF + WIDTH * FF + WIDTH;
    fprintf(J, "],\n\"weights\":{\"total\":%zu,\"letters_table\":%d,\"positions_table\":%d,\"per_layer\":%d,\"layers\":%d,"
               "\"last_norm\":%d,\"output\":%d,\"layer_parts\":{\"norm1\":%d,\"qkv\":%d,\"o\":%d,\"norm2\":%d,\"ff1\":%d,\"ff2\":%d}},\n",
            params.size(), V * WIDTH, CONTEXT * WIDTH, L1, LAYERS * L1, 2 * WIDTH, WIDTH * V + V, 2 * WIDTH,
            3 * WIDTH * WIDTH + 3 * WIDTH, WIDTH * WIDTH + WIDTH, 2 * WIDTH, FF * WIDTH + FF, WIDTH * FF + WIDTH);
    // multiply-adds per character (forward): every linear layer, plus attention at an average look-back of 32.5
    long long lin = LAYERS * (long long)(WIDTH * 3 * WIDTH + WIDTH * WIDTH + WIDTH * FF + FF * WIDTH) + WIDTH * V;
    long long att = LAYERS * (long long)HEADS * HS * 2 * (CONTEXT + 1) / 2;
    fprintf(J, "\"work\":{\"forward_multiply_adds_per_char\":%lld,\"step_multiply_adds_forward_plus_backward\":%lld},\n", lin + att,
            3 * (lin + att) * MAXN);

    fprintf(J, "\"models\":{");
    model_section("step0");

    // replay train() exactly: same seeds, same order of random draws
    std::vector<int> in(MAXN), target(MAXN), starts(ROWS);
    std::mt19937 dice(42);
    std::uniform_int_distribution<int> anywhere(0, split - CONTEXT - 1);
    const int steps = 1000;
    std::vector<float> loss_log, norm_log, rate_log;
    std::string snaps = "[";
    auto snapshot = [&](int done) {
        forward(ids.data(), nullptr, 1, (int)ids.size());
        auto p = probs_last((int)ids.size());
        char b[200];
        snprintf(b, sizeof b, "%s{\"step\":%d,\"p_answer\":%.5f,\"loss_answer\":%.4f,\"rank_answer\":%d}", done ? "," : "", done,
                 p[ans], -log(p[ans]), rank_of(p, ans));
        snaps += b;
    };
    snapshot(0);
    auto began = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; step++) {
        for (int& s : starts) s = anywhere(dice);
        make_batch(in, target, starts.data());
        double loss = forward(in.data(), target.data(), ROWS, CONTEXT);
        backward(in.data(), target.data(), ROWS, CONTEXT);
        float norm = clip_gradients(1.0f);
        float rate = learning_rate(step, steps);
        adamw(step + 1, rate);
        loss_log.push_back((float)loss);
        norm_log.push_back(norm);
        rate_log.push_back(rate);
        if ((step + 1) % 50 == 0) snapshot(step + 1);
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    snaps += "]";
    // The replay is a separate program, and /fp:fast lets each program order its sums its own way, so its weights can
    // differ from the saved ones in the last digits. Measure that, then use the saved model itself from here on.
    double max_diff = -1;
    if (FILE* f = fopen("../../demo_cpp/tiny_gpt.bin", "rb")) {
        std::vector<float> saved(params.size());
        fseek(f, 4 + 4 + V, SEEK_SET);
        if (fread(saved.data(), sizeof(float), saved.size(), f) == saved.size()) {
            max_diff = 0;
            for (size_t i = 0; i < saved.size(); i++) max_diff = std::max(max_diff, (double)fabs(saved[i] - params[i]));
            params = saved;
        }
        fclose(f);
    }
    fputc(',', J);
    model_section("step1000");
    fprintf(J, "},\n\"snapshots_every_50\":%s,\n\"train_loss_per_step\":", snaps.c_str());
    arr(loss_log.data(), steps, "%.3f");
    fprintf(J, ",\n\"gradient_size_per_step\":");
    arr(norm_log.data(), steps, "%.3f");
    int clipped = 0;
    for (float n : norm_log) clipped += n > 1.0f;
    fprintf(J, ",\n\"steps_clipped\":%d,\n\"learning_rate_per_step\":", clipped);
    arr(rate_log.data(), steps, "%.6f");
    fprintf(J, ",\n\"replay_seconds\":%.1f", seconds);

    // writing with temperature (trained model, running example)
    forward(ids.data(), nullptr, 1, (int)ids.size());
    fprintf(J, ",\n\"temperature\":{");
    const double temps[] = {0.5, 0.8, 1.0, 1.2};
    for (int k = 0; k < 4; k++) {
        auto p = probs_last((int)ids.size(), temps[k]);
        fprintf(J, "%s\"%.1f\":", k ? "," : "", temps[k]);
        top_list(p, 8);
    }
    fputc('}', J);

    // the gradient of one weight: the output bias for the answer, on the last character's loss alone
    {
        const int T = (int)ids.size();
        forward(ids.data(), nullptr, 1, T);
        double p0 = probs_last(T)[ans], loss0 = -log(p0);
        float keep = W.out_b[ans];
        fprintf(J, ",\n\"one_weight\":{\"weight\":\"output bias for %c\",\"value\":%.5f,\"p\":%.5f,\"loss\":%.5f,\"gradient\":%.5f,\"nudges\":[",
                ANSWER, keep, p0, loss0, p0 - 1);
        const float moves[] = {-0.5f, -0.1f, 0.1f, 0.5f};
        for (int k = 0; k < 4; k++) {
            W.out_b[ans] = keep + moves[k];
            forward(ids.data(), nullptr, 1, T);
            double p = probs_last(T)[ans];
            fprintf(J, "%s{\"move\":%.1f,\"p\":%.5f,\"loss\":%.5f}", k ? "," : "", moves[k], p, -log(p));
        }
        W.out_b[ans] = keep;
        forward(ids.data(), nullptr, 1, T);
        // first link of the backward pass: score slope = probability - 1 for the right character, probability otherwise;
        // then each output weight's gradient = that slope x the input it multiplied
        auto p = probs_last(T);
        fprintf(J, "],\"score_slopes_top5\":[");
        std::vector<int> idx(V);
        for (int i = 0; i < V; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
        for (int i = 0; i < 5; i++)
            fprintf(J, "%s[\"%s\",%.5f]", i ? "," : "", label(idx[i]).c_str(), p[idx[i]] - (idx[i] == ans ? 1.0 : 0.0));
        fprintf(J, "],\"output_weight_gradients_first4_for_answer\":[");
        for (int i = 0; i < 4; i++) fprintf(J, "%s%.5f", i ? "," : "", (p[ans] - 1) * lnf[(T - 1) * WIDTH + i]);
        fprintf(J, "]}");
    }

    fprintf(J, ",\n\"replay_largest_weight_difference_from_saved\":%.3g,\n\"step1000_numbers_from\":\"demo_cpp/tiny_gpt.bin\"}\n", max_diff);
    fclose(J);
    printf("numbers.json written; replay's largest weight difference from the saved model %.3g; %d of %d steps clipped; %.0f s\n",
           max_diff, clipped, steps, seconds);
    return max_diff < 0 ? 1 : 0;
}
