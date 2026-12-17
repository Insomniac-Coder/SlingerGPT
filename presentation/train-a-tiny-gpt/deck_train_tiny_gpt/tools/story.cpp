// story.cpp - the numbers for the deck's story slides (5-13): the trained model (demo_cpp/tiny_gpt.bin) reading the
// running example "Trane Technologie", followed through every stage for its last character, the "e" at place 16.
// Writes story.json, once for the untrained model (step0) and once for the trained one (step1000). Run from demo_cpp:  ..\deck_train_tiny_gpt\tools\story.exe   (make_story.cmd does both)
#define main tiny_gpt_main
#include "../../demo_cpp/tiny_gpt.cpp"
#undef main

static const char* EX = "Trane Technologie";   // the answer is "s"
static FILE* J;
static void arr(const char* name, const float* v, int n, bool comma = true) {
    fprintf(J, "\"%s\":[", name);
    for (int i = 0; i < n; i++) fprintf(J, "%s%.5f", i ? "," : "", v[i]);
    fprintf(J, "]%s\n", comma ? "," : "");
}
// scores the model would give if it stopped here: the last LayerNorm and the 90 output sums applied to these numbers
static void stop_here(const char* name, const float* x, bool comma = true) {
    std::vector<float> ln(WIDTH), sc(V);
    float mean, rstd;
    layernorm_forward(ln.data(), &mean, &rstd, x, W.lnf_w, W.lnf_b, 1);
    linear_forward(sc.data(), ln.data(), W.out_w, W.out_b, 1, WIDTH, V);
    double top = sc[0], sum = 0;
    for (int j = 1; j < V; j++) top = std::max(top, (double)sc[j]);
    for (int j = 0; j < V; j++) sum += exp(sc[j] - top);
    std::vector<int> idx(V);
    for (int j = 0; j < V; j++) idx[j] = j;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    int s = id_of['s'], rank = 1;
    while (idx[rank - 1] != s) rank++;
    fprintf(J, "{\"stage\":\"%s\",\"p_s\":%.5f,\"rank_s\":%d,\"top3\":[", name, exp(sc[s] - top) / sum, rank);
    for (int k = 0; k < 3; k++) {
        unsigned char c = chars[idx[k]];
        fprintf(J, "%s[\"%s\",%.5f]", k ? "," : "", c == ' ' ? " " : c == '"' ? "\\\"" : std::string(1, (char)c).c_str(), exp(sc[idx[k]] - top) / sum);
    }
    fprintf(J, "]}%s\n", comma ? "," : "");
}

static void one_model(const char* key, bool last) {
    std::vector<int> in;
    for (const char* p = EX; *p; p++) in.push_back(id_of[(unsigned char)*p]);
    const int T = (int)in.size(), t = T - 1, H = 1;   // follow the last character; head 2 of layer 1 (index 1)
    forward(in.data(), nullptr, 1, T);
    fprintf(J, "\"%s\":{\"place\":%d,\"token\":%d,\n", key, t, in[t]);

    // slide 6: the start numbers = letters row + positions row
    fprintf(J, "\"start\":{"); arr("letters", W.tok + in[t] * WIDTH, 8); arr("positions", W.pos + t * WIDTH, 8);
    arr("sum", act[0].x.data() + t * WIDTH, 8, false); fprintf(J, "},\n");

    // slide 7: one weighted sum: the first number of the e's question in layer 1, head 2
    const Layer& L = W.layer[0];
    const int o = H * HS;   // output 32 of the 384 = the question's first number for head 2
    fprintf(J, "\"weighted_sum\":{\"what\":\"layer 1, head 2: the first of the 32 question numbers of the e\",");
    arr("tidied_inputs", act[0].ln1.data() + t * WIDTH, WIDTH);
    arr("weights", L.qkv_w + o * WIDTH, WIDTH);
    fprintf(J, "\"bias\":%.5f,\"result\":%.5f,\"start_numbers\":", L.qkv_b[o], act[0].qkv[t * 3 * WIDTH + o]);
    fprintf(J, "[");
    for (int i = 0; i < WIDTH; i++) fprintf(J, "%s%.5f", i ? "," : "", act[0].x[t * WIDTH + i]);
    fprintf(J, "]},\n");

    // slide 8: question, labels, match scores (layer 1, head 2)
    const float* q = act[0].qkv.data() + t * 3 * WIDTH + H * HS;
    fprintf(J, "\"look_back\":{"); arr("question", q, HS);
    fprintf(J, "\"labels\":[");
    for (int t2 = 0; t2 <= t; t2++) {
        fprintf(J, "%s[", t2 ? "," : "");
        const float* k = act[0].qkv.data() + t2 * 3 * WIDTH + WIDTH + H * HS;
        for (int i = 0; i < HS; i++) fprintf(J, "%s%.5f", i ? "," : "", k[i]);
        fprintf(J, "]");
    }
    fprintf(J, "],\n\"match\":[");
    for (int t2 = 0; t2 <= t; t2++) {
        const float* k = act[0].qkv.data() + t2 * 3 * WIDTH + WIDTH + H * HS;
        double s = 0; for (int i = 0; i < HS; i++) s += q[i] * k[i];
        fprintf(J, "%s%.5f", t2 ? "," : "", s);
    }
    fprintf(J, "],\n\"score\":[");
    for (int t2 = 0; t2 <= t; t2++) {
        const float* k = act[0].qkv.data() + t2 * 3 * WIDTH + WIDTH + H * HS;
        double s = 0; for (int i = 0; i < HS; i++) s += q[i] * k[i];
        fprintf(J, "%s%.5f", t2 ? "," : "", s / sqrt((double)HS));
    }
    fprintf(J, "],\n");
    // slide 9: shares (softmax of the scores), contents, and the mix
    const float* sh = act[0].att.data() + (H * T + t) * T;
    arr("shares", sh, t + 1);
    fprintf(J, "\"contents\":[");
    for (int t2 = 0; t2 <= t; t2++) {
        fprintf(J, "%s[", t2 ? "," : "");
        const float* v = act[0].qkv.data() + t2 * 3 * WIDTH + 2 * WIDTH + H * HS;
        for (int i = 0; i < HS; i++) fprintf(J, "%s%.5f", i ? "," : "", v[i]);
        fprintf(J, "]");
    }
    fprintf(J, "],\n");
    arr("mix", act[0].atty.data() + t * WIDTH + H * HS, HS, false);
    fprintf(J, "},\n");

    // slide 10: think (feed-forward) in layer 1, and the add-back
    std::vector<float> ff_out(WIDTH);
    linear_forward(ff_out.data(), act[0].ff_act.data() + t * FF, L.ff2_w, L.ff2_b, 1, FF, WIDTH);
    int on = 0; for (int i = 0; i < FF; i++) on += act[0].ff_act[t * FF + i] > 0.1f;
    fprintf(J, "\"think\":{\"switched_on_of_512\":%d,", on);
    arr("before_add", act[0].x2.data() + t * WIDTH, 8); arr("ff_out", ff_out.data(), 8);
    arr("after_add", act[1].x.data() + t * WIDTH, 8, false); fprintf(J, "},\n");

    // slide 11: the guess for "s" if the model stopped after each stage
    fprintf(J, "\"stages\":[\n");
    stop_here("start numbers", act[0].x.data() + t * WIDTH);
    for (int l = 0; l < LAYERS; l++) {
        char a[64], f[64];
        snprintf(a, sizeof a, "layer %d look back", l + 1);
        snprintf(f, sizeof f, "layer %d think", l + 1);
        stop_here(a, act[l].x2.data() + t * WIDTH);
        stop_here(f, (l + 1 < LAYERS ? act[l + 1].x.data() : x_out.data()) + t * WIDTH, l + 1 < LAYERS);
    }
    fprintf(J, "]}%s\n", last ? "" : ",");
}

int main() {
    read_book("../data/hvac/trane_hvac.txt");
    J = fopen("../deck_train_tiny_gpt/tools/story.json", "wb");
    fprintf(J, "{\"example\":\"%s\",\n", EX);
    make_weights(1234);   // the untrained model: exactly the weights training starts from
    make_buffers();
    one_model("step0", false);
    load_model();         // the trained model, tiny_gpt.bin
    make_buffers();
    one_model("step1000", true);
    fprintf(J, "}\n");
    fclose(J);
    printf("story.json written (step0 and step1000)\n");
}
