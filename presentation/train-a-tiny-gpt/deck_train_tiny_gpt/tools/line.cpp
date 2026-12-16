// line.cpp - the model's real guesses along the text's opening line, for the untrained model (step 0) and the
// trained one (demo_cpp/tiny_gpt.bin). Writes line.json. Run from demo_cpp:  ..\deck_train_tiny_gpt\tools\line.exe
#define main tiny_gpt_main
#include "../../demo_cpp/tiny_gpt.cpp"
#undef main
#include <algorithm>

static const char* LINE = "Trane Technologies plc is an American company domiciled in Irelan";   // 64 in + 1 answer: the opening of trane_hvac.txt

std::string label(int id) {
    unsigned char c = chars[id];
    if (c == '\n') return "\\n";
    if (c == '"') return "\\\"";
    if (c == '\\') return "\\\\";
    if (c < 0x80) return std::string(1, (char)c);
    char b[8];
    snprintf(b, sizeof b, "<%02X>", c);
    return b;
}

void guesses(FILE* J, const char* name) {
    std::vector<int> in, target;
    for (int i = 0; i < CONTEXT; i++) { in.push_back(id_of[(unsigned char)LINE[i]]); target.push_back(id_of[(unsigned char)LINE[i + 1]]); }
    double mean = forward(in.data(), target.data(), 1, CONTEXT);
    fprintf(J, "\"%s\":{\"mean_loss_64\":%.4f,\"places\":[", name, mean);
    for (int t = 0; t < CONTEXT; t++) {
        const float* s = logits.data() + t * V;
        double top = s[0], sum = 0;
        for (int j = 1; j < V; j++) top = std::max(top, (double)s[j]);
        std::vector<double> p(V);
        for (int j = 0; j < V; j++) sum += p[j] = exp(s[j] - top);
        for (double& x : p) x /= sum;
        std::vector<int> idx(V);
        for (int i = 0; i < V; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
        fprintf(J, "%s\n{\"in\":\"%s\",\"next\":\"%s\",\"p_next\":%.5f,\"loss\":%.4f,\"top5\":[", t ? "," : "", label(in[t]).c_str(),
                label(target[t]).c_str(), p[target[t]], -log(p[target[t]]));
        for (int k = 0; k < 5; k++) fprintf(J, "%s[\"%s\",%.5f]", k ? "," : "", label(idx[k]).c_str(), p[idx[k]]);
        fprintf(J, "]}");
    }
    fprintf(J, "]}");
}

int main() {
    FILE* J = fopen("../deck_train_tiny_gpt/tools/line.json", "wb");
    read_book("../data/hvac/trane_hvac.txt");
    make_weights(1234);   // exactly the weights train() starts from
    make_buffers();
    fprintf(J, "{\"line\":\"%s\",", LINE);
    guesses(J, "step0");
    load_model();         // the trained model, tiny_gpt.bin
    make_buffers();
    fputc(',', J);
    guesses(J, "step1000");
    // attention shares of the trained model over the running example: [layer][head][place][earlier place]
    const char* EX = "Trane Technologie";
    std::vector<int> ex;
    for (const char* p = EX; *p; p++) ex.push_back(id_of[(unsigned char)*p]);
    const int T = (int)ex.size();
    forward(ex.data(), nullptr, 1, T);
    fprintf(J, ",\n\"example\":\"%s\",\"example_attention\":[", EX);
    for (int l = 0; l < LAYERS; l++) {
        fprintf(J, "%s[", l ? "," : "");
        for (int h = 0; h < HEADS; h++) {
            fprintf(J, "%s[", h ? "," : "");
            for (int t = 0; t < T; t++) {
                fprintf(J, "%s[", t ? "," : "");
                for (int t2 = 0; t2 <= t; t2++) fprintf(J, "%s%.3f", t2 ? "," : "", act[l].att[(h * T + t) * T + t2]);
                fputc(']', J);
            }
            fputc(']', J);
        }
        fputc(']', J);
    }
    fprintf(J, "]}\n");
    fclose(J);
    printf("line.json written\n");
}
