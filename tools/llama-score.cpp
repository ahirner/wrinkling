// Teacher-forced scoring with llama.cpp: for every position of a replay's token sequence, the log-probability
// of the next token and the greedy argmax (llama.cpp applies Inkling's logit softcap and drops the padded vocab).
//   llama-score <model.gguf> <replay.json> <out.json>
// replay.json holds {"tokens": [...], ...} (scripts/replay-tokens.py); out.json gets {"logprob": [...], "argmax": [...]}
// with one entry per position but the last. Build with scripts/build-llama-score.sh.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

static std::vector<llama_token> parse_tokens(const std::string& json) {
  const size_t key = json.find("\"tokens\"");
  if (key == std::string::npos) { fprintf(stderr, "no \"tokens\" array\n"); exit(1); }
  std::vector<llama_token> ids;
  const char* p = json.c_str() + json.find('[', key) + 1;
  while (*p && *p != ']') {
    if (*p >= '0' && *p <= '9') { char* end; ids.push_back((llama_token)strtol(p, &end, 10)); p = end; }
    else ++p;
  }
  return ids;
}

int main(int argc, char** argv) {
  if (argc != 4) { fprintf(stderr, "usage: llama-score <model.gguf> <replay.json> <out.json>\n"); return 2; }
  llama_log_set([](ggml_log_level level, const char* text, void*) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
  llama_backend_init();
  const std::vector<llama_token> toks = parse_tokens(slurp(argv[2]));

  auto mp = llama_model_default_params(); mp.n_gpu_layers = 999;
  mp.progress_callback = [](float, void*) { return true; };
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
  const int n_batch = 512;
  auto cp = llama_context_default_params();
  cp.n_ctx = (uint32_t)(toks.size() + 64); cp.n_batch = n_batch; cp.n_ubatch = n_batch; cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) { fprintf(stderr, "cannot create context\n"); return 1; }
  const int n_vocab = 200058;  // Inkling's unpadded vocabulary, the width of llama.cpp's logits rows

  std::vector<float> logprob;
  std::vector<int> argmax;
  llama_batch b = llama_batch_init(n_batch, 0, 1);
  for (size_t i0 = 0; i0 < toks.size(); i0 += n_batch) {
    const int n = (int)std::min<size_t>(n_batch, toks.size() - i0);
    b.n_tokens = n;
    for (int j = 0; j < n; ++j) {
      b.token[j] = toks[i0 + j]; b.pos[j] = (llama_pos)(i0 + j);
      b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = true;
    }
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %zu\n", i0); return 1; }
    for (int j = 0; j < n && i0 + j + 1 < toks.size(); ++j) {
      const float* lg = llama_get_logits_ith(ctx, j);
      float mx = lg[0]; int am = 0;
      for (int v = 1; v < n_vocab; ++v) if (lg[v] > mx) { mx = lg[v]; am = v; }
      double se = 0; for (int v = 0; v < n_vocab; ++v) se += std::exp((double)lg[v] - mx);
      logprob.push_back((float)(lg[toks[i0 + j + 1]] - mx - std::log(se)));
      argmax.push_back(am);
    }
  }
  FILE* f = fopen(argv[3], "w");
  if (!f) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
  fputs("{\"logprob\":[", f);
  for (size_t i = 0; i < logprob.size(); ++i) fprintf(f, "%s%.5f", i ? "," : "", logprob[i]);
  fputs("],\"argmax\":[", f);
  for (size_t i = 0; i < argmax.size(); ++i) fprintf(f, "%s%d", i ? "," : "", argmax[i]);
  fputs("]}\n", f); fclose(f);
  llama_batch_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
  return 0;
}
