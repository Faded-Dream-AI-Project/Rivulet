/* chat-template builder tests (no model needed) */
#include "../src/rv_chat.h"
#include <stdio.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); failures++; } } while (0)

static void expect(rv_chat_template t, const char *system, const char *user,
                   const char *want) {
    char *got = NULL;
    CHECK(rv_chat_build(t, system, user, &got) == 0, "%s build", rv_chat_name(t));
    CHECK(got && strcmp(got, want) == 0, "%s prompt\n  got:  [%s]\n  want: [%s]",
          rv_chat_name(t), got ? got : "(null)", want);
    free(got);
}

int main(void) {
    rv_chat_template t;
    CHECK(rv_chat_parse("chatml", &t) == 0 && t == RV_CHAT_CHATML, "parse chatml");
    CHECK(rv_chat_parse("qwen2", &t) == 0 && t == RV_CHAT_CHATML, "alias qwen2");
    CHECK(rv_chat_parse("llama3", &t) == 0 && t == RV_CHAT_LLAMA3, "parse llama3");
    CHECK(rv_chat_parse("nope", &t) != 0, "unknown template rejected");

    expect(RV_CHAT_CHATML, NULL, "Hi",
           "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    expect(RV_CHAT_CHATML, "Be brief", "Hi",
           "<|im_start|>system\nBe brief<|im_end|>\n"
           "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");

    expect(RV_CHAT_LLAMA3, NULL, "Hi",
           "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
           "Hi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    expect(RV_CHAT_LLAMA3, "Be brief", "Hi",
           "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
           "Be brief<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
           "Hi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");

    expect(RV_CHAT_MISTRAL, NULL, "Hi", "<s>[INST] Hi [/INST]");
    expect(RV_CHAT_MISTRAL, "Be brief", "Hi",
           "<s>[INST] Be brief\n\nHi [/INST]");

    expect(RV_CHAT_GEMMA, NULL, "Hi",
           "<bos><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n");

    expect(RV_CHAT_PHI3, "Be brief", "Hi",
           "<|system|>\nBe brief<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\n");

    expect(RV_CHAT_ZEPHYR, NULL, "Hi",
           "<|user|>\nHi</s>\n<|assistant|>\n");

    expect(RV_CHAT_ALPACA, NULL, "Hi",
           "### Instruction:\nHi\n\n### Response:\n");

    const char *const *stops = rv_chat_stop_texts(RV_CHAT_LLAMA3);
    CHECK(stops && stops[0] && strcmp(stops[0], "<|eot_id|>") == 0, "llama3 stop");
    stops = rv_chat_stop_texts(RV_CHAT_CHATML);
    CHECK(stops && stops[0] && strcmp(stops[0], "<|im_end|>") == 0, "chatml stop");

    printf(failures ? "TEST_CHAT: %d FAILURES\n" : "TEST_CHAT: OK\n", failures);
    return failures ? 1 : 0;
}
