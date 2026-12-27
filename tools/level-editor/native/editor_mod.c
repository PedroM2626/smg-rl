/* The level editor's mod code: sets Mario's numbers and, for Play, starts the game in the edited stage.
   The editor writes the settings into its copy of this library, in the space `settings` keeps for them:
     stage NAME SCENARIO
     number FIELD INDEX VALUE        (VALUE with six decimals)
   Built without a C runtime; see build-mod.bat. */
#include <stdint.h>
#include <luma.h>

int _fltused = 0;

static const LumaCore* core = 0;
static const LumaMod* self_mod = 0;
static const LumaFunction *fn_change_stage, *fn_create_file, *fn_load_file, *fn_save_busy, *fn_stage_name, *fn_swing, *fn_constant;

#define SETTINGS_ROOM 65536
__declspec(dllexport) struct { char mark[16]; char text[SETTINGS_ROOM]; char end[16]; } settings = {"@LEVEL-SETTINGS", "", "@SETTINGS-END"};

static char stage[64];
static int32_t scenario = 1;
static int phase = 0; /* 0 wait for the title, 1 making a save, 2 loading it, 3 in the stage, 4 nothing to start */
static uint64_t frames = 0;

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\r'; }
static const char* word(const char* p, const char* end, char* out, int most) {
    int n = 0;
    while (p < end && is_space(*p)) p++;
    while (p < end && !is_space(*p) && *p != '\n') { if (n < most - 1) out[n++] = *p; p++; }
    out[n] = 0;
    return p;
}
static int same(const char* a, const char* b) {
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}
static double number(const char* s) {
    double value = 0, place = 0.1;
    int negative = *s == '-';
    if (negative) s++;
    while (*s >= '0' && *s <= '9') value = value * 10 + (*s++ - '0');
    if (*s == '.') for (s++; *s >= '0' && *s <= '9'; s++, place *= 0.1) value += (*s - '0') * place;
    return negative ? -value : value;
}

static void read_settings(void) {
    const char *p = settings.text, *end = p;
    while (end < settings.text + SETTINGS_ROOM && *end) end++;
    while (p < end) {
        char kind[16], a[64], b[32], c[32];
        p = word(p, end, kind, sizeof(kind));
        if (same(kind, "stage")) {
            p = word(p, end, stage, sizeof(stage));
            p = word(p, end, b, sizeof(b));
            scenario = (int32_t)number(b);
        } else if (same(kind, "number")) {
            p = word(p, end, a, sizeof(a));
            p = word(p, end, b, sizeof(b));
            p = word(p, end, c, sizeof(c));
            int32_t mario = 0, index = (int32_t)number(b);
            const char* name = a;
            float value = (float)number(c);
            uint8_t done = 0;
            void* args[5] = {0, &mario, (void*)&name, &index, &value};
            fn_constant->invoke(args, &done);
            if (!done) core->log(self_mod, "level editor: the game refused a number of Mario's");
        }
        while (p < end && *p != '\n') p++;
        p++;
    }
}

static int busy(void) {
    uint8_t result = 1;
    fn_save_busy->invoke(0, &result);
    return result;
}

static int32_t on_frame(LumaCall* call, void* user) {
    (void)call; (void)user;
    frames++;
    if (phase == 4) return 0;
    const char* now = 0;
    fn_stage_name->invoke(0, &now);
    int32_t slot = 1;
    uint8_t yes = 1;
    if (phase == 0 && now && now[0] && !same(now, "Boot") && frames >= 30) {
        void* args[2] = {0, &slot};
        fn_create_file->invoke(args, 0);
        phase = 1;
    } else if (phase == 1 && !busy()) {
        void* args[3] = {0, &slot, &yes};
        fn_load_file->invoke(args, 0);
        phase = 2;
    } else if (phase == 2 && !busy()) {
        const char* name = stage;
        void* args[3] = {0, (void*)&name, &scenario};
        fn_change_stage->invoke(args, 0);
        phase = 3;
    } else if (phase == 3 && now && same(now, stage)) {
        void* args[2] = {0, &yes}; /* a new save has no spin yet */
        fn_swing->invoke(args, 0);
    }
    return 0;
}

static int32_t start(const LumaCore* given, const LumaMod* mod) {
    core = given;
    self_mod = mod;
    read_settings();
    if (!stage[0]) phase = 4;
    return 0;
}

static const LumaImport imports[] = {
    LUMA_FUNCTION(fn_change_stage, "MR::requestChangeStageInGameMoving", "void(const char *, s32)"),
    LUMA_FUNCTION(fn_create_file, "GameSequenceFunction::startCreateUserFileSequence", "void(int)"),
    LUMA_FUNCTION(fn_load_file, "GameSequenceFunction::startGameDataLoadSequence", "void(int, bool)"),
    LUMA_FUNCTION(fn_save_busy, "GameSequenceFunction::isActiveSaveDataHandleSequence", "bool()"),
    LUMA_FUNCTION(fn_stage_name, "MR::getCurrentStageName", "const char *()"),
    LUMA_FUNCTION(fn_swing, "MR::setPlayerSwingPermission", "void(bool)"),
    LUMA_FUNCTION(fn_constant, "setMarioConstant", "bool(s32, const char *, s32, f32)"),
    LUMA_HOOK_ON("GameSystem::update", "void()", LUMA_AFTER, on_frame),
};

__declspec(dllexport) const LumaModInfo luma_mod = {
    sizeof(LumaModInfo), LUMA_API, imports, sizeof(imports) / sizeof(imports[0]), start, 0, 0, 0, 0, 0, 0, 0, 0, 0};
