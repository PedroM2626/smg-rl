/* The level editor's mod code: sets Mario's numbers and, for Play, starts the game in the edited stage.
   The editor writes the settings into its copy of this library, in the space `settings` keeps for them:
     stage NAME SCENARIO [Luigi]
     number FIELD INDEX VALUE        (VALUE with six decimals)
   Built without a C runtime; see build-mod.bat. */
#include <stdint.h>
#include <luma.h>

int _fltused = 0;

static const LumaCore* core = 0;
static const LumaMod* self_mod = 0;
static const LumaFunction *fn_change_stage, *fn_create_file, *fn_load_file, *fn_save_busy, *fn_stage_name, *fn_swing, *fn_constant, *fn_clip_holder, *fn_base_matrix, *fn_shadow_matrix;

#define SETTINGS_ROOM 65536
__declspec(dllexport) struct { char mark[16]; char text[SETTINGS_ROOM]; char end[16]; } settings = {"@LEVEL-SETTINGS", "", "@SETTINGS-END"};

static char stage[64];
static int32_t scenario = 1;
static uint8_t mario = 1; /* who plays: Mario, or Luigi */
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
            p = word(p, end, c, sizeof(c));
            mario = !same(c, "Luigi");
        } else if (same(kind, "number")) {
            p = word(p, end, a, sizeof(a));
            p = word(p, end, b, sizeof(b));
            p = word(p, end, c, sizeof(c));
            int32_t who = 0, index = (int32_t)number(b);
            const char* name = a;
            float value = (float)number(c);
            uint8_t done = 0;
            void* args[5] = {0, &who, (void*)&name, &index, &value};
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
        void* args[3] = {0, &slot, &mario};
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

/* The game asks for this name right before it makes each placed object: the last one in the log is the one that
   closed the game, if one does. */
static int32_t on_object(LumaCall* call, void* user) {
    static const char lead[] = "level editor: placing ";
    static char last[64];
    char line[sizeof(lead) + 64];
    const char* name = *(const char**)call->args[1];
    int n = 0, k = 0;
    (void)user;
    if (phase != 3 || !name || same(name, last)) return 0;
    while (lead[n]) { line[n] = lead[n]; n++; }
    while (name[k] && k < 63) { last[k] = line[n++] = name[k]; k++; }
    last[k] = line[n] = 0;
    core->log(self_mod, line);
    return 0;
}

/* What stages of Galaxy 2 ask of Galaxy 1's engine that its own stages never do. Each closed the game. */

/* A flat shadow described by a table is given no matrix to stand on: it takes its object's. */
static int32_t on_flat_shadow(LumaCall* call, void* user) {
    void *matrix = 0, *shadow = *(void**)call->result, *actor = *(void**)call->args[1];
    void* of[1] = {actor}; /* the object itself, not where it is kept */
    void* args[2] = {shadow, &matrix};
    (void)user;
    if (!shadow || !actor) return 0;
    fn_base_matrix->invoke(of, &matrix);
    fn_shadow_matrix->invoke(args, 0);
    return 0;
}
/* A stage without clip areas has nothing that keeps them: no place is in one. */
static int32_t on_clip_area(LumaCall* call, void* user) {
    uint8_t there = 0;
    (void)user;
    fn_clip_holder->invoke(0, &there);
    if (there) return 0;
    *(uint8_t*)call->result = 0;
    return 1;
}
/* An object that waits for its appear switch and was given none appears at once; each such object is watched alone. */
static int32_t on_appear_switch(LumaCall* call, void* user) {
    (void)user;
    if (call->args[0]) return 0;
    *(uint8_t*)call->result = 1;
    return 1;
}
static int32_t on_find_watcher(LumaCall* call, void* user) {
    (void)user;
    if (*(void**)call->args[1]) return 0;
    *(void**)call->result = 0;
    return 1;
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
    LUMA_FUNCTION(fn_clip_holder, "MR::isExistClipAreaHolder", "bool()"),
    LUMA_FUNCTION(fn_base_matrix, "LiveActor::getBaseMtx", "MtxPtr() const"),
    LUMA_FUNCTION(fn_shadow_matrix, "ShadowVolumeFlatModel::setBaseMatrixPtr", "void(MtxPtr)"),
    LUMA_HOOK_ON("ActorShadow::createShadowVolumeFlatModelFromCSV", "ShadowVolumeFlatModel *(LiveActor *, const TableIter &)", LUMA_AFTER, on_flat_shadow),
    LUMA_HOOK_ON("MR::isInClipArea", "bool(const Vec3f &, f32)", LUMA_BEFORE, on_clip_area),
    LUMA_HOOK_ON("StageSwitchCtrl::isOnSwitchAppear", "bool() const", LUMA_BEFORE, on_appear_switch),
    LUMA_HOOK_ON("SwitchWatcherHolder::findSwitchWatcher", "SwitchWatcher *(const StageSwitchCtrl *)", LUMA_BEFORE, on_find_watcher),
    LUMA_HOOK_ON("GameSystem::update", "void()", LUMA_AFTER, on_frame),
    LUMA_HOOK_ON("MR::getJapaneseObjectName", "const char *(const char *)", LUMA_BEFORE, on_object),
};

__declspec(dllexport) const LumaModInfo luma_mod = {
    sizeof(LumaModInfo), LUMA_API, imports, sizeof(imports) / sizeof(imports[0]), start, 0, 0, 0, 0, 0, 0, 0, 0, 0};
