// Co-Pilot Data Collector — standalone X-Plane plugin.
//
// Records raw flight data (datarefs) at 2 Hz + instructor event marks, with
// epoch-millisecond timestamps for later alignment with on-site video/audio.
// Fully independent of the Co-Pilot Python project: no UDP, no Python, no AI.
//
// The instructor UI is a MODERN X-Plane window (XPLMCreateWindowEx) that
// AUTO-POPS-OUT into its own OS window (not on the students' view).
// Event marking is fully CLICK-BASED: a dropdown to pick the event type
// (list read from event_types.txt, editable) + 1-5 score buttons +
// Event Start/End. The plugin NEVER touches X-Plane's keyboard, so it cannot
// interfere with the sim's key handling.
//
// Output: <X-Plane>/CoPilotDataCollector/sessions/<session_id>/
//   states.jsonl, input_events.jsonl, instructor_marks.jsonl, manifest.json
//
// Requires XPLM300 SDK (modern windows / pop-out).

#define NOMINMAX
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if IBM
#include <direct.h>
#define MKDIR(path) ::_mkdir(path)
#else
#include <sys/stat.h>
#define MKDIR(path) ::mkdir(path, 0777)
#endif

#include "XPLMDataAccess.h"
#include "XPLMDisplay.h"
#include "XPLMGraphics.h"
#include "XPLMMenus.h"
#include "XPLMPlugin.h"
#include "XPLMProcessing.h"
#include "XPLMUtilities.h"

namespace {

const float kSampleInterval = 0.1f;   // 飞行循环 10 Hz：controls 每 tick 写，state 每 kStateEveryN 个 tick
const int kStateEveryN = 5;           // state 维持 2 Hz
const char* kCollectorDirName = "CoPilotDataCollector";
const int kMaxArrayRead = 8;

// ===================== dataref entry =====================
struct DataRef {
    std::string name;
    XPLMDataRef ref;
    XPLMDataTypeID types;
    bool is_array;
    bool track_events;
    bool has_last;
    double last_scalar;
    std::vector<float> last_array;
};

std::vector<DataRef> gDataRefs;
int gSkippedRefs = 0;

// ===================== recording state =====================
bool gRecording = false;
std::string gSessionId;
std::string gSessionDir;
std::ofstream gStatesF;
std::ofstream gEventsF;
std::ofstream gMarksF;
std::string gCurrentEvent;
int gPendingScore = -1;   // -1 = no score
long long gLastSampleMs = 0;
int gSampleCount = 0;

// ===================== control channels (xpc 动作空间) =====================
// 这 8 个是 xpc sendCTRL 可写的全部通道 + 停留刹，也是人类操纵杆写入的同一批 dataref。
// 记录到 controls.jsonl（10Hz，键用 xpc 工具名）+ 变化进 input_events.jsonl（工具词汇）。
struct ControlChannel {
    const char* tool;        // xpc 工具名（动作词汇）
    const char* dref;        // dataref（sendCTRL 写 / 人类操纵杆写）
    XPLMDataRef ref;
    bool is_int;             // gear 为 int
    bool is_array;           // 数组型 dataref（读第 0 个元素）
    double deadband;         // 变化死区：超过则记一条 input_events
    double last;
    bool has_last;
};
std::vector<ControlChannel> gControls;
std::ofstream gControlsF;
int gTickCtrl = 0;

// ===================== event types (editable via event_types.txt) =====================
struct EventType { std::string key; std::string label; };
std::vector<EventType> gEventTypes;
int gSelectedType = -1;
bool gDropdownOpen = false;
const int kDropdownItemH = 22;
const int kDropdownMaxVisible = 12;

const char* kDefaultEventTypes =
"engine_failure|发动机故障\n"
"engine_fire|发动机失火\n"
"system_fault|系统失效\n"
"avionics_failure|航电失效\n"
"weather_windshear|天气/风切变\n"
"traffic_tcas_ra|交通避让RA\n"
"go_around|复飞\n"
"bird_strike|鸟击\n"
"runway_incursion|跑道入侵\n"
"cabin_emergency|客舱紧急\n"
"medical|机上医疗\n"
"other|其他\n";

// ===================== UI =====================
XPLMWindowID gWindow = nullptr;
bool gWantPopout = false;
XPLMMenuID gMenu = nullptr;
int gMenuItem = 0;

struct Btn { int x, y, w, h; std::string label; int act; int extra; };
enum { ACT_START = 1, ACT_STOP, ACT_EVENT_START, ACT_EVENT_END, ACT_SCORE, ACT_SCORE_CLEAR };
std::vector<Btn> gButtons;

// selector (dropdown trigger) rect, local coords
const int kSel[4] = { 10, 94, 460, 24 };

// ===================== default dataref list（飞行状态 + 离散系统事件；控制通道在 gControls） =====================
const char* kDefaultDataRefs =
"sim/flightmodel/position/theta\n"
"sim/flightmodel/position/phi\n"
"sim/flightmodel/position/psi\n"
"sim/flightmodel/position/elevation\n"
"sim/flightmodel/position/latitude\n"
"sim/flightmodel/position/longitude\n"
"sim/cockpit2/gauges/indicators/airspeed_kts_pilot\n"
"sim/cockpit2/gauges/indicators/ground_speed_kt\n"
"sim/cockpit2/gauges/indicators/vvi_fpm_pilot\n"
"sim/cockpit2/gauges/indicators/altitude_ft_pilot\n"
"sim/cockpit2/gauges/indicators/heading_AHARS_deg_mag_pilot\n"
"sim/cockpit2/gauges/indicators/g_force\n"
"sim/flightmodel2/gear/gear_deploy_ratio\n"
"sim/flightmodel2/controls/pitch_trim_ratio\n"
"sim/flightmodel2/controls/roll_trim_ratio\n"
"sim/flightmodel2/controls/yaw_trim_ratio\n"
"sim/cockpit2/engine/indicators/engine_speed_rpm[0]\n"
"sim/cockpit2/engine/indicators/EGT_deg_C[0]\n"
"sim/cockpit2/engine/indicators/fuel_flow_kg_sec[0]\n"
"sim/cockpit2/engine/indicators/manifold_pressure_in_hg[0]\n"
"sim/cockpit2/fuel/fuel_quantity\n"
"sim/cockpit2/electrical/bus_voltage[0]\n"
"sim/weather/aircraft/wind_speed_kt\n"
"sim/weather/aircraft/wind_direction_degt\n"
"sim/weather/aircraft/temp_le_c\n"
"sim/time/total_running_time_sec\n"
"sim/cockpit2/autopilot/autopilot_mode event\n"
"sim/cockpit2/autopilot/autopilot_state event\n"
"sim/cockpit2/autopilot/heading_mag event\n"
"sim/cockpit2/autopilot/altitude_reference event\n"
"sim/cockpit2/radios/frequencies/com1 event\n"
"sim/cockpit2/radios/frequencies/com2 event\n"
"sim/cockpit2/radios/frequencies/nav1 event\n"
"sim/cockpit2/radios/transponder_code event\n"
"sim/cockpit2/switches/beacon_on event\n"
"sim/cockpit2/switches/strobe_lights_on event\n"
"sim/cockpit2/switches/landing_lights_on event\n"
"sim/cockpit2/switches/taxi_light_on event\n"
"sim/cockpit2/switches/nav_lights_on event\n"
"sim/cockpit2/electrical/battery_on[0] event\n"
"sim/cockpit2/electrical/generator_on[0] event\n";

// ===================== helpers =====================

long long epoch_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string num_str(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return std::string(buf);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string trim(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])) != 0) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])) != 0) --b;
    return s.substr(a, b - a);
}

// ===================== paths =====================

std::string get_system_path() {
    char buf[1024];
    buf[0] = '\0';
    XPLMGetSystemPath(buf);
    return std::string(buf);
}

std::string get_collector_root() {
    std::string sp = get_system_path();
    if (!sp.empty() && sp.back() != '/' && sp.back() != '\\') sp += "/";
    return sp + kCollectorDirName;
}

void ensure_dir(const std::string& path) {
    MKDIR(path.c_str());
}

// ===================== dataref loading =====================

bool parse_dref_line(const std::string& line, std::string& outName, bool& outEvent) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') return false;
    std::istringstream iss(t);
    iss >> outName;
    std::string tag;
    iss >> tag;
    outEvent = (tag == "event");
    return !outName.empty();
}

void load_datarefs_from_text(const std::string& text) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        std::string name;
        bool ev = false;
        if (!parse_dref_line(line, name, ev)) continue;
        XPLMDataRef ref = XPLMFindDataRef(name.c_str());
        if (ref == nullptr) { ++gSkippedRefs; continue; }
        XPLMDataTypeID types = XPLMGetDataRefTypes(ref);
        bool has_scalar = (types & xplmType_Int) || (types & xplmType_Float) || (types & xplmType_Double);
        bool has_array = (types & xplmType_FloatArray) || (types & xplmType_IntArray);
        DataRef d;
        d.name = name;
        d.ref = ref;
        d.types = types;
        d.is_array = has_array && !has_scalar;
        d.track_events = ev;
        d.has_last = false;
        d.last_scalar = 0.0;
        gDataRefs.push_back(d);
    }
}

void load_datarefs() {
    gDataRefs.clear();
    gSkippedRefs = 0;
    std::string root = get_collector_root();
    std::ifstream f(root + "/datarefs.txt");
    if (f) {
        std::stringstream ss;
        ss << f.rdbuf();
        load_datarefs_from_text(ss.str());
    } else {
        load_datarefs_from_text(kDefaultDataRefs);
    }
}

// ===================== event type loading =====================

void parse_event_line(const std::string& line, std::string& key, std::string& label) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') { key.clear(); return; }
    std::size_t p = t.find('|');
    if (p == std::string::npos) {
        key = t;
        label = t;
    } else {
        key = trim(t.substr(0, p));
        label = trim(t.substr(p + 1));
        if (label.empty()) label = key;
    }
}

void load_event_types_from_text(const std::string& text) {
    gEventTypes.clear();
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        std::string k, l;
        parse_event_line(line, k, l);
        if (!k.empty()) gEventTypes.push_back({k, l});
    }
}

void load_event_types() {
    std::string root = get_collector_root();
    std::ifstream f(root + "/event_types.txt");
    if (f) {
        std::stringstream ss;
        ss << f.rdbuf();
        load_event_types_from_text(ss.str());
    } else {
        load_event_types_from_text(kDefaultEventTypes);
    }
    gSelectedType = gEventTypes.empty() ? -1 : 0;
}

// ===================== sampling =====================

void sample_one(DataRef& d, std::string& pairs, std::vector<std::string>& events, long long t_ms) {
    if (d.is_array) {
        float fbuf[kMaxArrayRead];
        int ibuf[kMaxArrayRead];
        int n = 0;
        if (d.types & xplmType_FloatArray) {
            n = XPLMGetDatavf(d.ref, fbuf, 0, kMaxArrayRead);
        } else if (d.types & xplmType_IntArray) {
            n = XPLMGetDatavi(d.ref, ibuf, 0, kMaxArrayRead);
            for (int i = 0; i < n; ++i) fbuf[i] = static_cast<float>(ibuf[i]);
        }
        std::vector<float> cur(fbuf, fbuf + n);
        std::string arr = "[";
        for (int i = 0; i < n; ++i) {
            if (i != 0) arr += ",";
            arr += num_str(cur[static_cast<std::size_t>(i)]);
        }
        arr += "]";
        pairs += "\"" + json_escape(d.name) + "\":" + arr + ",";
        if (d.track_events && d.has_last) {
            bool changed = (cur.size() != d.last_array.size());
            for (std::size_t i = 0; !changed && i < cur.size(); ++i)
                if (std::fabs(cur[i] - d.last_array[i]) > 1e-4) changed = true;
            if (changed)
                events.push_back("{\"t_ms\":" + std::to_string(t_ms) +
                                 ",\"dataref\":\"" + json_escape(d.name) + "\",\"new\":" + arr + "}");
        }
        d.last_array = cur;
        d.has_last = true;
    } else {
        double v = 0.0;
        if (d.types & xplmType_Double) v = XPLMGetDatad(d.ref);
        else if (d.types & xplmType_Float) v = static_cast<double>(XPLMGetDataf(d.ref));
        else if (d.types & xplmType_Int) v = static_cast<double>(XPLMGetDatai(d.ref));
        else return;
        pairs += "\"" + json_escape(d.name) + "\":" + num_str(v) + ",";
        if (d.track_events && d.has_last && std::fabs(v - d.last_scalar) > 1e-4)
            events.push_back("{\"t_ms\":" + std::to_string(t_ms) +
                             ",\"dataref\":\"" + json_escape(d.name) +
                             "\",\"old\":" + num_str(d.last_scalar) + ",\"new\":" + num_str(v) + "}");
        d.last_scalar = v;
        d.has_last = true;
    }
}

// ===================== session / marks =====================

void start_session() {
    if (gRecording) return;
    time_t now = std::time(nullptr);
    struct tm* lt = std::localtime(&now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", lt);
    gSessionId = buf;

    std::string root = get_collector_root();
    ensure_dir(root);
    ensure_dir(root + "/sessions");
    gSessionDir = root + "/sessions/" + gSessionId;
    ensure_dir(gSessionDir);

    gStatesF.open(gSessionDir + "/states.jsonl", std::ios::app);
    gEventsF.open(gSessionDir + "/input_events.jsonl", std::ios::app);
    gMarksF.open(gSessionDir + "/instructor_marks.jsonl", std::ios::app);
    gControlsF.open(gSessionDir + "/controls.jsonl", std::ios::app);

    std::ofstream mf(gSessionDir + "/manifest.json");
    mf << "{\"session_id\":\"" << gSessionId << "\",\"start_t_ms\":" << epoch_ms()
       << ",\"dataref_count\":" << gDataRefs.size()
       << ",\"control_count\":" << gControls.size()
       << ",\"schema_version\":2"
       << ",\"control_schema_version\":2"
       << ",\"control_sample_hz\":" << static_cast<int>(1.0f / kSampleInterval)
       << ",\"control_semantics\":\"commanded_controls\""
       << ",\"control_datarefs\":{";
    for (std::size_t i = 0; i < gControls.size(); ++i) {
        if (i != 0) mf << ',';
        mf << '\"' << json_escape(gControls[i].tool) << "\":\""
           << json_escape(gControls[i].dref) << '\"';
    }
    mf << "}}\n";

    gRecording = true;
    gSampleCount = 0;
    gTickCtrl = 0;
    for (auto& c : gControls) c.has_last = false;  // 会话起始不误触发变化事件
    gCurrentEvent.clear();
    gPendingScore = -1;
}

void stop_session() {
    if (!gRecording) return;
    if (gMarksF.is_open())
        gMarksF << "{\"t_ms\":" << epoch_ms() << ",\"kind\":\"session_end\"}\n";
    gRecording = false;
    if (gControlsF.is_open()) { gControlsF.flush(); gControlsF.close(); }
    if (gStatesF.is_open()) gStatesF.close();
    if (gEventsF.is_open()) gEventsF.close();
    if (gMarksF.is_open()) gMarksF.close();
}

void write_mark(const std::string& kind, const std::string& name, const std::string& score) {
    if (!gRecording || !gMarksF.is_open()) return;
    std::string s = "{\"t_ms\":" + std::to_string(epoch_ms()) + ",\"kind\":\"" + kind + "\"";
    if (!name.empty()) s += ",\"event_name\":\"" + json_escape(name) + "\"";
    if (!score.empty()) s += ",\"score\":" + score;
    else s += ",\"score\":null";
    s += "}\n";
    gMarksF << s;
    gMarksF.flush();
}

std::string selected_event_key() {
    if (gSelectedType >= 0 && gSelectedType < static_cast<int>(gEventTypes.size()))
        return gEventTypes[gSelectedType].key;
    return "unnamed";
}

void do_event_start() {
    if (!gRecording) return;
    gCurrentEvent = selected_event_key();
    gPendingScore = -1;
    write_mark("event_start", gCurrentEvent, "");
}

void do_event_end() {
    if (!gRecording || gCurrentEvent.empty()) return;
    std::string score_str = (gPendingScore > 0) ? std::to_string(gPendingScore) : "";
    write_mark("event_end", gCurrentEvent, score_str);
    gCurrentEvent.clear();
    gPendingScore = -1;
}

// ===================== control channels（xpc 动作空间，8 通道）=====================
// dataref 取自 XPC sendCTRL 所写 / 人类操纵杆所写的同一批（已核实自 .xpc_ref/xpcPlugin 源码）。

void load_controls() {
    // 每个通道给多个候选 dataref，按优先级取第一个非 null 的（兼容不同机型/X-Plane 版本）。
    // nullptr 结尾标记候选列表结束。
    struct Def { const char* tool; const char* drefs[6]; bool is_int; double db; };
    const Def defs[] = {
        {"set_pitch_cmd",
         {"sim/joystick/yoke_pitch_ratio", nullptr}, false, 0.02},
        {"set_roll_cmd",
         {"sim/joystick/yoke_roll_ratio", nullptr}, false, 0.02},
        {"set_rudder_cmd",
         {"sim/joystick/yoke_heading_ratio", nullptr}, false, 0.02},
        // 油门必须记录 commanded control，而不是 throttle_used_ratio 等受发动机状态影响的结果量。
        // 先试驾驶舱 actuator，再回退到 X-Plane 的 throttle command 数组。
        {"set_throttle",
         {"sim/cockpit2/engine/actuators/throttle_ratio[0]",
          "sim/cockpit2/engine/actuators/throttle_ratio",
          "sim/flightmodel/engine/ENGN_thro[0]",
          "sim/flightmodel/engine/ENGN_thro", nullptr}, false, 0.02},
        {"set_speedbrake",
         {"sim/flightmodel/controls/sbrkrqst",
          "sim/cockpit2/controls/speedbrake_ratio", nullptr}, false, 0.05},
        {"set_flaps",
         {"sim/flightmodel/controls/flaprqst",
          "sim/cockpit2/controls/flap_ratio", nullptr}, false, 0.05},
        {"set_gear",
         {"sim/cockpit/switches/gear_handle_status",
          "sim/cockpit2/controls/gear_handle_down", nullptr}, true, 0.0},
        // parkbrake 状态：1=刹住、0=松开（松开即对应 agent 的 release_brakes 工具）
        {"parkbrake",
         {"sim/flightmodel/controls/parkbrake",
          "sim/cockpit2/controls/parking_brake_ratio", nullptr}, false, 0.0},
    };
    gControls.clear();
    for (const auto& d : defs) {
        XPLMDataRef ref = nullptr;
        const char* found_dref = nullptr;
        for (int j = 0; d.drefs[j] != nullptr && ref == nullptr; ++j) {
            ref = XPLMFindDataRef(d.drefs[j]);
            if (ref != nullptr) found_dref = d.drefs[j];
        }
        if (ref == nullptr) { ++gSkippedRefs; continue; }
        ControlChannel c;
        c.tool = d.tool;
        c.dref = found_dref;  // 记下实际命中的 dataref（调试用）
        c.ref = ref;
        c.is_int = d.is_int;
        // 检测是否为数组型 dataref（如 ENGN_thro 基名）→ sample_controls 用 XPLMGetDatavf 读元素 0
        XPLMDataTypeID types = XPLMGetDataRefTypes(ref);
        c.is_array = (types & xplmType_FloatArray) != 0;
        c.deadband = d.db;
        c.last = 0.0;
        c.has_last = false;
        gControls.push_back(c);
    }
}

void sample_controls(long long t_ms) {
    if (gControlsF.is_open() && !gControls.empty()) {
        std::string rec = "{\"t_ms\":" + std::to_string(t_ms) + ",\"controls\":{";
        bool first = true;
        for (auto& c : gControls) {
            double v;
            if (c.is_array) {
                float buf[1];
                XPLMGetDatavf(c.ref, buf, 0, 1);
                v = static_cast<double>(buf[0]);
            } else if (c.is_int) {
                v = static_cast<double>(XPLMGetDatai(c.ref));
            } else {
                v = static_cast<double>(XPLMGetDataf(c.ref));
            }
            if (!first) rec += ",";
            first = false;
            rec += "\"" + std::string(c.tool) + "\":" + num_str(v);
            // 变化超死区 → 工具词汇事件进 input_events.jsonl
            if (c.has_last && std::fabs(v - c.last) > c.deadband && gEventsF.is_open()) {
                gEventsF << "{\"t_ms\":" + std::to_string(t_ms) +
                             ",\"tool\":\"" + std::string(c.tool) +
                             "\",\"value\":" + num_str(v) + "}\n";
            }
            c.last = v;
            c.has_last = true;
        }
        rec += "}}\n";
        gControlsF << rec;
    }
}

float flight_loop_cb(float, float, int, void*) {
    if (gRecording) {
        long long t = epoch_ms();
        gLastSampleMs = t;
        // 控制通道：每 tick（10Hz）写 controls.jsonl + 变化进 input_events
        sample_controls(t);
        // 飞行状态：每 kStateEveryN 个 tick（2Hz）写 states.jsonl
        if ((gTickCtrl % kStateEveryN) == 0 && !gDataRefs.empty()) {
            std::string pairs;
            std::vector<std::string> events;
            for (auto& d : gDataRefs) sample_one(d, pairs, events, t);
            if (!pairs.empty()) pairs.pop_back();
            std::string rec = "{\"t_ms\":" + std::to_string(t) + ",\"datarefs\":{" + pairs + "}}\n";
            if (gStatesF.is_open()) gStatesF << rec;
            if (gEventsF.is_open()) for (const auto& e : events) gEventsF << e << "\n";
            ++gSampleCount;
        }
        ++gTickCtrl;
    }
    return kSampleInterval;
}

// ===================== modern window UI (click-only, no keyboard) =====================

void draw_str_global(int gx, int gy, const std::string& s, float col[3]) {
    if (s.empty()) return;
    XPLMDrawString(col, gx, gy, const_cast<char*>(s.c_str()), nullptr, xplmFont_Proportional);
}

void draw_str(int l, int t, int lx, int ly, const std::string& s, float col[3]) {
    draw_str_global(l + lx, t - ly - 13, s, col);
}

void draw_box(int l, int t, int lx, int ly, int w, int h, float col[3]) {
    XPLMDrawTranslucentDarkBox(l + lx, t - ly, l + lx + w, t - ly - h);
    (void)col;
}

void draw_button(int l, int t, const Btn& btn, bool highlight) {
    draw_box(l, t, btn.x, btn.y, btn.w, btn.h, nullptr);
    float fg[3] = {1.0f, 1.0f, 1.0f};
    float hc[3] = {0.3f, 1.0f, 0.4f};
    draw_str_global(l + btn.x + 8, t - btn.y - btn.h + 8, btn.label, highlight ? hc : fg);
    if (highlight) {
        // 边框高亮
        XPLMDrawTranslucentDarkBox(l + btn.x, t - btn.y, l + btn.x + btn.w, t - btn.y - 2);
        XPLMDrawTranslucentDarkBox(l + btn.x, t - btn.y - btn.h + 2, l + btn.x + btn.w, t - btn.y - btn.h);
    }
}

void draw_cb(XPLMWindowID win, void*) {
    if (gWantPopout) {
        XPLMSetWindowPositioningMode(win, xplm_WindowPopOut, -1);
        gWantPopout = false;
    }
    int l = 0, t = 0, r = 0, b = 0;
    XPLMGetWindowGeometry(win, &l, &t, &r, &b);

    float green[3] = {0.3f, 1.0f, 0.4f};
    float dim[3] = {0.75f, 0.75f, 0.75f};
    float yellow[3] = {1.0f, 0.9f, 0.4f};
    float blue[3] = {0.4f, 0.7f, 1.0f};

    std::string status;
    if (gRecording) {
        status = "RECORDING | " + gSessionId + " | samples " + std::to_string(gSampleCount);
        if (!gCurrentEvent.empty()) status += " | EVENT: " + gCurrentEvent;
        if (gPendingScore > 0) status += " | score=" + std::to_string(gPendingScore);
    } else {
        status = "IDLE | datarefs " + std::to_string(gDataRefs.size()) + " (skipped " + std::to_string(gSkippedRefs) + ")"
                 + " | events " + std::to_string(gEventTypes.size());
        if (!gSessionId.empty()) status += " | last " + gSessionId;
    }
    draw_str(l, t, 10, 10, status, gRecording ? green : dim);

    for (const auto& btn : gButtons) {
        bool hi = false;
        if (btn.act == ACT_SCORE) hi = (gPendingScore == btn.extra);
        draw_button(l, t, btn, hi);
    }

    draw_str(l, t, 10, 76, "事件类型（下拉选取）:", yellow);
    // selector
    draw_box(l, t, kSel[0], kSel[1], kSel[2], kSel[3], nullptr);
    std::string sellabel = (gSelectedType >= 0 && gSelectedType < static_cast<int>(gEventTypes.size()))
                            ? gEventTypes[gSelectedType].label : "— 选择 —";
    draw_str_global(l + kSel[0] + 8, t - kSel[1] - kSel[3] + 7, sellabel, blue);
    draw_str_global(l + kSel[0] + kSel[2] - 22, t - kSel[1] - kSel[3] + 7,
                    gDropdownOpen ? "▲" : "▼", dim);

    draw_str(l, t, 10, 168, "打分 1-5（可选，Event End 前点）:", yellow);

    draw_str(l, t, 10, 224,
             "用法: Start Session 同步录像 → 下拉选事件类型 → Event Start → 处置 → (打分) → Event End。",
             dim);
    draw_str(l, t, 10, 242,
             "事件清单可编辑: <X-Plane>/CoPilotDataCollector/event_types.txt (每行  键|显示名)。",
             dim);

    // dropdown list overlay (drawn last, on top)
    if (gDropdownOpen) {
        int n = static_cast<int>(gEventTypes.size());
        int shown = std::min(n, kDropdownMaxVisible);
        int listTop = kSel[1] + kSel[3] + 2;  // local y
        // 背景遮罩条
        for (int i = 0; i < shown; ++i) {
            int iy = listTop + i * kDropdownItemH;
            bool sel = (i == gSelectedType);
            if (sel) {
                XPLMDrawTranslucentDarkBox(l + kSel[0], t - iy, l + kSel[0] + kSel[2], t - iy - kDropdownItemH);
            }
            draw_box(l, t, kSel[0], iy, kSel[2], kDropdownItemH, nullptr);
            float fc[3] = {1.0f, 1.0f, 1.0f};
            float sc[3] = {0.3f, 1.0f, 0.4f};
            draw_str_global(l + kSel[0] + 8, t - iy - kDropdownItemH + 5,
                            gEventTypes[i].label + "  (" + gEventTypes[i].key + ")", sel ? sc : fc);
        }
    }
}

bool in_rect(int lx, int ly, int bx, int by, int bw, int bh) {
    return lx >= bx && lx <= bx + bw && ly >= by && ly <= by + bh;
}

int mouse_cb(XPLMWindowID win, int x, int y, XPLMMouseStatus mouse, void*) {
    if (mouse != xplm_MouseDown) return 1;
    int l = 0, t = 0, r = 0, b = 0;
    XPLMGetWindowGeometry(win, &l, &t, &r, &b);
    int lx = x - l;
    int ly = t - y;

    // 下拉打开时：优先处理列表
    if (gDropdownOpen) {
        int n = static_cast<int>(gEventTypes.size());
        int shown = std::min(n, kDropdownMaxVisible);
        int listTop = kSel[1] + kSel[3] + 2;
        for (int i = 0; i < shown; ++i) {
            int iy = listTop + i * kDropdownItemH;
            if (in_rect(lx, ly, kSel[0], iy, kSel[2], kDropdownItemH)) {
                gSelectedType = i;
                gDropdownOpen = false;
                return 1;
            }
        }
        // 点别处一律收起
        gDropdownOpen = false;
        return 1;
    }

    // 普通按钮
    for (const auto& btn : gButtons) {
        if (in_rect(lx, ly, btn.x, btn.y, btn.w, btn.h)) {
            switch (btn.act) {
                case ACT_START: start_session(); break;
                case ACT_STOP: stop_session(); break;
                case ACT_EVENT_START: do_event_start(); break;
                case ACT_EVENT_END: do_event_end(); break;
                case ACT_SCORE: gPendingScore = btn.extra; break;
                case ACT_SCORE_CLEAR: gPendingScore = -1; break;
            }
            return 1;
        }
    }
    // 点 selector 打开下拉
    if (in_rect(lx, ly, kSel[0], kSel[1], kSel[2], kSel[3])) {
        gDropdownOpen = !gEventTypes.empty();
        return 1;
    }
    return 1;  // consume clicks
}

// XPLMCreateWindowEx requires a non-null key handler; we never take keyboard focus,
// so this is a no-op. The plugin does NOT touch X-Plane's keyboard.
void key_cb(XPLMWindowID, char, XPLMKeyFlags, char, void*, int) {}
XPLMCursorStatus cursor_cb(XPLMWindowID, int, int, void*) { return xplm_CursorArrow; }
int mouse_wheel_cb(XPLMWindowID, int, int, int, int, void*) { return 0; }  // 放行滚轮
int right_click_cb(XPLMWindowID, int, int, XPLMMouseStatus, void*) { return 1; }

void build_buttons() {
    gButtons.clear();
    gButtons.push_back({10, 38, 140, 26, "Start Session", ACT_START, 0});
    gButtons.push_back({160, 38, 140, 26, "Stop Session", ACT_STOP, 0});
    gButtons.push_back({10, 126, 225, 26, "▶ Event Start", ACT_EVENT_START, 0});
    gButtons.push_back({245, 126, 225, 26, "■ Event End", ACT_EVENT_END, 0});
    for (int v = 1; v <= 5; ++v)
        gButtons.push_back({10 + (v - 1) * 54, 186, 50, 26, std::to_string(v), ACT_SCORE, v});
    gButtons.push_back({10 + 5 * 54, 186, 60, 26, "清除", ACT_SCORE_CLEAR, 0});
}

void create_ui() {
    if (gWindow != nullptr) return;
    build_buttons();
    XPLMCreateWindow_t params;
    std::memset(&params, 0, sizeof(params));
    params.structSize = sizeof(params);
    params.left = 120;
    params.top = 860;
    params.right = 600;
    params.bottom = 470;  // 480 x 390
    params.visible = 1;
    params.drawWindowFunc = draw_cb;
    params.handleMouseClickFunc = mouse_cb;
    params.handleKeyFunc = key_cb;
    params.handleCursorFunc = cursor_cb;
    params.handleMouseWheelFunc = mouse_wheel_cb;
    params.refcon = nullptr;
#if XPLM300
    params.decorateAsFloatingWindow = 1;
    params.layer = xplm_WindowLayerFloatingWindows;
    params.handleRightClickFunc = right_click_cb;
#endif
    gWindow = XPLMCreateWindowEx(&params);
    gWantPopout = true;
}

void destroy_ui() {
    if (gWindow != nullptr) {
        XPLMDestroyWindow(gWindow);
        gWindow = nullptr;
    }
}

void toggle_window_visibility() {
    if (gWindow == nullptr) return;
    XPLMSetWindowIsVisible(gWindow, XPLMGetWindowIsVisible(gWindow) ? 0 : 1);
}

void menu_handler(void*, void*) {
    toggle_window_visibility();
}

void setup_menu() {
    XPLMMenuID container = XPLMFindPluginsMenu();
    gMenuItem = XPLMAppendMenuItem(container, "Co-Pilot Data Collector", nullptr, 0);
    gMenu = XPLMCreateMenu("Co-Pilot Data Collector", container, gMenuItem, menu_handler, nullptr);
    XPLMAppendMenuItem(gMenu, "Show/Hide Window", nullptr, 0);
}

void teardown_menu() {
    if (gMenu != nullptr) {
        XPLMDestroyMenu(gMenu);
        gMenu = nullptr;
    }
}

}  // namespace

// ===================== XPLM plugin entry points =====================

PLUGIN_API int XPluginStart(char* outName, char* outSig, char* outDesc) {
    std::strncpy(outName, "Co-Pilot Data Collector", 255);
    outName[255] = '\0';
    std::strncpy(outSig, "co.copilot.datacollector", 255);
    outSig[255] = '\0';
    std::strncpy(outDesc, "Standalone flight data + instructor event collector (click-only UI).", 255);
    outDesc[255] = '\0';
    load_datarefs();
    load_controls();
    load_event_types();
    setup_menu();
    return 1;
}

PLUGIN_API void XPluginStop() {
    stop_session();
    XPLMUnregisterFlightLoopCallback(flight_loop_cb, nullptr);
    destroy_ui();
    teardown_menu();
}

PLUGIN_API int XPluginEnable() {
    create_ui();
    XPLMRegisterFlightLoopCallback(flight_loop_cb, kSampleInterval, nullptr);
    return 1;
}

PLUGIN_API void XPluginDisable() {
    stop_session();
    XPLMUnregisterFlightLoopCallback(flight_loop_cb, nullptr);
    destroy_ui();
}

PLUGIN_API void XPluginReceiveMessage(XPLMPluginID, int, void*) {
}
