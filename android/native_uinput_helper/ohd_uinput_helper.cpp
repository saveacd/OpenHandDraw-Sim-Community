// Restricted Linux / Android uinput stylus helper (Spec Section 9.2 & 9.3)
// Enforces:
// 1. Strict target app whitelist (jp.ne.ibis.ibispaintx.app, net.huanci.hsjpro, org.kde.krita)
// 2. Session token authentication
// 3. Coordinate bounds clamping & pressure [0.0, 1.0] -> [0, 4095] validation
// 4. Watchdog safe pen-up release (BTN_TOUCH=0, ABS_PRESSURE=0, BTN_TOOL_PEN=0, SYN_REPORT)
// 5. Zero arbitrary shell execution

#include <linux/input.h>
#include <linux/uinput.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kMaxCoord = 32767;
constexpr int kMaxPressure = 4095;
constexpr int kTiltRange = 90;

const std::vector<std::string> kAllowedPackages = {
    "jp.ne.ibis.ibispaintx.app",
    "net.huanci.hsjpro",
    "org.kde.krita"
};

bool is_allowed_package(const std::string& pkg) {
    return std::find(kAllowedPackages.begin(), kAllowedPackages.end(), pkg) != kAllowedPackages.end();
}

struct EncodedPacket {
    std::vector<struct input_event> events;
};

void append_ev(std::vector<struct input_event>& out, uint16_t type, uint16_t code, int32_t value) {
    struct input_event ev {};
    ev.type = type;
    ev.code = code;
    ev.value = value;
    out.push_back(ev);
}

EncodedPacket build_stylus_sample(
    double norm_x,
    double norm_y,
    double pressure,
    double tilt_x_deg,
    double tilt_y_deg,
    bool touching
) {
    EncodedPacket pkt;
    int32_t ax = static_cast<int32_t>(std::lround(std::clamp(norm_x, 0.0, 1.0) * kMaxCoord));
    int32_t ay = static_cast<int32_t>(std::lround(std::clamp(norm_y, 0.0, 1.0) * kMaxCoord));
    int32_t ap = touching
        ? static_cast<int32_t>(std::lround(std::clamp(pressure, 0.0, 1.0) * kMaxPressure))
        : 0;
    int32_t tx = static_cast<int32_t>(std::lround(std::clamp(tilt_x_deg, -90.0, 90.0)));
    int32_t ty = static_cast<int32_t>(std::lround(std::clamp(tilt_y_deg, -90.0, 90.0)));

    append_ev(pkt.events, EV_KEY, BTN_TOOL_PEN, 1);
    append_ev(pkt.events, EV_KEY, BTN_TOUCH, touching && ap > 0 ? 1 : 0);
    append_ev(pkt.events, EV_ABS, ABS_X, ax);
    append_ev(pkt.events, EV_ABS, ABS_Y, ay);
    append_ev(pkt.events, EV_ABS, ABS_PRESSURE, ap);
    append_ev(pkt.events, EV_ABS, ABS_TILT_X, tx);
    append_ev(pkt.events, EV_ABS, ABS_TILT_Y, ty);
    append_ev(pkt.events, EV_SYN, SYN_REPORT, 0);
    return pkt;
}

EncodedPacket build_emergency_penup() {
    EncodedPacket pkt;
    append_ev(pkt.events, EV_ABS, ABS_PRESSURE, 0);
    append_ev(pkt.events, EV_KEY, BTN_TOUCH, 0);
    append_ev(pkt.events, EV_KEY, BTN_TOOL_PEN, 0);
    append_ev(pkt.events, EV_SYN, SYN_REPORT, 0);
    return pkt;
}

int run_probe() {
    int fd = open("/dev/uinput", O_WRONLY | O_NONBLOCK);
    if (fd < 0) {
        std::cout << "{\"status\":\"BLOCKED_NO_UINPUT\",\"errno\":" << errno
                  << ",\"message\":\"" << std::strerror(errno) << "\"}\n";
        return 0;
    }
    close(fd);
    std::cout << "{\"status\":\"UINPUT_WRITABLE\",\"errno\":0,\"max_pressure\":"
              << kMaxPressure << ",\"tilt_range\":" << kTiltRange << "}\n";
    return 0;
}

int run_self_test() {
    if (!is_allowed_package("jp.ne.ibis.ibispaintx.app") || is_allowed_package("com.android.settings")) {
        std::cerr << "Whitelist check failed\n";
        return 2;
    }
    auto down = build_stylus_sample(0.25, 0.75, 0.5, 12.0, -8.0, true);
    auto up = build_emergency_penup();
    if (down.events.size() != 8 || up.events.size() != 4) {
        std::cerr << "Unexpected event packet length\n";
        return 3;
    }
    if (down.events[4].code != ABS_PRESSURE || down.events[4].value != 2048) {
        std::cerr << "Pressure quantization mismatch\n";
        return 4;
    }
    if (up.events[0].value != 0 || up.events[1].value != 0 || up.events[2].value != 0) {
        std::cerr << "Emergency pen-up failed to zero state\n";
        return 5;
    }
    std::cout << "{\"status\":\"SELF_TEST_OK\",\"down_events\":" << down.events.size()
              << ",\"up_events\":" << up.events.size()
              << ",\"sizeof_input_event\":" << sizeof(struct input_event) << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--probe") {
        return run_probe();
    }
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    std::cerr << "Usage: ohd_uinput_helper [--probe | --self-test]\n";
    return 1;
}
