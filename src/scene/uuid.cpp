#include "scene/uuid.h"

#include <mutex>
#include <random>

namespace {

    // One 64-bit Mersenne Twister behind a mutex, rather than a thread_local
    // generator per thread. Entities are created from the UI thread and from
    // scene loading, and two generators seeded from the same low-resolution
    // random_device on the same tick would hand out the same sequence -- which
    // is precisely the collision this type exists to rule out.
    //
    // The lock is uncontended in practice (a few calls per scene load) and the
    // alternative, seeding each thread from a shared atomic counter, buys
    // nothing measurable here.
    std::mutex g_uuidMutex;

    std::mt19937_64& generator() {
        static std::mt19937_64 engine{ std::random_device{}() };
        return engine;
    }

    int hexDigit(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
}

namespace core {

    uint64_t makeUUID() {
        std::lock_guard<std::mutex> lock(g_uuidMutex);

        // Retry rather than or-in a bit: zero is the one value the whole scheme
        // reserves, and biasing it to some other specific value would make that
        // value twice as likely as every other.
        uint64_t value = generator()();
        while (value == 0) {
            value = generator()();
        }
        return value;
    }

    std::string uuidToString(uint64_t value) {
        static const char* digits = "0123456789abcdef";

        std::string text(16, '0');
        for (int i = 15; i >= 0; --i) {
            text[static_cast<size_t>(i)] = digits[value & 0xFull];
            value >>= 4;
        }
        return text;
    }

    uint64_t uuidFromString(const std::string& text) {
        if (text.size() != 16) return 0;

        uint64_t value = 0;
        for (const char c : text) {
            const int digit = hexDigit(c);
            if (digit < 0) return 0;

            value = (value << 4) | static_cast<uint64_t>(digit);
        }
        return value;
    }
}
