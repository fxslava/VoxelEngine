#pragma once

#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace core {
    // Startup settings are independent of the scene and never serialized.
    inline unsigned graphicsOption(const char* key, unsigned fallback, unsigned low, unsigned high) {
        const char* text = std::getenv(key);
        if (!text || !*text) return fallback;
        const char* end = text + std::char_traits<char>::length(text);
        unsigned value = 0;
        const auto result = std::from_chars(text, end, value);
        if (result.ec != std::errc{} || result.ptr != end || value < low || value > high)
            throw std::invalid_argument(std::string(key) + " must be an integer in [" +
                                        std::to_string(low) + ", " + std::to_string(high) + "]");
        return value;
    }

    inline unsigned sceneDimension(unsigned pixels) {
        static const auto percent = graphicsOption("ISOLITH_RENDER_PERCENT", 100, 50, 100);
        const auto scaled = (pixels * percent + 50) / 100;
        return pixels && !scaled ? 1 : scaled;
    }
}
