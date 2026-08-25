#include "compute/svo/geometryTrace.h"

#include "core/logger.h"

#include <cstring>

namespace compute::svo {
    namespace {
        constexpr char     kMagic[8] = { 'D','X','G','T','R','A','C','E' };

        // 2 adds the per-frame camera pose. The reader still accepts 1 -- traces are
        // expensive to record and the replay suite reads one that is already on disk.
        constexpr uint32_t kVersion         = 2u;
        constexpr uint32_t kOldestReadable  = 1u;
        constexpr uint32_t kFirstWithCamera = 2u;

        template <typename T>
        bool put(std::FILE* file, const T& value) {
            return std::fwrite(&value, sizeof(T), 1, file) == 1;
        }

        template <typename T>
        bool putVector(std::FILE* file, const std::vector<T>& values) {
            const uint32_t count = static_cast<uint32_t>(values.size());
            if (!put(file, count)) return false;
            if (count == 0) return true;
            return std::fwrite(values.data(), sizeof(T), count, file) == count;
        }

        template <typename T>
        bool get(std::FILE* file, T& value) {
            return std::fread(&value, sizeof(T), 1, file) == 1;
        }

        // A truncated trace is the normal case, not the exceptional one: the recorder is
        // killed by process exit. Refusing to read a count the file cannot satisfy is what
        // turns that into a short trace rather than a heap of garbage entries.
        template <typename T>
        bool getVector(std::FILE* file, std::vector<T>& values) {
            uint32_t count = 0;
            if (!get(file, count)) return false;

            values.clear();
            if (count == 0) return true;
            if (count > (1u << 24)) return false;

            values.resize(count);
            return std::fread(values.data(), sizeof(T), count, file) == count;
        }
    }

    GeometryTraceWriter::~GeometryTraceWriter() { close(); }

    bool GeometryTraceWriter::open(const std::string& path, uint32_t gridX, uint32_t gridY,
                                   uint32_t gridZ) {
        close();

        m_file = std::fopen(path.c_str(), "wb");
        if (!m_file) {
            LOG_WARN("[GeometryTrace] Could not open '{}' for writing; no trace recorded.", path);
            return false;
        }

        m_path   = path;
        m_frames = 0;

        std::fwrite(kMagic, 1, sizeof(kMagic), m_file);
        put(m_file, kVersion);
        put(m_file, gridX);
        put(m_file, gridY);
        put(m_file, gridZ);
        std::fflush(m_file);

        LOG_INFO("[GeometryTrace] Recording to '{}' -- grid {}x{}x{}.", path, gridX, gridY, gridZ);
        return true;
    }

    void GeometryTraceWriter::writeFrame(const GeometryTraceFrame& frame) {
        if (!m_file) return;

        put(m_file, frame.frame);
        put(m_file, frame.camVoxX);
        put(m_file, frame.camVoxY);
        put(m_file, frame.camVoxZ);
        put(m_file, frame.camera);
        std::fwrite(frame.lodMinDist, sizeof(float), SVO_MAX_LODS, m_file);
        std::fwrite(frame.lodMaxDist, sizeof(float), SVO_MAX_LODS, m_file);
        put(m_file, frame.coarseMask);
        put(m_file, frame.drawHoleUnits);
        put(m_file, frame.vistaHoleUnits);

        putVector(m_file, frame.needed);
        putVector(m_file, frame.additions);
        putVector(m_file, frame.evictions);
        putVector(m_file, frame.batched);
        putVector(m_file, frame.records);
        putVector(m_file, frame.holes);

        // Flushed every frame because the recorder's normal end is the process exiting on
        // --exit-after-frame, which runs no destructor for it.
        std::fflush(m_file);
        ++m_frames;
    }

    void GeometryTraceWriter::close() {
        if (!m_file) return;

        std::fclose(m_file);
        m_file = nullptr;

        LOG_INFO("[GeometryTrace] Closed '{}' after {} frame(s).", m_path, m_frames);
    }

    bool readGeometryTrace(const std::string& path, GeometryTrace& out) {
        out = GeometryTrace{};

        std::FILE* file = std::fopen(path.c_str(), "rb");
        if (!file) return false;

        char magic[8] = {};
        if (std::fread(magic, 1, sizeof(magic), file) != sizeof(magic)
            || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
            std::fclose(file);
            return false;
        }

        uint32_t version = 0;
        if (!get(file, version) || version < kOldestReadable || version > kVersion) {
            std::fclose(file);
            return false;
        }

        const bool hasCamera = (version >= kFirstWithCamera);

        if (!get(file, out.gridX) || !get(file, out.gridY) || !get(file, out.gridZ)) {
            std::fclose(file);
            return false;
        }

        for (;;) {
            GeometryTraceFrame frame;

            if (!get(file, frame.frame)) break;
            if (!get(file, frame.camVoxX) || !get(file, frame.camVoxY) || !get(file, frame.camVoxZ))
                break;
            if (hasCamera) {
                if (!get(file, frame.camera)) break;
                frame.hasCamera = true;
            }
            if (std::fread(frame.lodMinDist, sizeof(float), SVO_MAX_LODS, file) != SVO_MAX_LODS)
                break;
            if (std::fread(frame.lodMaxDist, sizeof(float), SVO_MAX_LODS, file) != SVO_MAX_LODS)
                break;
            if (!get(file, frame.coarseMask)) break;
            if (!get(file, frame.drawHoleUnits) || !get(file, frame.vistaHoleUnits)) break;

            if (!getVector(file, frame.needed))    break;
            if (!getVector(file, frame.additions)) break;
            if (!getVector(file, frame.evictions)) break;
            if (!getVector(file, frame.batched))   break;
            if (!getVector(file, frame.records))   break;
            if (!getVector(file, frame.holes))     break;

            out.frames.push_back(std::move(frame));
        }

        std::fclose(file);
        return !out.frames.empty();
    }

}
