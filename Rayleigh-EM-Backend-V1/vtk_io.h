#pragma once
#include <cstdio>
#include <string>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <algorithm>

#include "fdtd_common.h"

namespace vtkio {

    inline void write_structured_points_scalar_i32_ascii(
        const std::string& path,
        int nx, int ny, int nz,
        float dx, float dy, float dz,
        float ox, float oy, float oz,
        const char* scalar_name,
        const std::vector<int32_t>& data)
    {
        if ((int)data.size() != nx * ny * nz) {
            std::fprintf(stderr, "VTK write error: size mismatch in %s\n", path.c_str());
            std::exit(1);
        }

        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "VTK write error: cannot open %s\n", path.c_str());
            std::exit(1);
        }

        std::fprintf(f, "# vtk DataFile Version 3.0\n");
        std::fprintf(f, "Rayleigh-EM geometry\n");
        std::fprintf(f, "ASCII\n");
        std::fprintf(f, "DATASET STRUCTURED_POINTS\n");
        std::fprintf(f, "DIMENSIONS %d %d %d\n", nx, ny, nz);
        std::fprintf(f, "ORIGIN %.9g %.9g %.9g\n", ox, oy, oz);
        std::fprintf(f, "SPACING %.9g %.9g %.9g\n", dx, dy, dz);
        std::fprintf(f, "POINT_DATA %d\n", nx * ny * nz);
        std::fprintf(f, "SCALARS %s int 1\n", scalar_name);
        std::fprintf(f, "LOOKUP_TABLE default\n");

        for (int i = 0; i < nx * ny * nz; i++) {
            std::fprintf(f, "%d\n", (int)data[i]);
        }

        std::fclose(f);
    }

    inline void write_structured_points_scalar_u8_ascii(
        const std::string& path,
        int nx, int ny, int nz,
        float dx, float dy, float dz,
        float ox, float oy, float oz,
        const char* scalar_name,
        const std::vector<uint8_t>& data)
    {
        if ((int)data.size() != nx * ny * nz) {
            std::fprintf(stderr, "VTK write error: size mismatch in %s\n", path.c_str());
            std::exit(1);
        }

        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "VTK write error: cannot open %s\n", path.c_str());
            std::exit(1);
        }

        std::fprintf(f, "# vtk DataFile Version 3.0\n");
        std::fprintf(f, "Rayleigh-EM geometry mask\n");
        std::fprintf(f, "ASCII\n");
        std::fprintf(f, "DATASET STRUCTURED_POINTS\n");
        std::fprintf(f, "DIMENSIONS %d %d %d\n", nx, ny, nz);
        std::fprintf(f, "ORIGIN %.9g %.9g %.9g\n", ox, oy, oz);
        std::fprintf(f, "SPACING %.9g %.9g %.9g\n", dx, dy, dz);
        std::fprintf(f, "POINT_DATA %d\n", nx * ny * nz);
        std::fprintf(f, "SCALARS %s unsigned_char 1\n", scalar_name);
        std::fprintf(f, "LOOKUP_TABLE default\n");

        for (int i = 0; i < nx * ny * nz; i++) {
            std::fprintf(f, "%u\n", (unsigned)data[i]);
        }

        std::fclose(f);
    }

    static inline uint32_t bswap32(uint32_t x) {
        return (x >> 24) | ((x >> 8) & 0x0000FF00u) | ((x << 8) & 0x00FF0000u) | (x << 24);
    }

    struct MemWriter {
        std::vector<uint8_t> b;

        void reserve(size_t n) { b.reserve(n); }

        void append(const void* p, size_t n) {
            size_t off = b.size();
            b.resize(off + n);
            std::memcpy(b.data() + off, p, n);
        }

        void append_str(const char* s) { append(s, std::strlen(s)); }

        void appendf(const char* fmt, ...) {
            char tmp[2048];
            va_list args;
            va_start(args, fmt);
            int n = std::vsnprintf(tmp, sizeof(tmp), fmt, args);
            va_end(args);

            if (n < 0) return;

            if ((size_t)n < sizeof(tmp)) {
                append(tmp, (size_t)n);
            }
            else {
                std::string big;
                big.resize((size_t)n + 1);
                va_start(args, fmt);
                std::vsnprintf(&big[0], big.size(), fmt, args); // writable buffer for C++14/NVCC
                va_end(args);
                append(big.data(), (size_t)n);
            }
        }
    };

    static inline void mw_write_f32_be(MemWriter& mw, real f) {
        uint32_t u;
        static_assert(sizeof(real) == 4, "This VTK writer expects float32 real.");
        std::memcpy(&u, &f, 4);
        u = bswap32(u);
        mw.append(&u, 4);
    }

    static inline void mw_write_u8(MemWriter& mw, uint8_t v) { mw.append(&v, 1); }

    inline void write_blob_to_file_or_die(const char* path, const std::vector<uint8_t>& bytes) {
        FILE* fp = std::fopen(path, "wb");
        if (!fp) {
            std::fprintf(stderr, "VTK write error: cannot open %s\n", path);
            std::exit(1);
        }
        size_t wrote = std::fwrite(bytes.data(), 1, bytes.size(), fp);
        std::fclose(fp);
        if (wrote != bytes.size()) {
            std::fprintf(stderr, "VTK write error: short write %s\n", path);
            std::exit(1);
        }
    }

    //   0 = air
    //   1 = substrate volume (between ground and substrate_top-1)
    //   2 = PEC metal (ground plane or conductor rect on patch z)
    inline uint8_t classify_material(const FDTDConfig& cfg, int i, int j, int k) {
        bool inBoard = true;
        if (cfg.board.enabled) {
            inBoard = (i >= cfg.board.x1 && i <= cfg.board.x2 &&
                j >= cfg.board.y1 && j <= cfg.board.y2);
        }

        bool isPEC = false;
        if (cfg.ground.enabled && inBoard && (k == cfg.ground.z)) {
            isPEC = true;
        }
        if (!cfg.conductors.empty()) {
            for (const auto& r : cfg.conductors) {
                if (k == r.z && i >= r.x1 && i <= r.x2 && j >= r.y1 && j <= r.y2) {
                    isPEC = true;
                    break;
                }
            }
        }
        if (isPEC) return 2;

        bool isSub = false;
        if (inBoard && cfg.ground.enabled) {
            if (k > cfg.ground.z && k <= (cfg.substrate.z_top - 1)) isSub = true;
        }
        return isSub ? 1 : 0;
    }

    inline std::vector<uint8_t> build_vtk_fields_only_blob(
        const FDTDConfig& cfg,
        int i0, int i1, int j0, int j1, int k0, int k1,
        const std::vector<real>& Ex,
        const std::vector<real>& Ey,
        const std::vector<real>& Ez,
        const std::vector<real>& Hx,
        const std::vector<real>& Hy,
        const std::vector<real>& Hz)
    {
        int ni = i1 - i0 + 1;
        int nj = j1 - j0 + 1;
        int nk = k1 - k0 + 1;
        const size_t N = (size_t)ni * (size_t)nj * (size_t)nk;

        if (Ex.size() != N || Ey.size() != N || Ez.size() != N ||
            Hx.size() != N || Hy.size() != N || Hz.size() != N) {
            std::fprintf(stderr, "VTK blob build error: field vector size mismatch\n");
            std::exit(1);
        }

        size_t approx = 2048 + N * 24;

        MemWriter mw;
        mw.reserve(approx);

        mw.append_str("# vtk DataFile Version 3.0\n");
        mw.append_str("FDTD fields (E,H) only\n");
        mw.append_str("BINARY\n");
        mw.append_str("DATASET STRUCTURED_POINTS\n");
        mw.appendf("ORIGIN %.9e %.9e %.9e\n",
            (double)((real)i0 * cfg.dx), (double)((real)j0 * cfg.dy), (double)((real)k0 * cfg.dz));
        mw.appendf("SPACING %.9e %.9e %.9e\n", (double)cfg.dx, (double)cfg.dy, (double)cfg.dz);
        mw.appendf("DIMENSIONS %d %d %d\n", ni, nj, nk);
        mw.appendf("POINT_DATA %zu\n", N);

        mw.append_str("VECTORS E float\n");
        for (size_t n = 0; n < N; n++) {
            mw_write_f32_be(mw, Ex[n]);
            mw_write_f32_be(mw, Ey[n]);
            mw_write_f32_be(mw, Ez[n]);
        }

        mw.append_str("VECTORS H float\n");
        for (size_t n = 0; n < N; n++) {
            mw_write_f32_be(mw, Hx[n]);
            mw_write_f32_be(mw, Hy[n]);
            mw_write_f32_be(mw, Hz[n]);
        }

        return std::move(mw.b);
    }

    inline std::vector<uint8_t> build_vtk_static_geometry_blob(
        const FDTDConfig& cfg,
        int i0, int i1, int j0, int j1, int k0, int k1)
    {
        int ni = i1 - i0 + 1;
        int nj = j1 - j0 + 1;
        int nk = k1 - k0 + 1;
        const size_t N = (size_t)ni * (size_t)nj * (size_t)nk;

        size_t approx = 4096 + N * 4;

        MemWriter mw;
        mw.reserve(approx);

        mw.append_str("# vtk DataFile Version 3.0\n");
        mw.append_str("Static geometry (material + masks)\n");
        mw.append_str("BINARY\n");
        mw.append_str("DATASET STRUCTURED_POINTS\n");
        mw.appendf("ORIGIN %.9e %.9e %.9e\n",
            (double)((real)i0 * cfg.dx), (double)((real)j0 * cfg.dy), (double)((real)k0 * cfg.dz));
        mw.appendf("SPACING %.9e %.9e %.9e\n", (double)cfg.dx, (double)cfg.dy, (double)cfg.dz);
        mw.appendf("DIMENSIONS %d %d %d\n", ni, nj, nk);
        mw.appendf("POINT_DATA %zu\n", N);

        mw.append_str("SCALARS material_id unsigned_char 1\n");
        mw.append_str("LOOKUP_TABLE default\n");
        for (int kk = 0; kk < nk; kk++) {
            int k = k0 + kk;
            for (int jj = 0; jj < nj; jj++) {
                int j = j0 + jj;
                for (int ii = 0; ii < ni; ii++) {
                    int i = i0 + ii;
                    uint8_t m = classify_material(cfg, i, j, k);
                    mw_write_u8(mw, m);
                }
            }
        }

        mw.append_str("SCALARS is_air unsigned_char 1\n");
        mw.append_str("LOOKUP_TABLE default\n");
        for (int kk = 0; kk < nk; kk++) {
            int k = k0 + kk;
            for (int jj = 0; jj < nj; jj++) {
                int j = j0 + jj;
                for (int ii = 0; ii < ni; ii++) {
                    int i = i0 + ii;
                    uint8_t m = classify_material(cfg, i, j, k);
                    mw_write_u8(mw, (m == 0) ? 1u : 0u);
                }
            }
        }

        mw.append_str("SCALARS is_substrate unsigned_char 1\n");
        mw.append_str("LOOKUP_TABLE default\n");
        for (int kk = 0; kk < nk; kk++) {
            int k = k0 + kk;
            for (int jj = 0; jj < nj; jj++) {
                int j = j0 + jj;
                for (int ii = 0; ii < ni; ii++) {
                    int i = i0 + ii;
                    uint8_t m = classify_material(cfg, i, j, k);
                    mw_write_u8(mw, (m == 1) ? 1u : 0u);
                }
            }
        }

        mw.append_str("SCALARS is_pec unsigned_char 1\n");
        mw.append_str("LOOKUP_TABLE default\n");
        for (int kk = 0; kk < nk; kk++) {
            int k = k0 + kk;
            for (int jj = 0; jj < nj; jj++) {
                int j = j0 + jj;
                for (int ii = 0; ii < ni; ii++) {
                    int i = i0 + ii;
                    uint8_t m = classify_material(cfg, i, j, k);
                    mw_write_u8(mw, (m == 2) ? 1u : 0u);
                }
            }
        }

        return std::move(mw.b);
    }

    struct PendingVTK {
        int step = 0;
        std::string filename;
        std::vector<uint8_t> bytes;
    };

    class VTKRamCache {
    public:
        VTKRamCache(const char* base_outdir, uint64_t max_bytes)
            : base_outdir_(base_outdir), max_bytes_(max_bytes) {
        }

        void push(int step, const char* filename, std::vector<uint8_t>&& bytes) {
            uint64_t sz = (uint64_t)bytes.size();

            if (sz > max_bytes_) {
                flush();
                write_one_immediate_(filename, bytes);
                return;
            }

            if (used_bytes_ + sz > max_bytes_) {
                flush();
            }

            PendingVTK p;
            p.step = step;
            p.filename = filename;
            p.bytes = std::move(bytes);

            used_bytes_ += (uint64_t)p.bytes.size();
            pending_.push_back(std::move(p));
        }

        void flush() {
            if (pending_.empty()) return;

            std::sort(pending_.begin(), pending_.end(),
                [](const PendingVTK& a, const PendingVTK& b) { return a.step < b.step; });

            for (auto& p : pending_) {
                std::string path = base_outdir_;
                path += "\\";
                path += p.filename;
                write_blob_to_file_or_die(path.c_str(), p.bytes);
            }

            pending_.clear();
            used_bytes_ = 0;
        }

        uint64_t used_bytes() const { return used_bytes_; }

    private:
        void write_one_immediate_(const char* filename, const std::vector<uint8_t>& bytes) {
            std::string path = base_outdir_;
            path += "\\";
            path += filename;
            write_blob_to_file_or_die(path.c_str(), bytes);
        }

        std::string base_outdir_;
        uint64_t max_bytes_ = 0;

        uint64_t used_bytes_ = 0;
        std::vector<PendingVTK> pending_;
    };

}
