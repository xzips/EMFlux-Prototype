#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

using real = float;

// don't use x##f here, MSVC/NVCC choke on it
#define REAL(x) (static_cast<real>(x))

constexpr real PI = REAL(3.1415926535897932384626433832795);
constexpr real MU0 = REAL(1.2566370614e-6);
constexpr real EPS0 = REAL(8.854187817e-12);

constexpr double MU0_D = 1.2566370614e-6;
constexpr double EPS0_D = 8.854187817e-12;

__host__ __device__ __forceinline__ int idx3(int i, int j, int k, int nx, int ny) {
    return i + nx * (j + ny * k);
}

enum FaceIndex : int { XMIN = 0, XMAX = 1, YMIN = 2, YMAX = 3, ZMIN = 4, ZMAX = 5 };

enum class BoundaryType : int {
    NONE = 0,
    PEC = 1,
    MUR1 = 2,
};

enum class Axis : int { AXIS_X = 0, AXIS_Y = 1, AXIS_Z = 2 };
enum class ProbeField : int { E = 0, H = 1 };

enum class FieldComponent : int {
    EX = 0, EY = 1, EZ = 2,
    HX = 3, HY = 4, HZ = 5
};

enum class WaveformType : int {
    GAUSSIAN_PULSE = 0,
};

enum class LoadType : int {
    NONE = 0,
    PARALLEL_RLC = 1
};

// Rectangular PEC sheet on a z-plane
struct Rectangle { int x1, x2, y1, y2, z; };

struct Substrate {
    int  z_top = 1;     // k index of substrate top (where the patch sits)
    real epsr = REAL(1.0);
};

struct BoardRegion {
    bool enabled = false;
    int x1 = 0, x2 = 0, y1 = 0, y2 = 0;
};

struct GroundPlane {
    bool enabled = false;
    int z = 0; // absolute k index
};

struct SourceConfig {
    bool enabled = false;
    Axis axis = Axis::AXIS_Y;
    int plane_index = 0;
    int r1_min = 0, r1_max = 0;
    int r2_min = 0, r2_max = 0;
    FieldComponent component = FieldComponent::EZ;
    WaveformType waveform = WaveformType::GAUSSIAN_PULSE;

    // in time steps
    real gauss_t0 = REAL(80.0);
    real gauss_spread = REAL(22.0);
};

struct LoadConfig {
    LoadType type = LoadType::NONE;
    Axis axis = Axis::AXIS_X;
    int plane_index = 0;
    int r1_min = 0, r1_max = 0;
    int r2_min = 0, r2_max = 0;
    FieldComponent component = FieldComponent::EY;
    real R = REAL(0.0), L = REAL(0.0), C = REAL(0.0);
};

struct ProbePoint {
    ProbeField field;
    FieldComponent component;
    int i, j, k;
};

struct PortConfig {
    bool enabled = false;
    const char* name = "port";
    Axis propagation_axis = Axis::AXIS_Y;
    int probe_V = -1;
    int probe_I = -1;
    real Zref_ohms = REAL(0.0);
    int zref_t0 = 0;
    int zref_t1 = 0;
};

struct SParamConfig {
    bool enabled = false;
    real fmax_hz = REAL(10e9);
};

struct ExportConfig {
    bool enabled = false;
    int interval = 200;
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0, k0 = 0, k1 = 0;
};

struct SimSnapshotConfig {
    bool enabled = false;
    int interval = 200;
    int k_plane = 0;
};

struct FDTDConfig {
    int nx = 0, ny = 0, nz = 0;
    real Lx = REAL(0), Ly = REAL(0), Lz = REAL(0);
    real dx = REAL(0), dy = REAL(0), dz = REAL(0);
    real dt = REAL(0);
    int total_steps = 0;

    BoundaryType bc[6]{
        BoundaryType::MUR1, BoundaryType::MUR1,
        BoundaryType::MUR1, BoundaryType::MUR1,
        BoundaryType::MUR1, BoundaryType::MUR1
    };

    int switch_time = 0;
    int delay = 0;

    Substrate substrate;
    BoardRegion board;
    GroundPlane ground;
    std::vector<Rectangle> conductors;

    SourceConfig source;
    LoadConfig load;

    bool probes_enabled = false;
    std::vector<ProbePoint> probes;

    PortConfig port1, port2;
    SParamConfig sparam;

    ExportConfig ex;

    real tMUX = REAL(0), tMUY = REAL(0), tMUZ = REAL(0);
    real tEPX = REAL(0), tEPY = REAL(0), tEPZ = REAL(0);
    real tERX = REAL(0), tERY = REAL(0), tERZ = REAL(0);
    real tEBX = REAL(0), tEBY = REAL(0), tEBZ = REAL(0);

    real abcFSx = REAL(0), abcFSy = REAL(0), abcFSz = REAL(0);

    FDTDConfig() = default;

    FDTDConfig(int _nx, int _ny, int _nz,
        real _Lx, real _Ly, real _Lz,
        real _dt,
        int _steps,
        int z_sub_top_abs,
        real epsr)
    {
        nx = _nx; ny = _ny; nz = _nz;
        Lx = _Lx; Ly = _Ly; Lz = _Lz;
        dx = Lx / (real)nx;
        dy = Ly / (real)ny;
        dz = Lz / (real)nz;

        dt = _dt;
        total_steps = _steps;

        substrate.z_top = z_sub_top_abs;
        substrate.epsr = epsr;

        computeCoefficients();
    }

    inline bool inBoardXY(int i, int j) const {
        if (!board.enabled) return true;
        return (i >= board.x1 && i <= board.x2 && j >= board.y1 && j <= board.y2);
    }

    inline void addConductor(int x1, int x2, int y1, int y2, int z) {
        conductors.push_back({ x1,x2,y1,y2,z });
    }

    void computeCoefficients() {
        // dt <= 0 means work it out from CFL
        if (dt <= REAL(0.0)) {
            const double c0_d = 1.0 / std::sqrt(MU0_D * EPS0_D);
            const double dx_d = (double)dx, dy_d = (double)dy, dz_d = (double)dz;
            const double s = (1.0 / (dx_d * dx_d)) + (1.0 / (dy_d * dy_d)) + (1.0 / (dz_d * dz_d));
            dt = (real)(0.95 / (c0_d * std::sqrt(s)));
        }

        const double c0_d = 1.0 / std::sqrt(MU0_D * EPS0_D);
        const real c0 = (real)c0_d;
        abcFSx = (dt * c0 - dx) / (dt * c0 + dx);
        abcFSy = (dt * c0 - dy) / (dt * c0 + dy);
        abcFSz = (dt * c0 - dz) / (dt * c0 + dz);

        tMUX = dt / MU0 / dx;
        tMUY = dt / MU0 / dy;
        tMUZ = dt / MU0 / dz;

        tEPX = dt / EPS0 / dx;
        tEPY = dt / EPS0 / dy;
        tEPZ = dt / EPS0 / dz;

        const real epsr = std::max(REAL(1.0), substrate.epsr);
        tERX = dt / (EPS0 * epsr) / dx;
        tERY = dt / (EPS0 * epsr) / dy;
        tERZ = dt / (EPS0 * epsr) / dz;

        const real eps_avg = REAL(0.5) * (REAL(1.0) + epsr);
        tEBX = dt / (EPS0 * eps_avg) / dx;
        tEBY = dt / (EPS0 * eps_avg) / dy;
        tEBZ = dt / (EPS0 * eps_avg) / dz;
    }
};
