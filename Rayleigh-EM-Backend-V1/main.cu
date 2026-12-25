#include "fdtd_solver.cuh"
#include "vtk_io.h"
#include "cuda_runtime.h"

#include <direct.h>
#include <errno.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <complex>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>

static const char* OUTPUT_DIR = "outputs";

// true = dump the whole domain so you can see the boundaries
static const bool EXPORT_FULL_DOMAIN = false;

#define NX0 60
#define NY0 100
#define NZ0 16

enum class ExampleCase : int {
    PATCH_ANTENNA_SPARAM = 0,
    TX_LINE_FREQ_SELECTIVE_LOAD = 1,
    FREE_SPACE_PULSE_MUR = 2
};

static inline void scale_range(int a, int b, double s, int& a_new, int& b_new) {
    a_new = (int)floor(a * s + 0.5);
    b_new = (int)floor((b + 1) * s + 0.5) - 1;
}
static inline int clampi(int v, int lo, int hi) { return (v < lo) ? lo : (v > hi) ? hi : v; }

static inline int nextPow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// N must be a power of 2
static void fft_inplace(std::vector<std::complex<real>>& a, bool inverse) {
    const int n = (int)a.size();
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        real ang = (inverse ? REAL(2.0) : REAL(-2.0)) * PI / (real)len;
        std::complex<real> wlen((real)cos((double)ang), (real)sin((double)ang));
        for (int i = 0; i < n; i += len) {
            std::complex<real> w(REAL(1.0), REAL(0.0));
            for (int j = 0; j < len / 2; j++) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) for (int i = 0; i < n; i++) a[i] /= (real)n;
}

static real robustMedian(std::vector<real>& v) {
    if (v.empty()) return REAL(0.0);
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    real m = v[mid];
    if ((v.size() & 1) == 0) {
        std::nth_element(v.begin(), v.begin() + mid - 1, v.end());
        m = (m + v[mid - 1]) * REAL(0.5);
    }
    return m;
}

static void compute_a_waves(const std::vector<real>& V,
    const std::vector<real>& I,
    real Z,
    std::vector<real>& aplus,
    std::vector<real>& aminus)
{
    const int N = (int)V.size();
    aplus.resize(N);
    aminus.resize(N);
    const real half = REAL(0.5);
    for (int t = 0; t < N; t++) {
        real v = V[t];
        real i = I[t];
        aplus[t] = (v + Z * i) * half;
        aminus[t] = (v - Z * i) * half;
    }
}

static real estimate_Zref_ohms(const std::vector<real>& V,
    const std::vector<real>& I,
    int t0, int t1)
{
    if (V.empty() || I.empty()) return REAL(0.0);
    t0 = std::max(0, t0);
    t1 = std::min((int)V.size() - 1, t1);
    std::vector<real> ratios;
    ratios.reserve((size_t)std::max(0, t1 - t0 + 1));
    for (int t = t0; t <= t1; t++) {
        real i = I[t];
        if (fabs((double)i) < 1e-9) continue;
        ratios.push_back(V[t] / i);
    }
    return robustMedian(ratios);
}

static void write_port_csv(const char* path,
    real dt,
    const std::vector<std::pair<const char*, std::vector<real>>>& signals)
{
    if (signals.empty()) return;
    FILE* fp = fopen(path, "w");
    if (!fp) return;

    fprintf(fp, "t_s");
    for (auto& s : signals) fprintf(fp, ",%s", s.first);
    fprintf(fp, "\n");

    const int N = (int)signals[0].second.size();
    for (int t = 0; t < N; t++) {
        fprintf(fp, "%.9e", (double)((real)t * dt));
        for (auto& s : signals) fprintf(fp, ",%.9e", (double)s.second[t]);
        fprintf(fp, "\n");
    }
    fclose(fp);
}

static void write_sparams_csv(const char* path,
    real dt,
    real fmax,
    const std::vector<real>& aplus_1,
    const std::vector<real>* aminus_1,
    const std::vector<real>* aplus_2)
{
    const int N = (int)aplus_1.size();
    int Nfft = nextPow2(N);
    std::vector<std::complex<real>> A1p(Nfft), A1m(Nfft), A2p(Nfft);

    for (int t = 0; t < N; t++) {
        real w = REAL(0.5) - REAL(0.5) * (real)cos((double)(REAL(2.0) * PI * (real)t / (real)(N - 1)));
        A1p[t] = std::complex<real>(aplus_1[t] * w, REAL(0.0));
        if (aminus_1) A1m[t] = std::complex<real>((*aminus_1)[t] * w, REAL(0.0));
        if (aplus_2)  A2p[t] = std::complex<real>((*aplus_2)[t] * w, REAL(0.0));
    }

    fft_inplace(A1p, false);
    if (aminus_1) fft_inplace(A1m, false);
    if (aplus_2)  fft_inplace(A2p, false);

    const real df = REAL(1.0) / (dt * (real)Nfft);
    const int kmax = std::min((int)(fmax / df), Nfft / 2);

    FILE* fp = fopen(path, "w");
    if (!fp) return;

    fprintf(fp, "f_hz");
    if (aminus_1) fprintf(fp, ",S11_mag,S11_phase_rad");
    if (aplus_2)  fprintf(fp, ",T21_mag,T21_phase_rad");
    fprintf(fp, "\n");

    for (int k = 1; k <= kmax; k++) {
        real f = (real)k * df;

        std::complex<real> den = A1p[k];
        real den_mag2 = (real)(den.real() * den.real() + den.imag() * den.imag());
        if (den_mag2 < REAL(1e-20)) continue;

        fprintf(fp, "%.9e", (double)f);

        if (aminus_1) {
            std::complex<real> s11 = A1m[k] / den;
            real mag = (real)std::abs(s11);
            real ph = (real)std::arg(s11);
            fprintf(fp, ",%.9e,%.9e", (double)mag, (double)ph);
        }

        if (aplus_2) {
            std::complex<real> t21 = A2p[k] / den;
            real mag = (real)std::abs(t21);
            real ph = (real)std::arg(t21);
            fprintf(fp, ",%.9e,%.9e", (double)mag, (double)ph);
        }

        fprintf(fp, "\n");
    }
    fclose(fp);
}

static void setDefaultExportBounds(FDTDConfig& cfg, real marginFrac)
{
    int xmin = cfg.nx - 1, xmax = 0;
    int ymin = cfg.ny - 1, ymax = 0;
    int zmin = cfg.nz - 1, zmax = 0;

    auto grow = [&](int x0, int x1, int y0, int y1, int z0, int z1) {
        xmin = std::min(xmin, x0); xmax = std::max(xmax, x1);
        ymin = std::min(ymin, y0); ymax = std::max(ymax, y1);
        zmin = std::min(zmin, z0); zmax = std::max(zmax, z1);
        };

    if (cfg.board.enabled) {
        grow(cfg.board.x1, cfg.board.x2, cfg.board.y1, cfg.board.y2,
            std::max(0, cfg.ground.enabled ? (cfg.ground.z - 2) : 0),
            std::min(cfg.nz - 1, cfg.substrate.z_top + 6));
    }

    for (auto& r : cfg.conductors) {
        grow(r.x1, r.x2 + 1, r.y1, r.y2 + 1,
            std::max(0, r.z - 2), std::min(cfg.nz - 1, r.z + 2));
    }

    if (cfg.source.enabled) {
        if (cfg.source.axis == Axis::AXIS_Y) {
            grow(cfg.source.r1_min, cfg.source.r1_max,
                cfg.source.plane_index, cfg.source.plane_index,
                cfg.source.r2_min, cfg.source.r2_max);
        }
        else if (cfg.source.axis == Axis::AXIS_X) {
            grow(cfg.source.plane_index, cfg.source.plane_index,
                cfg.source.r1_min, cfg.source.r1_max,
                cfg.source.r2_min, cfg.source.r2_max);
        }
        else {
            grow(cfg.source.r1_min, cfg.source.r1_max,
                cfg.source.r2_min, cfg.source.r2_max,
                cfg.source.plane_index, cfg.source.plane_index);
        }
    }

    if (cfg.probes_enabled) {
        for (auto& p : cfg.probes) grow(p.i, p.i, p.j, p.j, p.k, p.k);
    }

    if (xmin > xmax || ymin > ymax || zmin > zmax) {
        cfg.ex.i0 = 0; cfg.ex.i1 = cfg.nx - 1;
        cfg.ex.j0 = 0; cfg.ex.j1 = cfg.ny - 1;
        cfg.ex.k0 = 0; cfg.ex.k1 = cfg.nz - 1;
        return;
    }

    int sx = std::max(2, (int)floor((xmax - xmin + 1) * marginFrac));
    int sy = std::max(2, (int)floor((ymax - ymin + 1) * marginFrac));
    int sz = std::max(2, (int)floor((zmax - zmin + 1) * marginFrac));

    cfg.ex.i0 = clampi(xmin - sx, 0, cfg.nx - 1);
    cfg.ex.i1 = clampi(xmax + sx, 0, cfg.nx - 1);
    cfg.ex.j0 = clampi(ymin - sy, 0, cfg.ny - 1);
    cfg.ex.j1 = clampi(ymax + sy, 0, cfg.ny - 1);
    cfg.ex.k0 = clampi(zmin - sz, 0, cfg.nz - 1);
    cfg.ex.k1 = clampi(zmax + sz, 0, cfg.nz - 1);
}

static FDTDConfig makePatchAntennaSParamConfig()
{
    real Lx0 = NX0 * REAL(0.389e-3);
    real Ly0 = NY0 * REAL(0.400e-3);
    real Lz0 = NZ0 * REAL(0.265e-3);

    int nx_core = 240;
    int ny_core = 200;
    int nz_core = 64;

    real dx = Lx0 / (real)nx_core;
    real dy = Ly0 / (real)ny_core;
    real dz = Lz0 / (real)nz_core;

    int pad_x = 120;
    int pad_y_neg = 120;
    int pad_y_pos = 120;
    int pad_z = 40;
    int pad_top = 100;

    int nx = nx_core + 2 * pad_x;
    int ny = ny_core + pad_y_neg + pad_y_pos;
    int nz = nz_core + pad_z + pad_top;

    real Lx = dx * (real)nx;
    real Ly = dy * (real)ny;
    real Lz = dz * (real)nz;

    double sx = (double)nx_core / (double)NX0;
    double sy = (double)ny_core / (double)NY0;
    double sz = (double)nz_core / (double)NZ0;

    int z_sub_ref = 3;
    int z_sub_local = (int)(z_sub_ref * sz + 0.5);

    int ground_z = pad_z;
    int z_sub_abs = ground_z + z_sub_local;

    real epsr = REAL(4.2);

    real dt = REAL(0.0);
    int steps = 20000; //was running 300000 for S11, takes a while

    FDTDConfig cfg(nx, ny, nz, Lx, Ly, Lz, dt, steps, z_sub_abs, epsr);
    cfg.switch_time = 0;

    cfg.bc[XMIN] = BoundaryType::MUR1;
    cfg.bc[XMAX] = BoundaryType::MUR1;
    cfg.bc[YMIN] = BoundaryType::MUR1;
    cfg.bc[YMAX] = BoundaryType::MUR1;
    cfg.bc[ZMIN] = BoundaryType::MUR1;
    cfg.bc[ZMAX] = BoundaryType::MUR1;

    cfg.board.enabled = true;
    cfg.board.x1 = pad_x;
    cfg.board.x2 = pad_x + nx_core - 1;
    cfg.board.y1 = pad_y_neg;
    cfg.board.y2 = pad_y_neg + ny_core - 1;

    cfg.ground.enabled = true;
    cfg.ground.z = ground_z;

    int x1_1, x2_1, y1_1, y2_1;
    scale_range(19, 24, sx, x1_1, x2_1);
    scale_range(0, 49, sy, y1_1, y2_1);

    int x1_2, x2_2, y1_2, y2_2;
    scale_range(14, 45, sx, x1_2, x2_2);
    scale_range(50, 88, sy, y1_2, y2_2);

    auto shiftX = [&](int& a, int& b) { a += pad_x; b += pad_x; };
    auto shiftY = [&](int& a, int& b) { a += pad_y_neg; b += pad_y_neg; };

    shiftX(x1_1, x2_1); shiftY(y1_1, y2_1);
    shiftX(x1_2, x2_2); shiftY(y1_2, y2_2);

    cfg.addConductor(x1_1, x2_1, y1_1, y2_1, z_sub_abs);
    cfg.addConductor(x1_2, x2_2, y1_2, y2_2, z_sub_abs);

    int sx_int = nx_core / NX0;
    int src_i_start_core = 19 * sx_int;
    int src_i_end_core = (25 + 1) * sx_int - 1;

    int src_i_start = src_i_start_core + pad_x;
    int src_i_end = src_i_end_core + pad_x;

    int src_plane_y = pad_y_neg;

    cfg.source.enabled = true;
    cfg.source.axis = Axis::AXIS_Y;
    cfg.source.plane_index = src_plane_y;
    cfg.source.r1_min = src_i_start;
    cfg.source.r1_max = src_i_end;
    cfg.source.r2_min = ground_z + 1;
    cfg.source.r2_max = z_sub_abs - 1;
    cfg.source.component = FieldComponent::EZ;
    cfg.source.waveform = WaveformType::GAUSSIAN_PULSE;
    cfg.source.gauss_t0 = REAL(140.0);
    cfg.source.gauss_spread = REAL(38.0);

    cfg.probes_enabled = true;
    cfg.probes.clear();

    int ip = (src_i_start + src_i_end) / 2;
    int jp = src_plane_y + 24;
    int kp = std::max(ground_z + 1, cfg.substrate.z_top - 1);

    cfg.probes.push_back({ ProbeField::E, FieldComponent::EZ, ip, jp, kp });
    cfg.probes.push_back({ ProbeField::H, FieldComponent::HX, ip, jp, kp });

    cfg.port1.enabled = true;
    cfg.port1.name = "patch_port";
    cfg.port1.propagation_axis = Axis::AXIS_Y;
    cfg.port1.probe_V = 0;
    cfg.port1.probe_I = 1;
    cfg.port1.Zref_ohms = REAL(0.0);
    cfg.port1.zref_t0 = 80;
    cfg.port1.zref_t1 = 1200;

    cfg.port2.enabled = false;

    cfg.sparam.enabled = true;
    cfg.sparam.fmax_hz = REAL(12e9);

    cfg.ex.enabled = true;
    cfg.ex.interval = 1000;
    setDefaultExportBounds(cfg, REAL(0.2));
    return cfg;
}

static FDTDConfig makeTxLineFreqSelectiveConfig()
{
    int nx = 2048;
    int ny = 32;
    int nz = 32;

    real dx = REAL(1.0e-3), dy = REAL(1.0e-3), dz = REAL(1.0e-3);
    real Lx = dx * nx, Ly = dy * ny, Lz = dz * nz;

    int z_sub_abs = 1;
    real dt = REAL(0.0);
    int steps = 8192;

    FDTDConfig cfg(nx, ny, nz, Lx, Ly, Lz, dt, steps, z_sub_abs, REAL(1.0));
    cfg.switch_time = 0;

    cfg.bc[XMIN] = BoundaryType::MUR1; cfg.bc[XMAX] = BoundaryType::MUR1;
    cfg.bc[YMIN] = BoundaryType::MUR1; cfg.bc[YMAX] = BoundaryType::MUR1;
    cfg.bc[ZMIN] = BoundaryType::MUR1; cfg.bc[ZMAX] = BoundaryType::MUR1;

    cfg.board.enabled = false;
    cfg.ground.enabled = false;
    cfg.conductors.clear();

    cfg.source.enabled = true;
    cfg.source.axis = Axis::AXIS_X;
    cfg.source.plane_index = 16;
    cfg.source.r1_min = ny / 2 - 2; cfg.source.r1_max = ny / 2 + 2;
    cfg.source.r2_min = nz / 2 - 2; cfg.source.r2_max = nz / 2 + 2;
    cfg.source.component = FieldComponent::EY;
    cfg.source.waveform = WaveformType::GAUSSIAN_PULSE;
    cfg.source.gauss_t0 = REAL(70.0);
    cfg.source.gauss_spread = REAL(22.0);

    cfg.load.type = LoadType::PARALLEL_RLC;
    cfg.load.axis = Axis::AXIS_X;
    cfg.load.plane_index = nx - 8;
    cfg.load.r1_min = ny / 2 - 2; cfg.load.r1_max = ny / 2 + 2;
    cfg.load.r2_min = nz / 2 - 2; cfg.load.r2_max = nz / 2 + 2;
    cfg.load.component = FieldComponent::EY;
    cfg.load.R = REAL(377.0);
    cfg.load.C = REAL(2e-12);
    real f0 = REAL(2.0e9);
    real w0 = REAL(2.0) * PI * f0;
    cfg.load.L = REAL(1.0) / (w0 * w0 * cfg.load.C);

    cfg.probes_enabled = true;
    cfg.probes.clear();
    int jmid = ny / 2;
    int kmid = nz / 2;

    int x1 = 64;
    int x2 = nx - 128;

    cfg.probes.push_back({ ProbeField::E, FieldComponent::EY, x1, jmid, kmid });
    cfg.probes.push_back({ ProbeField::H, FieldComponent::HZ, x1, jmid, kmid });
    cfg.probes.push_back({ ProbeField::E, FieldComponent::EY, x2, jmid, kmid });
    cfg.probes.push_back({ ProbeField::H, FieldComponent::HZ, x2, jmid, kmid });

    cfg.port1.enabled = true;
    cfg.port1.name = "tx_port1";
    cfg.port1.propagation_axis = Axis::AXIS_X;
    cfg.port1.probe_V = 0;
    cfg.port1.probe_I = 1;
    cfg.port1.Zref_ohms = REAL(377.0);
    cfg.port1.zref_t0 = 30;
    cfg.port1.zref_t1 = 300;

    cfg.port2.enabled = true;
    cfg.port2.name = "tx_port2";
    cfg.port2.propagation_axis = Axis::AXIS_X;
    cfg.port2.probe_V = 2;
    cfg.port2.probe_I = 3;
    cfg.port2.Zref_ohms = REAL(377.0);
    cfg.port2.zref_t0 = 30;
    cfg.port2.zref_t1 = 300;

    cfg.sparam.enabled = true;
    cfg.sparam.fmax_hz = REAL(5e9);

    cfg.ex.enabled = true;
    cfg.ex.interval = 200;
    setDefaultExportBounds(cfg, REAL(0.08));
    return cfg;
}

static FDTDConfig makeFreeSpaceMurPulseConfig()
{
    int nx = 256, ny = 256, nz = 256;
    real dx = REAL(1.5e-3), dy = REAL(1.5e-3), dz = REAL(1.5e-3);
    real Lx = dx * nx, Ly = dy * ny, Lz = dz * nz;

    int z_sub_abs = 1;
    real dt = REAL(0.0);
    int steps = 2400;

    FDTDConfig cfg(nx, ny, nz, Lx, Ly, Lz, dt, steps, z_sub_abs, REAL(1.0));
    cfg.switch_time = 0;

    cfg.bc[XMIN] = BoundaryType::MUR1; cfg.bc[XMAX] = BoundaryType::MUR1;
    cfg.bc[YMIN] = BoundaryType::MUR1; cfg.bc[YMAX] = BoundaryType::MUR1;
    cfg.bc[ZMIN] = BoundaryType::MUR1; cfg.bc[ZMAX] = BoundaryType::MUR1;

    cfg.board.enabled = false;
    cfg.ground.enabled = false;
    cfg.conductors.clear();

    cfg.source.enabled = true;
    cfg.source.axis = Axis::AXIS_Z;
    cfg.source.plane_index = nz / 2;
    cfg.source.r1_min = nx / 2 - 2; cfg.source.r1_max = nx / 2 + 2;
    cfg.source.r2_min = ny / 2 - 2; cfg.source.r2_max = ny / 2 + 2;
    cfg.source.component = FieldComponent::EZ;
    cfg.source.waveform = WaveformType::GAUSSIAN_PULSE;
    cfg.source.gauss_t0 = REAL(50.0);
    cfg.source.gauss_spread = REAL(16.0);

    cfg.probes_enabled = true;
    cfg.probes.clear();
    cfg.probes.push_back({ ProbeField::E, FieldComponent::EZ, nx / 2, ny / 2, nz / 2 + 20 });
    cfg.probes.push_back({ ProbeField::H, FieldComponent::HX, nx / 2, ny / 2, nz / 2 + 20 });

    cfg.port1.enabled = true;
    cfg.port1.name = "fs_port";
    cfg.port1.probe_V = 0;
    cfg.port1.probe_I = 1;
    cfg.port1.Zref_ohms = REAL(377.0);
    cfg.port1.zref_t0 = 10;
    cfg.port1.zref_t1 = 200;

    cfg.port2.enabled = false;

    cfg.sparam.enabled = true;
    cfg.sparam.fmax_hz = REAL(2e9);

    cfg.ex.enabled = true;
    cfg.ex.interval = 200;
    setDefaultExportBounds(cfg, REAL(0.10));
    return cfg;
}

int main()
{
    if (_mkdir(OUTPUT_DIR) == -1 && errno != EEXIST) {
        fprintf(stderr, "Failed to create output directory: %s\n", OUTPUT_DIR);
        return 1;
    }

    printf("Output dir: %s\n", OUTPUT_DIR);

    ExampleCase which = ExampleCase::PATCH_ANTENNA_SPARAM;
    //ExampleCase which = ExampleCase::TX_LINE_FREQ_SELECTIVE_LOAD;
    //ExampleCase which = ExampleCase::FREE_SPACE_PULSE_MUR;

    FDTDConfig cfg = (which == ExampleCase::PATCH_ANTENNA_SPARAM) ?
        makePatchAntennaSParamConfig() :
        (which == ExampleCase::TX_LINE_FREQ_SELECTIVE_LOAD) ?
        makeTxLineFreqSelectiveConfig() :
        makeFreeSpaceMurPulseConfig();

    if (cfg.ex.enabled && EXPORT_FULL_DOMAIN) {
        cfg.ex.i0 = 0; cfg.ex.i1 = cfg.nx - 1;
        cfg.ex.j0 = 0; cfg.ex.j1 = cfg.ny - 1;
        cfg.ex.k0 = 0; cfg.ex.k1 = cfg.nz - 1;
        printf("[Export] EXPORT_FULL_DOMAIN = true (export bounds overridden to full domain)\n");
    }

    SimSnapshotConfig snap;
    snap.enabled = false;
    snap.interval = 50;
    snap.k_plane = 2;

    bool enable_realtime_io = false;
    CUDAFDTDSolver solver(cfg, enable_realtime_io);

    const uint64_t VTK_CACHE_BYTES = 4ull * 1024ull * 1024ull * 1024ull;
    vtkio::VTKRamCache vtkcache(OUTPUT_DIR, VTK_CACHE_BYTES);

    if (cfg.ex.enabled) {
        auto staticBlob = vtkio::build_vtk_static_geometry_blob(
            cfg,
            cfg.ex.i0, cfg.ex.i1,
            cfg.ex.j0, cfg.ex.j1,
            cfg.ex.k0, cfg.ex.k1);

        char path[260];
        std::snprintf(path, sizeof(path), "%s\\static_geometry.vtk", OUTPUT_DIR);
        vtkio::write_blob_to_file_or_die(path, staticBlob);
        printf("[Export] Wrote %s\n", path);
    }

    int warmup_steps = 0;
    printf("Warmup: %d steps\n", warmup_steps);
    for (int i = 0; i < warmup_steps; i++) solver.step();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    printf("Starting simulation (%d steps)...\n", cfg.total_steps);
    cudaEventRecord(start);

    int frame = 0;
    for (int n = 0; n < cfg.total_steps; n++) {
        solver.step();

        if (snap.enabled && (n % snap.interval == 0)) {
            char basename[260];
            snprintf(basename, sizeof(basename), "%s\\junk", OUTPUT_DIR);
            solver.writeFrameSliceLegacy(basename, frame++, snap);
        }

        if (cfg.ex.enabled && (n % cfg.ex.interval == 0)) {
            std::vector<real> Ex, Ey, Ez, Hx, Hy, Hz;
            solver.downloadSubregionFields(cfg.ex.i0, cfg.ex.i1, cfg.ex.j0, cfg.ex.j1, cfg.ex.k0, cfg.ex.k1,
                Ex, Ey, Ez, Hx, Hy, Hz);

            // fields only, geometry is written once so the files stay small
            auto blob = vtkio::build_vtk_fields_only_blob(
                cfg,
                cfg.ex.i0, cfg.ex.i1,
                cfg.ex.j0, cfg.ex.j1,
                cfg.ex.k0, cfg.ex.k1,
                Ex, Ey, Ez, Hx, Hy, Hz);

            char fname[64];
            std::snprintf(fname, sizeof(fname), "fields_%06d.vtk", n);
            vtkcache.push(n, fname, std::move(blob));
        }
    }

    vtkcache.flush();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    double elapsed = elapsed_ms / 1000.0;
    double total_cells = (double)cfg.nx * cfg.ny * cfg.nz * cfg.total_steps;

    printf("\n=== Performance Results ===\n");
    printf("Elapsed: %.6f s\n", elapsed);
    printf("Throughput: %.3f MCells/s\n", total_cells / elapsed / 1e6);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    if (cfg.sparam.enabled && cfg.probes_enabled) {
        std::vector<real> probeOut;
        int P = 0, steps = 0;
        solver.downloadProbes(probeOut, P, steps);

        if (P <= 0 || steps <= 0) {
            printf("[Sparam] No probes recorded.\n");
        }
        else {
            auto getProbeSeries = [&](int probeIdx) -> std::vector<real> {
                std::vector<real> s(steps, REAL(0.0));
                if (probeIdx < 0 || probeIdx >= P) return s;
                const real* base = probeOut.data() + (size_t)probeIdx * (size_t)steps;
                for (int t = 0; t < steps; t++) s[t] = base[t];
                return s;
                };

            std::vector<real> V1 = getProbeSeries(cfg.port1.probe_V);
            std::vector<real> I1 = getProbeSeries(cfg.port1.probe_I);

            real Z1 = cfg.port1.Zref_ohms;
            if (Z1 <= REAL(0.0)) {
                Z1 = estimate_Zref_ohms(V1, I1, cfg.port1.zref_t0, cfg.port1.zref_t1);
                printf("[Sparam] Auto-estimated Zref for %s: %.3f ohms\n", cfg.port1.name, (double)Z1);
            }
            else {
                printf("[Sparam] Using fixed Zref for %s: %.3f ohms\n", cfg.port1.name, (double)Z1);
            }

            std::vector<real> a1p, a1m;
            compute_a_waves(V1, I1, Z1, a1p, a1m);

            bool have2 = cfg.port2.enabled && cfg.port2.probe_V >= 0 && cfg.port2.probe_I >= 0;
            std::vector<real> V2, I2, a2p, dummy;
            if (have2) {
                V2 = getProbeSeries(cfg.port2.probe_V);
                I2 = getProbeSeries(cfg.port2.probe_I);

                real Z2 = cfg.port2.Zref_ohms;
                if (Z2 <= REAL(0.0)) Z2 = estimate_Zref_ohms(V2, I2, cfg.port2.zref_t0, cfg.port2.zref_t1);
                printf("[Sparam] Using Zref for %s: %.3f ohms\n", cfg.port2.name, (double)Z2);
                compute_a_waves(V2, I2, Z2, a2p, dummy);
            }

            {
                char path[260];
                sprintf(path, "%s\\port_signals.csv", OUTPUT_DIR);
                std::vector<std::pair<const char*, std::vector<real>>> sigs;
                sigs.push_back({ "V1", V1 });
                sigs.push_back({ "I1", I1 });
                if (have2) { sigs.push_back({ "V2", V2 }); sigs.push_back({ "I2", I2 }); }
                write_port_csv(path, cfg.dt, sigs);
                printf("[Sparam] Wrote %s\n", path);
            }

            {
                char path[260];
                sprintf(path, "%s\\sparams.csv", OUTPUT_DIR);
                write_sparams_csv(path, cfg.dt, cfg.sparam.fmax_hz, a1p, &a1m, have2 ? &a2p : nullptr);
                printf("[Sparam] Wrote %s\n", path);
            }
        }
    }

    printf("\nSimulation complete!\n");
    return 0;
}
