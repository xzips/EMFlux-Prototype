#include "fdtd_solver.cuh"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(1); \
    } \
} while(0)

__constant__ DeviceConstants d_const;

#define TILE_X 32
#define TILE_Y 8
#define TILE_Z 2

#define H_LX (TILE_X + 2)
#define H_LY (TILE_Y + 2)
#define H_LZ (TILE_Z + 2)

#define E_LX (TILE_X + 1)
#define E_LY (TILE_Y + 1)
#define E_LZ (TILE_Z + 1)

__device__ __forceinline__ int Hs(int lx, int ly, int lz) { return (lz * H_LY + ly) * H_LX + lx; }
__device__ __forceinline__ int Es(int lx, int ly, int lz) { return (lz * E_LY + ly) * E_LX + lx; }

__device__ __forceinline__ bool inBoardXY_dev(int i, int j) {
    if (!d_const.board_enabled) return true;
    return (i >= d_const.board_x1 && i <= d_const.board_x2 &&
        j >= d_const.board_y1 && j <= d_const.board_y2);
}

__device__ __forceinline__ real gaussian_pulse(int t, real t0, real spread) {
    real x = ((real)t - t0) / spread;
    return __expf(-(x * x));
}

__device__ __forceinline__ void apply_source(int i, int j, int k, int ntime,
    real& Exv, real& Eyv, real& Ezv)
{
    if (!d_const.src_enabled) return;

    if (d_const.src_axis == (int)Axis::AXIS_Y) {
        if (j != d_const.src_plane) return;
        if (i < d_const.src_r1_min || i > d_const.src_r1_max) return;
        if (k < d_const.src_r2_min || k > d_const.src_r2_max) return;
    }
    else if (d_const.src_axis == (int)Axis::AXIS_X) {
        if (i != d_const.src_plane) return;
        if (j < d_const.src_r1_min || j > d_const.src_r1_max) return;
        if (k < d_const.src_r2_min || k > d_const.src_r2_max) return;
    }
    else {
        if (k != d_const.src_plane) return;
        if (i < d_const.src_r1_min || i > d_const.src_r1_max) return;
        if (j < d_const.src_r2_min || j > d_const.src_r2_max) return;
    }

    real s = REAL(0.0);
    if (d_const.src_wave == (int)WaveformType::GAUSSIAN_PULSE) {
        s = gaussian_pulse(ntime, d_const.src_t0, d_const.src_spread);
    }

    switch ((FieldComponent)d_const.src_comp) {
    case FieldComponent::EX: Exv = s; break;
    case FieldComponent::EY: Eyv = s; break;
    case FieldComponent::EZ: Ezv = s; break;
    default: break;
    }
}

__device__ __forceinline__ void apply_pec_geometry(int i, int j, int k,
    real& Exv, real& Eyv,
    int num_conductors, const int* __restrict__ cond_data)
{
    // finite ground sheet (tangential E = 0)
    if (d_const.ground_enabled && k == d_const.ground_z && inBoardXY_dev(i, j)) {
        Exv = REAL(0.0);
        Eyv = REAL(0.0);
    }

    // conductor rectangles on z-plane (patch/feed copper)
    for (int c = 0; c < num_conductors; c++) {
        int x1 = cond_data[c * 5 + 0], x2 = cond_data[c * 5 + 1];
        int y1 = cond_data[c * 5 + 2], y2 = cond_data[c * 5 + 3];
        int z = cond_data[c * 5 + 4];
        if (k != z) continue;

        if (i >= x1 && i <= x2 && j >= y1 && j <= y2) {
            Exv = REAL(0.0); Eyv = REAL(0.0);
        }
        if (i == x2 + 1 && i < d_const.nx && j >= y1 && j <= y2) {
            Eyv = REAL(0.0);
        }
        if (j == y2 + 1 && j < d_const.ny && i >= x1 && i <= x2) {
            Exv = REAL(0.0);
        }
    }
}

__device__ __forceinline__ void selectECoefs(int k, bool inBoard,
    real& cx, real& cy, real& cz)
{
    if (!inBoard) {
        cx = d_const.tEPX; cy = d_const.tEPY; cz = d_const.tEPZ;
        return;
    }

    if (k > d_const.substrate_top_z) {
        cx = d_const.tEPX; cy = d_const.tEPY; cz = d_const.tEPZ;
    }
    else if (k == d_const.substrate_top_z) {
        cx = d_const.tEBX; cy = d_const.tEBY; cz = d_const.tEBZ;
    }
    else if (d_const.ground_enabled && k > d_const.ground_z) {
        cx = d_const.tERX; cy = d_const.tERY; cz = d_const.tERZ;
    }
    else {
        cx = d_const.tEPX; cy = d_const.tEPY; cz = d_const.tEPZ;
    }
}

__global__ void updateEH_fused_kernel(
    const real* __restrict__ Ex_old,
    const real* __restrict__ Ey_old,
    const real* __restrict__ Ez_old,
    const real* __restrict__ Hx_old,
    const real* __restrict__ Hy_old,
    const real* __restrict__ Hz_old,
    real* __restrict__ Ex_new,
    real* __restrict__ Ey_new,
    real* __restrict__ Ez_new,
    real* __restrict__ Hx_new,
    real* __restrict__ Hy_new,
    real* __restrict__ Hz_new,
    int ntime,
    int num_conductors,
    const int* __restrict__ cond_data)
{
    const int nx = d_const.nx, ny = d_const.ny, nz = d_const.nz;

    const int i0 = (int)blockIdx.x * TILE_X;
    const int j0 = (int)blockIdx.y * TILE_Y;
    const int k0 = (int)blockIdx.z * TILE_Z;

    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int tz = (int)threadIdx.z;

    const int tid = tx + blockDim.x * (ty + blockDim.y * tz);
    const int nthreads = blockDim.x * blockDim.y * blockDim.z;

    __shared__ real sHx[H_LX * H_LY * H_LZ];
    __shared__ real sHy[H_LX * H_LY * H_LZ];
    __shared__ real sHz[H_LX * H_LY * H_LZ];
    __shared__ real sEx[E_LX * E_LY * E_LZ];
    __shared__ real sEy[E_LX * E_LY * E_LZ];
    __shared__ real sEz[E_LX * E_LY * E_LZ];

    // load H tile + halo
    const int H_SIZE = H_LX * H_LY * H_LZ;
    for (int t = tid; t < H_SIZE; t += nthreads) {
        int lx = t % H_LX;
        int tmp = t / H_LX;
        int ly = tmp % H_LY;
        int lz = tmp / H_LY;

        int gi = i0 + (lx - 1);
        int gj = j0 + (ly - 1);
        int gk = k0 + (lz - 1);

        real hx = REAL(0.0), hy = REAL(0.0), hz = REAL(0.0);
        if ((unsigned)gi < (unsigned)nx &&
            (unsigned)gj < (unsigned)ny &&
            (unsigned)gk < (unsigned)nz)
        {
            int g = idx3(gi, gj, gk, nx, ny);
            hx = Hx_old[g]; hy = Hy_old[g]; hz = Hz_old[g];
        }
        sHx[t] = hx; sHy[t] = hy; sHz[t] = hz;
    }

    // load E tile (+1 forward)
    const int E_SIZE = E_LX * E_LY * E_LZ;
    for (int t = tid; t < E_SIZE; t += nthreads) {
        int lx = t % E_LX;
        int tmp = t / E_LX;
        int ly = tmp % E_LY;
        int lz = tmp / E_LY;

        int gi = i0 + lx;
        int gj = j0 + ly;
        int gk = k0 + lz;

        real ex = REAL(0.0), ey = REAL(0.0), ez = REAL(0.0);
        if ((unsigned)gi < (unsigned)nx &&
            (unsigned)gj < (unsigned)ny &&
            (unsigned)gk < (unsigned)nz)
        {
            int g = idx3(gi, gj, gk, nx, ny);
            ex = Ex_old[g]; ey = Ey_old[g]; ez = Ez_old[g];
        }
        sEx[t] = ex; sEy[t] = ey; sEz[t] = ez;
    }

    __syncthreads();

    // E update, then PEC and source
    for (int t = tid; t < E_SIZE; t += nthreads) {
        int lx = t % E_LX;
        int tmp = t / E_LX;
        int ly = tmp % E_LY;
        int lz = tmp / E_LY;

        int i = i0 + lx;
        int j = j0 + ly;
        int k = k0 + lz;

        if (!((unsigned)i < (unsigned)nx &&
            (unsigned)j < (unsigned)ny &&
            (unsigned)k < (unsigned)nz))
            continue;

        const int hi = lx + 1, hj = ly + 1, hk = lz + 1;

        real Exv = sEx[t];
        real Eyv = sEy[t];
        real Ezv = sEz[t];

        bool inBoard = inBoardXY_dev(i, j);

        real cx, cy, cz;
        selectECoefs(k, inBoard, cx, cy, cz);

        if (j >= 1 && j < ny - 1 && k >= 1) {
            real Hz_g = sHz[Hs(hi, hj, hk)];
            real Hz_jm1 = sHz[Hs(hi, hj - 1, hk)];
            real Hy_g = sHy[Hs(hi, hj, hk)];
            real Hy_km1 = sHy[Hs(hi, hj, hk - 1)];
            Exv += cy * (Hz_g - Hz_jm1) - cz * (Hy_g - Hy_km1);
        }

        if (i >= 1 && k >= 1 && j < ny - 1) {
            real Hx_g = sHx[Hs(hi, hj, hk)];
            real Hx_km1 = sHx[Hs(hi, hj, hk - 1)];
            real Hz_g = sHz[Hs(hi, hj, hk)];
            real Hz_im1 = sHz[Hs(hi - 1, hj, hk)];
            Eyv += cz * (Hx_g - Hx_km1) - cx * (Hz_g - Hz_im1);
        }

        if (i >= 1 && j >= 1 && j < ny - 1) {
            real cx2 = d_const.tEPX, cy2 = d_const.tEPY;
            if (inBoard && d_const.ground_enabled &&
                k <= (d_const.substrate_top_z - 1) && k > d_const.ground_z) {
                cx2 = d_const.tERX;
                cy2 = d_const.tERY;
            }
            real Hy_g = sHy[Hs(hi, hj, hk)];
            real Hy_im1 = sHy[Hs(hi - 1, hj, hk)];
            real Hx_g = sHx[Hs(hi, hj, hk)];
            real Hx_jm1 = sHx[Hs(hi, hj - 1, hk)];
            Ezv += cx2 * (Hy_g - Hy_im1) - cy2 * (Hx_g - Hx_jm1);
        }

        apply_pec_geometry(i, j, k, Exv, Eyv, num_conductors, cond_data);
        apply_source(i, j, k, ntime, Exv, Eyv, Ezv);

        sEx[t] = Exv; sEy[t] = Eyv; sEz[t] = Ezv;
    }

    // Mur needs the updated E from every thread
    __syncthreads();

    // Mur
    {
        const bool hasMur =
            (d_const.bc_xmin == (int)BoundaryType::MUR1) ||
            (d_const.bc_xmax == (int)BoundaryType::MUR1) ||
            (d_const.bc_ymin == (int)BoundaryType::MUR1) ||
            (d_const.bc_ymax == (int)BoundaryType::MUR1) ||
            (d_const.bc_zmin == (int)BoundaryType::MUR1) ||
            (d_const.bc_zmax == (int)BoundaryType::MUR1);

        if (hasMur) {
            const real ax = d_const.abcFSx;
            const real ay = d_const.abcFSy;
            const real az = d_const.abcFSz;

            for (int t2 = tid; t2 < E_SIZE; t2 += nthreads) {
                int lx = t2 % E_LX;
                int tmp = t2 / E_LX;
                int ly = tmp % E_LY;
                int lz = tmp / E_LY;

                int i = i0 + lx;
                int j = j0 + ly;
                int k = k0 + lz;

                if (!((unsigned)i < (unsigned)nx &&
                    (unsigned)j < (unsigned)ny &&
                    (unsigned)k < (unsigned)nz))
                    continue;

                const int idx0 = Es(lx, ly, lz);

                bool on_xmin = (d_const.bc_xmin == (int)BoundaryType::MUR1 && i == 0);
                bool on_xmax = (d_const.bc_xmax == (int)BoundaryType::MUR1 && i == nx - 1);
                bool on_ymin = (d_const.bc_ymin == (int)BoundaryType::MUR1 && j == 0);
                bool on_ymax = (d_const.bc_ymax == (int)BoundaryType::MUR1 && j == ny - 1);
                bool on_zmin = (d_const.bc_zmin == (int)BoundaryType::MUR1 && k == 0);
                bool on_zmax = (d_const.bc_zmax == (int)BoundaryType::MUR1 && k == nz - 1);

                int faces =
                    (int)on_xmin + (int)on_xmax +
                    (int)on_ymin + (int)on_ymax +
                    (int)on_zmin + (int)on_zmax;

                if (faces == 0) {
                    continue;
                }

                if (faces == 1) {
                    if (on_xmin && nx >= 2 &&
                        j > 0 && j < ny - 1 &&
                        k > 0 && k < nz - 1)
                    {
                        int g0 = idx3(0, j, k, nx, ny);
                        int g1 = idx3(1, j, k, nx, ny);
                        int li_n = lx + 1;
                        int idx_n = Es(li_n, ly, lz);

                        real Ey_old_g0 = Ey_old[g0];
                        real Ey_new_g1 = sEy[idx_n];
                        real Ey_old_g1 = Ey_old[g1];
                        (void)Ey_old_g1;

                        real Ez_old_g0 = Ez_old[g0];
                        real Ez_new_g1 = sEz[idx_n];
                        real Ez_old_g1 = Ez_old[g1];
                        (void)Ez_old_g1;

                        sEy[idx0] = Ey_old_g1 + ax * (Ey_new_g1 - Ey_old_g0);
                        sEz[idx0] = Ez_old_g1 + ax * (Ez_new_g1 - Ez_old_g0);
                    }
                    else if (on_xmax && nx >= 2 &&
                        j > 0 && j < ny - 1 &&
                        k > 0 && k < nz - 1)
                    {
                        int g0 = idx3(nx - 1, j, k, nx, ny);
                        int g1 = idx3(nx - 2, j, k, nx, ny);
                        int li_n = lx - 1;
                        int idx_n = Es(li_n, ly, lz);

                        real Ey_old_g0 = Ey_old[g0];
                        real Ey_new_g1 = sEy[idx_n];
                        real Ey_old_g1 = Ey_old[g1];
                        (void)Ey_old_g1;

                        real Ez_old_g0 = Ez_old[g0];
                        real Ez_new_g1 = sEz[idx_n];
                        real Ez_old_g1 = Ez_old[g1];
                        (void)Ez_old_g1;

                        sEy[idx0] = Ey_old_g1 + ax * (Ey_new_g1 - Ey_old_g0);
                        sEz[idx0] = Ez_old_g1 + ax * (Ez_new_g1 - Ez_old_g0);
                    }

                    else if (on_ymin && ny >= 2 &&
                        i > 0 && i < nx - 1 &&
                        k > 0 && k < nz - 1)
                    {
                        int g0 = idx3(i, 0, k, nx, ny);
                        int g1 = idx3(i, 1, k, nx, ny);
                        int lj_n = ly + 1;
                        int idx_n = Es(lx, lj_n, lz);

                        real Ex_old_g0 = Ex_old[g0];
                        real Ex_new_g1 = sEx[idx_n];
                        real Ex_old_g1 = Ex_old[g1];
                        (void)Ex_old_g1;

                        real Ez_old_g0 = Ez_old[g0];
                        real Ez_new_g1 = sEz[idx_n];
                        real Ez_old_g1 = Ez_old[g1];
                        (void)Ez_old_g1;

                        sEx[idx0] = Ex_old_g1 + ay * (Ex_new_g1 - Ex_old_g0);
                        sEz[idx0] = Ez_old_g1 + ay * (Ez_new_g1 - Ez_old_g0);
                    }
                    else if (on_ymax && ny >= 2 &&
                        i > 0 && i < nx - 1 &&
                        k > 0 && k < nz - 1)
                    {
                        int g0 = idx3(i, ny - 1, k, nx, ny);
                        int g1 = idx3(i, ny - 2, k, nx, ny);
                        int lj_n = ly - 1;
                        int idx_n = Es(lx, lj_n, lz);

                        real Ex_old_g0 = Ex_old[g0];
                        real Ex_new_g1 = sEx[idx_n];
                        real Ex_old_g1 = Ex_old[g1];
                        (void)Ex_old_g1;

                        real Ez_old_g0 = Ez_old[g0];
                        real Ez_new_g1 = sEz[idx_n];
                        real Ez_old_g1 = Ez_old[g1];
                        (void)Ez_old_g1;

                        sEx[idx0] = Ex_old_g1 + ay * (Ex_new_g1 - Ex_old_g0);
                        sEz[idx0] = Ez_old_g1 + ay * (Ez_new_g1 - Ez_old_g0);
                    }

                    else if (on_zmin && nz >= 2 &&
                        i > 0 && i < nx - 1 &&
                        j > 0 && j < ny - 1)
                    {
                        int g0 = idx3(i, j, 0, nx, ny);
                        int g1 = idx3(i, j, 1, nx, ny);
                        int lk_n = lz + 1;
                        int idx_n = Es(lx, ly, lk_n);

                        real Ex_old_g0 = Ex_old[g0];
                        real Ex_new_g1 = sEx[idx_n];
                        real Ex_old_g1 = Ex_old[g1];
                        (void)Ex_old_g1;

                        real Ey_old_g0 = Ey_old[g0];
                        real Ey_new_g1 = sEy[idx_n];
                        real Ey_old_g1 = Ey_old[g1];
                        (void)Ey_old_g1;

                        sEx[idx0] = Ex_old_g1 + az * (Ex_new_g1 - Ex_old_g0);
                        sEy[idx0] = Ey_old_g1 + az * (Ey_new_g1 - Ey_old_g0);
                    }
                    else if (on_zmax && nz >= 2 &&
                        i > 0 && i < nx - 1 &&
                        j > 0 && j < ny - 1)
                    {
                        int g0 = idx3(i, j, nz - 1, nx, ny);
                        int g1 = idx3(i, j, nz - 2, nx, ny);
                        int lk_n = lz - 1;
                        int idx_n = Es(lx, ly, lk_n);

                        real Ex_old_g0 = Ex_old[g0];
                        real Ex_new_g1 = sEx[idx_n];
                        real Ex_old_g1 = Ex_old[g1];
                        (void)Ex_old_g1;

                        real Ey_old_g0 = Ey_old[g0];
                        real Ey_new_g1 = sEy[idx_n];
                        real Ey_old_g1 = Ey_old[g1];
                        (void)Ey_old_g1;

                        sEx[idx0] = Ex_old_g1 + az * (Ex_new_g1 - Ex_old_g0);
                        sEy[idx0] = Ey_old_g1 + az * (Ey_new_g1 - Ey_old_g0);
                    }

                }
                // edges and corners: just zero tangential E, otherwise this blows up
                else {
                    if (on_xmin || on_xmax) {
                        sEy[idx0] = REAL(0.0);
                        sEz[idx0] = REAL(0.0);
                    }
                    if (on_ymin || on_ymax) {
                        sEx[idx0] = REAL(0.0);
                        sEz[idx0] = REAL(0.0);
                    }
                    if (on_zmin || on_zmax) {
                        sEx[idx0] = REAL(0.0);
                        sEy[idx0] = REAL(0.0);
                    }
                }
            }
        }
    }

    __syncthreads();

    // H update, write everything back
    const int i_cell = i0 + tx;
    const int j_cell = j0 + ty;
    const int k_cell = k0 + tz;

    if (!((unsigned)i_cell < (unsigned)nx &&
        (unsigned)j_cell < (unsigned)ny &&
        (unsigned)k_cell < (unsigned)nz))
        return;

    int g = idx3(i_cell, j_cell, k_cell, nx, ny);

    int li = tx, lj = ty, lk = tz;
    Ex_new[g] = sEx[Es(li, lj, lk)];
    Ey_new[g] = sEy[Es(li, lj, lk)];
    Ez_new[g] = sEz[Es(li, lj, lk)];

    int hi = li + 1, hj = lj + 1, hk = lk + 1;

    real Hxv = sHx[Hs(hi, hj, hk)];
    real Hyv = sHy[Hs(hi, hj, hk)];
    real Hzv = sHz[Hs(hi, hj, hk)];

    if (j_cell < ny - 1 && k_cell < nz - 1) {
        real Ey_kp1 = sEy[Es(li, lj, lk + 1)];
        real Ey_g = sEy[Es(li, lj, lk)];
        real Ez_jp1 = sEz[Es(li, lj + 1, lk)];
        real Ez_g = sEz[Es(li, lj, lk)];
        Hxv += d_const.tMUZ * (Ey_kp1 - Ey_g) - d_const.tMUY * (Ez_jp1 - Ez_g);
    }
    if (i_cell < nx - 1 && k_cell < nz - 1) {
        real Ez_ip1 = sEz[Es(li + 1, lj, lk)];
        real Ez_g = sEz[Es(li, lj, lk)];
        real Ex_kp1 = sEx[Es(li, lj, lk + 1)];
        real Ex_g = sEx[Es(li, lj, lk)];
        Hyv += d_const.tMUX * (Ez_ip1 - Ez_g) - d_const.tMUZ * (Ex_kp1 - Ex_g);
    }
    if (i_cell < nx - 1 && j_cell < ny - 1) {
        real Ex_jp1 = sEx[Es(li, lj + 1, lk)];
        real Ex_g = sEx[Es(li, lj, lk)];
        real Ey_ip1 = sEy[Es(li + 1, lj, lk)];
        real Ey_g = sEy[Es(li, lj, lk)];
        Hzv += d_const.tMUY * (Ex_jp1 - Ex_g) - d_const.tMUX * (Ey_ip1 - Ey_g);
    }

    Hx_new[g] = Hxv;
    Hy_new[g] = Hyv;
    Hz_new[g] = Hzv;
}

__global__ void record_probes_kernel(const real* Ex, const real* Ey, const real* Ez,
    const real* Hx, const real* Hy, const real* Hz,
    const int* lin, const int* comp, const int* isH,
    real* series, int P, int steps, int t)
{
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= P) return;
    if (t >= steps) return;

    int g = lin[p];
    real v = REAL(0.0);

    if (isH[p]) {
        switch ((FieldComponent)comp[p]) {
        case FieldComponent::HX: v = Hx[g]; break;
        case FieldComponent::HY: v = Hy[g]; break;
        case FieldComponent::HZ: v = Hz[g]; break;
        default: v = REAL(0.0); break;
        }
    }
    else {
        switch ((FieldComponent)comp[p]) {
        case FieldComponent::EX: v = Ex[g]; break;
        case FieldComponent::EY: v = Ey[g]; break;
        case FieldComponent::EZ: v = Ez[g]; break;
        default: v = REAL(0.0); break;
        }
    }

    series[(size_t)p * (size_t)steps + (size_t)t] = v;
}

__global__ void pack_subregion_kernel(
    int nx, int ny,
    int i0, int j0, int k0,
    int ni, int nj, int nk,
    const real* Ex, const real* Ey, const real* Ez,
    const real* Hx, const real* Hy, const real* Hz,
    real* oEx, real* oEy, real* oEz,
    real* oHx, real* oHy, real* oHz)
{
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int N = ni * nj * nk;
    for (int t = tid; t < N; t += (int)(gridDim.x * blockDim.x)) {
        int ii = t % ni;
        int tmp = t / ni;
        int jj = tmp % nj;
        int kk = tmp / nj;

        int i = i0 + ii;
        int j = j0 + jj;
        int k = k0 + kk;

        int g = idx3(i, j, k, nx, ny);
        oEx[t] = Ex[g]; oEy[t] = Ey[g]; oEz[t] = Ez[g];
        oHx[t] = Hx[g]; oHy[t] = Hy[g]; oHz[t] = Hz[g];
    }
}

CUDAFDTDSolver::CUDAFDTDSolver(const FDTDConfig& cfg, bool enable_realtime_io)
    : cfg_(cfg), enable_realtime_io_(enable_realtime_io)
{
    size_t N = (size_t)cfg_.nx * (size_t)cfg_.ny * (size_t)cfg_.nz;
    size_t bytes = N * sizeof(real);

    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaMalloc(&d_Ex_[b], bytes));
        CUDA_CHECK(cudaMalloc(&d_Ey_[b], bytes));
        CUDA_CHECK(cudaMalloc(&d_Ez_[b], bytes));
        CUDA_CHECK(cudaMalloc(&d_Hx_[b], bytes));
        CUDA_CHECK(cudaMalloc(&d_Hy_[b], bytes));
        CUDA_CHECK(cudaMalloc(&d_Hz_[b], bytes));
        CUDA_CHECK(cudaMemset(d_Ex_[b], 0, bytes));
        CUDA_CHECK(cudaMemset(d_Ey_[b], 0, bytes));
        CUDA_CHECK(cudaMemset(d_Ez_[b], 0, bytes));
        CUDA_CHECK(cudaMemset(d_Hx_[b], 0, bytes));
        CUDA_CHECK(cudaMemset(d_Hy_[b], 0, bytes));
        CUDA_CHECK(cudaMemset(d_Hz_[b], 0, bytes));
    }

    num_cond_ = (int)cfg_.conductors.size();
    if (num_cond_ > 0) {
        std::vector<int> flat;
        flat.reserve((size_t)num_cond_ * 5);
        for (auto& r : cfg_.conductors) {
            flat.push_back(r.x1); flat.push_back(r.x2);
            flat.push_back(r.y1); flat.push_back(r.y2);
            flat.push_back(r.z);
        }
        CUDA_CHECK(cudaMalloc(&d_cond_data_, flat.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cond_data_, flat.data(),
            flat.size() * sizeof(int),
            cudaMemcpyHostToDevice));
    }

    P_ = (cfg_.probes_enabled) ? (int)cfg_.probes.size() : 0;
    if (P_ > 0) {
        std::vector<int> lin(P_), comp(P_), isH(P_);
        for (int p = 0; p < P_; p++) {
            auto& pr = cfg_.probes[p];
            lin[p] = idx3(pr.i, pr.j, pr.k, cfg_.nx, cfg_.ny);
            comp[p] = (int)pr.component;
            isH[p] = (pr.field == ProbeField::H) ? 1 : 0;
        }
        CUDA_CHECK(cudaMalloc(&d_probe_lin_, P_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_probe_comp_, P_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_probe_isH_, P_ * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_probe_lin_, lin.data(), P_ * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_probe_comp_, comp.data(), P_ * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_probe_isH_, isH.data(), P_ * sizeof(int), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_probe_series_,
            (size_t)P_ * (size_t)cfg_.total_steps * sizeof(real)));
        CUDA_CHECK(cudaMemset(d_probe_series_, 0,
            (size_t)P_ * (size_t)cfg_.total_steps * sizeof(real)));
    }

    uploadConstants_();
}

CUDAFDTDSolver::~CUDAFDTDSolver() {
    for (int b = 0; b < 2; b++) {
        if (d_Ex_[b]) cudaFree(d_Ex_[b]);
        if (d_Ey_[b]) cudaFree(d_Ey_[b]);
        if (d_Ez_[b]) cudaFree(d_Ez_[b]);
        if (d_Hx_[b]) cudaFree(d_Hx_[b]);
        if (d_Hy_[b]) cudaFree(d_Hy_[b]);
        if (d_Hz_[b]) cudaFree(d_Hz_[b]);
    }
    if (d_cond_data_)    cudaFree(d_cond_data_);
    if (d_probe_lin_)    cudaFree(d_probe_lin_);
    if (d_probe_comp_)   cudaFree(d_probe_comp_);
    if (d_probe_isH_)    cudaFree(d_probe_isH_);
    if (d_probe_series_) cudaFree(d_probe_series_);
}

void CUDAFDTDSolver::uploadConstants_() {
    DeviceConstants h{};
    h.nx = cfg_.nx; h.ny = cfg_.ny; h.nz = cfg_.nz;

    h.substrate_top_z = cfg_.substrate.z_top;
    h.substrate_epsr = cfg_.substrate.epsr;

    h.board_enabled = cfg_.board.enabled ? 1 : 0;
    h.board_x1 = cfg_.board.x1;
    h.board_x2 = cfg_.board.x2;
    h.board_y1 = cfg_.board.y1;
    h.board_y2 = cfg_.board.y2;

    h.ground_enabled = cfg_.ground.enabled ? 1 : 0;
    h.ground_z = cfg_.ground.z;

    h.bc_xmin = (int)cfg_.bc[XMIN];
    h.bc_xmax = (int)cfg_.bc[XMAX];
    h.bc_ymin = (int)cfg_.bc[YMIN];
    h.bc_ymax = (int)cfg_.bc[YMAX];
    h.bc_zmin = (int)cfg_.bc[ZMIN];
    h.bc_zmax = (int)cfg_.bc[ZMAX];

    h.dt = cfg_.dt;
    h.tMUX = cfg_.tMUX; h.tMUY = cfg_.tMUY; h.tMUZ = cfg_.tMUZ;
    h.tEPX = cfg_.tEPX; h.tEPY = cfg_.tEPY; h.tEPZ = cfg_.tEPZ;
    h.tERX = cfg_.tERX; h.tERY = cfg_.tERY; h.tERZ = cfg_.tERZ;
    h.tEBX = cfg_.tEBX; h.tEBY = cfg_.tEBY; h.tEBZ = cfg_.tEBZ;

    h.abcFSx = cfg_.abcFSx;
    h.abcFSy = cfg_.abcFSy;
    h.abcFSz = cfg_.abcFSz;

    h.src_enabled = cfg_.source.enabled ? 1 : 0;
    h.src_axis = (int)cfg_.source.axis;
    h.src_plane = cfg_.source.plane_index;
    h.src_r1_min = cfg_.source.r1_min;
    h.src_r1_max = cfg_.source.r1_max;
    h.src_r2_min = cfg_.source.r2_min;
    h.src_r2_max = cfg_.source.r2_max;
    h.src_comp = (int)cfg_.source.component;
    h.src_wave = (int)cfg_.source.waveform;
    h.src_t0 = cfg_.source.gauss_t0;
    h.src_spread = cfg_.source.gauss_spread;

    h.load_type = (int)cfg_.load.type;
    h.load_axis = (int)cfg_.load.axis;
    h.load_plane = cfg_.load.plane_index;
    h.load_r1_min = cfg_.load.r1_min;
    h.load_r1_max = cfg_.load.r1_max;
    h.load_r2_min = cfg_.load.r2_min;
    h.load_r2_max = cfg_.load.r2_max;
    h.load_comp = (int)cfg_.load.component;
    h.load_R = cfg_.load.R;
    h.load_L = cfg_.load.L;
    h.load_C = cfg_.load.C;

    CUDA_CHECK(cudaMemcpyToSymbol(d_const, &h, sizeof(DeviceConstants)));
}

void CUDAFDTDSolver::step() {
    dim3 block(TILE_X, TILE_Y, TILE_Z);
    dim3 grid((cfg_.nx + TILE_X - 1) / TILE_X,
        (cfg_.ny + TILE_Y - 1) / TILE_Y,
        (cfg_.nz + TILE_Z - 1) / TILE_Z);

    int oldb = cur_;
    int newb = cur_ ^ 1;

    updateEH_fused_kernel << <grid, block >> > (
        d_Ex_[oldb], d_Ey_[oldb], d_Ez_[oldb],
        d_Hx_[oldb], d_Hy_[oldb], d_Hz_[oldb],
        d_Ex_[newb], d_Ey_[newb], d_Ez_[newb],
        d_Hx_[newb], d_Hy_[newb], d_Hz_[newb],
        ntime_,
        num_cond_,
        d_cond_data_);
    CUDA_CHECK(cudaGetLastError());

    cur_ = newb;

    if (P_ > 0 && d_probe_series_) {
        int threads = 128;
        int blocks = (P_ + threads - 1) / threads;
        record_probes_kernel << <blocks, threads >> > (
            d_Ex_[cur_], d_Ey_[cur_], d_Ez_[cur_],
            d_Hx_[cur_], d_Hy_[cur_], d_Hz_[cur_],
            d_probe_lin_, d_probe_comp_, d_probe_isH_,
            d_probe_series_, P_, cfg_.total_steps, ntime_);
        CUDA_CHECK(cudaGetLastError());
    }

    ntime_++;
}

void CUDAFDTDSolver::writeFrameSliceLegacy(const char*, int, const SimSnapshotConfig&) {
}

void CUDAFDTDSolver::downloadSubregionFields(int i0, int i1, int j0, int j1, int k0, int k1,
    std::vector<real>& Ex, std::vector<real>& Ey, std::vector<real>& Ez,
    std::vector<real>& Hx, std::vector<real>& Hy, std::vector<real>& Hz) const
{
    int ni = (i1 - i0 + 1);
    int nj = (j1 - j0 + 1);
    int nk = (k1 - k0 + 1);
    int N = ni * nj * nk;
    size_t bytes = (size_t)N * sizeof(real);

    Ex.resize(N); Ey.resize(N); Ez.resize(N);
    Hx.resize(N); Hy.resize(N); Hz.resize(N);

    real* dEx = nullptr; real* dEy = nullptr; real* dEz = nullptr;
    real* dHx = nullptr; real* dHy = nullptr; real* dHz = nullptr;
    CUDA_CHECK(cudaMalloc(&dEx, bytes));
    CUDA_CHECK(cudaMalloc(&dEy, bytes));
    CUDA_CHECK(cudaMalloc(&dEz, bytes));
    CUDA_CHECK(cudaMalloc(&dHx, bytes));
    CUDA_CHECK(cudaMalloc(&dHy, bytes));
    CUDA_CHECK(cudaMalloc(&dHz, bytes));

    int threads = 256;
    int blocks = std::min(4096, (N + threads - 1) / threads);
    pack_subregion_kernel << <blocks, threads >> > (
        cfg_.nx, cfg_.ny,
        i0, j0, k0, ni, nj, nk,
        d_Ex_[cur_], d_Ey_[cur_], d_Ez_[cur_],
        d_Hx_[cur_], d_Hy_[cur_], d_Hz_[cur_],
        dEx, dEy, dEz, dHx, dHy, dHz);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(Ex.data(), dEx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Ey.data(), dEy, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Ez.data(), dEz, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Hx.data(), dHx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Hy.data(), dHy, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Hz.data(), dHz, bytes, cudaMemcpyDeviceToHost));

    cudaFree(dEx); cudaFree(dEy); cudaFree(dEz);
    cudaFree(dHx); cudaFree(dHy); cudaFree(dHz);
}

void CUDAFDTDSolver::downloadProbes(std::vector<real>& out, int& P, int& steps) const {
    P = P_;
    steps = cfg_.total_steps;
    out.clear();
    if (P_ <= 0 || !d_probe_series_) return;
    out.resize((size_t)P_ * (size_t)steps);
    CUDA_CHECK(cudaMemcpy(out.data(), d_probe_series_,
        out.size() * sizeof(real),
        cudaMemcpyDeviceToHost));
}
