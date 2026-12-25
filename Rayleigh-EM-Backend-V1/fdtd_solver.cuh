#pragma once
#include "fdtd_common.h"
#include <vector>

struct DeviceConstants {
    int nx, ny, nz;

    int substrate_top_z;
    real substrate_epsr;
    int board_enabled;
    int board_x1, board_x2, board_y1, board_y2;
    int ground_enabled;
    int ground_z;

    int bc_xmin, bc_xmax, bc_ymin, bc_ymax, bc_zmin, bc_zmax;

    real dt;
    real tMUX, tMUY, tMUZ;
    real tEPX, tEPY, tEPZ;
    real tERX, tERY, tERZ;
    real tEBX, tEBY, tEBZ;

    real abcFSx, abcFSy, abcFSz;

    int src_enabled;
    int src_axis;
    int src_plane;
    int src_r1_min, src_r1_max;
    int src_r2_min, src_r2_max;
    int src_comp;
    int src_wave;
    real src_t0, src_spread;

    // load, not hooked up in the kernel yet
    int load_type;
    int load_axis;
    int load_plane;
    int load_r1_min, load_r1_max;
    int load_r2_min, load_r2_max;
    int load_comp;
    real load_R, load_L, load_C;
};

class CUDAFDTDSolver {
public:
    CUDAFDTDSolver(const FDTDConfig& cfg, bool enable_realtime_io);
    ~CUDAFDTDSolver();

    void step();

    void writeFrameSliceLegacy(const char* , int , const SimSnapshotConfig& );

    void downloadSubregionFields(int i0, int i1, int j0, int j1, int k0, int k1,
        std::vector<real>& Ex, std::vector<real>& Ey, std::vector<real>& Ez,
        std::vector<real>& Hx, std::vector<real>& Hy, std::vector<real>& Hz) const;

    void downloadProbes(std::vector<real>& out, int& P, int& steps) const;

private:
    FDTDConfig cfg_;
    bool enable_realtime_io_ = false;

    int cur_ = 0;
    int ntime_ = 0;

    real* d_Ex_[2]{};
    real* d_Ey_[2]{};
    real* d_Ez_[2]{};
    real* d_Hx_[2]{};
    real* d_Hy_[2]{};
    real* d_Hz_[2]{};

    int* d_cond_data_ = nullptr; // flat 5-int per conductor
    int num_cond_ = 0;

    int P_ = 0;
    int* d_probe_lin_ = nullptr;      // linear indices
    int* d_probe_comp_ = nullptr;
    int* d_probe_isH_ = nullptr;      // 0 E, 1 H
    real* d_probe_series_ = nullptr;  // size P_*total_steps

    void uploadConstants_();
};
