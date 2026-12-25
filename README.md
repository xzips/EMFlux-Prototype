# EMFlux - GPU electromagnetic simulator prototype

This is one of the first working versions of the GPU FDTD solver I started in fall 2025. I wanted to simulate a patch antenna array for a radar I was building, and openEMS was going to take over a week for one run, so I started writing my own in CUDA. It eventually turned into [RayRF](https://rayrf.com). I'm putting this old version up on its own since the real repo is private, so there's no commit history.

It gets around 14 billion cell updates per second on my RTX 5070 Ti. The whole update (E, H, metal, source and the Mur boundaries) runs in one kernel, and each block copies a small tile of the grid into shared memory before working on it, which is where most of the speed comes from.

To run it, open the solution in Visual Studio 2022 with CUDA 13.0 installed, set it to Release and hit run. The demo is a patch antenna, it takes about a minute and dumps around 1.3 GB of VTK files you can open in ParaView to watch the fields. There are two other demos you can switch to at the top of `main()`.

It only has basic Mur boundaries, so waves bounce back a bit and I wouldn't trust the S11 it spits out. I added PML and fixed that later on.
