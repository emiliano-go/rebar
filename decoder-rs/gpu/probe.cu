// Sizes the GPU port before any of it is written.
//
// The question this answers is not "is a 3070 fast", it is "what fraction of a
// per-byte budget survives the things a GPU makes you pay for": one launch per
// dependent step, and one pass of 12.37 MB of weights over the memory bus for
// every byte generated, because at batch one nothing is reused.
//
// Measured here:
//   launch      one empty kernel launch, back to back, one stream
//   graph       the same launches inside a captured graph, replayed
//   stream      12.37 MB read by a grid-stride loop, reported in GB/s
//   chain       nine dependent kernels each reading 1/9 of the weights, which
//               is the shape of one byte through eight blocks and a head:
//               repeated with and without graph capture, since that is the
//               whole architectural choice.
//
// Build: nvcc -O3 -arch=sm_86 -o probe probe.cu
// A 4 GB card is the smallest target and 12.37 MB of weights plus a windowed KV
// cache fit in it many times over, so capacity is never the constraint; latency
// and launch overhead are.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t e = (call);                                                    \
    if (e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e));          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static const size_t WEIGHT_BYTES = 12370048;  // the real dump is 12.37 MB
static const int CHAIN = 9;                   // eight blocks and the head

__global__ void k_empty() {}

// Reads `n` floats and folds them into one accumulator so the compiler cannot
// delete the loads. This is the bandwidth floor: every byte generated has to
// pull the whole model across the bus at batch one.
__global__ void k_read(const float* __restrict__ w, int n, float* __restrict__ sink) {
  float acc = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    acc += w[i];
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(sink, acc);
  }
}

// A short dependent tail, so the launch is not the only thing measured: this
// stands in for the per-layer arithmetic whose result the next layer needs.
__global__ void k_touch(const float* __restrict__ w, int n, float* __restrict__ sink) {
  __shared__ float s[32];
  float acc = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    acc += w[i] * w[i];
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) atomicAdd(sink, acc);
  if (blockIdx.x == 0 && threadIdx.x == 0) s[0] = *sink;
  (void)s;
}

static float now_us(void) {
  cudaEvent_t a, b;
  static bool made = false;
  static cudaEvent_t s0, s1;
  if (!made) {
    cudaEventCreate(&s0);
    cudaEventCreate(&s1);
    made = true;
  }
  a = s0;
  b = s1;
  (void)a;
  (void)b;
  return 0.0f;
}

static double ms_between(cudaEvent_t a, cudaEvent_t b) {
  cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  return (double)ms;
}

int main(void) {
  int dev = 0;
  cudaDeviceProp p{};
  CHECK(cudaGetDeviceProperties(&p, dev));
  std::printf("device            %s  sm_%d%d  %d SMs  %.1f GB\n", p.name, p.major, p.minor,
              p.multiProcessorCount, p.totalGlobalMem / 1073741824.0);
  std::printf("weight bytes      %.2f MB\n", WEIGHT_BYTES / 1048576.0);

  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));

  // --- launch overhead -----------------------------------------------------
  const int N_LAUNCH = 20000;
  k_empty<<<1, 32>>>();
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(t0));
  for (int i = 0; i < N_LAUNCH; i++) k_empty<<<1, 32>>>();
  CHECK(cudaEventRecord(t1));
  double launch_ms = ms_between(t0, t1);
  std::printf("\nlaunch            %.2f us per empty launch\n", launch_ms * 1000.0 / N_LAUNCH);

  // --- graph replay overhead ----------------------------------------------
  cudaStream_t cap;
  CHECK(cudaStreamCreate(&cap));
  cudaGraph_t g = nullptr;
  CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < 1000; i++) k_empty<<<1, 32, 0, cap>>>();
  CHECK(cudaStreamEndCapture(cap, &g));
  cudaGraphExec_t ge = nullptr;
  CHECK(cudaGraphInstantiate(&ge, g, 0));
  CHECK(cudaGraphLaunch(ge, cap));
  CHECK(cudaEventRecord(t0, cap));
  for (int r = 0; r < 20; r++) CHECK(cudaGraphLaunch(ge, cap));
  CHECK(cudaEventRecord(t1, cap));
  double graph_ms = ms_between(t0, t1);
  std::printf("graph             %.2f us per launch inside a 1000-launch graph\n",
              graph_ms * 1000.0 / (20.0 * 1000.0));

  // --- the weight stream ---------------------------------------------------
  const int n = (int)(WEIGHT_BYTES / sizeof(float));
  float* w = nullptr;
  float* sink = nullptr;
  CHECK(cudaMalloc(&w, WEIGHT_BYTES));
  CHECK(cudaMalloc(&sink, sizeof(float)));
  CHECK(cudaMemset(w, 0, WEIGHT_BYTES));
  int blocks = p.multiProcessorCount * 8;
  int threads = 256;

  k_read<<<blocks, threads>>>(w, n, sink);
  CHECK(cudaDeviceSynchronize());
  const int N_STREAM = 200;
  CHECK(cudaEventRecord(t0));
  for (int i = 0; i < N_STREAM; i++) k_read<<<blocks, threads>>>(w, n, sink);
  CHECK(cudaEventRecord(t1));
  double stream_ms = ms_between(t0, t1) / N_STREAM;
  std::printf("\nstream            %.2f us for 12.37 MB  = %.1f GB/s\n", stream_ms * 1000.0,
              (WEIGHT_BYTES / (stream_ms / 1000.0)) / 1e9);
  std::printf("                  that is %.1f us per byte if one pass serves one byte\n",
              stream_ms * 1000.0);

  // --- the chain: nine dependent kernels per byte --------------------------
  const int per = (int)(WEIGHT_BYTES / sizeof(float)) / CHAIN;
  cudaStream_t s;
  CHECK(cudaStreamCreate(&s));
  auto run_chain = [&](bool graph) {
    if (!graph) {
      CHECK(cudaEventRecord(t0, s));
      for (int i = 0; i < CHAIN; i++) k_touch<<<blocks, threads, 0, s>>>(w + (size_t)i * per, per, sink);
      CHECK(cudaEventRecord(t1, s));
      return ms_between(t0, t1) * 1000.0;
    }
    cudaGraph_t cg = nullptr;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < CHAIN; i++) k_touch<<<blocks, threads, 0, s>>>(w + (size_t)i * per, per, sink);
    CHECK(cudaStreamEndCapture(s, &cg));
    cudaGraphExec_t ce = nullptr;
    CHECK(cudaGraphInstantiate(&ce, cg, 0));
    CHECK(cudaGraphLaunch(ce, s));
    CHECK(cudaStreamSynchronize(s));
    CHECK(cudaEventRecord(t0, s));
    for (int r = 0; r < 50; r++) CHECK(cudaGraphLaunch(ce, s));
    CHECK(cudaEventRecord(t1, s));
    double us = ms_between(t0, t1) * 1000.0 / 50.0;
    cudaGraphExecDestroy(ce);
    cudaGraphDestroy(cg);
    return us;
  };

  run_chain(false);
  run_chain(true);
  double raw = run_chain(false);
  double graphed = run_chain(true);
  std::printf("\nchain (9 kernels, 12.37 MB per byte)\n");
  std::printf("  plain           %.1f us per byte  = %.0f tok/s\n", raw, 1e6 / raw);
  std::printf("  graphed         %.1f us per byte  = %.0f tok/s\n", graphed, 1e6 / graphed);
  std::printf("  launch share    %.0f%% plain, %.0f%% graphed\n", 100.0 * (CHAIN * launch_ms * 1000.0 / N_LAUNCH) / raw,
              100.0 * (CHAIN * (graph_ms * 1000.0 / (20.0 * 1000.0))) / graphed);
  (void)now_us;
  return 0;
}
