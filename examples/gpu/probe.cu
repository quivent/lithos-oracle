// probe.cu — run the emitted `magnitude ⇌ √ ·` as CUDA on the actual Hopper,
// verify against a CPU reference on-device. Proves the silicon path before
// generalizing the emitter.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>

__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
// kernel body is the CUDA emission of `magnitude ⇌ √ ·`  (sqrt(dot(x,x)))
__global__ void magnitude(const float3* x, float* out, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(dot3(x[i], x[i]));
}

int main() {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("device: %s  (sm_%d%d)\n", p.name, p.major, p.minor);

    const int n = 200000;
    float3* hx = new float3[n];
    float*  ref = new float[n];
    srand(7);
    for (int i = 0; i < n; i++) {
        float a = (rand()/(float)RAND_MAX)*6-3, b = (rand()/(float)RAND_MAX)*6-3, c = (rand()/(float)RAND_MAX)*6-3;
        hx[i] = make_float3(a,b,c);
        ref[i] = sqrtf(a*a+b*b+c*c);          // CPU reference
    }
    float3* dx; float* dout;
    cudaMalloc(&dx, n*sizeof(float3)); cudaMalloc(&dout, n*sizeof(float));
    cudaMemcpy(dx, hx, n*sizeof(float3), cudaMemcpyHostToDevice);
    magnitude<<<(n+255)/256, 256>>>(dx, dout, n);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }

    float* hout = new float[n];
    cudaMemcpy(hout, dout, n*sizeof(float), cudaMemcpyDeviceToHost);
    double maxrel = 0;
    for (int i = 0; i < n; i++) {
        double r = fabs(hout[i]-ref[i]) / (fabs(ref[i])+1e-9);
        if (r > maxrel) maxrel = r;
    }
    printf("magnitude on Hopper vs CPU ref over %d vec3: max rel err = %g  -> %s\n",
           n, maxrel, maxrel < 1e-4 ? "PASS" : "FAIL");
    return 0;
}
