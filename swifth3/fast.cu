// Runtime compiled for the worker. No device or math headers required by NVRTC.
using bf = unsigned short;
using byte = unsigned char;
using u32 = unsigned;
__device__ inline float fp(bf v) { return __uint_as_float(u32(v)<<16); }
__device__ inline bf rnd(float x) {
    bf y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

// SiLU must round to BF16 *before* multiplication. Compact the strided halves.
extern "C" __global__ void swiglu(const bf *x, bf *y, int cols) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= cols) return;
    const long long i = (long long)row * cols;
    const float a = fp(x[2*i+col]), b = fp(x[2*i+cols+col]);
    y[i+col] = rnd(fp(rnd(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))))) * b);
}

// All offsets are row-relative. A single dispatch handles every text, anchor,
// audio and video segment. The table holds the same rounded BF16 factors as eager.
extern "C" __global__ void modulate(bf *x, const bf *mul, const bf *shift,
                                    const int *which, int width) {
    const int r = blockIdx.x, j = which[r] * width, offset = r * width;
    for (int c=threadIdx.x; c<width; c+=256) {
        const float z = fp(rnd(fp(x[offset+c])*fp(mul[j+c])));
        x[offset+c] = rnd(z+fp(shift[j+c]));
    }
}
extern "C" __global__ void residual(bf *x, const bf *branch, const bf *gate,
                                    const int *which, int width) {
    const int r = blockIdx.x, j = which[r] * width, offset = r * width;
    for (int c=threadIdx.x; c<width; c+=256)
        x[offset+c] = rnd(__fmaf_rn(fp(branch[offset+c]),fp(gate[j+c]),fp(x[offset+c])));
}

// Lossless BF16 exponent coding. Each 256-value group shares one stream offset.
// Common exponents live in bit planes. Outliers store the original 8-bit exponent.
__device__ inline unsigned expcode(bf x, int base, int bits) {
    unsigned e = unsigned((x>>7)&255) - unsigned(base);
    unsigned esc = (1u<<bits)-1u;
    return e>=esc ? esc : e;
}
extern "C" __global__ void counts(const bf *x, int *len, int base, int bits) {
    int i=blockIdx.x*256+threadIdx.x;
    int n=__syncthreads_count(expcode(x[i],base,bits)==(1u<<bits)-1u);
    if (threadIdx.x==0) len[blockIdx.x]=n;
}
__device__ inline int rank_in_block(u32 mask, int *warps) {
    int w=threadIdx.x/32, lane=threadIdx.x&31;
    if (!lane) warps[w]=__popc(mask);
    __syncthreads();
    int i=__popc(mask & ((1u<<lane)-1u));
    #pragma unroll
    for (int j=0;j<8;j++) if (j<w) i+=warps[j];
    return i;
}
extern "C" __global__ void encode(const bf *src, byte *out, int n, int base, int bits) {
    __shared__ int warps[8];
    int g=blockIdx.x, i=g*256+threadIdx.x;
    u32 *plane=(u32*)(out+n);
    int *off=(int*)(out+n+(n/8)*bits);
    byte *tail=(byte*)(off+n/256+1);
    bf x=src[i];
    out[i]=byte((x&127)|((x>>8)&128));
    u32 e=expcode(x,base,bits);
    for (int k=0;k<bits;k++) {
        unsigned b=__ballot_sync(0xffffffffu, (e>>k)&1u);
        if (!(threadIdx.x&31)) plane[(n/32)*k+i/32]=b;
    }
    if (off[g+1]==off[g]) return;
    bool spill=e==((1u<<bits)-1u);
    u32 mask=__ballot_sync(0xffffffffu,spill);
    int r=rank_in_block(mask,warps);
    if (spill) tail[off[g]+r]=byte(x>>7);
}
extern "C" __global__ void decode(const byte *src, bf *out, int n, int base, int bits, int spills) {
    __shared__ int warps[8];
    int g=blockIdx.x, i=g*256+threadIdx.x;
    const u32 *plane=(const u32*)(src+n);
    const int *off=(const int*)(src+n+(n/8)*bits);
    const byte *tail=(const byte*)(off+n/256+1);
    unsigned sf=src[i], e=0, mask=0xffffffffu;
    for (int k=0;k<bits;k++) {
        u32 b=plane[(n/32)*k+i/32];
        e|=((b>>(threadIdx.x&31))&1u)<<k;
        mask&=b;
    }
    e+=base;
    if (off[g+1]!=off[g]) {
        int r=rank_in_block(mask,warps);
        unsigned at=unsigned(off[g])+unsigned(r);
        if (((mask>>(threadIdx.x&31))&1u) && at<unsigned(spills)) e=tail[at];
    }
    out[i]=bf(((sf&128)<<8)|(e<<7)|(sf&127));
}

// Keep the original BF16 boundary between weighted RMSNorm and modulation.
// One CTA per row. Probe the reduction order and rounding against the worker.
extern "C" __global__ void norm_mod(const bf *x, const bf *w, const bf *mul,
        const bf *shift, const int *which, bf *out, int width, float eps, int variant) {
    const int r = blockIdx.x, start=r*width, j=which[r]*width;
    const int id=threadIdx.x, lane=id&31, warp=id>>5;
    const int lanes=(variant&1) ? 4 : 1;
    const int threads=(variant&2) ? 128 : 256;
    float acc=0.f;
    if (id<threads) {
        for(int base=id*lanes;base<width;base+=threads*lanes) {
            for(int k=0;k<lanes;k++) {
                const float v=fp(x[start+base+k]);
                acc=__fmaf_rn(v,v,acc);
            }
        }
    }
    __shared__ float partial[8];
    for(int d=16;d;d>>=1) acc+=__shfl_down_sync(0xffffffffu,acc,d);
    if (lane==0) partial[warp]=acc;
    __syncthreads();
    if (warp==0) {
        acc=lane<8 ? partial[lane] : 0.f;
        for(int d=4;d;d>>=1) acc+=__shfl_down_sync(0xffffffffu,acc,d);
        if (lane==0) partial[0]=rsqrtf(acc/float(width)+eps);
    }
    __syncthreads();
    const float inv=partial[0];
    for(int c=id;c<width;c+=256) {
        float unit=fp(x[start+c])*inv;
        if(variant&4) unit=fp(rnd(unit));
        const float norm=fp(rnd(unit*fp(w[c])));
        const float scaled=fp(rnd(norm*fp(mul[j+c])));
        out[start+c]=rnd(scaled+fp(shift[j+c]));
    }
}
