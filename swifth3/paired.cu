// H3 gate + value projection. The packed archive remains unchanged.
// Pair 64 gate rows with their original value rows while loading each K tile.
using bf = unsigned short;
using u32 = unsigned;
#define DEV __device__ __forceinline__
struct R4 { u32 a,b,c,d; };
struct F4 { float a,b,c,d; };

DEV u32 pack_bf(float lo, float hi) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(r) : "f"(lo),"f"(hi));
    return r;
}
DEV void dot(F4 &d, R4 a, u32 x, u32 y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.a),"+f"(d.b),"+f"(d.c),"+f"(d.d)
        : "r"(a.a),"r"(a.b),"r"(a.c),"r"(a.d),"r"(x),"r"(y));
}
template<bool Transpose> DEV R4 fetch(u32 addr) {
    R4 x;
    if constexpr(Transpose)
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(x.a),"=r"(x.b),"=r"(x.c),"=r"(x.d) : "r"(addr) : "memory");
    else
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(x.a),"=r"(x.b),"=r"(x.c),"=r"(x.d) : "r"(addr) : "memory");
    return x;
}
DEV void wait_copy() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}
constexpr int K=5376, N=14336;
DEV float project(float x) {
    bf b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(x));
    return __uint_as_float(u32(b)<<16);
}
DEV float gated(float a,float b) {
    float x=project(a);
    // Projected gate and value, SiLU and the product each round to BF16.
    return project(__fdiv_rn(x,__fadd_rn(1.f,expf(-x)))) * project(b);
}
DEV int bank(int row,int vec) {return row*64+((vec^(row&3))*16);}
template<int M> DEV void load_tile(u32 sm, const bf *x,const bf *w, int remaining) {
    const int lane=threadIdx.x;
    int r=lane/4;
    int vec=lane%4;
    #pragma unroll
    for(int j=0;j<M;j+=M/2) {
        int t=r+j;
        u32 dest=sm+bank(t,vec);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                     :: "r"(dest),"l"(t<remaining ? x+t*K+vec*8 : x),"r"(t<remaining?16:0) : "memory");
    }
    #pragma unroll
    for(int i=0;i<128;i+=M/2) {
        const int row=r+i;
        const bf *p=w+((row&63)+(row>=64?N:0))*K+vec*8;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                     :: "r"(sm+bank(row+M,vec)),"l"(p) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template<int M> DEV void paired(const bf *x,const bf *w,bf *y,int n,u32 sm) {
    constexpr int BYTES=(M+128)*64;
    // Consecutive CTAs reuse X groups, adjacent rows share W.
    int group=blockIdx.x/(8*(N/64));
    int start=group*8*M;
    int left=min(8,(n-start+M-1)/M);
    int block=blockIdx.x%(8*(N/64));
    int r=start+(block%left)*M;
    int c=(block/left)*64;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=(warp/2)*32, col=(warp%2)*32;
    const u32 a=bank(row+(lane&15),lane>>4);
    const u32 b=bank(M+col+(lane&7)+(lane>>4)*8,(lane>>3)&1);
    x+=r*K;
    w+=c*K;
    F4 acc[2][8]={};
    load_tile<M>(sm,x,w,n-r);
    #pragma unroll 1
    for(int k=0;k<K;k+=32) {
        wait_copy();
        // The barrier in wait_copy also retires all reads of the old slot.
        u32 next=sm+((k&32)?-BYTES:BYTES);
        if(k+32<K)load_tile<M>(next,x+k+32,w+k+32,n-r);
        #pragma unroll
        for(int step=0;step<2;step++) {
            R4 lhs[2];
            #pragma unroll
            for(int i=0;i<2;i++)lhs[i]=fetch<false>(sm+(a^(step*32))+i*1024);
            #pragma unroll
            for(int j=0;j<4;j++) {
                R4 rhs=fetch<false>(sm+(b^(step*32))+(j/2)*4096+(j%2)*1024);
                #pragma unroll
                for(int i=0;i<2;i++){
                    dot(acc[i][j*2],lhs[i],rhs.a,rhs.b);
                    dot(acc[i][j*2+1],lhs[i],rhs.c,rhs.d);
                }
            }
        }
        sm=next;
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        int rr=r+row+i*16+(lane>>2);
        #pragma unroll
        for(int j=0;j<4;j++){
            int cc=c+col+j*8+(lane&3)*2;
            F4 g=acc[i][j],v=acc[i][j+4];
            if(rr<n) *reinterpret_cast<u32*>(y+rr*N+cc)=pack_bf(gated(g.a,v.a),gated(g.b,v.b));
            if(rr+8<n) *reinterpret_cast<u32*>(y+(rr+8)*N+cc)=pack_bf(gated(g.c,v.c),gated(g.d,v.d));
        }
    }
}
#define GEMM(M) \
extern "C" __global__ __launch_bounds__(M*2, 1) \
void pair##M(const bf *x, const bf *w, bf *y,int n) { \
    __shared__ __align__(128) unsigned char buf[(M+128)*128]; \
    paired<M>(x,w,y,n,(u32)__cvta_generic_to_shared(buf)); \
}
GEMM(128)
