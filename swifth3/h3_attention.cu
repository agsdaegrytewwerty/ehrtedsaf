// H3 dense, noncausal, forward-only BF16 attention. SM 12.0.
// qkv [N,3,56,128], out [N,H,128]. H <= 56 selects leading heads for probes.
// One warp owns 16 queries. Each lane tracks two rows and 1/4 of their columns.
// Keep Q and the FP32 accumulator live across all 64-key tiles.
using u32 = unsigned;
using bf = unsigned short;
constexpr int D = 128, H = 56, HD = H*D, STRIDE = 3*HD;
constexpr int TILE = 64, BYTES = TILE*D*2;
constexpr float LOG_SCALE = 0.1275174319744110107421875f; // log2(e) / sqrt(128)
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
// 16-byte vectors. Swizzle in eight-row groups for both LDSM orientations.
DEV u32 swizzle(int row,int vec) { return row*256 + ((vec ^ (row&7))<<4); }
template<int W, bool Partial, int Rows=TILE>
DEV void stage(u32 sm, const bf *src, int count) {
    constexpr int STEP = W*2; // 16 threads per row
    const int r = threadIdx.x>>4, c = threadIdx.x & 15;
    #pragma unroll
    for (int i=0;i<Rows;i+=STEP) {
        if (Rows%STEP==0 || i+r<Rows) {
            u32 dst=sm+swizzle(r+i,c);
            const bf *ptr=src+(r+i)*STRIDE+c*8;
            if constexpr(Partial) {
                const bool ok = r+i<count;
                asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16,%2;"
                        :: "r"(dst),"l"(ok?ptr:src),"r"(ok?16:0) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16;"
                        :: "r"(dst),"l"(ptr) : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
DEV void scores(const R4 (&q)[8],u32 kaddr,F4 (&s)[8]) {
    #pragma unroll
    for(int j=0;j<8;j++) s[j]={0,0,0,0};
    #pragma unroll
    for(int i=0;i<8;i++) {
        u32 addr=(kaddr^(i*32));
        #pragma unroll
        for(int j=0;j<4;j++) {
            R4 k=fetch<false>(addr+j*4096);
            dot(s[j*2],q[i],k.a,k.b);
            dot(s[j*2+1],q[i],k.c,k.d);
        }
    }
}
DEV void weighted_values(const R4 (&p)[4], u32 vaddr, F4 (&o)[16]) {
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            u32 addr=(vaddr^(j*32));
            R4 v=fetch<true>(addr+i*4096);
            dot(o[2*j],p[i],v.a,v.b);
            dot(o[2*j+1],p[i],v.c,v.d);
        }
    }
}
DEV float quad_max(float x) {
    x = fmaxf(x,__shfl_xor_sync(0xffffffffu,x,2));
    return fmaxf(x,__shfl_xor_sync(0xffffffffu,x,1));
}
DEV float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu,x,2);
    return x+__shfl_xor_sync(0xffffffffu,x,1);
}
// Skip rescaling only when all 16 running maxima are unchanged.
template<bool First>
DEV void update(F4 (&s)[8],F4 (&o)[16],float &mx,float &my,
                float &lx,float &ly,R4 (&p)[4],int tail,int lane) {
    float topx=-__int_as_float(0x7f800000), topy=topx;
    #pragma unroll
    for(int j=0;j<8;j++) {
        if constexpr(First) {
            int col=j*8+(lane&3)*2;
            if(col>=tail) s[j].a=s[j].c=-__int_as_float(0x7f800000);
            if(col+1>=tail) s[j].b=s[j].d=-__int_as_float(0x7f800000);
        }
        topx=fmaxf(topx,fmaxf(s[j].a,s[j].b));
        topy=fmaxf(topy,fmaxf(s[j].c,s[j].d));
    }
    float ax=1.0f, ay=1.0f;
    if constexpr(First) {
        mx=quad_max(topx); my=quad_max(topy);
    } else if(__any_sync(0xffffffffu, (topx>mx)|(topy>my))) {
        const float nx=quad_max(fmaxf(topx,mx)), ny=quad_max(fmaxf(topy,my));
        ax=exp2f((mx-nx)*LOG_SCALE);
        ay=exp2f((my-ny)*LOG_SCALE);
        mx=nx; my=ny;
        #pragma unroll
        for(int j=0;j<16;j++) {
            o[j].a*=ax; o[j].b*=ax; o[j].c*=ay; o[j].d*=ay;
        }
    }
    const float sx=__fmul_rn(mx,LOG_SCALE),sy=__fmul_rn(my,LOG_SCALE);
    #pragma unroll
    for(int j=0;j<8;j++) {
        float a=exp2f(__fmul_rn(s[j].a,LOG_SCALE)-sx);
        float b=exp2f(__fmul_rn(s[j].b,LOG_SCALE)-sx);
        float c=exp2f(__fmul_rn(s[j].c,LOG_SCALE)-sy);
        float d=exp2f(__fmul_rn(s[j].d,LOG_SCALE)-sy);
        if (j==0) {
            if constexpr(First) {lx=a; ly=c;}
            else {lx=__fmaf_rn(lx,ax,a); ly=__fmaf_rn(ly,ay,c);}
        } else {lx+=a; ly+=c;}
        lx+=b; ly+=d;
        if ((j&1)==0) {p[j/2].a=pack_bf(a,b);p[j/2].b=pack_bf(c,d);}
        else {p[j/2].c=pack_bf(a,b);p[j/2].d=pack_bf(c,d);}
    }
}

template<int W>
DEV void forward(const bf *qkv,bf *output,int n,int heads,u32 sm) {
    constexpr int M=W*16;
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int start=blockIdx.x*M, head=blockIdx.y;
    const int last=(n-1)&~63;
    const bf *q=qkv+head*D;
    const bf *k=q+HD;
    const bf *v=k+HD;
    const u32 qa=swizzle(lane&15,lane>>4);
    const u32 ka=sm+swizzle((lane&7)+(lane>>4)*8,(lane>>3)&1);
    const u32 va=sm+BYTES+qa;
    // Stage Q once in the space later used by V. For >64 queries use
    // direct vector loads to keep this variant within the same SMEM budget.
    R4 qr[8],p[4];
    F4 s[8],o[16]={};
    float mx=0,my=0,lx=0,ly=0;
    if constexpr(M<=TILE) {
        stage<W,true,M>(sm+BYTES,q+start*STRIDE,n-start);
        stage<W,true>(sm,k+last*STRIDE,n-last);
        wait_copy();
        #pragma unroll
        for(int i=0;i<8;i++) qr[i]=fetch<false>((va^(i*32))+warp*4096);
        __syncthreads();
    } else {
        stage<W,true>(sm,k+last*STRIDE,n-last);
        int row=start+warp*16+(lane>>2);
        int pair=(lane&3)*2;
        const u32 *a=(const u32*)(q+min(row,n-1)*STRIDE+pair);
        const u32 *b=(const u32*)(q+min(row+8,n-1)*STRIDE+pair);
        #pragma unroll
        for(int i=0;i<8;i++) qr[i]={a[8*i],b[8*i],a[8*i+4],b[8*i+4]};
        wait_copy();
    }
    stage<W,true>(sm+BYTES,v+last*STRIDE,n-last);

    scores(qr,ka,s);
    wait_copy();
    if(last>0) stage<W,false>(sm,k+(last-64)*STRIDE,64);
    update<true>(s,o,mx,my,lx,ly,p,n-last,lane);
    weighted_values(p,va,o);
    #pragma unroll 1
    for(int i=last-64;i>=0;i-=64) {
        wait_copy();
        stage<W,false>(sm+BYTES,v+i*STRIDE,64);
        scores(qr,ka,s);
        wait_copy();
        if(i>0) stage<W,false>(sm,k+(i-64)*STRIDE,64);
        update<false>(s,o,mx,my,lx,ly,p,64,lane);
        weighted_values(p,va,o);
    }
    const float ix=__frcp_rn(quad_sum(lx)), iy=__frcp_rn(quad_sum(ly));
    const int row=start+warp*16+(lane>>2);
    #pragma unroll
    for(int j=0;j<16;j++) {
        const int col=head*D+8*j+(lane&3)*2;
        if(row<n) *reinterpret_cast<u32*>(output+(row*heads*D+col))=pack_bf(o[j].a*ix,o[j].b*ix);
        if(row+8<n) *reinterpret_cast<u32*>(output+((row+8)*heads*D+col))=pack_bf(o[j].c*iy,o[j].d*iy);
    }
}


extern "C" __global__ __launch_bounds__(128, 2)
void skip4(const bf *qkv,bf *output,int n,int heads) {
    __shared__ __align__(256) unsigned char buf[2*BYTES];
    forward<4>(qkv,output,n,heads,(u32)__cvta_generic_to_shared(buf));
}
