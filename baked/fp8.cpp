// Exact entropy coding of the existing Krea FP8 magnitude stream.
// Preserve the original permutation and signs in the side data.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
using B=uint8_t; using U=uint32_t; using H=uint16_t;
constexpr U bits=13,M=1<<bits,L=1<<23;
extern "C" int pack8(const B* src, U n,B* dst,U cap){
    if(!n||n%4||n>(1<<27))return -1;
    std::vector<B> scratch(n*2+32);
    U at=scratch.size(), state[4]={L,L,L,L};
    U hist[128]={}, start[128];
    H freq[128]={};
    for(U i=0;i<n;i++){
        if(src[i]>=128)return -1;
        hist[src[i]]++;
    }
    int s=0;
    for(U i=0;i<128;i++) if(hist[i]){
        freq[i]=std::max(1U,U((uint64_t(hist[i])*M+n/2)/n));
        s+=freq[i];
    }
    while(s!=int(M)){
        int d=s>int(M)?-1:1;
        double best=-1e100; U v=0;
        for(U i=0;i<128;i++) if(hist[i] && freq[i]+d>0){
            double a=hist[i]*std::log1p(double(d)/freq[i]);
            if(a>best){best=a;v=i;}
        }
        freq[v]+=d;s+=d;
    }
    U cumulative=0;
    for(U i=0;i<128;i++){start[i]=cumulative;cumulative+=freq[i];}
    for(U i=n;i-->0;){
        U &x=state[i%4],v=src[i],f=freq[v];
        while(x>=((L>>bits)<<8)*f){scratch[--at]=B(x);x>>=8;}
        x=((x/f)<<bits)+(x%f)+start[v];
    }
    U length=272+scratch.size()-at;
    if(length>cap)return -2;
    memcpy(dst,freq,256);memcpy(dst+256,state,16);
    memcpy(dst+272,scratch.data()+at,scratch.size()-at);
    return int(length);
}
extern "C" int unpack8(const B* src,U bytes,B* dst,U n){
    if(!n||n%4||n>(1<<27)||bytes<272)return -1;
    U x[4]; H freq[128];memcpy(freq,src,256);memcpy(x,src+256,16);
    struct Slot {H f,delta; B value;};
    Slot slots[M];
    U p=0;
    for(U v=0;v<128;v++){
        if(p+freq[v]>M)return -2;
        for(U k=0;k<freq[v];k++)slots[p++]={freq[v],H(k),B(v)};
    }
    if(p!=M)return -3;
    p=272;
    for(U i=0;i<n;i++){
        U &s=x[i%4];
        auto slot=slots[s&(M-1)];
        dst[i]=slot.value;
        s=slot.f*(s>>bits)+slot.delta;
        while(s<L){if(p>=bytes)return -4;s=(s<<8)|src[p++];}
    }
    for(U s:x)if(s!=L)return -5;
    return p==bytes?0:-6;
}
