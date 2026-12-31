// Lossless transport for H3's three-plane packets. The first N sign/mantissa
// bytes stay as-is. Entropy code the exponent and regenerate the offset table.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdio>
using B=uint8_t;
using U=uint32_t;
using H=uint16_t;
constexpr U logM=13, M=1<<logM, L=1<<23, K=263, C=4, lanes=4;
using Table=std::array<std::array<H,K>,C>;
static U ctx(B x){return (x>>5)&3;}
static U read32(const B *a){U v; memcpy(&v,a,4);return v;}
static void write32(B *a,U v){memcpy(a,&v,4);}
static bool model(const Table &freq,Table &start,H (*sym)[M]){
    for(U c=0;c<C;c++){
        U s=0;
        for(U v=0;v<K;v++){
            start[c][v]=s;
            U t=s+freq[c][v];
            if(t>M)return false;
            if(sym)std::fill(sym[c]+s,sym[c]+t,H(v));
            s=t;
        }
        if(s!=M)return false;
    }
    return true;
}
// src is a validated v2 packet. All fields use little-endian storage.
static std::vector<B> encode(const B *src,U n,U size){
    U stride=n/8, first=n+3*stride+4*(n/256+1);
    if(n%256 || size<first)return {};
    std::vector<H> vals(n);
    U hist[C][K]={},total[C]={},p=first;
    for(U i=0;i<n;i++){
        U code=0;
        for(U j=0;j<3;j++)code|=((src[n+j*stride+i/8]>>(i%8))&1)<<j;
        if(code==7){if(p>=size)return {};code+=src[p++];}
        vals[i]=code;
        U c=ctx(src[i]);hist[c][code]++;total[c]++;
    }
    if(p!=size)return {};
    Table freq={},start;
    for(U c=0;c<C;c++){
        if(!total[c]){freq[c][0]=M;continue;}
        int sum=0;
        for(U v=0;v<K;v++)if(hist[c][v]){
            freq[c][v]=std::max(1U,U((uint64_t(hist[c][v])*M+total[c]/2)/total[c]));
            sum+=freq[c][v];
        }
        while(sum!=int(M)){
            int d=sum>int(M)?-1:1;
            double best=-1e100; U at=0;
            for(U v=0;v<K;v++)if(hist[c][v] && freq[c][v]+d>0){
                double score=hist[c][v]*std::log1p(double(d)/freq[c][v]);
                if(score>best){at=v;best=score;}
            }
            freq[c][at]+=d;sum+=d;
        }
    }
    if(!model(freq,start,nullptr))return {};
    std::vector<B> dst(3*n+sizeof(freq)+4*lanes);
    U pos=dst.size(),x[lanes];std::fill(x,x+lanes,L);
    for(U i=n;i-->0;){
        U &s=x[i%lanes],v=vals[i],c=ctx(src[i]),f=freq[c][v];
        while(s>=((L>>logM)<<8)*f){dst[--pos]=B(s);s>>=8;}
        s=((s/f)<<logM)+(s%f)+start[c][v];
    }
    memcpy(dst.data(),src,n);
    memcpy(dst.data()+n,&freq,sizeof(freq));
    memcpy(dst.data()+n+sizeof(freq),x,sizeof(x));
    U head=n+sizeof(freq)+sizeof(x);
    memmove(dst.data()+head,dst.data()+pos,dst.size()-pos);
    dst.resize(head+dst.size()-pos);
    return dst;
}
static bool decode(const B *src,U bytes,U n,B *dst,U size){
    Table freq,start;
    H symbols[C][M]; U x[lanes];
    U stride=n/8, first=n+3*stride+4*(n/256+1);
    U pos=n+sizeof(freq)+sizeof(x);
    if(n%256 || size<first || pos>bytes)return false;
    memcpy(dst,src,n);
    memcpy(&freq,src+n,sizeof(freq));
    memcpy(x,src+n+sizeof(freq),sizeof(x));
    if(!model(freq,start,symbols))return false;
    for(U s:x)if(s<L || s>=L*256U)return false;
    U tail=0;
    B *planes=dst+n,*offsets=planes+3*stride;
    for(U i=0;i<n;i+=8){
        if(i%256==0)write32(offsets+4*(i/256),tail);
        U packed=0;
        for(U j=0;j<8;j++){
            U &s=x[j%lanes],lo=s&(M-1),c=ctx(src[i+j]),v=symbols[c][lo];
            s=freq[c][v]*(s>>logM)+lo-start[c][v];
            while(s<L){if(pos>=bytes)return false;s=(s<<8)|src[pos++];}
            if(v>=7){if(first+tail>=size)return false;dst[first+tail++]=B(v-7);v=7;}
            packed|=v<<(3*j);
        }
        for(U k=0;k<3;k++){
            U a=(packed>>k)&0x249249U;
            a=(a|(a>>2))&0x0c30c3U;
            a=(a|(a>>4))&0x00f00fU;
            planes[stride*k+i/8]=B(a|(a>>8));
        }
    }
    write32(offsets+4*(n/256),tail);
    for(U s:x)if(s!=L)return false;
    return first+tail==size && pos==bytes;
}
extern "C" int test(const B *src,U n,U size,double *elapsed){
    if(!n||n>160000000||n%256||size>3*n)return -1;
    auto buf=encode(src,n,size);
    if(buf.empty())return -2;
    std::vector<B> out(size);
    auto t=std::chrono::steady_clock::now();
    if(!decode(buf.data(),buf.size(),n,out.data(),size))return -3;
    *elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    if(memcmp(src,out.data(),size))return -4;
    return int(buf.size());
}

extern "C" int encode_checked(const B* src,U n,U size,B* dst,U cap){
    if(!n || n>160000000 || n%256 || size>3*n)return -1;
    auto buf=encode(src,n,size);
    if(buf.empty()||buf.size()>cap)return -2;
    std::vector<B> out(size);
    if(!decode(buf.data(),buf.size(),n,out.data(),size)||memcmp(src,out.data(),size))return -3;
    memcpy(dst,buf.data(),buf.size());
    return int(buf.size());
}
extern "C" int unpack(const B *src,U bytes,U n,B *dst,U size){
    if(!n || n>160000000 || n%256 || size>3*n || bytes>3*n)return -1;
    return decode(src,bytes,n,dst,size)?0:-2;
}
