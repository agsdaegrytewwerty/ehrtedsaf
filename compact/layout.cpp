// The packed format only changes byte order. All floating point values remain opaque.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using byte = unsigned char;
using idx = uint16_t;
using Counts = std::vector<uint32_t>;
bool shape(int r, int c) {
    return r>0 && c>0 && r<=32768 && c<=32768 && r%8==0 && c%8==0;
}
void order(idx *p, const Counts& sums) {
    std::iota(p, p+sums.size(), 0);
    std::stable_sort(p,p+sums.size(),[&](idx i,idx j){ return sums[i]<sums[j]; });
}
bool valid(const idx *p, int count) {
    std::vector<byte> seen(count);
    for (int i=0;i<count;i++) if (p[i]>=count || seen[p[i]]++) return false;
    return true;
}
template<int S>
void rearrange(const byte* __restrict a, byte* __restrict b, size_t n, bool reverse) {
    n /= S;
    if (reverse) {
        for (size_t i=0;i<n;i++) for(int j=0;j<S;j++) b[S*i+j]=a[i+j*n];
    } else {
        for (size_t i=0;i<n;i++) for(int j=0;j<S;j++) b[i+j*n]=a[S*i+j];
    }
}
}
extern "C" int planes(const byte* src, byte* dst, size_t n, int step, int reverse) {
    if ((step!=2 && step!=4) || n%step) return -1;
    if (step==2) rearrange<2>(src,dst,n,reverse);
    else rearrange<4>(src,dst,n,reverse);
    return 0;
}
// Side data: sorted row indices, column indices, then eight signs per byte.
extern "C" int sort8(const byte* src, byte* dst, idx* rows, int r, int c) {
    if (!shape(r,c)) return -1;
    idx *cols=rows+r;
    byte *signs=reinterpret_cast<byte*>(cols+c);
    Counts sy(r), sx(c);
    for (int y=0;y<r;y++) {
        uint32_t sum=0;
        for (int x=0;x<c;x++) {
            byte m=src[y*c+x]&127;
            sum+=m; sx[x]+=m;
        }
        sy[y]=sum;
    }
    order(rows,sy);
    order(cols,sx);
    int p=0;
    for(int u=0;u<r;u+=r/8) for(int v=0;v<c;v+=c/8)
        for(int i=u;i<u+r/8;i++) {
            const byte* row=src+rows[i]*c;
            for(int j=v;j<v+c/8;j++) dst[p++]=row[cols[j]];
        }
    for(int i=0;i<p;i+=8) {
        unsigned s=0;
        for(int j=0;j<8;j++){ s|=(dst[i+j]>>7)<<j; dst[i+j]&=127; }
        signs[i/8]=s;
    }
    return 0;
}
extern "C" int restore8(byte* src, byte* dst, const idx* rows, int r, int c) {
    if (!shape(r,c)) return -1;
    const idx* cols=rows+r;
    const byte* signs=reinterpret_cast<const byte*>(cols+c);
    if (!valid(rows,r) || !valid(cols,c)) return -1;
    for(int i=0;i<r*c;i+=8){
        unsigned s=signs[i/8];
        for(int j=0;j<8;j++) src[i+j]|=((s>>j)&1)<<7;
    }
    int p=0;
    for(int u=0;u<r;u+=r/8) for(int v=0;v<c;v+=c/8)
        for(int i=u;i<u+r/8;i++) {
            byte* row=dst+rows[i]*c;
            for(int j=v;j<v+c/8;j++) row[cols[j]]=src[p++];
        }
    return 0;
}
