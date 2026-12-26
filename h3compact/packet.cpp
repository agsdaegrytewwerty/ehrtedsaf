// Encode exact BF16 bytes as sign/mantissa, three exponent planes, escape offsets and spills.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <algorithm>
using U=uint8_t;
using W=uint16_t;

extern "C" int make_packet(const W* src, int n, U* dst, int *base) {
    if (n<=0 || n%256 || n>=(1<<29)) return -1;
    int hist[256]={};
    for (int i=0;i<n;i++) hist[(src[i]>>7)&255]++;
    int best=0;
    for (int i=0;i<=249;i++) {
        int count=0;
        for(int j=0;j<7;j++) count+=hist[i+j];
        if (count>best) {best=count;*base=i;}
    }
    U* planes=dst+n;
    U* offsets=planes+3*(n/8);
    U* spills=offsets+4*(n/256+1);
    int used=0;
    std::memset(planes,0,3*(n/8));
    for(int group=0;group<n/256;group++){
        std::memcpy(offsets+4*group,&used,4);
        for (int i=group*256;i<(group+1)*256;i++) {
            const W v=src[i];
            const U exp=(v>>7)&255;
            dst[i]=(v&127)|((v>>8)&128);
            unsigned code=unsigned(exp)-*base;
            if (code>=7) { code=7; spills[used++]=exp; }
            for(int k=0;k<3;k++) planes[k*(n/8)+i/8]|=((code>>k)&1)<<(i%8);
        }
    }
    std::memcpy(offsets+4*(n/256),&used,4);
    return used;
}

extern "C" int check_packet(const W* src, int n, const U* data, int base, int count) {
    if(n<=0 || n%256 || n>=(1<<29) || count<0 || count>n || base<0 || base>249) return 0;
    const U* bits=data+n;
    const U* offsets=bits+3*(n/8);
    const U* extra=offsets+4*(n/256+1);
    int p=0;
    for (int i=0;i<n;i++) {
        if (i%256==0 && std::memcmp(offsets+4*(i/256),&p,4)) return 0;
        unsigned e=0;
        for(int k=2;k>=0;k--) e=2*e+((bits[k*(n/8)+i/8]>>(i%8))&1);
        if(e==7 && p>=count) return 0;
        e=(e==7)?extra[p++]:(base+e);
        W value=((data[i]&128)<<8)|(e<<7)|(data[i]&127);
        if(src[i]!=value) return 0;
    }
    return p==count && !std::memcmp(offsets+4*(n/256),&p,4);
}
