#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    uint8_t buffer[65536];
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), f)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            hash ^= buffer[i];
            hash *= UINT64_C(0x100000001b3);
        }
    }
    if (ferror(f)) { fclose(f); return 4; }
    fclose(f);
    printf("%016" PRIx64 "\n", hash);
    return 0;
}
