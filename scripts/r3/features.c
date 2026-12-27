/* Online normalized differences from contiguous BF16 [2,T,H,W] observations. */
#include <immintrin.h>
#include <stdint.h>
static inline __m256 read8(const uint16_t *x) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)x)),16));
}
static inline float reduce8(__m256 v) {
    __m128 q=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    q=_mm_hadd_ps(q,q);
    return _mm_cvtss_f32(_mm_hadd_ps(q,q));
}
__declspec(dllexport) void measure(const uint16_t *x,int t,int h,int w,float *out) {
    __m256 p=_mm256_setzero_ps(),f=p,d=p;
    int stride=h*w;
    for (int row=0;row<2*t*h;++row) {
        const uint16_t *r=x+row*w;
        for (int j=0;j<w;j+=8) {
            int k=j+8>w?w-8:j;
            __m256 v=read8(r+k);
            __m256 mask=k==j?_mm256_castsi256_ps(_mm256_set1_epi32(-1)):
                            _mm256_castsi256_ps(_mm256_setr_epi32(0,0,0,0,-1,-1,-1,-1));
            v=_mm256_and_ps(v,mask);
            p=_mm256_fmadd_ps(v,v,p);
            if ((row/h)%t) {
                __m256 z=_mm256_sub_ps(v,_mm256_and_ps(read8(r+k-stride),mask));
                d=_mm256_fmadd_ps(z,z,d);
            }
            __m256 a=j ? _mm256_and_ps(read8(r+k-1),mask) : _mm256_permutevar8x32_ps(v,_mm256_setr_epi32(0,0,1,2,3,4,5,6));
            __m256 u=_mm256_sub_ps(a,v);
            f=_mm256_fmadd_ps(u,u,f);
        }
    }
    out[0]=reduce8(d)/reduce8(p)*t/(t-1);
    out[1]=reduce8(f)/reduce8(p)*w/(w-1);
}
