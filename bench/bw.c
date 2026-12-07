#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#ifdef __AVX512F__ // (else AVX2: the rented Zen 2 / Zen 3 boxes)
typedef __m512i V; enum { VB = 64 };
#define VZERO() _mm512_setzero_si512()
#define VADD(a, b) _mm512_add_epi64(a, b)
#define VLOAD(p) _mm512_load_si512(p)
static long long vsum(V v) { return _mm512_reduce_add_epi64(v); }
#else
typedef __m256i V; enum { VB = 32 };
#define VZERO() _mm256_setzero_si256()
#define VADD(a, b) _mm256_add_epi64(a, b)
#define VLOAD(p) _mm256_load_si256((const __m256i *)(p))
static long long vsum(V v) { long long t[4]; memcpy(t, &v, 32); return t[0] + t[1] + t[2] + t[3]; }
#endif
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  size_t mb = argc>1? atol(argv[1]):1024; size_t n = mb<<20;
  uint8_t *a = aligned_alloc(64,n);
  #pragma omp parallel for
  for(size_t i=0;i<n;i+=4096) memset(a+i,1,4096);
  int reps=10; double best=1e9; long long sink=0;
  for(int r=0;r<reps;r++){
    double t0=now(); V acc=VZERO();
    #pragma omp parallel
    { V s=VZERO();
      #pragma omp for nowait
      for(size_t i=0;i<n;i+=256){
        for(int j=0;j<256;j+=VB) s=VADD(s,VLOAD(a+i+j));
      }
      #pragma omp critical
      acc=VADD(acc,s);
    }
    double dt=now()-t0; if(dt<best)best=dt; sink+=vsum(acc);
  }
  printf("threads=%d size=%zuMB read BW=%.1f GB/s (sink %lld)\n",omp_get_max_threads(),mb,n/best/1e9,sink&1);
  return 0;
}
