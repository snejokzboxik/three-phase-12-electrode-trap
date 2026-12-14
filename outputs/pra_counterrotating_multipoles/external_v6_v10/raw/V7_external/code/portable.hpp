#pragma once
#include <cmath>
#include <cstring>
struct __m512d { double a[8]; };
inline __m512d _mm512_set1_pd(double x){__m512d r;for(int i=0;i<8;i++)r.a[i]=x;return r;}
inline __m512d _mm512_add_pd(__m512d x,__m512d y){__m512d r;for(int i=0;i<8;i++)r.a[i]=x.a[i]+y.a[i];return r;}
inline __m512d _mm512_sub_pd(__m512d x,__m512d y){__m512d r;for(int i=0;i<8;i++)r.a[i]=x.a[i]-y.a[i];return r;}
inline __m512d _mm512_mul_pd(__m512d x,__m512d y){__m512d r;for(int i=0;i<8;i++)r.a[i]=x.a[i]*y.a[i];return r;}
inline __m512d _mm512_fmadd_pd(__m512d x,__m512d y,__m512d z){__m512d r;for(int i=0;i<8;i++)r.a[i]=std::fma(x.a[i],y.a[i],z.a[i]);return r;}
inline __m512d _mm512_load_pd(const double*x){__m512d r;std::memcpy(r.a,x,64);return r;}
inline void _mm512_store_pd(double*x,__m512d r){std::memcpy(x,r.a,64);}
#define _CMP_NLT_UQ 0
inline unsigned _mm512_cmp_pd_mask(__m512d x,__m512d y,int){unsigned r=0;for(int i=0;i<8;i++)if(!(x.a[i]<y.a[i]))r|=1u<<i;return r;}
inline __m512d _mm512_maskz_mov_pd(unsigned m,__m512d x){for(int i=0;i<8;i++)if(!(m&(1u<<i)))x.a[i]=0;return x;}
