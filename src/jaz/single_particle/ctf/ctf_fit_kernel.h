/***************************************************************************
 *
 * The innermost loop of the per-micrograph CTF refinement (ModularCtfOptimisation):
 * cost and gradient of one particle over the pixels of its optics group.
 *
 * About 80% of the time of a defocus fit is spent here, most of it in sincos() and
 * exp(). The AVX2 version evaluates four pixels at a time, with its own sin, cos and
 * exp (within about 1 ulp of the C library). It is compiled for every x86-64 build
 * and chosen at run time, so that the program still starts on older processors.
 *
 * RELION_CTF_REFINE_SIMD=0 selects the plain loop.
 *
 ***************************************************************************/

#ifndef CTF_FIT_KERNEL_H
#define CTF_FIT_KERNEL_H

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>

#if (defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__))
#define CTF_FIT_HAS_AVX2 1
#include <immintrin.h>
#endif

namespace ctf_fit
{

// the pixels of an optics group: u^2 = xu^2 + yu^2, a1 = xu^2 - yu^2, a2 = 2 xu yu;
// gammaOffset may be NULL (no even Zernike terms)
struct Pixels
{
	size_t n;
	const double *u2, *a1, *a2, *gammaOffset;
};

struct Params
{
	double ph, dz, a1, a2, cs, bf, kf;
};

// sum over the pixels of the cost (without the constant |obs|^2 term) and its derivatives
struct Sums
{
	double cost, ph, dz, a1, a2, cs, bf, kf;
};

// A = w |pred|^2, B = w Re(pred* obs)
inline void addScalar(const Pixels& px, const double* A, const double* B, const Params& q,
                      size_t first, size_t last, Sums& s)
{
	for (size_t i = first; i < last; i++)
	{
		const double u2 = px.u2[i], u4 = u2 * u2;
		const double gamma = q.ph + q.dz * u2 + q.a1 * px.a1[i] + q.a2 * px.a2[i] + q.cs * u4
				+ (px.gammaOffset ? px.gammaOffset[i] : 0.0);
		const double bfq = -u2 / 4.0;
		const double env = q.bf != 0.0 ? std::exp(q.bf * bfq) : 1.0;
		const double sg = std::sin(gamma), cg = std::cos(gamma);

		const double ew = -env * sg;
		const double ctf = q.kf * ew;
		const double err = ctf * A[i] - B[i];
		const double dCtf = 2.0 * err;
		const double dGamma = -dCtf * q.kf * env * cg;

		s.cost += ctf * (err - B[i]);
		s.ph += dGamma;
		s.dz += dGamma * u2;
		s.a1 += dGamma * px.a1[i];
		s.a2 += dGamma * px.a2[i];
		s.cs += dGamma * u4;
		s.bf += dCtf * ctf * bfq;
		s.kf += dCtf * ew;
	}
}

#ifdef CTF_FIT_HAS_AVX2

#define CTF_FIT_AVX2 __attribute__((target("avx2,fma")))
#define CTF_FIT_AVX2_INLINE static inline __attribute__((always_inline, target("avx2,fma")))

// Largest |x| for which sincos4 is used; beyond it (or for NaN) the C library takes over
static const double SINCOS4_MAX = 1e8;

// sin and cos for |x| <= SINCOS4_MAX: reduction by pi/2 in three parts, then the fdlibm polynomials
CTF_FIT_AVX2_INLINE void sincos4(__m256d x, __m256d& sinx, __m256d& cosx)
{
	const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(0.63661977236758134308)),
			_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	__m256d r = _mm256_fnmadd_pd(k, _mm256_set1_pd(1.5707963267948966), x);
	r = _mm256_fnmadd_pd(k, _mm256_set1_pd(6.123233995736766e-17), r);
	r = _mm256_fnmadd_pd(k, _mm256_set1_pd(-1.4973849048591833e-33), r);
	const __m256d z = _mm256_mul_pd(r, r);

	__m256d s = _mm256_set1_pd(1.58969099521155010221e-10);
	s = _mm256_fmadd_pd(s, z, _mm256_set1_pd(-2.50507602534068634195e-08));
	s = _mm256_fmadd_pd(s, z, _mm256_set1_pd(2.75573137070700676789e-06));
	s = _mm256_fmadd_pd(s, z, _mm256_set1_pd(-1.98412698298579493134e-04));
	s = _mm256_fmadd_pd(s, z, _mm256_set1_pd(8.33333333332248946124e-03));
	s = _mm256_fmadd_pd(s, z, _mm256_set1_pd(-1.66666666666666324348e-01));
	s = _mm256_fmadd_pd(_mm256_mul_pd(s, z), r, r);

	__m256d c = _mm256_set1_pd(-1.13596475577881948265e-11);
	c = _mm256_fmadd_pd(c, z, _mm256_set1_pd(2.08757232129817482790e-09));
	c = _mm256_fmadd_pd(c, z, _mm256_set1_pd(-2.75573143513906633035e-07));
	c = _mm256_fmadd_pd(c, z, _mm256_set1_pd(2.48015872894767294178e-05));
	c = _mm256_fmadd_pd(c, z, _mm256_set1_pd(-1.38888888888741095749e-03));
	c = _mm256_fmadd_pd(c, z, _mm256_set1_pd(4.16666666666666019037e-02));
	const __m256d one = _mm256_set1_pd(1.0);
	const __m256d hz = _mm256_mul_pd(z, _mm256_set1_pd(0.5));
	const __m256d w = _mm256_sub_pd(one, hz);
	c = _mm256_add_pd(w, _mm256_fmadd_pd(_mm256_mul_pd(c, z), z, _mm256_sub_pd(_mm256_sub_pd(one, w), hz)));

	// quadrant: swap for odd k, then the signs
	const __m256i ki = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k));
	const __m256d swap = _mm256_castsi256_pd(_mm256_slli_epi64(ki, 63));
	const __m256i two = _mm256_set1_epi64x(2);
	const __m256d signS = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_and_si256(ki, two), 62));
	const __m256d signC = _mm256_castsi256_pd(_mm256_slli_epi64(
			_mm256_and_si256(_mm256_add_epi64(ki, _mm256_set1_epi64x(1)), two), 62));
	sinx = _mm256_xor_pd(_mm256_blendv_pd(s, c, swap), signS);
	cosx = _mm256_xor_pd(_mm256_blendv_pd(c, s, swap), signC);
}

// exp, with the argument limited to the range of normal numbers
CTF_FIT_AVX2_INLINE __m256d exp4(__m256d x)
{
	// (the operand order of min and max lets a NaN through)
	x = _mm256_min_pd(_mm256_set1_pd(709.0), _mm256_max_pd(_mm256_set1_pd(-708.0), x));
	const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634074)),
			_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	__m256d r = _mm256_fnmadd_pd(k, _mm256_set1_pd(6.93147180559945286227e-01), x);
	r = _mm256_fnmadd_pd(k, _mm256_set1_pd(2.31904681384629955842e-17), r);

	// Taylor series to r^13; |r| <= ln(2)/2
	__m256d p = _mm256_set1_pd(1.0 / 6227020800.0);
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 479001600.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 39916800.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
	p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));

	const __m256i e = _mm256_slli_epi64(_mm256_add_epi64(
			_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), _mm256_set1_epi64x(1023)), 52);
	return _mm256_mul_pd(p, _mm256_castsi256_pd(e));
}

CTF_FIT_AVX2_INLINE double sum4(__m256d v)
{
	const __m128d h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
	return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}

template <bool HAS_BF, bool HAS_OFFSET>
CTF_FIT_AVX2 inline void addAvx2T(const Pixels& px, const double* A, const double* B, const Params& q, Sums& s)
{
	const __m256d ph = _mm256_set1_pd(q.ph), dz = _mm256_set1_pd(q.dz), a1 = _mm256_set1_pd(q.a1),
			a2 = _mm256_set1_pd(q.a2), cs = _mm256_set1_pd(q.cs), kf = _mm256_set1_pd(q.kf),
			bf4 = _mm256_set1_pd(-0.25 * q.bf), two = _mm256_set1_pd(2.0),
			signBit = _mm256_set1_pd(-0.0), limit = _mm256_set1_pd(SINCOS4_MAX);
	__m256d sCost = _mm256_setzero_pd(), sPh = sCost, sDz = sCost, sA1 = sCost, sA2 = sCost,
			sCs = sCost, sBf = sCost, sKf = sCost;

	const size_t n4 = px.n & ~(size_t) 3;

	for (size_t i = 0; i < n4; i += 4)
	{
		const __m256d u2 = _mm256_loadu_pd(px.u2 + i);
		const __m256d a1q = _mm256_loadu_pd(px.a1 + i);
		const __m256d a2q = _mm256_loadu_pd(px.a2 + i);
		const __m256d u4 = _mm256_mul_pd(u2, u2);

		__m256d gamma = _mm256_fmadd_pd(dz, u2, ph);
		gamma = _mm256_fmadd_pd(a1, a1q, gamma);
		gamma = _mm256_fmadd_pd(a2, a2q, gamma);
		gamma = _mm256_fmadd_pd(cs, u4, gamma);
		if (HAS_OFFSET) gamma = _mm256_add_pd(gamma, _mm256_loadu_pd(px.gammaOffset + i));

		// a wild step of the line search: these four pixels go through the C library
		if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(signBit, gamma), limit, _CMP_LE_OQ)) != 15)
		{
			addScalar(px, A, B, q, i, i + 4, s);
			continue;
		}

		__m256d sg, cg;
		sincos4(gamma, sg, cg);

		__m256d ew = _mm256_xor_pd(sg, signBit);
		__m256d kc = _mm256_mul_pd(kf, cg);
		if (HAS_BF)
		{
			const __m256d env = exp4(_mm256_mul_pd(bf4, u2));
			ew = _mm256_mul_pd(ew, env);
			kc = _mm256_mul_pd(kc, env);
		}

		const __m256d b = _mm256_loadu_pd(B + i);
		const __m256d ctf = _mm256_mul_pd(kf, ew);
		const __m256d err = _mm256_fmsub_pd(ctf, _mm256_loadu_pd(A + i), b);
		const __m256d dCtf = _mm256_mul_pd(two, err);
		const __m256d dGamma = _mm256_xor_pd(_mm256_mul_pd(dCtf, kc), signBit);

		sCost = _mm256_fmadd_pd(ctf, _mm256_sub_pd(err, b), sCost);
		sPh = _mm256_add_pd(sPh, dGamma);
		sDz = _mm256_fmadd_pd(dGamma, u2, sDz);
		sA1 = _mm256_fmadd_pd(dGamma, a1q, sA1);
		sA2 = _mm256_fmadd_pd(dGamma, a2q, sA2);
		sCs = _mm256_fmadd_pd(dGamma, u4, sCs);
		sBf = _mm256_fmadd_pd(_mm256_mul_pd(dCtf, ctf), u2, sBf);
		sKf = _mm256_fmadd_pd(dCtf, ew, sKf);
	}

	s.cost += sum4(sCost);
	s.ph += sum4(sPh);
	s.dz += sum4(sDz);
	s.a1 += sum4(sA1);
	s.a2 += sum4(sA2);
	s.cs += sum4(sCs);
	s.bf += -0.25 * sum4(sBf);
	s.kf += sum4(sKf);

	addScalar(px, A, B, q, n4, px.n, s);
}

inline bool hasAvx2()
{
	static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	return has;
}

inline void addAvx2(const Pixels& px, const double* A, const double* B, const Params& q, Sums& s)
{
	if (q.bf != 0.0)
	{
		if (px.gammaOffset) addAvx2T<true, true>(px, A, B, q, s);
		else addAvx2T<true, false>(px, A, B, q, s);
	}
	else
	{
		if (px.gammaOffset) addAvx2T<false, true>(px, A, B, q, s);
		else addAvx2T<false, false>(px, A, B, q, s);
	}
}

#else

inline bool hasAvx2() { return false; }
inline void addAvx2(const Pixels& px, const double* A, const double* B, const Params& q, Sums& s)
{
	addScalar(px, A, B, q, 0, px.n, s);
}

#endif

inline bool useSimd()
{
	const char* env = getenv("RELION_CTF_REFINE_SIMD");
	return hasAvx2() && !(env && std::string(env) == "0");
}

} // namespace ctf_fit

#endif
