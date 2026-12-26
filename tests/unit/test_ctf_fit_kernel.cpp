/**
 * test_ctf_fit_kernel.cpp
 * The AVX2 loop of the per-micrograph CTF refinement against the plain one.
 */
#include <catch2/catch.hpp>
#include <cmath>
#include <limits>
#include <random>
#include <vector>
#include "src/jaz/single_particle/ctf/ctf_fit_kernel.h"

using namespace ctf_fit;

namespace
{
struct Problem
{
	std::vector<double> u2, a1, a2, go, A, B;
	Pixels px(bool offset) const { return Pixels{u2.size(), u2.data(), a1.data(), a2.data(), offset ? go.data() : 0}; }
};

// pixels up to 1/(2 A); the images are noisy copies of the reference
Problem makeProblem(size_t n, unsigned seed)
{
	std::mt19937 g(seed);
	std::uniform_real_distribution<double> freq(-0.5, 0.5), amp(0.0, 3.0);
	std::normal_distribution<double> noise(0.0, 1.0);
	Problem p;
	for (size_t i = 0; i < n; i++)
	{
		const double x = freq(g), y = freq(g), a = amp(g);
		p.u2.push_back(x*x + y*y);
		p.a1.push_back(x*x - y*y);
		p.a2.push_back(2*x*y);
		p.go.push_back(0.3 * noise(g));
		p.A.push_back(a * a);
		p.B.push_back(a * noise(g));
	}
	return p;
}

void requireClose(double a, double b, double scale)
{
	INFO("plain " << a << " AVX2 " << b);
	REQUIRE(std::fabs(a - b) <= 1e-12 * scale);
}
}

TEST_CASE("CTF fit: the AVX2 loop gives the sums of the plain loop", "[ctf][ctf_fit][unit]")
{
	if (!hasAvx2()) { WARN("no AVX2 on this processor"); return; }

	// 15000 A defocus at 300 kV: gamma reaches a few hundred radians
	const double K1 = -M_PI * 0.0196875 * 15000.0;
	const Params base = {-0.1, K1, 20.0, -35.0, 300.0, 0.0, 1.0};

	for (size_t n : {0, 1, 3, 4, 7, 5001})
	for (bool offset : {false, true})
	for (double bf : {0.0, 25.0, -4.0})
	{
		const Problem p = makeProblem(n, 7 + n);
		Params q = base;
		q.bf = bf;
		if (bf != 0.0) q.kf = 0.83;
		const Pixels px = p.px(offset);

		Sums a = {}, b = {};
		addScalar(px, p.A.data(), p.B.data(), q, 0, n, a);
		addAvx2(px, p.A.data(), p.B.data(), q, b);

		// the sums are over terms of both signs: compare with the size of the terms
		const double scale = 100.0 * (n + 1);
		requireClose(a.cost, b.cost, scale);
		requireClose(a.ph, b.ph, scale);
		requireClose(a.dz, b.dz, scale);
		requireClose(a.a1, b.a1, scale);
		requireClose(a.a2, b.a2, scale);
		requireClose(a.cs, b.cs, scale);
		requireClose(a.bf, b.bf, scale);
		requireClose(a.kf, b.kf, scale);
	}
}

TEST_CASE("CTF fit: the gradient of the AVX2 loop is the derivative of its cost", "[ctf][ctf_fit][unit]")
{
	if (!hasAvx2()) { WARN("no AVX2 on this processor"); return; }

	const Problem p = makeProblem(4096, 3);
	const Pixels px = p.px(true);
	const Params q0 = {-0.1, -40.0, 2.0, -3.0, 5.0, 6.0, 0.9};
	Sums s = {};
	addAvx2(px, p.A.data(), p.B.data(), q0, s);
	const double grad[7] = {s.ph, s.dz, s.a1, s.a2, s.cs, s.bf, s.kf};

	for (int i = 0; i < 7; i++)
	{
		const double h = 1e-5;
		Params q1 = q0, q2 = q0;
		(&q1.ph)[i] += h;
		(&q2.ph)[i] -= h;
		Sums s1 = {}, s2 = {};
		addAvx2(px, p.A.data(), p.B.data(), q1, s1);
		addAvx2(px, p.A.data(), p.B.data(), q2, s2);
		INFO("parameter " << i);
		REQUIRE((s1.cost - s2.cost) / (2*h) == Approx(grad[i]).epsilon(1e-5).margin(1e-3));
	}
}

TEST_CASE("CTF fit: huge, infinite and NaN phases are treated as by the C library", "[ctf][ctf_fit][unit]")
{
	if (!hasAvx2()) { WARN("no AVX2 on this processor"); return; }

	const Problem p = makeProblem(64, 5);
	const Pixels px = p.px(false);

	Params q = {0.0, 1e12, 0.0, 0.0, 0.0, 0.0, 1.0};
	Sums a = {}, b = {};
	addScalar(px, p.A.data(), p.B.data(), q, 0, px.n, a);
	addAvx2(px, p.A.data(), p.B.data(), q, b);
	// gamma itself differs in the last bit (fused multiply-add), which is a large angle here
	REQUIRE(std::isfinite(a.cost));
	REQUIRE(std::isfinite(b.cost));

	for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
	{
		q.dz = bad;
		Sums c = {};
		addAvx2(px, p.A.data(), p.B.data(), q, c);
		REQUIRE(std::isnan(c.cost));
	}

	q.dz = -40.0;
	q.bf = std::numeric_limits<double>::quiet_NaN();
	Sums d = {};
	addAvx2(px, p.A.data(), p.B.data(), q, d);
	REQUIRE(std::isnan(d.cost));
}

#ifdef CTF_FIT_HAS_AVX2
namespace
{
CTF_FIT_AVX2 void evalSincos(const double* x, double* s, double* c)
{
	__m256d vs, vc;
	sincos4(_mm256_loadu_pd(x), vs, vc);
	_mm256_storeu_pd(s, vs);
	_mm256_storeu_pd(c, vc);
}
CTF_FIT_AVX2 void evalExp(const double* x, double* e) { _mm256_storeu_pd(e, exp4(_mm256_loadu_pd(x))); }
}

TEST_CASE("CTF fit: sin, cos and exp are accurate to about an ulp", "[ctf][ctf_fit][unit]")
{
	if (!hasAvx2()) { WARN("no AVX2 on this processor"); return; }

	std::mt19937 g(11);
	double worstS = 0, worstC = 0, worstE = 0;
	for (double range : {1.0, 10.0, 1e3, 1e5, 1e8})
	{
		std::uniform_real_distribution<double> u(-range, range);
		for (int i = 0; i < 20000; i++)
		{
			double x[4], s[4], c[4];
			for (double& v : x) v = u(g);
			if (i == 0) { x[0] = 0.0; x[1] = M_PI/2; x[2] = -M_PI/4; x[3] = M_PI; }
			evalSincos(x, s, c);
			for (int k = 0; k < 4; k++)
			{
				worstS = std::max(worstS, std::fabs(s[k] - std::sin(x[k])));
				worstC = std::max(worstC, std::fabs(c[k] - std::cos(x[k])));
			}
		}
	}
	REQUIRE(worstS < 3e-16);
	REQUIRE(worstC < 3e-16);

	std::uniform_real_distribution<double> u(-700.0, 700.0);
	for (int i = 0; i < 50000; i++)
	{
		double x[4], e[4];
		for (double& v : x) v = (i % 2) ? u(g) : u(g) / 100.0;
		if (i == 0) { x[0] = 0.0; x[1] = -0.0; x[2] = 1.0; x[3] = -1.0; }
		evalExp(x, e);
		for (int k = 0; k < 4; k++) worstE = std::max(worstE, std::fabs(e[k] / std::exp(x[k]) - 1.0));
	}
	REQUIRE(worstE < 5e-16);

	double x[4] = {-1e4, -708.5, 0.5, 2.0}, e[4];
	evalExp(x, e);
	REQUIRE(e[0] < 1e-300);
	REQUIRE(e[1] < 1e-300);
}
#endif
