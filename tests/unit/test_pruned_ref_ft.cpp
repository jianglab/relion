/*
 * tests/unit/test_pruned_ref_ft.cpp
 *
 * Projector::computeFourierTransformMap() on the CPU transforms only the lines of the padded 3D map that
 * matter (Projector::prunedTransform). It must give the same as the transform of the whole padded map
 * (RELION_PRUNED_FT=0) up to rounding, and the same bits on any number of threads. The same for the inverse
 * transform that ends a reconstruction (BackProjector::prunedInverse).
 */

#include <catch2/catch.hpp>

#include "src/backprojector.h"
#include "src/fftw.h"
#include "src/projector.h"

#include <cstdlib>
#include <random>

namespace
{
MultidimArray<RFLOAT> randomMap(long int nz, long int ny, long int nx)
{
	MultidimArray<RFLOAT> v(nz, ny, nx);
	std::mt19937 rng(11);
	std::normal_distribution<RFLOAT> g(0.3, 1.);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(v) DIRECT_MULTIDIM_ELEM(v, n) = g(rng);
	v.setXmippOrigin();
	return v;
}

struct Result
{
	MultidimArray<Complex> data;
	MultidimArray<RFLOAT> spectrum;
};

struct Setting
{
	int box, padding, current_size, min_ires, interpolator, data_dim;
	bool mask, gridding;
};

Result transform(const Setting &s, const MultidimArray<RFLOAT> &map, bool pruned, int threads)
{
	setenv("RELION_PRUNED_FT", pruned ? "1" : "0", 1);
	relionFftwPlanThreads(threads);
	Projector P(s.box, s.interpolator, s.padding, 10, s.data_dim);
	MultidimArray<RFLOAT> v = map, mask;
	if (s.mask)
	{
		mask.resize(s.box, s.box, s.box / 2 + 1);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mask) DIRECT_MULTIDIM_ELEM(mask, n) = 0.25 + 0.5 * ((n * 7) % 11) / 11.;
	}
	Result r;
	P.computeFourierTransformMap(v, r.spectrum, s.current_size, threads, s.gridding, true, s.min_ires, s.mask ? &mask : NULL);
	r.data = P.data;
	relionFftwPlanThreads(1);
	unsetenv("RELION_PRUNED_FT");
	CHECK(STARTINGZ(v) == STARTINGZ(map));
	return r;
}

template <class T> bool sameBits(const MultidimArray<T> &a, const MultidimArray<T> &b)
{
	return a.sameShape(b) && memcmp(MULTIDIM_ARRAY(a), MULTIDIM_ARRAY(b), MULTIDIM_SIZE(a) * sizeof(T)) == 0;
}
}

TEST_CASE("pruned transform of a 3D reference equals the full one", "[pruned_ref_ft]")
{
	relionFftwInitThreads();
	const double tol = (sizeof(RFLOAT) == 8) ? 1e-12 : 1e-4;

	const Setting settings[] = {
		{ 64, 2, -1, -1, TRILINEAR, 2, false, true},    // full size, slices wait in the output array
		{ 64, 2, 64, -1, TRILINEAR, 2, false, true},
		{ 64, 2, 20, -1, TRILINEAR, 2, false, true},    // small sphere: a separate array
		{ 64, 2, 62,  6, TRILINEAR, 2, false, true},    // high-pass filter
		{ 64, 2, 48,  4, TRILINEAR, 2, true,  true},    // and a Fourier mask
		{ 64, 1, -1, -1, TRILINEAR, 2, false, true},    // nothing but the corners to prune
		{ 64, 1, 30, -1, TRILINEAR, 3, false, false},
		{ 50, 3, 44, -1, NEAREST_NEIGHBOUR, 2, false, true},
		{ 45, 2, 40, -1, TRILINEAR, 2, false, true},    // odd box
	};
	for (const Setting &s : settings)
	{
		INFO("box " << s.box << " padding " << s.padding << " current size " << s.current_size << " min_ires " << s.min_ires << " mask " << s.mask);
		const MultidimArray<RFLOAT> map = randomMap(s.box, s.box, s.box);
		const Result full = transform(s, map, false, 4), one = transform(s, map, true, 1), four = transform(s, map, true, 4);
		CHECK(sameBits(one.data, four.data));
		CHECK(sameBits(one.spectrum, four.spectrum));

		REQUIRE(one.data.sameShape(full.data));
		double worst = 0., largest = 0.;
		long int zero_differs = 0, filled = 0;
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(full.data)
		{
			const Complex a = DIRECT_MULTIDIM_ELEM(full.data, n), b = DIRECT_MULTIDIM_ELEM(one.data, n);
			worst = std::max(worst, (double)std::max(fabs(a.real - b.real), fabs(a.imag - b.imag)));
			largest = std::max(largest, (double)std::max(fabs(a.real), fabs(a.imag)));
			const bool za = (a.real == 0. && a.imag == 0.), zb = (b.real == 0. && b.imag == 0.);
			if (za != zb) zero_differs++;
			if (!za) filled++;
		}
		CHECK(filled > 1000);
		CHECK(zero_differs == 0);          // the same elements are filled
		CHECK(worst < tol * largest);

		REQUIRE(one.spectrum.sameShape(full.spectrum));
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(full.spectrum)
			CHECK(DIRECT_A1D_ELEM(one.spectrum, i) == Approx(DIRECT_A1D_ELEM(full.spectrum, i)).epsilon(sizeof(RFLOAT) == 8 ? 1e-10 : 1e-3).margin(tol));
	}
}

namespace
{
// The map from a transform of size P, filled with random numbers inside a sphere of the given radius
MultidimArray<RFLOAT> backTransform(int box, int padding, int data_dim, long int P, long int radius, bool pruned, int threads)
{
	setenv("RELION_PRUNED_FT", pruned ? "1" : "0", 1);
	relionFftwPlanThreads(threads);
	BackProjector BP(box, 3, "c1", TRILINEAR, padding, 10, 0, 1.9, 15, 2, data_dim);
	FourierTransformer transformer;
	MultidimArray<RFLOAT> out;
	out.setDimensions(P, P, P, 1);       // as BackProjector::reconstructGrad does
	transformer.setReal(out);
	MultidimArray<Complex> &F = transformer.getFourierReference();
	std::mt19937 rng(5);
	std::normal_distribution<RFLOAT> g(0., 1.);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F)
	{
		const Complex v(g(rng), g(rng));
		DIRECT_A3D_ELEM(F, k, i, j) = (kp * kp + ip * ip + jp * jp <= radius * radius) ? v : Complex(0., 0.);
	}
	BP.windowToOridimRealSpace(transformer, out);
	relionFftwPlanThreads(1);
	unsetenv("RELION_PRUNED_FT");
	return out;
}
}

TEST_CASE("pruned inverse transform of a 3D map equals the full one", "[pruned_ref_ft]")
{
	relionFftwInitThreads();
	const double tol = (sizeof(RFLOAT) == 8) ? 1e-12 : 1e-4;
	struct { int box, padding, data_dim; long int P, radius; } settings[] = {
		{ 64, 2, 2, 131, 64},     // full resolution: the transform is larger than the padded map
		{ 64, 2, 2, 128, 64},     // the same size
		{ 64, 2, 2,  83, 40},     // smaller, but with more planes than the map: works in place
		{ 64, 2, 3,  83, 500},    // and with its corners, which must be cut off
		{ 64, 2, 2,  43, 20},     // a separate array
		{ 64, 1, 2,  67, 32},     // no padding
		{ 64, 1, 2,  31, 14},
		{ 50, 3, 2,  97, 47},
		{ 45, 2, 2,  73, 35},     // odd box
	};
	for (const auto &s : settings)
	{
		INFO("box " << s.box << " padding " << s.padding << " transform " << s.P << " radius " << s.radius);
		const MultidimArray<RFLOAT> full = backTransform(s.box, s.padding, s.data_dim, s.P, s.radius, false, 4);
		const MultidimArray<RFLOAT> one  = backTransform(s.box, s.padding, s.data_dim, s.P, s.radius, true, 1);
		const MultidimArray<RFLOAT> four = backTransform(s.box, s.padding, s.data_dim, s.P, s.radius, true, 4);
		CHECK(sameBits(one, four));
		REQUIRE(one.sameShape(full));
		CHECK(STARTINGX(one) == STARTINGX(full));
		double worst = 0., largest = 0.;
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(full)
		{
			worst = std::max(worst, (double)fabs(DIRECT_MULTIDIM_ELEM(full, n) - DIRECT_MULTIDIM_ELEM(one, n)));
			largest = std::max(largest, (double)fabs(DIRECT_MULTIDIM_ELEM(full, n)));
		}
		CHECK(largest > 0.);
		CHECK(worst < tol * largest);
	}
}
