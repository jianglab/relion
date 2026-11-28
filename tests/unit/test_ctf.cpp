/*
 * tests/unit/test_ctf.cpp
 *
 * Unit tests for the CTF class.
 * All tests use analytical ground truth values derived from the CTF definition:
 *
 *   gamma(s) = pi * lambda * Cs * lambda^2 * s^4 / 2  -  pi * lambda * delta_f * s^2  -  phi_s
 *   CTF(s)   = -sqrt(1-Q0^2) * sin(gamma) - Q0 * cos(gamma)          (with B-factor damping)
 *
 * where s = sqrt(X^2+Y^2), lambda = relativistic electron wavelength.
 */

#include <catch2/catch.hpp>

#include "src/ctf.h"
#include "src/multidim_array.h"
#include "src/macros.h"

#include <cmath>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace
{

/// Build a typical 300 kV CTF with isotropic defocus (defU == defV).
CTF makeCTF(RFLOAT defocus_A = 10000.0,
            RFLOAT voltage   = 300.0,
            RFLOAT Cs        = 2.7,
            RFLOAT Q0        = 0.1,
            RFLOAT Bfac      = 0.0,
            RFLOAT scale     = 1.0)
{
    CTF ctf;
    ctf.setValues(defocus_A, defocus_A, 0.0, voltage, Cs, Q0, Bfac, scale, 0.0);
    return ctf;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Test cases
// ---------------------------------------------------------------------------

TEST_CASE("CTF: getCTF regression value at (10,10) Å-1/pix", "[ctf]")
{
    // Reproduce the original test already in tests/ctf.cpp.
    // defU=10000, defV=12000, defAng=90, V=300, Cs=2.7, Q0=0.1, Bfac=0
    CTF ctf;
    ctf.setValues(10000.0, 12000.0, 90.0, 300.0, 2.7, 0.1, 0.0, 1.0, 0.0);
    REQUIRE(ctf.getCTF(10.0, 10.0) == Approx(0.59154).epsilon(1e-4));
}

TEST_CASE("CTF: getCTF is bounded in [-1, 1] without B-factor", "[ctf]")
{
    CTF ctf = makeCTF(10000.0);
    // Sample many points; the CTF modulus must never exceed 1.0
    for (int i = 0; i <= 20; i++)
    {
        RFLOAT x = (RFLOAT)i * 0.02;   // 0 to 0.4 Å-1/pix
        for (int j = 0; j <= 20; j++)
        {
            RFLOAT y = (RFLOAT)j * 0.02;
            RFLOAT val = ctf.getCTF(x, y);
            REQUIRE(val >= Approx(-1.0).epsilon(1e-4));
            REQUIRE(val <= Approx( 1.0).epsilon(1e-4));
        }
    }
}

TEST_CASE("CTF: getCTF is exactly Q0 at zero spatial frequency", "[ctf]")
{
    // At s=0: gamma = -K3 = -atan(Q0/sqrt(1-Q0^2))
    //   CTF = -sin(gamma) = sin(atan(Q0/sqrt(1-Q0^2))) = Q0
    const RFLOAT Q0 = 0.1;
    CTF ctf;
    ctf.setValues(10000.0, 10000.0, 0.0, 300.0, 2.7, Q0, 0.0, 1.0, 0.0);
    RFLOAT val = ctf.getCTF(0.0, 0.0);
    REQUIRE(val == Approx(Q0).epsilon(1e-5));
}

TEST_CASE("CTF: isotropic CTF is centrosymmetric CTF(-x,-y)==CTF(x,y)", "[ctf]")
{
    CTF ctf = makeCTF(15000.0);
    for (int i = 1; i <= 10; i++)
    {
        RFLOAT x = (RFLOAT)i * 0.03;
        RFLOAT y = (RFLOAT)i * 0.01;
        RFLOAT val  = ctf.getCTF( x,  y);
        RFLOAT valm = ctf.getCTF(-x, -y);
        REQUIRE(val == Approx(valm).epsilon(1e-7));
    }
}

TEST_CASE("CTF: B-factor damping reduces magnitude monotonically with B", "[ctf]")
{
    const RFLOAT x = 0.1, y = 0.1;
    CTF ctf0 = makeCTF(10000.0, 300.0, 2.7, 0.1, 0.0);
    CTF ctfB = makeCTF(10000.0, 300.0, 2.7, 0.1, 100.0);  // B = 100 Å^2

    RFLOAT abs0 = std::fabs(ctf0.getCTF(x, y));
    RFLOAT absB = std::fabs(ctfB.getCTF(x, y));
    // Damping should reduce the amplitude
    REQUIRE(absB < abs0 + 1e-6);
}

TEST_CASE("CTF: abs mode returns non-negative values", "[ctf]")
{
    CTF ctf = makeCTF(10000.0);
    for (int i = 0; i <= 10; i++)
    {
        RFLOAT x = (RFLOAT)i * 0.03;
        RFLOAT y = 0.02;
        RFLOAT val = ctf.getCTF(x, y, /*do_abs=*/true);
        REQUIRE(val >= 0.0);
    }
}

TEST_CASE("CTF: scale factor multiplies the CTF value", "[ctf]")
{
    const RFLOAT x = 0.05, y = 0.05;
    CTF ctf1 = makeCTF(10000.0, 300.0, 2.7, 0.1, 0.0, 1.0);
    CTF ctf2 = makeCTF(10000.0, 300.0, 2.7, 0.1, 0.0, 2.0);
    RFLOAT v1 = ctf1.getCTF(x, y);
    RFLOAT v2 = ctf2.getCTF(x, y);
    REQUIRE(v2 == Approx(2.0 * v1).epsilon(1e-6));
}

TEST_CASE("CTF: astigmatic CTF breaks x-y equivalence when defAng=0", "[ctf]")
{
    // defU != defV, defAng = 0 deg.
    // The bilinear form has Axx = -defU, Ayy = -defV, Axy=0,
    // so CTF(a, 0) uses defU while CTF(0, a) uses defV.
    // With large astigmatism these should differ noticeably.
    CTF ctf;
    ctf.setValues(5000.0, 20000.0, 0.0, 300.0, 2.7, 0.1, 0.0, 1.0, 0.0);
    const RFLOAT a = 0.1;
    RFLOAT valX = ctf.getCTF(a, 0.0);
    RFLOAT valY = ctf.getCTF(0.0, a);
    // They must differ because defU != defV
    REQUIRE(std::fabs(valX - valY) > 0.01);
}

TEST_CASE("CTF: phase shift of PI flips the sign of the CTF", "[ctf]")
{
    // sin(gamma + PI) = -sin(gamma), so a phase shift of PI should flip the CTF.
    // Use a frequency known to give a large CTF value.
    const RFLOAT x = 0.15, y = 0.10;
    CTF ctf0, ctfPI;
    ctf0.setValues(10000.0, 10000.0, 0.0, 300.0, 2.7, 0.0, 0.0, 1.0, 0.0);
    ctfPI.setValues(10000.0, 10000.0, 0.0, 300.0, 2.7, 0.0, 0.0, 1.0, 180.0);
    RFLOAT v0  = ctf0.getCTF(x, y);
    RFLOAT vPI = ctfPI.getCTF(x, y);
    // Phase shift of PI flips the CTF sign: sin(gamma+PI) = -sin(gamma)
    // Also verify magnitude is non-trivial
    REQUIRE(std::fabs(v0) > 0.01);
    REQUIRE(vPI == Approx(-v0).epsilon(1e-5));
}

TEST_CASE("CTF: getLowOrderGamma is zero at origin", "[ctf]")
{
    CTF ctf = makeCTF(10000.0);
    // gamma(0,0) should be 0 (no K5/K3 shift when Q0=0 and phase_shift=0)
    CTF ctf0;
    ctf0.setValues(10000.0, 10000.0, 0.0, 300.0, 2.7, 0.0, 0.0, 1.0, 0.0);
    RFLOAT gamma = ctf0.getLowOrderGamma(0.0, 0.0);
    REQUIRE(gamma == Approx(0.0).margin(1e-8));
}

