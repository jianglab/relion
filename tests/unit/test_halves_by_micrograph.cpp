/*
 * tests/unit/test_halves_by_micrograph.cpp
 *
 * --halves_by_micrograph (Experiment::divideParticlesInRandomHalves): no micrograph in both half-sets, and the
 * smallest possible difference between their numbers of particles.
 */

#include <catch2/catch.hpp>

#include "src/exp_model.h"

#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static long int differenceOf(const std::vector<long int> &counts, const std::vector<int> &halves)
{
	REQUIRE(halves.size() == counts.size());
	long int diff = 0;
	for (size_t i = 0; i < counts.size(); i++)
	{
		REQUIRE((halves[i] == 1 || halves[i] == 2));
		diff += (halves[i] == 1) ? counts[i] : -counts[i];
	}
	return std::labs(diff);
}

static long int bestDifference(const std::vector<long int> &counts)
{
	long int best = -1;
	for (unsigned long int mask = 0; mask < (1UL << counts.size()); mask++)
	{
		long int diff = 0;
		for (size_t i = 0; i < counts.size(); i++) diff += ((mask >> i) & 1UL) ? counts[i] : -counts[i];
		if (best < 0 || std::labs(diff) < best) best = std::labs(diff);
	}
	return best;
}

static void addParticles(Experiment &exp, const std::string &mic, int n, int subset = 0, int tube = 0)
{
	for (int i = 0; i < n; i++)
	{
		ExpParticle p;
		p.name = std::to_string(i + 1) + "@" + mic + "s";
		p.random_subset = subset;
		exp.sorted_idx.push_back(exp.particles.size());
		exp.particles.push_back(p);
		exp.MDimg.addObject();
		exp.MDimg.setValue(EMDL_MICROGRAPH_NAME, mic);
		if (subset > 0) exp.MDimg.setValue(EMDL_PARTICLE_RANDOM_SUBSET, subset);
		if (tube > 0) exp.MDimg.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, tube);
	}
}

// Subset of each micrograph; fails if a micrograph is in both, or if MDimg, counts or order disagree
static std::map<std::string, int> checkedSubsets(Experiment &exp)
{
	std::map<std::string, int> result;
	long int n[3] = {0, 0, 0};
	for (long int i = 0; i < (long int) exp.particles.size(); i++)
	{
		const int subset = exp.getRandomSubset(i);
		REQUIRE((subset == 1 || subset == 2));
		n[subset]++;
		int in_table = 0;
		REQUIRE(exp.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, in_table, i));
		REQUIRE(in_table == subset);
		REQUIRE(result.insert(std::make_pair(exp.getMicrographKey(i), subset)).first->second == subset);
	}
	REQUIRE(exp.numberOfParticles(1) == n[1]);
	REQUIRE(exp.numberOfParticles(2) == n[2]);
	for (long int i = 0; i < (long int) exp.particles.size(); i++)
		REQUIRE(exp.getRandomSubset(exp.sorted_idx[i]) == (i < n[1] ? 1 : 2));
	return result;
}

TEST_CASE("balanced halves: as small a difference as an exhaustive search finds", "[halves_by_micrograph]")
{
	std::mt19937 rng(3);
	for (int trial = 0; trial < 400; trial++)
	{
		const int n = 2 + rng() % 11;
		// small, large (several 64-bit words) and multiples of 64, which take different paths through the bit set
		const long int scale = (trial % 4 == 3) ? 64 : 1;
		const long int max = (trial % 4 == 0) ? 8 : 300;
		std::vector<long int> counts(n);
		for (long int &c : counts) c = scale * (1 + rng() % max);
		const std::vector<int> halves = Experiment::balancedRandomHalves(counts, trial);
		CAPTURE(trial);
		REQUIRE(differenceOf(counts, halves) == bestDifference(counts));
		REQUIRE(std::set<int>(halves.begin(), halves.end()).size() == 2);
	}
}

TEST_CASE("balanced halves: cases where assigning to the smaller half fails", "[halves_by_micrograph]")
{
	std::vector<long int> counts = {8, 7, 6, 5, 4};
	REQUIRE(differenceOf(counts, Experiment::balancedRandomHalves(counts, 1)) == 0);
	// one crowded micrograph
	counts.assign(1000, 10);
	counts.push_back(5000);
	REQUIRE(differenceOf(counts, Experiment::balancedRandomHalves(counts, 1)) == 0);
	// ... with more than half of all particles: it gets a half of its own
	counts.assign(10, 10);
	counts.push_back(500);
	REQUIRE(differenceOf(counts, Experiment::balancedRandomHalves(counts, 1)) == 400);
}

TEST_CASE("balanced halves: large data set, reproducible and random", "[halves_by_micrograph]")
{
	std::mt19937 rng(11);
	std::vector<long int> counts(20000);
	long int total = 0;
	for (long int &c : counts) total += (c = 1 + rng() % 400);
	const std::vector<int> a = Experiment::balancedRandomHalves(counts, 1);
	REQUIRE(differenceOf(counts, a) == total % 2);
	REQUIRE(a == Experiment::balancedRandomHalves(counts, 1));

	// Independent random divisions agree for half of the micrographs, and neither half prefers a part of the list
	// or crowded micrographs
	const std::vector<int> b = Experiment::balancedRandomHalves(counts, 2);
	long int same = 0, ones = 0, ones_early = 0;
	for (size_t i = 0; i < counts.size(); i++)
	{
		same += (a[i] == b[i]);
		ones += (a[i] == 1);
		ones_early += (a[i] == 1 && i < counts.size() / 2);
	}
	REQUIRE(std::labs(same - 10000) < 500);
	REQUIRE(std::labs(ones - 10000) < 500);
	REQUIRE(std::labs(ones_early - 5000) < 300);
}

TEST_CASE("half-sets by micrograph: no micrograph in both", "[halves_by_micrograph]")
{
	for (bool helical : {false, true})
	{
		Experiment exp;
		exp.clear();
		// filaments 1 and 2 of each micrograph: without the option these are divided separately
		for (int m = 0; m < 30; m++)
			for (int tube = 1; tube <= 2; tube++)
				addParticles(exp, "MotionCorr/job002/Movies/mic" + std::to_string(m) + ".mrc", 3 + (m * tube) % 7, 0, tube);
		// the same micrograph from another job
		addParticles(exp, "MotionCorr/job007/Movies/mic3.mrc", 5, 0, 1);
		exp.divideParticlesInRandomHalves(5, helical, true);
		REQUIRE(checkedSubsets(exp).size() == 30);
		REQUIRE(std::labs(exp.numberOfParticles(1) - exp.numberOfParticles(2)) == (long int) exp.particles.size() % 2);
	}
}

TEST_CASE("half-sets by micrograph: half-sets of the input STAR file", "[halves_by_micrograph]")
{
	Experiment exp;
	exp.clear();

	SECTION("kept when they share no micrographs")
	{
		addParticles(exp, "a.mrc", 10, 2);
		addParticles(exp, "b.mrc", 3, 1);
		addParticles(exp, "c.mrc", 4, 1);
		exp.divideParticlesInRandomHalves(5, false, true);
		const std::map<std::string, int> expected = {{"a.mrc", 2}, {"b.mrc", 1}, {"c.mrc", 1}};
		REQUIRE(checkedSubsets(exp) == expected);
	}
	SECTION("replaced when they do")
	{
		for (const char *mic : {"a.mrc", "b.mrc", "c.mrc", "d.mrc"})
			for (int subset : {1, 2})
				addParticles(exp, mic, 5, subset);
		exp.divideParticlesInRandomHalves(5, false, true);
		REQUIRE(checkedSubsets(exp).size() == 4);
		REQUIRE(exp.numberOfParticles(1) == 20);
		REQUIRE(exp.numberOfParticles(2) == 20);
	}
	SECTION("always kept without the option")
	{
		addParticles(exp, "a.mrc", 5, 1);
		addParticles(exp, "a.mrc", 7, 2);
		exp.divideParticlesInRandomHalves(5, false);
		REQUIRE(exp.numberOfParticles(1) == 5);
		REQUIRE(exp.numberOfParticles(2) == 7);
	}
}

TEST_CASE("half-sets by micrograph: input that cannot be divided is an error", "[halves_by_micrograph]")
{
	Experiment exp;
	exp.clear();
	SECTION("one micrograph")
	{
		addParticles(exp, "a.mrc", 10);
	}
	SECTION("no micrograph names")
	{
		addParticles(exp, "", 10);
	}
	REQUIRE_THROWS_AS(exp.divideParticlesInRandomHalves(5, false, true), RelionError);
}
