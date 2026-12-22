/***************************************************************************
 *
 * Author: "Jiang Lab"
 *
 * Convert the particle stacks of existing Extract jobs into virtual particle
 * stacks, reclaiming their disk space.
 *
 * Each .mrcs written by relion_preprocess is replaced, under the same name, by
 * a small descriptor from which the same particles are computed on demand (see
 * documentation/virtual_particles.md). Because the name does not change, no
 * STAR file anywhere in the project has to be touched.
 *
 * Nothing is replaced on trust. For every stack the particles are recomputed
 * from the micrograph with the recipe recorded in the job's note.txt and
 * compared, pixel by pixel, with the stack on disk; only a stack reproduced
 * exactly is replaced. Without --convert nothing is written at all.
 *
 * Upstream relion_preprocess cuts each box around the truncated coordinate,
 * this one around the rounded coordinate; the two differ by a pixel when a
 * coordinate's fraction is .5 or more. A stack not reproduced at its rounded
 * centres is therefore tried again at its truncated ones. One run of
 * relion_preprocess cuts every particle of a stack the same way, so one of the
 * two must reproduce the whole stack; a stack that would need some particles
 * one way and some the other is kept.
 *
 * Helical segments are normalised against a background oriented by psi, which
 * relion_preprocess held at full precision and the STAR file keeps to 8
 * significant digits. Where the lost digits matter (the tube axis passes
 * through pixel centres) the tube had a whole-number slope, whose angle gives
 * the full psi back; a stack not reproduced is tried again with it, and each
 * segment keeps whichever psi reproduces it.
 *
 * A stack that cannot be read (an I/O error, a damaged header) cannot be
 * verified. It is reported and kept, and the rest of the job goes on; with
 * --rebuild_unreadable it is replaced instead by a descriptor made with the
 * job's recipe, centres cut the way the job's verified stacks were cut, and
 * the job's pixel size: the particles the damaged file can no longer give.
 *
 * A verdict holds for the FFTW library it was reached with: another version or
 * build of it can turn the last bit of a few pixels in a million. Descriptors
 * and the conversion log therefore name the library, and each particle's
 * descriptor line holds a hash of its pixels, which --check_converted compares
 * with the pixels computed now, whenever anyone wants to know. Stacks converted
 * before that was recorded get theirs from --record_checksums.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include <src/args.h>
#include <src/fftw.h>
#include <src/image.h>
#include <src/metadata_table.h>
#include <src/virtual_particles.h>
#include <src/pipeline_jobs.h>
#include <src/float16.h>
#include <src/euler.h>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

#include <algorithm>
#include <exception>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string humanBytes(double b)
{
	const char* u[] = {"B", "KB", "MB", "GB", "TB"};
	int k = 0;
	while (b >= 1024. && k < 4) { b /= 1024.; k++; }
	std::ostringstream s;
	s << std::fixed << std::setprecision(k == 0 ? 0 : 1) << b << " " << u[k];
	return s.str();
}

long long fileSize(const std::string& path)
{
	struct stat st;
	return (stat(path.c_str(), &st) == 0) ? (long long)st.st_size : -1;
}

/// Where path points if it is a symbolic link, else ""
std::string linkTarget(const std::string& path)
{
	struct stat st;
	if (lstat(path.c_str(), &st) != 0 || !S_ISLNK(st.st_mode)) return "";
	std::vector<char> buf(4096);
	const ssize_t n = readlink(path.c_str(), buf.data(), buf.size() - 1);
	return (n > 0) ? std::string(buf.data(), n) : std::string("?");
}

/* vparticles::writeDescriptor, one thread at a time. An exception must not leave
 * an OpenMP critical section (the program is terminated): it is caught inside
 * and thrown again outside, where the caller's handler skips the stack. */
void writeDescriptorSerially(const std::string& fn, const std::string& mic, const vparticles::Recipe& recipe,
                             const std::vector<std::pair<long, long> >& centres, const std::vector<double>& psi,
                             const std::vector<std::string>& checksums = std::vector<std::string>())
{
	std::exception_ptr failed;
	#pragma omp critical(stacks_to_virtual_write)
	{
		try
		{
			vparticles::writeDescriptor(fn, mic, recipe, centres, psi, std::vector<double>(), std::vector<double>(),
			                            std::vector<double>(), std::vector<vparticles::ParticleCtf>(), checksums);
		}
		catch (...) { failed = std::current_exception(); }
	}
	if (failed) std::rethrow_exception(failed);
}

/// Every file named *_extract.star below dir (Extract writes one per micrograph).
void findExtractStars(const std::string& dir, std::vector<std::string>& out, int depth = 0)
{
	if (depth > 6) return;
	DIR* d = opendir(dir.c_str());
	if (d == NULL) return;
	struct dirent* e;
	while ((e = readdir(d)) != NULL)
	{
		const std::string name = e->d_name;
		if (name == "." || name == "..") continue;
		const std::string full = dir + "/" + name;
		struct stat st;
		if (lstat(full.c_str(), &st) != 0) continue;
		if (S_ISDIR(st.st_mode)) findExtractStars(full, out, depth + 1);
		else if (name.size() > 13 && name.compare(name.size() - 13, 13, "_extract.star") == 0)
			out.push_back(full);
	}
	closedir(d);
	std::sort(out.begin(), out.end());
}

/* The relion_preprocess command a job ran: the last one in its note.txt (the
 * GUI appends every run there), else rebuilt from its job.star the way the GUI
 * builds it (projects where note.txt was deleted or never written). */
bool extractionCommand(const std::string& job, std::string& cmd, std::string& source, std::string& why)
{
	cmd.clear();
	std::ifstream f((job + "/note.txt").c_str());
	if (f)
	{
		std::string line;
		while (std::getline(f, line))
			if (line.find("relion_preprocess") != std::string::npos) cmd = line;
		source = "note.txt";
		if (!cmd.empty()) return true;
	}
	if (!exists(job + "/job.star"))
	{
		why = f ? "no relion_preprocess command in note.txt, and no job.star"
		        : "neither note.txt nor job.star records how the job was run";
		return false;
	}
	try
	{
		RelionJob rj;
		bool is_continue = false;
		if (!rj.read(job + "/", is_continue, true) || rj.type != PROC_EXTRACT)
		{
			why = "job.star is not an Extract job's";
			return false;
		}
		const size_t at = job.rfind("job");
		const int counter = (at == std::string::npos) ? 1 : atoi(job.c_str() + at + 3);
		std::string outputname, final_command, err;
		std::vector<std::string> commands;
		if (!rj.getCommands(outputname, commands, final_command, false, counter, err))
		{
			why = "job.star: " + err.substr(0, err.find('\n'));
			return false;
		}
		for (size_t i = 0; i < commands.size(); i++)
			if (commands[i].find("relion_preprocess") != std::string::npos) cmd = commands[i];
	}
	catch (RelionError& e)
	{
		why = "job.star: " + e.msg.substr(0, e.msg.find('\n'));
		return false;
	}
	source = "job.star";
	if (cmd.empty()) { why = "no relion_preprocess command from job.star"; return false; }
	return true;
}

/* The recipe an Extract job used, from its command line (extractionCommand()).
 * Returns false, with a reason, for jobs the virtual reader cannot reproduce. */
/// What a job's command line says beyond the per-particle recipe.
struct JobInfo {
	std::string mics_star;           ///< --i: the micrographs STAR (for pixel sizes)
	std::string source;              ///< where the command line came from
	double helical_diameter = -1.;   ///< --helical_outer_diameter, in Angstrom
};

bool recipeFromNote(const std::string& job, vparticles::Recipe& r, JobInfo& info, std::string& why)
{
	std::string cmd, source;
	if (!extractionCommand(job, cmd, source, why)) return false;
	info.source = source;

	std::vector<std::string> t;
	{
		std::istringstream is(cmd);
		std::string w;
		while (is >> w) t.push_back(w);
	}
	std::map<std::string, std::string> opt;
	for (size_t i = 0; i < t.size(); i++)
	{
		if (t[i].compare(0, 2, "--") != 0) continue;
		const bool has_value = (i + 1 < t.size()) &&
			!(t[i + 1].compare(0, 2, "--") == 0 && !isdigit((unsigned char)t[i + 1][2]));
		opt[t[i]] = has_value ? t[i + 1] : "";
	}

	if (!opt.count("--extract")) { why = "not an extraction"; return false; }
	for (const char* bad : {"--phase_flip", "--premultiply_ctf", "--project3d"})
		if (opt.count(bad)) { why = std::string("uses ") + bad + ", which virtual particles do not support"; return false; }
	if (opt.count("--virtual")) { why = "already extracted as virtual particles"; return false; }

	r = vparticles::Recipe();
	r.extract_size = opt.count("--extract_size") ? textToInteger(opt["--extract_size"]) : -1;
	r.scale = opt.count("--scale") ? textToInteger(opt["--scale"]) : -1;
	r.window = opt.count("--window") ? textToInteger(opt["--window"]) : -1;
	// relion_preprocess rounds odd output sizes up to even
	if (r.scale > 0 && r.scale % 2) r.scale++;
	if (r.window > 0 && r.window % 2) r.window++;
	r.normalise = opt.count("--norm") > 0;
	r.bg_radius = opt.count("--bg_radius") ? textToInteger(opt["--bg_radius"]) : -1;
	r.ramp = opt.count("--no_ramp") == 0;
	r.white_dust = opt.count("--white_dust") ? textToFloat(opt["--white_dust"]) : -1;
	r.black_dust = opt.count("--black_dust") ? textToFloat(opt["--black_dust"]) : -1;
	r.invert_contrast = opt.count("--invert_contrast") > 0;
	r.float16 = opt.count("--float16") > 0;
	r.helical = opt.count("--helix") > 0;
	info.mics_star = opt.count("--i") ? opt["--i"] : "";
	info.helical_diameter = opt.count("--helical_outer_diameter") ? textToFloat(opt["--helical_outer_diameter"]) : -1.;
	if (r.extract_size <= 0) { why = "no --extract_size in " + source; return false; }
	if (r.helical && info.mics_star.empty()) { why = "helical job without --i in " + source; return false; }
	if (r.white_dust > 0 || r.black_dust > 0)
	{
		why = "uses dust removal, which fills dust pixels with random values that cannot be reproduced";
		return false;
	}
	return true;
}

std::string describe(const vparticles::Recipe& r)
{
	std::ostringstream s;
	s << "box " << r.extract_size;
	if (r.scale > 0) s << " -> " << r.scale;
	if (r.window > 0) s << ", window " << r.window;
	if (r.normalise) s << ", norm r=" << r.bg_radius << (r.ramp ? "" : " (no ramp)");
	if (r.white_dust > 0 || r.black_dust > 0) s << ", dust " << r.white_dust << "/" << r.black_dust;
	if (r.invert_contrast) s << ", invert";
	if (r.helical) s << ", helical";
	s << (r.float16 ? ", float16" : ", float32");
	return s.str();
}

/// Every virtual stack below dir, whatever its name (converted ones are still called .mrcs).
void findVirtualStacks(const std::string& dir, std::vector<std::string>& out, int depth = 0)
{
	if (depth > 6) return;
	DIR* d = opendir(dir.c_str());
	if (d == NULL) return;
	struct dirent* e;
	while ((e = readdir(d)) != NULL)
	{
		const std::string name = e->d_name;
		if (name == "." || name == "..") continue;
		const std::string full = dir + "/" + name;
		struct stat st;
		if (lstat(full.c_str(), &st) != 0) continue;
		if (S_ISDIR(st.st_mode)) { findVirtualStacks(full, out, depth + 1); continue; }
		const size_t dot = name.rfind('.');
		const std::string ext = (dot == std::string::npos) ? "" : name.substr(dot);
		if ((ext == ".mrcs" || ext == ".vstack") && vparticles::isVirtualStackFile(full)) out.push_back(full);
	}
	closedir(d);
}

/// One stack to consider, gathered serially before the parallel work.
struct StackTask {
	std::string stack, mic;
	std::vector<std::pair<long, long> > centres;   // in stack order, rounded coordinates
	std::vector<std::pair<long, long> > truncated; // the same, truncated (upstream relion_preprocess)
	std::vector<double> psi;                        // helical: per segment, in stack order
	std::vector<std::pair<double, double> > coords; // the coordinates as recorded, in stack order
	std::vector<int> tube;                          // rlnHelicalTubeID, in stack order (-1: none)
	double helical_radius = -1.;
	std::string skip;                               // non-empty: why it is left alone
	bool unreadable = false;                        // the stack file itself cannot be read
};

/// One differing pixel of a particle (--particle_report's pixel file).
struct PixelDiff {
	long x = 0, y = 0;       ///< from the box centre (RELION's origin), y down
	double axis = NAN;       ///< helical: signed distance from the tube axis, in pixels
	double stack = 0, virt = 0;
	double exact = 0;        ///< the virtual pixel before rounding to float32 or float16
	long long ulps = 0;      ///< stack - virtual, in values of the stack's type
	double fraction = 0;     ///< where exact lies between the two values around it (see roundingFraction)
};

/// How one particle of a stack compares with its virtual particle.
struct ParticleCheck {
	long differing = 0;      ///< pixels that differ (pre-5.0 float16 doubled pixels not counted)
	double max_diff = 0;
	// Stack = a * virtual + b, fitted over the particle's pixels (differing particles only):
	// a and b away from 1 and 0 with a small rms mean the two were normalised differently
	double a = 1., b = 0., rms = 0.;
	long mask_edge = -1;     ///< helical: pixels on the edge of the background mask (-1: not helical)
	int off_edge = -1;       ///< the box reaches over the micrograph's edge (1), does not (0), unknown (-1)
	int psi_from_slope = 0;        ///< compared with psi taken from the tube's whole-pixel slope (1), or from
	                               ///< that of the tube traced from its other end (2); 0: the recorded psi
	std::vector<PixelDiff> pixels; ///< --particle_report: the largest differences (at most PIXELS_REPORTED)
};

/// Differing pixels per particle that --particle_report lists, largest |diff| first.
const size_t PIXELS_REPORTED = 20;

struct StackResult {
	enum Status { IDENTICAL, FLOAT16_FIX, DIFFERENT, SKIPPED,
	              UNREADABLE,   ///< the stack cannot be read, so cannot be verified; kept
	              REBUILT       ///< unreadable, and replaced (dry run: replaceable) by an unverified descriptor
	} status;
	std::string detail;
	long long bytes_before = 0, bytes_after = 0;
	long n = 0;
	long doubled = 0;
	bool truncated = false;  ///< reproduced only at truncated centres (cut by upstream relion_preprocess)
	double max_diff = 0;
	double angpix = 0;       ///< pixel size in the stack's header (when it could be read)
	bool replaced = false;
	std::vector<ParticleCheck> particles;   ///< DIFFERENT stacks: each particle, at the centres reported
	bool particles_truncated = false;       ///< ... which are the truncated ones
	long psi_from_slope = 0;                ///< helical segments whose psi was taken from their tube's whole-pixel slope
	long psi_reversed = 0;                  ///< ... of those, the slope of the tube traced from its other end
	// Segments reproduced exactly with one psi and not with the other: what the
	// job says about where relion_preprocess's psi came from (--rebuild_unreadable)
	long slope_needed = 0, recorded_needed = 0;
};

/// The pixel file next to a --particle_report: report.tsv -> report_pixels.tsv
std::string pixelReportName(const std::string& fn)
{
	const size_t slash = fn.find_last_of('/');
	const size_t dot = fn.find_last_of('.');
	if (dot == std::string::npos || (slash != std::string::npos && dot < slash) || dot == slash + 1)
		return fn + "_pixels";
	return fn.substr(0, dot) + "_pixels" + fn.substr(dot);
}

/// First informative line of an error message (REPORT_ERROR texts may start with a bare "ERROR:")
std::string firstLine(const std::string& msg)
{
	std::istringstream is(msg);
	std::string line;
	while (std::getline(is, line))
	{
		const size_t b = line.find_first_not_of(" \t\r");
		if (b == std::string::npos) continue;
		line = line.substr(b);
		const size_t e = line.find_last_not_of(" \t\r");
		line = line.substr(0, e + 1);
		if (line != "ERROR:" && line != "ERROR") return line;
	}
	return "";
}

/* A pixel the pre-5.0 float16 writer corrupted: the correctly rounded value is
 * a power of two and the stack holds exactly twice it (the rounding carry was
 * applied twice). Fixed upstream in 1b8adc2e (RELION 5.0.0). */
inline bool isDoubledPixel(RFLOAT stack_value, RFLOAT virtual_value)
{
	if (virtual_value == 0 || stack_value != 2 * virtual_value) return false;
	int e;
	return std::frexp(std::fabs(virtual_value), &e) == 0.5;
}

/* Values of the stack's type in a monotonic integer order: the difference of
 * two is how many representable values (ulps) apart they are. */
inline long long orderedBits(double v, bool half)
{
	if (half)
	{
		const long long b = float2half((float)v);
		return (b & 0x8000) ? -(b & 0x7fff) : b;
	}
	float f = (float)v;
	int32_t b;
	memcpy(&b, &f, sizeof(b));
	return (b < 0) ? -(long long)(b & 0x7fffffff) : (long long)b;
}

inline double fromOrderedBits(long long o, bool half)
{
	if (half) return half2float((float16)(o < 0 ? (0x8000 | -o) : o));
	const int32_t b = (o < 0) ? (int32_t)(0x80000000u | (uint32_t)(-o)) : (int32_t)o;
	float f;
	memcpy(&f, &b, sizeof(f));
	return f;
}

/* Where an unrounded value lies between the two values of the stack's type
 * around it: 0 on the lower, 1 on the upper, 0.5 halfway. A value within a
 * hair of 0.5 rounds either way on the slightest change in the computation. */
inline double roundingFraction(double exact, bool half)
{
	long long o = orderedBits(exact, half);
	if (fromOrderedBits(o, half) > exact) o--;
	const double lo = fromOrderedBits(o, half), hi = fromOrderedBits(o + 1, half);
	return (hi > lo) ? (exact - lo) / (hi - lo) : 0.;
}

/* Pixels of an nx x ny helical segment whose place in the background mask of
 * normalise() hinges on rounding. The background is every pixel farther than
 * radius from the tube axis (oriented by psi); a pixel at a distance within
 * 1e-4 of the radius goes either way, depending on the last bits of psi (the
 * STAR file keeps five or six decimals, relion_preprocess held it at full
 * precision) and on how the distance was computed (fused multiply-add or not).
 * The tolerance covers a psi off by 5e-6 degrees across a 128 pixel box. When the
 * particles are downscaled, relion_preprocess's tube radius is 0 (int / int):
 * the background is every pixel off the axis, and the pixels on it are the
 * ones that go either way whenever the axis passes through pixel centres. */
long maskEdgePixels(long nx, long ny, double radius, double psi)
{
	Matrix2D<RFLOAT> A;
	Euler_angles2matrix(0., 0., psi, A, false);
	A = A.transpose();
	const double a10 = MAT_ELEM(A, 1, 0), a11 = MAT_ELEM(A, 1, 1);
	long n = 0;
	for (long i = FIRST_XMIPP_INDEX(ny); i <= LAST_XMIPP_INDEX(ny); i++)
		for (long j = FIRST_XMIPP_INDEX(nx); j <= LAST_XMIPP_INDEX(nx); j++)
		{
			if (i == 0 && j == 0) continue;   // on the axis however it is computed
			if (std::fabs(std::fabs(a10 * j + a11 * i) - radius) <= 1e-4) n++;
		}
	return n;
}

class StacksToVirtual {
public:
	void read(int argc, char** argv)
	{
		parser.setCommandLine(argc, argv);
		parser.addSection("Options");
		fn_project = parser.getOption("--project", "RELION project directory", ".");
		jobs_arg = parser.getOption("--job", "Extract job(s) to convert, comma-separated (default: every Extract job in the project)", "");
		do_convert = parser.checkOption("--convert", "Replace verified stacks (otherwise only verify and report; nothing is written)");
		accept_fix = parser.checkOption("--accept_float16_fix", "Also convert float16 stacks whose only differences are pixels corrupted by the pre-5.0 float16 writer");
		rebuild_unreadable = parser.checkOption("--rebuild_unreadable", "Also replace stacks that cannot be read (I/O errors, damaged files) by descriptors computed from their micrographs. These cannot be verified against the stack; without this option they are reported and kept");
		check_converted = parser.checkOption("--check_converted", "Instead of converting: compute the particles of the stacks converted earlier again and compare them with the checksums recorded at conversion (nothing is written)");
		record_checksums = parser.checkOption("--record_checksums", "Instead of converting: add to the stacks converted before RELION recorded them the FFTW library and the checksums of the particles as they are computed now. Run it while the FFTW library is still the one they were converted with");
		nr_threads = textToInteger(parser.getOption("--j", "Number of threads", "1"));
		sample = textToInteger(parser.getOption("--sample", "Dry run only: check this many stacks per job, spread evenly over its micrographs, and estimate the savings of the whole job from them (0: check every stack)", "0"));
		follow_links = parser.checkOption("--follow_links", "Also convert Extract jobs whose directory is a symbolic link (by default these, often another user's jobs linked into this project, are skipped and left as they are)");
		max_stacks = textToInteger(parser.getOption("--max_stacks", "Consider at most this many stacks per job, the first ones (for a trial run; -1: all)", "-1"));
		fn_report = parser.getOption("--particle_report", "Write a tab-separated line for every particle of every stack that is not reproduced, and, to the same name with _pixels before the extension, the largest differing pixels of each particle that differs, with the virtual value before rounding (relative paths: from where this program is started)", "");
		verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));
		if (parser.checkForErrors())
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		if (sample > 0 && do_convert)
			REPORT_ERROR("--sample is for a dry run: converting checks, and replaces, every stack");
		if (sample > 0 && max_stacks > 0)
			REPORT_ERROR("Give --sample or --max_stacks, not both");
		if (check_converted && do_convert)
			REPORT_ERROR("Give --check_converted or --convert, not both");
		if (record_checksums && (check_converted || do_convert))
			REPORT_ERROR("Give --record_checksums on its own, without --convert or --check_converted");
		if (record_checksums && sample > 0)
			REPORT_ERROR("--sample is for a dry run or --check_converted: --record_checksums goes through every converted stack");
		const char* plans = getenv("RELION_FFTW_PLANS");
		if (record_checksums && plans != NULL && std::string(plans) == "measure")
			REPORT_ERROR("Unset RELION_FFTW_PLANS for --record_checksums: with measured plans the particles need not come out as they were verified");
	}

	void run()
	{
		if (!fn_report.empty())
		{
			// Before entering the project: the name is relative to where we were started
			report.open(fn_report.c_str());
			if (!report) REPORT_ERROR("Cannot write the particle report " + fn_report);
			report << "job\tstack\tparticle\tcentres\tcoord_x\tcoord_y\ttube\tpsi\tpsi_from_slope\tmask_edge_pixels\toff_mic_edge"
			       << "\tdiffering_pixels\tmax_diff\tfit_a\tfit_b\tfit_rms\n";
			fn_pixels = pixelReportName(fn_report);
			pixel_report.open(fn_pixels.c_str());
			if (!pixel_report) REPORT_ERROR("Cannot write the pixel report " + fn_pixels);
			pixel_report << "job\tstack\tparticle\tx\ty\taxis_dist\tstack_value\tvirtual_value\texact_value"
			             << "\tulps\trounding_fraction\n";
		}
		if (chdir(fn_project.c_str()) != 0)
			REPORT_ERROR("Cannot enter project directory " + fn_project);

		// Converting must not fill a cache: verification computes particles directly
		setenv("RELION_VPARTICLE_CACHE", "off", 1);

		if (!do_convert && !check_converted && !record_checksums)
		{
			const char* base = getenv("TMPDIR");
			std::string tmpl = std::string((base && base[0]) ? base : "/tmp") + "/relion_stacks_to_virtual.XXXXXX";
			std::vector<char> buf(tmpl.begin(), tmpl.end());
			buf.push_back('\0');
			if (mkdtemp(buf.data()) == NULL) REPORT_ERROR("Cannot create a temporary directory in " + tmpl);
			private_tmp = buf.data();
		}

		std::vector<std::string> jobs;
		if (!jobs_arg.empty())
		{
			std::stringstream ss(jobs_arg);
			std::string j;
			while (std::getline(ss, j, ',')) if (!j.empty()) jobs.push_back(j);
		}
		else
		{
			DIR* d = opendir("Extract");
			if (d != NULL)
			{
				struct dirent* e;
				while ((e = readdir(d)) != NULL)
				{
					const std::string n = e->d_name;
					if (n.compare(0, 3, "job") == 0) jobs.push_back("Extract/" + n);
				}
				closedir(d);
			}
			std::sort(jobs.begin(), jobs.end());
		}
		if (jobs.empty())
			REPORT_ERROR("No Extract jobs found in " + fn_project);
		if (check_converted) { checkConverted(jobs); return; }
		if (record_checksums) { recordChecksums(jobs); return; }

		std::cout << (do_convert ? " Converting" : " Checking (dry run; nothing will be written)")
		          << " " << jobs.size() << " Extract job(s) in " << fn_project;
		if (sample > 0) std::cout << ", a sample of up to " << sample << " stacks per job";
		std::cout << std::endl;

		long long total_before = 0, total_after = 0, total_saved = 0;
		double est_before = 0, est_after = 0;
		long sampled_stacks = 0, all_stacks = 0;
		for (size_t j = 0; j < jobs.size(); j++)
		{
			std::string job = jobs[j];
			while (job.size() > 1 && job[job.size() - 1] == '/') job.erase(job.size() - 1);
			long long before = 0, after = 0;
			std::string skipped;
			job_checked = job_total = 0;
			try
			{
				const std::string link = linkTarget(job);
				if (!link.empty() && !follow_links)
				{
					// Often another user's job linked into this project: not ours to rewrite
					skipped = "a symbolic link (to " + link + "), so perhaps not this project's own job;"
					          " --follow_links converts it too";
					std::cout << std::endl << " " << job << "/" << std::endl << "   skipped: " << skipped << std::endl;
				}
				else
					skipped = processJob(job, before, after);
			}
			catch (RelionError& e)
			{
				// One damaged job (an unreadable STAR file, ...) must not stop the others
				skipped = "error: " + firstLine(e.msg);
				before = after = 0;
				job_checked = job_total = 0;
				std::cout << "   skipped: " << skipped << std::endl;
			}
			if (!skipped.empty()) skipped_jobs.push_back(job + ": " + skipped);
			total_before += before;
			total_after += after;
			// What the job's sample says about all its stacks
			const double scale = (job_checked > 0) ? (double)job_total / job_checked : 1.;
			est_before += before * scale;
			est_after += after * scale;
			sampled_stacks += job_checked;
			all_stacks += job_total;
		}
		total_saved = total_before - total_after;

		std::cout << std::endl << " Total" << (sample > 0 ? " for the sample" : "") << ": "
		          << humanBytes(total_before) << " of stacks "
		          << (do_convert ? "replaced by " : "can be replaced by ") << humanBytes(total_after)
		          << " of descriptors, " << (do_convert ? "saving " : "which would save ")
		          << humanBytes(total_saved) << "." << std::endl;
		if (sample > 0)
		{
			std::cout << " Estimated for every stack (" << sampled_stacks << " of " << all_stacks << " checked): about "
			          << humanBytes(est_before) << " of stacks can be replaced by about " << humanBytes(est_after)
			          << " of descriptors, which would save about " << humanBytes(est_before - est_after) << "." << std::endl
			          << " The stacks not in the sample were not checked: a full dry run or the conversion checks each one,"
			          << std::endl << " and keeps any that is not reproduced exactly." << std::endl;
		}
		if (!skipped_jobs.empty())
		{
			std::cout << " WARNING: " << skipped_jobs.size() << " of " << jobs.size()
			          << " Extract job(s) were skipped, and their stacks kept:" << std::endl;
			for (size_t i = 0; i < skipped_jobs.size(); i++)
				std::cout << "   " << skipped_jobs[i] << std::endl;
		}
		if (!unreadable_jobs.empty())
		{
			long n = 0;
			for (size_t i = 0; i < unreadable_jobs.size(); i++) n += unreadable_jobs[i].second;
			std::cout << " WARNING: " << n << " stack(s) could not be read" << (rebuild_unreadable ? " or rebuilt" : "")
			          << ", so could not be verified, and were kept (listed under each job above):" << std::endl;
			for (size_t i = 0; i < unreadable_jobs.size(); i++)
				std::cout << "   " << unreadable_jobs[i].first << ": " << unreadable_jobs[i].second << std::endl;
			if (!rebuild_unreadable)
				std::cout << "   Run again with --rebuild_unreadable to replace them by descriptors computed from their\n"
				          << "   micrographs (unverified: the damaged files cannot be compared), or leave them as they are." << std::endl;
		}
		if (n_rebuilt_total > 0)
			std::cout << " NOTE: " << n_rebuilt_total << " unreadable stack(s) " << (do_convert ? "were" : "would be")
			          << " replaced by descriptors that could not be verified against them (--rebuild_unreadable)." << std::endl;
		if (!do_convert && total_saved > 0)
			std::cout << " Run again with --convert to replace the verified stacks." << std::endl;
		if (!truncated_jobs.empty())
		{
			// The stacks are reproduced either way; what this tells the user is
			// how programs that cut new boxes must read these jobs' offsets
			std::cout << std::endl << " NOTE: upstream RELION cut the particles of these job(s) around truncated coordinates:"
			          << std::endl;
			for (size_t i = 0; i < truncated_jobs.size(); i++)
				std::cout << "   " << truncated_jobs[i] << std::endl;
			std::cout << "   Their offsets (rlnOriginX/YAngst, also after refinement) are measured from those centres. Before\n"
			          << "   re-extracting, polishing (relion_motion_refine) or running relion_reconstruct --fused_extract\n"
			          << "   on their particles, set RELION_COORD_CENTRE=trunc (or pass --coord_centre trunc to\n"
			          << "   relion_preprocess); otherwise particles whose coordinates have a fraction of .5 or more\n"
			          << "   come out one pixel off. See documentation/coordinate_centres.md." << std::endl;
		}
		if (!private_tmp.empty())
			if (system(("rm -rf '" + private_tmp + "'").c_str()) != 0) { /* best effort */ }
	}

private:
	std::vector<std::string> skipped_jobs;
	std::vector<std::string> truncated_jobs;   // jobs with stacks reproduced only at truncated centres
	std::vector<std::pair<std::string, long> > unreadable_jobs;   // jobs with stacks left unreadable, and how many
	long n_rebuilt_total = 0;
	std::string private_tmp;   // dry run: descriptors are written here, never in the project

	/* Where a stack's candidate descriptor goes. Converting needs it beside the
	 * stack, so the final rename is atomic; a dry run must not write into the
	 * project at all (it may not even be ours to write to). */
	std::string tmpNameFor(const std::string& stack) const
	{
		if (do_convert) return stack + ".virtual.tmp";
		std::string flat = stack;
		for (size_t i = 0; i < flat.size(); i++) if (flat[i] == '/') flat[i] = '_';
		return private_tmp + "/" + flat;
	}

	IOParser parser;
	std::string fn_project, jobs_arg, fn_report;
	std::ofstream report;   // --particle_report
	std::string fn_pixels;  // ... and its differing pixels, next to it
	std::ofstream pixel_report;
	bool do_convert, accept_fix, rebuild_unreadable, follow_links, check_converted, record_checksums;
	int nr_threads, sample, max_stacks, verb;
	long job_checked = 0, job_total = 0;   // --sample: stacks of the current job checked, and in all

	/// k of n items spread evenly: the middle of each of k equal parts
	static std::vector<size_t> spread(size_t n, size_t k)
	{
		std::vector<size_t> out;
		if (k >= n) { for (size_t i = 0; i < n; i++) out.push_back(i); return out; }
		for (size_t i = 0; i < k; i++) out.push_back((size_t)(((2 * i + 1) * (unsigned long long)n) / (2 * k)));
		return out;
	}

	/// "# date time FFTW library: ...", for virtual_conversion.log
	static std::string logStamp()
	{
		char when[32] = "";
		const time_t now = time(NULL);
		struct tm tm;
		if (localtime_r(&now, &tm) != NULL) strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", &tm);
		const std::string fftw = relionFftwIdentity();
		return std::string("# ") + when + " FFTW library: " + (fftw.empty() ? "unknown" : fftw);
	}

	/// The job's virtual stacks, sorted; prints the job's name. False if the job is a link that is not followed.
	bool listVirtualStacks(std::string& job, std::vector<std::string>& stacks) const
	{
		while (job.size() > 1 && job[job.size() - 1] == '/') job.erase(job.size() - 1);
		std::cout << std::endl << " " << job << "/" << std::endl;
		if (!linkTarget(job).empty() && !follow_links)
		{
			std::cout << "   skipped: a symbolic link; --follow_links includes it" << std::endl;
			return false;
		}
		findVirtualStacks(job, stacks);
		std::sort(stacks.begin(), stacks.end());
		return true;
	}

	/* --record_checksums: stacks converted before the FFTW library and the
	 * checksums were recorded. Their originals are gone, so the pixels recorded
	 * are today's: those of the originals as long as nothing that computes them
	 * has changed since the conversion. */
	void recordChecksums(const std::vector<std::string>& jobs)
	{
		const std::string fftw = relionFftwIdentity();
		std::cout << " Recording the FFTW library and checksums in the converted stacks of " << jobs.size()
		          << " Extract job(s) in " << fn_project << std::endl
		          << " FFTW library of this program: " << (fftw.empty() ? "unknown" : fftw) << std::endl
		          << " The checksums are of the particles as computed now. They are those of the stacks that were replaced"
		          << " only if FFTW has not changed since the conversion." << std::endl;
		long all_added = 0, all_kept = 0;
		for (size_t j = 0; j < jobs.size(); j++)
		{
			std::string job = jobs[j];
			std::vector<std::string> found, stacks;
			if (!listVirtualStacks(job, found)) continue;
			// Converted stacks only: a .vstack was never compared with a real one
			for (size_t i = 0; i < found.size(); i++)
				if (found[i].compare(found[i].size() - 5, 5, ".mrcs") == 0) stacks.push_back(found[i]);
			if (max_stacks > 0 && (long)stacks.size() > max_stacks) stacks.resize(max_stacks);

			std::vector<char> added(stacks.size(), 0);
			std::vector<std::string> failed(stacks.size());
			#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
			for (long i = 0; i < (long)stacks.size(); i++)
			{
				// Replacing a link would cut it off from the file it points to
				if (!linkTarget(stacks[i]).empty()) { failed[i] = "a symbolic link"; continue; }
				try { added[i] = vparticles::addChecksums(stacks[i]); }
				catch (RelionError& e) { failed[i] = firstLine(e.msg); }
			}
			long n_added = 0, n_failed = 0;
			for (size_t i = 0; i < stacks.size(); i++)
			{
				if (added[i]) n_added++;
				if (failed[i].empty()) continue;
				n_failed++;
				std::cout << "     " << stacks[i] << ": left as it is: " << failed[i] << std::endl;
			}
			std::cout << "   converted stacks " << stacks.size() << ": recorded in " << n_added << ", "
			          << (long)stacks.size() - n_added - n_failed << " had checksums";
			if (n_failed) std::cout << ", " << n_failed << " left as they are";
			std::cout << std::endl;
			if (n_added > 0)
			{
				std::ofstream log((job + "/virtual_conversion.log").c_str(), std::ios::app);
				log << logStamp() << "; checksums recorded in " << n_added << " stacks converted earlier"
				    << " (particles as computed now, not compared with the original stacks)\n";
			}
			all_added += n_added;
			all_kept += n_failed;
		}
		std::cout << std::endl << " Total: recorded in " << all_added << " stacks";
		if (all_kept) std::cout << "; " << all_kept << " left as they are (see above)";
		std::cout << "." << std::endl;
	}

	/* --check_converted: are the particles of converted stacks still, bit for
	 * bit, those of the stacks they replaced? */
	void checkConverted(const std::vector<std::string>& jobs)
	{
		const std::string fftw_now = relionFftwIdentity();
		std::cout << " Checking the converted stacks of " << jobs.size() << " Extract job(s) in " << fn_project
		          << " against the checksums recorded at conversion" << std::endl
		          << " FFTW library of this program: " << (fftw_now.empty() ? "unknown" : fftw_now) << std::endl;
		long all_stacks = 0, all_changed = 0, all_differing = 0, all_particles = 0, all_failed = 0;
		for (size_t j = 0; j < jobs.size(); j++)
		{
			std::string job = jobs[j];
			std::vector<std::string> stacks;
			if (!listVirtualStacks(job, stacks)) continue;
			const size_t found = stacks.size();
			if (max_stacks > 0 && (long)stacks.size() > max_stacks) stacks.resize(max_stacks);
			if (sample > 0 && (long)stacks.size() > sample)
			{
				std::vector<std::string> picked;
				const std::vector<size_t> at = spread(stacks.size(), sample);
				for (size_t i = 0; i < at.size(); i++) picked.push_back(stacks[at[i]]);
				stacks.swap(picked);
			}

			std::vector<vparticles::RecordedCheck> checks(stacks.size());
			std::vector<std::string> failed(stacks.size());
			#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
			for (long i = 0; i < (long)stacks.size(); i++)
			{
				try { checks[i] = vparticles::checkRecorded(stacks[i]); }
				catch (RelionError& e) { failed[i] = firstLine(e.msg); }
			}

			long same = 0, changed = 0, without = 0, bad = 0, particles = 0, differing = 0;
			std::map<std::string, long> made_with;
			for (size_t i = 0; i < stacks.size(); i++)
			{
				const vparticles::RecordedCheck& c = checks[i];
				if (!failed[i].empty())
				{
					bad++;
					std::cout << "     " << stacks[i] << ": could not be computed: " << failed[i] << std::endl;
					continue;
				}
				made_with[c.fftw]++;
				if (c.recorded == 0) { without++; continue; }
				particles += c.recorded;
				differing += c.differing;
				if (c.differing > 0) changed++; else same++;
				if (verb > 1 || c.differing > 0)
					std::cout << "     " << stacks[i] << ": " << (c.differing > 0 ? integerToString(c.differing) + " of " +
					             integerToString(c.recorded) + " particles have CHANGED" : std::string("unchanged")) << std::endl;
			}
			std::cout << "   virtual stacks " << stacks.size();
			if (stacks.size() < found) std::cout << " (of " << found << ")";
			std::cout << ": " << same << " unchanged";
			if (changed) std::cout << ", " << changed << " CHANGED (" << differing << " of " << particles << " particles)";
			if (without) std::cout << ", " << without << " without checksums (written by relion_preprocess or Polish, or converted before they were recorded: --record_checksums adds them)";
			if (bad) std::cout << ", " << bad << " that could not be computed";
			std::cout << std::endl;
			for (std::map<std::string, long>::const_iterator it = made_with.begin(); it != made_with.end(); ++it)
				std::cout << "     " << it->second << " made with FFTW " << (it->first.empty() ? "not recorded" : it->first) << std::endl;
			all_stacks += same + changed;
			all_changed += changed;
			all_particles += particles;
			all_differing += differing;
			all_failed += bad;
		}
		std::cout << std::endl << " Total: " << all_stacks - all_changed << " of " << all_stacks
		          << " stacks with checksums unchanged";
		if (all_changed) std::cout << "; " << all_differing << " of " << all_particles << " particles CHANGED";
		if (all_failed) std::cout << "; " << all_failed << " stacks could not be computed";
		std::cout << "." << std::endl;
		if (all_changed)
			std::cout << " About 1 particle in 100 changed, or fewer: another FFTW library rounds single pixels differently, which is\n"
			          << " harmless; the library the stacks were made with gives the original bits back. Most particles changed: something\n"
			          << " else computes them differently. See \"Another FFTW library\" in documentation/virtual_particles.md." << std::endl;
	}

	// Per job, for helical recipes
	std::map<std::string, double> mic_angpix;
	double helical_diameter = -1.;
	std::vector<double> slope_angles;   // sorted; see slopeAngle

	/* relion_preprocess cut tubes into segments with psi = -RAD2DEG(atan2(dy, dx))
	 * of the tube's endpoints (helix.cpp), held it at full precision while it
	 * normalised them, and wrote it to the STAR file with 8 significant digits.
	 * Whether the pixels on a segment's axis belong to the helical background
	 * (see maskEdgePixels) can depend on the digits that were lost. Pixel
	 * centres lie exactly on the axis only when it has a whole-number slope
	 * p / q with |p| and |q| within half the box, and the angles of those slopes
	 * lie far apart (at least ~0.007 degrees for a 128 pixel box), so a
	 * recorded psi that belongs to one gives the full-precision value back. */
	void makeSlopeAngles(const vparticles::Recipe& recipe)
	{
		slope_angles.clear();
		const long lim = (std::max(recipe.outputSize(), recipe.outputSizeY()) + 1) / 2;
		for (long p = -lim; p <= lim; p++)
			for (long q = -lim; q <= lim; q++)
			{
				if ((p == 0 && q == 0) || gcd(std::labs(p), std::labs(q)) != 1) continue;
				const RFLOAT psi_rad = atan2((RFLOAT)p, (RFLOAT)q);
				const RFLOAT psi_deg = RAD2DEG(psi_rad);
				slope_angles.push_back(-psi_deg);
			}
		std::sort(slope_angles.begin(), slope_angles.end());
	}

	static long gcd(long a, long b) { while (b) { const long t = a % b; a = b; b = t; } return a; }

	/// The angle of a whole-number slope that psi was recorded from, or psi itself if there is none.
	double slopeAngle(double psi) const
	{
		// 1e-4 degrees: more than the rounding of 8 significant digits, far less
		// than the distance between two slope angles. A wrong match costs nothing:
		// a particle keeps the snapped psi only if it reproduces the stack better
		std::vector<double>::const_iterator it = std::lower_bound(slope_angles.begin(), slope_angles.end(), psi);
		double best = psi, d = 1e-4;
		if (it != slope_angles.end() && std::fabs(*it - psi) <= d) { best = *it; d = std::fabs(*it - psi); }
		if (it != slope_angles.begin() && std::fabs(*(it - 1) - psi) <= d) best = *(it - 1);
		return best;
	}

	/// Micrograph pixel sizes as relion_preprocess saw them (optics group of each micrograph).
	bool readMicrographPixelSizes(const std::string& fn, std::string& why)
	{
		mic_angpix.clear();
		if (!exists(fn)) { why = "input micrographs STAR " + fn + " not found"; return false; }
		MetaDataTable optics, mics;
		optics.read(fn, "optics");
		mics.read(fn, "micrographs");
		std::map<int, double> by_group;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(optics)
		{
			int g; RFLOAT a;
			if (optics.getValue(EMDL_IMAGE_OPTICS_GROUP, g) && optics.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, a))
				by_group[g] = a;
		}
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(mics)
		{
			FileName name; int g = 1;
			mics.getValue(EMDL_MICROGRAPH_NAME, name);
			mics.getValue(EMDL_IMAGE_OPTICS_GROUP, g);
			if (by_group.count(g)) mic_angpix[name] = by_group[g];
		}
		if (mic_angpix.empty()) { why = "no micrograph pixel sizes in " + fn; return false; }
		return true;
	}

	/// Returns why the whole job was skipped, or "" if it was processed
	std::string processJob(const std::string& job, long long& saved_before, long long& saved_after)
	{
		std::cout << std::endl << " " << job << "/" << std::endl;
		vparticles::Recipe recipe;
		JobInfo info;
		std::string why;
		if (!recipeFromNote(job, recipe, info, why) ||
		    (recipe.helical && !readMicrographPixelSizes(info.mics_star, why)))
		{
			std::cout << "   skipped: " << why << std::endl;
			return why;
		}
		helical_diameter = info.helical_diameter;
		if (recipe.helical) makeSlopeAngles(recipe);
		else slope_angles.clear();
		std::cout << "   recipe (from " << info.source << "): " << describe(recipe) << std::endl;

		// Each stack's particle list: from the per-micrograph *_extract.star
		// files when they survive, else from the job's particles.star (many
		// projects have the former cleaned away)
		std::map<std::string, std::vector<Row> > by_stack;
		std::vector<std::string> stars;
		findExtractStars(job, stars);
		std::string source;
		// --sample with one *_extract.star per micrograph (and so per stack):
		// only the sample's are read, which on a large job takes long by itself
		long sample_from = 0;   // *_extract.star files the sample was taken from; 0: all were read
		if (sample > 0 && (long)stars.size() > sample)
		{
			std::vector<std::string> picked;
			const std::vector<size_t> at = spread(stars.size(), sample);
			for (size_t i = 0; i < at.size(); i++) picked.push_back(stars[at[i]]);
			sample_from = stars.size();
			stars.swap(picked);
		}
		if (!stars.empty())
		{
			source = "*_extract.star";
			for (size_t i = 0; i < stars.size(); i++)
			{
				MetaDataTable md;
				md.read(stars[i]);
				collectRows(md, recipe, by_stack);
			}
		}
		else if (exists(job + "/particles.star"))
		{
			source = "particles.star";
			MetaDataTable md;
			md.read(job + "/particles.star", "particles");
			collectRows(md, recipe, by_stack);
		}
		else
		{
			std::cout << "   skipped: neither *_extract.star files nor particles.star" << std::endl;
			return "neither *_extract.star files nor particles.star";
		}
		if (verb > 0) std::cout << "   particle lists from " << source << std::endl;
		std::vector<std::string> names;
		for (std::map<std::string, std::vector<Row> >::const_iterator it = by_stack.begin(); it != by_stack.end(); ++it)
			names.push_back(it->first);
		if (max_stacks > 0 && (long)names.size() > max_stacks) names.resize(max_stacks);
		if (sample > 0)
		{
			// Stacks in the job: counted, or, when only some *_extract.star
			// files were read, estimated from the stacks those name
			job_total = (sample_from > 0) ? (long)std::llround((double)sample_from * names.size() / stars.size())
			                              : (long)names.size();
			if ((long)names.size() > sample)
			{
				std::vector<std::string> picked;
				const std::vector<size_t> at = spread(names.size(), sample);
				for (size_t i = 0; i < at.size(); i++) picked.push_back(names[at[i]]);
				names.swap(picked);
			}
			job_checked = names.size();
			std::cout << "   sample: " << job_checked << " of " << (sample_from > 0 ? "about " : "") << job_total
			          << " stacks, spread over the job" << std::endl;
		}

		// Gather serially: STAR parsing and the checks that need no pixels
		std::vector<StackTask> tasks(names.size());
		for (size_t i = 0; i < names.size(); i++) gather(names[i], by_stack[names[i]], recipe, tasks[i]);

		std::vector<StackResult> results(tasks.size());
		#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
		for (long i = 0; i < (long)tasks.size(); i++)
			verifyAndConvert(tasks[i], recipe, results[i]);

		// Stacks that could not be read: only now, with the verified ones to
		// tell how the job cut its particles
		if (rebuild_unreadable) rebuildUnreadable(info, recipe, tasks, results);

		// Report
		long n_ident = 0, n_fix = 0, n_diff = 0, n_skip = 0, n_part = 0, n_trunc = 0, n_trunc_part = 0;
		long n_unread = 0, n_rebuilt = 0, n_slope = 0, n_slope_seg = 0, n_reversed_seg = 0;
		std::map<std::string, long> skip_reasons;
		struct {
			long particles = 0, differing = 0, mask_diff = 0, mask_same = 0, edge_diff = 0, edge_same = 0;
			bool helical = false, mic_known = false;
		} pc;   // the particles of the stacks not reproduced
		std::ofstream log;
		if (do_convert)
		{
			log.open((job + "/virtual_conversion.log").c_str(), std::ios::app);
			log << logStamp() << "\n";   // what the verdicts below were reached with
		}
		for (size_t i = 0; i < results.size(); i++)
		{
			const StackResult& r = results[i];
			switch (r.status)
			{
			case StackResult::IDENTICAL:   n_ident++; break;
			case StackResult::FLOAT16_FIX: n_fix++;   break;
			case StackResult::DIFFERENT:   n_diff++;  break;
			case StackResult::SKIPPED:     n_skip++; skip_reasons[r.detail]++; break;
			case StackResult::UNREADABLE:  n_unread++; break;
			case StackResult::REBUILT:     n_rebuilt++; break;
			}
			n_part += r.n;
			if (r.truncated && (r.status == StackResult::IDENTICAL || r.status == StackResult::FLOAT16_FIX))
				{ n_trunc++; n_trunc_part += r.n; }
			if (r.psi_from_slope > 0 && (r.status == StackResult::IDENTICAL || r.status == StackResult::FLOAT16_FIX))
				{ n_slope++; n_slope_seg += r.psi_from_slope; n_reversed_seg += r.psi_reversed; }
			const bool counts = (r.status == StackResult::IDENTICAL) ||
			                    (r.status == StackResult::FLOAT16_FIX && accept_fix) ||
			                    (r.status == StackResult::REBUILT);
			if (counts && (!do_convert || r.replaced))
			{
				saved_before += r.bytes_before;
				saved_after += r.bytes_after;
			}
			if (verb > 1 || r.status == StackResult::DIFFERENT ||
			    r.status == StackResult::UNREADABLE || r.status == StackResult::REBUILT)
				std::cout << "     " << tasks[i].stack << ": " << r.detail << std::endl;
			if (log.is_open())
				log << tasks[i].stack << "\t" << (r.replaced ? "replaced" : "kept") << "\t" << r.detail << "\n";

			// The particles of the stacks not reproduced
			for (size_t k = 0; k < r.particles.size(); k++)
			{
				const ParticleCheck& p = r.particles[k];
				const bool differs = p.differing > 0;
				pc.particles++;
				if (differs) pc.differing++;
				if (p.mask_edge >= 0) pc.helical = true;
				if (p.mask_edge > 0) (differs ? pc.mask_diff : pc.mask_same)++;
				if (p.off_edge >= 0) pc.mic_known = true;
				if (p.off_edge == 1) (differs ? pc.edge_diff : pc.edge_same)++;
				if (!report.is_open()) continue;
				report << job << "\t" << tasks[i].stack << "\t" << k + 1 << "\t"
				       << (r.particles_truncated ? "truncated" : "rounded") << "\t"
				       << std::setprecision(10) << tasks[i].coords[k].first << "\t" << tasks[i].coords[k].second << "\t"
				       << tasks[i].tube[k] << "\t";
				if (!tasks[i].psi.empty()) report << tasks[i].psi[k];
				report << "\t" << p.psi_from_slope << "\t" << p.mask_edge << "\t" << p.off_edge << "\t" << p.differing << "\t"
				       << std::setprecision(6) << p.max_diff << "\t";
				if (differs) report << std::setprecision(9) << p.a << "\t" << p.b << "\t" << p.rms << "\n";
				else report << "\t\t\n";
				for (const PixelDiff& d : p.pixels)
				{
					pixel_report << job << "\t" << tasks[i].stack << "\t" << k + 1 << "\t" << d.x << "\t" << d.y << "\t";
					if (!std::isnan(d.axis)) pixel_report << std::setprecision(6) << d.axis;
					pixel_report << "\t" << std::setprecision(9) << d.stack << "\t" << d.virt << "\t"
					             << std::setprecision(17) << d.exact << "\t"
					             << d.ulps << "\t" << std::setprecision(9) << d.fraction << "\n";
				}
			}
		}

		std::cout << "   stacks " << results.size() << " (" << n_part << " particles): "
		          << n_ident << " identical";
		if (n_fix) std::cout << ", " << n_fix << " identical but for pre-5.0 float16 pixels"
		                     << (accept_fix ? "" : " (use --accept_float16_fix to convert these)");
		if (n_diff) std::cout << ", " << n_diff << " DIFFERENT (kept)";
		if (n_unread) std::cout << ", " << n_unread << " UNREADABLE (kept)";
		if (n_rebuilt) std::cout << ", " << n_rebuilt << " unreadable, rebuilt unverified";
		if (n_skip) std::cout << ", " << n_skip << " skipped";
		std::cout << std::endl;
		if (pc.particles > 0)
		{
			const long same = pc.particles - pc.differing;
			std::cout << "     in the stacks not reproduced, " << pc.differing << " of " << pc.particles
			          << " particles differ" << std::endl;
			if (pc.helical)
				std::cout << "       with pixels on the edge of the helical background mask: " << pc.mask_diff
				          << " of the " << pc.differing << " that differ, " << pc.mask_same << " of the " << same
				          << " that match" << std::endl;
			if (pc.mic_known)
				std::cout << "       boxes over the micrograph's edge: " << pc.edge_diff << " of the " << pc.differing
				          << " that differ, " << pc.edge_same << " of the " << same << " that match" << std::endl;
			if (report.is_open())
				std::cout << "       each particle: " << fn_report << "; their differing pixels: " << fn_pixels << std::endl;
		}
		if (n_unread) unreadable_jobs.push_back(std::make_pair(job, n_unread));
		n_rebuilt_total += n_rebuilt;
		if (n_trunc)
		{
			std::cout << "     " << n_trunc << " stacks (" << n_trunc_part << " particles) reproduced at truncated centres"
			          << " (cut by an upstream relion_preprocess, which truncates fractional coordinates)" << std::endl;
			truncated_jobs.push_back(job);
		}
		if (n_slope)
			std::cout << "     " << n_slope << " stacks reproduced with the psi of " << n_slope_seg << " segments taken from"
			          << " their tubes' whole-pixel slopes (relion_preprocess normalised them with psi at full precision;"
			          << " the STAR file rounds it)";
		if (n_reversed_seg)
			std::cout << "; " << n_reversed_seg << " of those segments with the slope of their tube traced from the other"
			          << " end (psi 180 degrees from the recorded one)";
		if (n_slope) std::cout << std::endl;
		for (std::map<std::string, long>::const_iterator it = skip_reasons.begin(); it != skip_reasons.end(); ++it)
			std::cout << "     skipped " << it->second << ": " << it->first << std::endl;
		std::cout << "   " << humanBytes(saved_before) << " of stacks -> " << humanBytes(saved_after)
		          << " of descriptors" << (do_convert ? " (replaced)" : " (if converted)") << std::endl;
		return "";
	}

	/// One particle as the extraction saw it.
	struct Row {
		long idx;
		long x, y;          // centre the window was cut around: the rounded coordinate (this relion_preprocess)
		long tx, ty;        // ... and the truncated one (upstream relion_preprocess, e.g. RELION 3.1-5.0)
		double fx, fy;      // the coordinate as recorded
		double psi;
		bool has_psi;
		int tube;           // rlnHelicalTubeID, -1 if none
		std::string mic;
	};

	void collectRows(MetaDataTable& md, const vparticles::Recipe& recipe,
	                 std::map<std::string, std::vector<Row> >& by_stack)
	{
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(md)
		{
			FileName name, stack, mic;
			RFLOAT x, y, psi = 0.;
			md.getValue(EMDL_IMAGE_NAME, name);
			md.getValue(EMDL_MICROGRAPH_NAME, mic);
			md.getValue(EMDL_IMAGE_COORD_X, x);
			md.getValue(EMDL_IMAGE_COORD_Y, y);
			Row r;
			r.has_psi = !recipe.helical || md.getValue(EMDL_ORIENT_PSI_PRIOR, psi);
			name.decompose(r.idx, stack);
			r.x = (long)std::floor(x + 0.5);
			r.y = (long)std::floor(y + 0.5);
			r.tx = (long)x;
			r.ty = (long)y;
			r.fx = x;
			r.fy = y;
			r.tube = -1;
			md.getValue(EMDL_PARTICLE_HELICAL_TUBE_ID, r.tube);
			r.psi = psi;
			r.mic = mic;
			by_stack[stack].push_back(r);
		}
	}

	void gather(const std::string& stack, std::vector<Row>& rows, const vparticles::Recipe& recipe, StackTask& t)
	{
		t.stack = stack;
		if (rows.empty()) { t.skip = "no particles listed"; return; }
		std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.idx < b.idx; });
		t.mic = rows[0].mic;
		for (size_t i = 0; i < rows.size(); i++)
		{
			if (rows[i].mic != t.mic) { t.skip = "particles from several micrographs in one stack"; return; }
			if (!rows[i].has_psi) { t.skip = "helical segments without rlnAnglePsiPrior"; return; }
			if (rows[i].idx != (long)i + 1) { t.skip = "stack numbering is not 1..n"; return; }
			t.centres.push_back(std::make_pair(rows[i].x, rows[i].y));
			t.truncated.push_back(std::make_pair(rows[i].tx, rows[i].ty));
			t.coords.push_back(std::make_pair(rows[i].fx, rows[i].fy));
			t.tube.push_back(rows[i].tube);
			if (recipe.helical) t.psi.push_back(rows[i].psi);
		}
		if (recipe.helical)
		{
			std::map<std::string, double>::const_iterator a = mic_angpix.find(t.mic);
			if (a == mic_angpix.end()) { t.skip = "micrograph not in the job's input STAR file"; return; }
			// Preprocessing::helicalBackgroundRadius, types and all (int / int)
			RFLOAT radius = (helical_diameter * 0.5) / a->second;
			if (recipe.scale > 0) radius *= recipe.scale / recipe.extract_size;
			t.helical_radius = radius;
		}

		if (!exists(t.stack)) { t.skip = "stack file missing"; return; }
		if (do_convert)
		{
			// The descriptor is written beside the stack and renamed over it
			const size_t slash = t.stack.rfind('/');
			const std::string dir = (slash == std::string::npos) ? "." : t.stack.substr(0, slash);
			if (access(dir.c_str(), W_OK) != 0) { t.skip = "no permission to write in the stack's folder"; return; }
		}
		Image<RFLOAT> head;
		try
		{
			if (vparticles::isVirtualStackFile(t.stack)) { t.skip = "already virtual"; return; }
			head.read(t.stack, false);
		}
		catch (RelionError& e)
		{
			t.unreadable = true;
			t.skip = "cannot read the stack: " + firstLine(e.msg);
			return;
		}
		if (!exists(t.mic)) { t.skip = "micrograph missing"; return; }
		if (NSIZE(head()) != (long)t.centres.size()) { t.skip = "stack holds a different number of particles than listed"; return; }
		if (XSIZE(head()) != recipe.outputSize() || YSIZE(head()) != recipe.outputSizeY())
			{ t.skip = "stack box size does not match the recorded recipe"; return; }
	}

	/// Each psi replaced by the angle of the whole-number slope it was recorded from, if any (see slopeAngle).
	std::vector<double> snappedPsi(const std::vector<double>& psi) const
	{
		std::vector<double> out(psi.size());
		for (size_t k = 0; k < psi.size(); k++) out[k] = slopeAngle(psi[k]);
		return out;
	}

	static bool sameValues(const MultidimArray<RFLOAT>& a, const MultidimArray<RFLOAT>& b)
	{
		if (NZYXSIZE(a) != NZYXSIZE(b)) return false;
		for (long n = 0; n < NZYXSIZE(a); n++)
			if (DIRECT_MULTIDIM_ELEM(a, n) != DIRECT_MULTIDIM_ELEM(b, n)) return false;
		return true;
	}

	/// The particles of a stack's micrograph with these centres and psi (through a scratch descriptor).
	void computeFor(const StackTask& t, const vparticles::Recipe& recipe,
	                const std::vector<std::pair<long, long> >& centres, const std::vector<double>& psi,
	                std::vector<MultidimArray<RFLOAT> >& out) const
	{
		const std::string tmp = tmpNameFor(t.stack) + ".psi";
		try
		{
			writeDescriptorSerially(tmp, t.mic, recipe, centres, psi);
			vparticles::computeParticles(tmp, out);
			vparticles::forget(tmp);
		}
		catch (RelionError&) { unlink(tmp.c_str()); throw; }
		unlink(tmp.c_str());
	}

	/* No segment of the job settled where psi came from (every stack was
	 * reproduced with the recorded psi, and the snapped one was never tried).
	 * Try it on the verified stacks whose psi would snap, until a segment
	 * reproduced with the recorded psi is not reproduced with the snapped one.
	 * Returns how many such segments were found (0 or a few). */
	long probeRecordedPsi(const vparticles::Recipe& recipe_in, const std::vector<StackTask>& tasks,
	                      const std::vector<StackResult>& results) const
	{
		std::vector<size_t> candidates;
		for (size_t i = 0; i < results.size(); i++)
		{
			const StackResult& r = results[i];
			if ((r.status != StackResult::IDENTICAL && r.status != StackResult::FLOAT16_FIX) || r.psi_from_slope > 0) continue;
			if (snappedPsi(tasks[i].psi) != tasks[i].psi) candidates.push_back(i);
		}
		long found = 0;
		#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
		for (long c = 0; c < (long)candidates.size(); c++)
		{
			long seen;
			#pragma omp atomic read
			seen = found;
			if (seen > 0) continue;
			const StackTask& t = tasks[candidates[c]];
			const StackResult& r = results[candidates[c]];
			try
			{
				Image<RFLOAT> real;
				if (real.read(t.stack) < 0) continue;
				vparticles::Recipe recipe = recipe_in;
				recipe.angpix = r.angpix;
				recipe.helical_radius = t.helical_radius;
				const std::vector<double> snapped = snappedPsi(t.psi);
				std::vector<MultidimArray<RFLOAT> > virt;
				computeFor(t, recipe, r.truncated ? t.truncated : t.centres, snapped, virt);
				const size_t slice = (size_t)XSIZE(real()) * YSIZE(real());
				long n = 0;
				for (size_t k = 0; k < virt.size(); k++)
				{
					if (snapped[k] == t.psi[k]) continue;   // reproduced with this psi already
					for (size_t i = 0; i < slice; i++)
					{
						const RFLOAT s = DIRECT_MULTIDIM_ELEM(real(), k * slice + i), v = DIRECT_MULTIDIM_ELEM(virt[k], i);
						if (s != v && !(recipe.float16 && isDoubledPixel(s, v))) { n++; break; }
					}
				}
				#pragma omp atomic
				found += n;
			}
			catch (RelionError&) {}
		}
		return found;
	}

	/* Replace the stacks that could not be read by descriptors (or, dry run,
	 * check that they could be). Nothing can be compared with them, so what is
	 * not per particle comes from the job: centres cut the way its verified
	 * stacks were cut, its pixel size. */
	void rebuildUnreadable(const JobInfo& info, const vparticles::Recipe& recipe_in,
	                       const std::vector<StackTask>& tasks, std::vector<StackResult>& results)
	{
		std::vector<long> todo;
		for (size_t i = 0; i < results.size(); i++)
			if (results[i].status == StackResult::UNREADABLE) todo.push_back(i);
		if (todo.empty()) return;

		// How the job cut its particles; only stacks with a centre that moves
		// between the two say anything
		long at_rounded = 0, at_truncated = 0;
		std::vector<double> observed;   // pixel sizes in the verified stacks' headers
		for (size_t i = 0; i < results.size(); i++)
		{
			const StackResult& r = results[i];
			if (r.status != StackResult::IDENTICAL && r.status != StackResult::FLOAT16_FIX) continue;
			if (r.truncated) at_truncated++;
			else if (tasks[i].truncated != tasks[i].centres) at_rounded++;
			if (std::find(observed.begin(), observed.end(), r.angpix) == observed.end())
				observed.push_back(r.angpix);
		}

		// The pixel size: the one every verified stack has; else what
		// relion_preprocess computes from the micrograph's (in an MRC header,
		// single precision)
		if (!recipe_in.helical && !info.mics_star.empty())
		{
			std::string ignored;
			try { readMicrographPixelSizes(info.mics_star, ignored); }
			catch (RelionError&) { mic_angpix.clear(); }
		}
		auto pixelSize = [&](const StackTask& t, std::string& why) -> double
		{
			if (observed.size() == 1) return observed[0];
			std::map<std::string, double>::const_iterator a = mic_angpix.find(t.mic);
			if (a == mic_angpix.end())
			{
				why = observed.empty() ? "no pixel size: no stack of the job was verified, and the micrograph is not in its input STAR file"
				                       : "the job's stacks have several pixel sizes, and the micrograph is not in its input STAR file";
				return -1.;
			}
			RFLOAT p = a->second;
			if (recipe_in.scale > 0) p *= (RFLOAT)recipe_in.extract_size / (RFLOAT)recipe_in.scale;
			for (size_t k = 0; k < observed.size(); k++)
				if (std::fabs(observed[k] - p) <= 1e-4 * p) return observed[k];
			return (double)(float)p;
		};

		// Centres and pixel size of each stack to rebuild (cheap, serial)
		std::vector<const std::vector<std::pair<long, long> >*> centres_of(todo.size());
		std::vector<vparticles::Recipe> recipe_of(todo.size(), recipe_in);
		std::vector<std::string> why_of(todo.size());
		for (size_t k = 0; k < todo.size(); k++)
		{
			const StackTask& t = tasks[todo[k]];
			std::string& why = why_of[k];
			centres_of[k] = &t.centres;
			if (t.truncated != t.centres)
			{
				if (at_truncated > 0 && at_rounded == 0) centres_of[k] = &t.truncated;
				else if (at_truncated == 0 && at_rounded == 0)
					why = "cannot tell whether it was cut at rounded or truncated centres: no verified stack of the job says";
				else if (at_truncated > 0)
					why = "cannot tell whether it was cut at rounded or truncated centres: the job's verified stacks were cut both ways";
			}
			recipe_of[k].helical_radius = t.helical_radius;
			if (why.empty()) recipe_of[k].angpix = pixelSize(t, why);
			if (why.empty() && !exists(t.mic)) why = "micrograph missing";
			// (-1: unset; 0 is relion_preprocess's radius whenever it downscaled, see helicalBackgroundRadius)
			if (why.empty() && recipe_in.helical && t.helical_radius < 0.) why = "micrograph not in the job's input STAR file";
		}

		// Helical segments: psi as recorded, or from the tubes' whole-pixel slopes
		// (see slopeAngle)? Only stacks whose particles come out differently need
		// to know, and the job's segments tell: those reproduced exactly with one
		// psi and not with the other.
		std::vector<std::vector<double> > snapped_of(todo.size());
		std::vector<char> psi_matters(todo.size(), 0);
		const bool helical_norm = recipe_in.helical && recipe_in.normalise;
		if (helical_norm)
		{
			#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
			for (long k = 0; k < (long)todo.size(); k++)
			{
				const StackTask& t = tasks[todo[k]];
				snapped_of[k] = snappedPsi(t.psi);
				if (!why_of[k].empty() || snapped_of[k] == t.psi) continue;
				try
				{
					std::vector<MultidimArray<RFLOAT> > a, b;
					computeFor(t, recipe_of[k], *centres_of[k], t.psi, a);
					computeFor(t, recipe_of[k], *centres_of[k], snapped_of[k], b);
					for (size_t p = 0; p < a.size() && p < b.size() && !psi_matters[k]; p++)
						if (!sameValues(a[p], b[p])) psi_matters[k] = 1;
				}
				catch (RelionError&) {}   // the rebuild below says what is wrong
			}
		}
		long slope_needed = 0, recorded_needed = 0;
		for (size_t i = 0; i < results.size(); i++)
		{
			slope_needed += results[i].slope_needed;
			recorded_needed += results[i].recorded_needed;
		}
		if (std::find(psi_matters.begin(), psi_matters.end(), 1) != psi_matters.end() &&
		    slope_needed == 0 && recorded_needed == 0)
			recorded_needed = probeRecordedPsi(recipe_in, tasks, results);
		for (size_t k = 0; k < todo.size(); k++)
		{
			if (!psi_matters[k] || !why_of[k].empty()) continue;
			if (slope_needed > 0 && recorded_needed > 0)
				why_of[k] = "cannot tell whether relion_preprocess took psi from the tubes' slopes or from a STAR file:"
				            " the job's segments show both";
			else if (slope_needed == 0 && recorded_needed == 0)
				why_of[k] = "cannot tell whether relion_preprocess took psi from the tubes' slopes or from a STAR file:"
				            " no segment of the job's readable stacks says";
		}
		const bool use_slopes = slope_needed > 0 && recorded_needed == 0;

		#pragma omp parallel for schedule(dynamic) num_threads(nr_threads)
		for (long k = 0; k < (long)todo.size(); k++)
		{
			const StackTask& t = tasks[todo[k]];
			StackResult& r = results[todo[k]];
			const std::string& why = why_of[k];
			const std::vector<std::pair<long, long> >* centres = centres_of[k];
			const vparticles::Recipe& recipe = recipe_of[k];
			if (!why.empty()) { r.detail += "; not rebuilt: " + why; continue; }
			const std::vector<double>& psi = (psi_matters[k] && use_slopes) ? snapped_of[k] : t.psi;

			const std::string tmp = tmpNameFor(t.stack);
			try
			{
				writeDescriptorSerially(tmp, t.mic, recipe, *centres, psi);
				// The micrograph must give every particle, at the recipe's size
				std::vector<MultidimArray<RFLOAT> > virt;
				vparticles::computeParticles(tmp, virt);
				vparticles::forget(tmp);
				if (virt.size() != t.centres.size())
					REPORT_ERROR("computed " + integerToString(virt.size()) + " particles for " +
					             integerToString(t.centres.size()) + " listed");
				for (size_t p = 0; p < virt.size(); p++)
					if (XSIZE(virt[p]) != recipe.outputSize() || YSIZE(virt[p]) != recipe.outputSizeY())
						REPORT_ERROR("computed particles of the wrong size");
				// Unverified, but later checks can tell whether they still come out as they did now
				std::vector<std::string> checksums(virt.size());
				for (size_t p = 0; p < virt.size(); p++) checksums[p] = vparticles::particleChecksum(virt[p], recipe.float16);
				writeDescriptorSerially(tmp, t.mic, recipe, *centres, psi, checksums);
			}
			catch (RelionError& e)
			{
				unlink(tmp.c_str());
				r.detail += "; not rebuilt: " + firstLine(e.msg);
				continue;
			}
			r.status = StackResult::REBUILT;
			r.truncated = (centres == &t.truncated);
			r.bytes_before = std::max(0LL, fileSize(t.stack));
			r.bytes_after = fileSize(tmp);
			for (size_t p = 0; p < psi.size(); p++)
				if (psi[p] != t.psi[p]) r.psi_from_slope++;
			r.detail += std::string("; rebuilt from the micrograph, unverified") + (r.truncated ? ", at truncated centres" : "");
			if (r.psi_from_slope > 0)
				r.detail += ", " + integerToString(r.psi_from_slope) + " segments with psi from whole-pixel tube slopes";
			if (do_convert)
			{
				// The damaged file goes: rename() only touches its directory entry
				if (rename(tmp.c_str(), t.stack.c_str()) == 0) r.replaced = true;
				else { unlink(tmp.c_str()); r.status = StackResult::UNREADABLE; r.detail += "; could not replace the stack"; }
			}
			else
				unlink(tmp.c_str());
		}
	}

	/* --particle_report: the differing pixels of each particle that differs,
	 * the largest first, with the virtual pixel as computed, before the
	 * rounding to the stack's type. A stack that differs by single pixels one
	 * ulp apart, whose computed values lie within a hair of halfway between two
	 * representable values, was computed the same way up to the last bits of
	 * double precision (FFT, sums), which the rounding brought out. The
	 * descriptor in tmp holds the centres and psi decided on. */
	void differingPixels(const std::string& tmp, const vparticles::Recipe& recipe,
	                     const MultidimArray<RFLOAT>& real, const std::vector<double>& psi, StackResult& r) const
	{
		std::vector<MultidimArray<RFLOAT> > exact;
		vparticles::computeParticles(tmp, exact, false);
		vparticles::forget(tmp);
		const long nx = XSIZE(real), ny = YSIZE(real);
		const size_t slice = (size_t)nx * ny;
		const bool helical = recipe.helical && !psi.empty();
		for (size_t k = 0; k < r.particles.size() && k < exact.size(); k++)
		{
			ParticleCheck& p = r.particles[k];
			if (p.differing == 0) continue;
			double a10 = 0, a11 = 0;
			if (helical)
			{
				Matrix2D<RFLOAT> A;
				Euler_angles2matrix(0., 0., psi[k], A, false);
				A = A.transpose();
				a10 = MAT_ELEM(A, 1, 0);
				a11 = MAT_ELEM(A, 1, 1);
			}
			std::vector<PixelDiff> all;
			for (size_t i = 0; i < slice; i++)
			{
				const double u = DIRECT_MULTIDIM_ELEM(exact[k], i);
				const RFLOAT v = recipe.float16 ? (RFLOAT)half2float(float2half((float)u)) : (RFLOAT)(float)u;
				const RFLOAT s = DIRECT_MULTIDIM_ELEM(real, k * slice + i);
				if (s == v || (recipe.float16 && isDoubledPixel(s, v))) continue;
				PixelDiff d;
				d.x = (long)(i % nx) + FIRST_XMIPP_INDEX(nx);
				d.y = (long)(i / nx) + FIRST_XMIPP_INDEX(ny);
				if (helical) d.axis = a10 * d.x + a11 * d.y;
				d.stack = s;
				d.virt = v;
				d.exact = u;
				d.ulps = orderedBits(s, recipe.float16) - orderedBits(v, recipe.float16);
				d.fraction = roundingFraction(u, recipe.float16);
				all.push_back(d);
			}
			const size_t n = std::min(all.size(), PIXELS_REPORTED);
			std::partial_sort(all.begin(), all.begin() + n, all.end(), [](const PixelDiff& a, const PixelDiff& b) {
				return std::fabs(a.stack - a.virt) > std::fabs(b.stack - b.virt);
			});
			all.resize(n);
			p.pixels.swap(all);
		}
	}

	/* A DIFFERENT stack: which of its particles differ, and what sets them
	 * apart from those that match. Fills in r.particles (mask edge, micrograph
	 * edge) and returns the summary for the stack's line. */
	std::string particleSummary(const StackTask& t, const vparticles::Recipe& recipe, StackResult& r) const
	{
		// The micrograph's size, for boxes that reach over its edge
		long mic_x = -1, mic_y = -1;
		if (!recipe.rotated)
		{
			try
			{
				Image<RFLOAT> head;
				head.read(t.mic, false);
				mic_x = XSIZE(head());
				mic_y = YSIZE(head());
			}
			catch (RelionError&) {}
		}
		const long box_x = recipe.extract_size;
		const long box_y = (recipe.extract_size_y > 0) ? recipe.extract_size_y : recipe.extract_size;
		const bool helical_mask = recipe.helical && recipe.normalise;
		const std::vector<std::pair<long, long> >& centres = r.particles_truncated ? t.truncated : t.centres;

		long n_diff = 0, mask_diff = 0, mask_same = 0, edge_diff = 0, edge_same = 0;
		for (size_t k = 0; k < r.particles.size(); k++)
		{
			ParticleCheck& p = r.particles[k];
			if (helical_mask)
				p.mask_edge = maskEdgePixels(recipe.outputSize(), recipe.outputSizeY(), t.helical_radius, t.psi[k]);
			if (mic_x > 0)
			{
				const long x0 = centres[k].first + FIRST_XMIPP_INDEX(box_x), y0 = centres[k].second + FIRST_XMIPP_INDEX(box_y);
				p.off_edge = (x0 < 0 || y0 < 0 || x0 + box_x > mic_x || y0 + box_y > mic_y) ? 1 : 0;
			}
			const bool differs = p.differing > 0;
			if (differs) n_diff++;
			if (p.mask_edge > 0) (differs ? mask_diff : mask_same)++;
			if (p.off_edge == 1) (differs ? edge_diff : edge_same)++;
		}
		const long n_same = (long)r.particles.size() - n_diff;
		std::ostringstream s;
		s << "; " << n_diff << " of " << r.particles.size() << " particles differ";
		if (r.particles_truncated) s << " (at truncated centres)";
		if (helical_mask)
			s << "; with pixels on the edge of the helical background mask: " << mask_diff << " of those, "
			  << mask_same << " of the " << n_same << " that match";
		if (mic_x > 0)
			s << "; boxes over the micrograph's edge: " << edge_diff << " of those, "
			  << edge_same << " of the " << n_same << " that match";
		return s.str();
	}

	void verifyAndConvert(const StackTask& t, const vparticles::Recipe& recipe_in, StackResult& r)
	{
		r.n = t.centres.size();
		if (!t.skip.empty())
		{
			r.status = t.unreadable ? StackResult::UNREADABLE : StackResult::SKIPPED;
			r.detail = t.skip;
			return;
		}
		r.bytes_before = fileSize(t.stack);

		try
		{
			Image<RFLOAT> real;
			try
			{
				// Whole stack: one sequential read. A failed or short data read
				// (an I/O error, a truncated file) is a negative return, not an error
				if (real.read(t.stack) < 0)
					REPORT_ERROR("error in reading the data of " + t.stack + " (I/O error or truncated file)");
			}
			catch (RelionError& e)
			{
				// A header that reads but data that does not
				r.status = StackResult::UNREADABLE;
				r.detail = "cannot read the stack: " + firstLine(e.msg);
				return;
			}

			vparticles::Recipe recipe = recipe_in;
			recipe.angpix = real.samplingRateX();
			r.angpix = recipe.angpix;
			recipe.helical_radius = t.helical_radius;

			const std::string tmp = tmpNameFor(t.stack);
			const size_t slice = (size_t)XSIZE(real()) * YSIZE(real());

			// Write a descriptor with these centres, compute its particles and
			// compare them with the stack
			struct Match {
				long differing = 0, doubled = 0;
				double max_diff = 0;
				std::vector<ParticleCheck> particles;
				std::vector<std::string> checksums;   // of the virtual particles
			};
			auto verify = [&](const std::vector<std::pair<long, long> >& centres, const std::vector<double>& psi)
			{
				writeDescriptorSerially(tmp, t.mic, recipe, centres, psi);
				std::vector<MultidimArray<RFLOAT> > virt;
				vparticles::computeParticles(tmp, virt);
				vparticles::forget(tmp);
				if (virt.size() != t.centres.size())
					REPORT_ERROR("computed " + integerToString(virt.size()) + " particles for a stack of " +
					             integerToString(t.centres.size()));
				Match m;
				m.particles.resize(virt.size());
				m.checksums.resize(virt.size());
				for (size_t k = 0; k < virt.size(); k++)
				{
					m.checksums[k] = vparticles::particleChecksum(virt[k], recipe.float16);
					ParticleCheck& p = m.particles[k];
					for (size_t i = 0; i < slice; i++)
					{
						const RFLOAT s = DIRECT_MULTIDIM_ELEM(real(), k * slice + i);
						const RFLOAT v = DIRECT_MULTIDIM_ELEM(virt[k], i);
						if (s == v) continue;
						if (recipe.float16 && isDoubledPixel(s, v)) { m.doubled++; continue; }
						p.differing++;
						p.max_diff = std::max(p.max_diff, (double)std::fabs(s - v));
					}
					m.differing += p.differing;
					m.max_diff = std::max(m.max_diff, p.max_diff);
					if (p.differing == 0) continue;

					// Stack = a * virtual + b, least squares over the particle (doubled pixels left out)
					double n = 0, sv = 0, ss = 0;
					for (size_t i = 0; i < slice; i++)
					{
						const double s = DIRECT_MULTIDIM_ELEM(real(), k * slice + i), v = DIRECT_MULTIDIM_ELEM(virt[k], i);
						if (recipe.float16 && isDoubledPixel(s, v)) continue;
						n++; sv += v; ss += s;
					}
					const double mv = sv / n, ms = ss / n;
					double vv = 0, vs = 0;
					for (size_t i = 0; i < slice; i++)
					{
						const double s = DIRECT_MULTIDIM_ELEM(real(), k * slice + i), v = DIRECT_MULTIDIM_ELEM(virt[k], i);
						if (recipe.float16 && isDoubledPixel(s, v)) continue;
						vv += (v - mv) * (v - mv); vs += (v - mv) * (s - ms);
					}
					p.a = (vv > 0) ? vs / vv : 1.;
					p.b = ms - p.a * mv;
					double rr = 0;
					for (size_t i = 0; i < slice; i++)
					{
						const double s = DIRECT_MULTIDIM_ELEM(real(), k * slice + i), v = DIRECT_MULTIDIM_ELEM(virt[k], i);
						if (recipe.float16 && isDoubledPixel(s, v)) continue;
						const double e = s - (p.a * v + p.b);
						rr += e * e;
					}
					p.rms = std::sqrt(rr / n);
				}
				return m;
			};

			// Rounded centres (this relion_preprocess); failing that, truncated
			// centres for the whole stack (upstream), if that moves any particle.
			const Match at_rounded = verify(t.centres, t.psi);
			Match m = at_rounded, at_truncated;
			const std::vector<std::pair<long, long> >* centres = &t.centres;
			bool tried_truncated = false;
			if (m.differing > 0 && t.truncated != t.centres)
			{
				at_truncated = verify(t.truncated, t.psi);
				tried_truncated = true;
				// Go on from whichever centres come closer
				if (at_truncated.differing <= at_rounded.differing)
				{
					m = at_truncated;
					centres = &t.truncated;
				}
			}

			// Helical segments: psi as relion_preprocess held it (see slopeAngle),
			// for each particle that it reproduces better than the recorded psi
			std::vector<double> psi = t.psi;
			bool tried_slopes = false;
			if (m.differing > 0 && !t.psi.empty() && recipe.normalise)
			{
				std::vector<double> snapped = t.psi;
				bool any = false;
				for (size_t k = 0; k < snapped.size(); k++)
				{
					snapped[k] = slopeAngle(t.psi[k]);
					if (snapped[k] != t.psi[k]) any = true;
				}
				if (any)
				{
					tried_slopes = true;
					const Match ms = verify(*centres, snapped);
					long n = 0;
					for (size_t k = 0; k < psi.size(); k++)
					{
						if (ms.particles[k].differing < m.particles[k].differing) { psi[k] = snapped[k]; n++; }
						// What the job's segments say about their psi (for --rebuild_unreadable)
						if (snapped[k] == t.psi[k]) continue;
						if (ms.particles[k].differing == 0 && m.particles[k].differing > 0) r.slope_needed++;
						if (m.particles[k].differing == 0 && ms.particles[k].differing > 0) r.recorded_needed++;
					}
					if (n > 0)
						m = (psi == snapped) ? ms : verify(*centres, psi);
					else
						psi = t.psi;
				}
			}

			/* A tube can be traced from either end. psi and psi - 180 give the same
			 * helical background, except where a pixel lies exactly on the axis:
			 * then whether its distance a10 * x + a11 * y comes out exactly 0 (and
			 * the pixel is left out) hinges on the last bits of the sine and cosine,
			 * and the two directions' slope angles can disagree. Some upstream
			 * segments were normalised with the slope angle of the reversed tube
			 * (seen in a downscaled job: slope 46/33, recorded psi 54.344672,
			 * normalised with -125.65532809790031). Tried for the segments that
			 * still differ, kept where it reproduces them better. */
			std::vector<char> reversed_used(psi.size(), 0);
			if (m.differing > 0 && !t.psi.empty() && recipe.normalise)
			{
				std::vector<double> reversed = psi;
				bool any = false;
				for (size_t k = 0; k < reversed.size(); k++)
				{
					if (m.particles[k].differing == 0) continue;
					const double back = (t.psi[k] > 0.) ? t.psi[k] - 180. : t.psi[k] + 180.;
					const double a = slopeAngle(back);
					if (a == back) continue;   // no whole-number slope: the background is the same
					reversed[k] = a;
					any = true;
				}
				if (any)
				{
					tried_slopes = true;
					const Match mr = verify(*centres, reversed);
					long n = 0;
					for (size_t k = 0; k < psi.size(); k++)
						if (reversed[k] != psi[k] && mr.particles[k].differing < m.particles[k].differing)
						{
							psi[k] = reversed[k];
							reversed_used[k] = 1;
							n++;
						}
					if (n > 0)
						m = (psi == reversed) ? mr : verify(*centres, psi);
				}
			}
			for (size_t k = 0; k < psi.size(); k++)
			{
				if (psi[k] != t.psi[k]) r.psi_from_slope++;
				if (reversed_used[k]) r.psi_reversed++;
			}

			// The descriptor on disk must hold what was decided, which the last
			// attempt need not have been. A reproduced stack's holds the checksums of
			// its particles too: m is the comparison made with these centres and psi
			if (m.differing == 0)
				writeDescriptorSerially(tmp, t.mic, recipe, *centres, psi, m.checksums);
			else if (tried_slopes || (tried_truncated && centres != &t.truncated))
				writeDescriptorSerially(tmp, t.mic, recipe, *centres, psi);
			r.truncated = (centres == &t.truncated) && m.differing == 0;
			r.doubled = m.doubled;
			r.max_diff = m.max_diff;

			std::ostringstream d;
			if (m.differing > 0)
			{
				r.status = StackResult::DIFFERENT;
				d << at_rounded.differing << " pixels differ (max |diff| " << at_rounded.max_diff << ")";
				if (tried_truncated)
					d << "; at truncated centres " << at_truncated.differing << " (max |diff| " << at_truncated.max_diff << ")";
				if (tried_slopes)
				{
					d << "; with psi from whole-pixel tube slopes (" << r.psi_from_slope << " segments";
					if (r.psi_reversed) d << ", " << r.psi_reversed << " traced from the other end";
					d << ") " << m.differing << " (max |diff| " << m.max_diff << ")";
				}
				r.particles = m.particles;
				for (size_t k = 0; k < psi.size(); k++)
					r.particles[k].psi_from_slope = reversed_used[k] ? 2 : (psi[k] != t.psi[k]) ? 1 : 0;
				r.particles_truncated = (centres == &t.truncated);
				if (report.is_open()) differingPixels(tmp, recipe, real(), psi, r);
				d << particleSummary(t, recipe, r);
			}
			else if (m.doubled > 0)
			{
				r.status = StackResult::FLOAT16_FIX;
				d << "identical except " << m.doubled << " pixels doubled by the pre-5.0 float16 writer";
			}
			else
			{
				r.status = StackResult::IDENTICAL;
				d << "identical";
			}
			if (r.truncated) d << " at truncated centres";
			if (r.psi_from_slope > 0 && m.differing == 0)
			{
				d << ", " << r.psi_from_slope << " segments with psi from whole-pixel tube slopes";
				if (r.psi_reversed) d << " (" << r.psi_reversed << " traced from the other end)";
			}
			r.detail = d.str();
			r.bytes_after = fileSize(tmp);

			const bool ok = (r.status == StackResult::IDENTICAL) ||
			                (r.status == StackResult::FLOAT16_FIX && accept_fix);
			if (do_convert && ok)
			{
				// Atomic: a reader sees either the old stack or the descriptor.
				// Processes holding the old stack open keep reading it until they close it.
				if (rename(tmp.c_str(), t.stack.c_str()) == 0) r.replaced = true;
				else { unlink(tmp.c_str()); r.detail += "; could not replace the stack"; }
			}
			else
				unlink(tmp.c_str());
		}
		catch (RelionError& e)
		{
			unlink(tmpNameFor(t.stack).c_str());
			r.status = StackResult::SKIPPED;
			r.detail = "error: " + e.msg.substr(0, e.msg.find('\n'));
		}
	}
};

} // namespace

int main(int argc, char* argv[])
{
	StacksToVirtual prm;
	try
	{
		prm.read(argc, argv);
		prm.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		return RELION_EXIT_FAILURE;
	}
	return RELION_EXIT_SUCCESS;
}
