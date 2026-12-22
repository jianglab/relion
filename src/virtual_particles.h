/***************************************************************************
 *
 * Author: "Jiang Lab"
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#ifndef VIRTUAL_PARTICLES_H
#define VIRTUAL_PARTICLES_H

/* Virtual particles: particles read straight from their micrographs.
 *
 * A virtual particle stack is a small descriptor file (".vstack") written by
 * relion_preprocess --virtual in place of an .mrcs. It names the micrograph,
 * records the extraction recipe and lists the particle coordinates. Image names
 * keep the usual form, "N@Extract/job012/Movies/mic.vstack", so every program
 * that passes names around is unaffected; only Image::_read dispatches a
 * .vstack to readParticle() here.
 *
 * Contract: a virtual particle is bitwise identical to the particle
 * relion_preprocess would have written with the same options, including the
 * float32 or float16 rounding of the stack it replaces.
 *
 * Reads go through a disposable on-disk cache (one file per micrograph and
 * recipe) so that random access costs no more than a stack; deleting the cache
 * only costs speed. See documentation/virtual_particles.md.
 */

#include <string>
#include <utility>
#include <vector>

#include "src/complex.h"
#include "src/multidim_array.h"
#include "src/resample_rotate.h"
#include "src/jaz/gravis/t2Vector.h"

class MetaDataTable;
class MicrographHandler;
class ObservationModel;

/// Helpers shared by the caches of virtual data (particles, movie averages).
namespace vcache {

/// False for unset, "", "0", "no", "off", "false", "none".
bool envTruthy(const char* v);

/// mkdir -p
void makeDirs(const std::string& path);

/// Remove the least recently used entries (files ending in `suffix`, one level
/// of shard directories below `dir`) until the cache is back under 90% of
/// `limit_bytes`; dead writers' temporary files older than a day go too.
void prune(const std::string& dir, long long limit_bytes, const std::string& suffix);

/// Delete a directory tree without a shell and without following symlinks
/// out of it. True if everything was removed.
bool removeTree(const std::string& path);

} // namespace vcache

namespace vparticles {

/// How particles are cut from a micrograph and processed: the plain 2D case of
/// relion_preprocess --extract.
struct Recipe {
	int    extract_size;   ///< box cut from the micrograph (micrograph pixels)
	int    scale;          ///< rescaled size, or -1
	int    window;         ///< re-windowed size after rescaling, or -1
	bool   normalise;
	int    bg_radius;      ///< in output pixels
	bool   ramp;
	double white_dust;     ///< sigma, or -1
	double black_dust;
	bool   invert_contrast;
	bool   float16;        ///< round as a --float16 stack would, else as float32
	double angpix;         ///< pixel size of the output particles
	bool   helical;        ///< helical segments: normalised against a tube-shaped background
	double helical_radius; ///< that tube's radius, exactly as relion_preprocess computed it
	int    extract_size_y; ///< height of a rectangular box (extract_size is then its width), or -1 for a square box
	bool   rotated;        ///< each particle is cut with its own box angle around a sub-pixel centre
	ResampleMethod interpolation; ///< resampling of rotated boxes
	int    premultiply_size; ///< CTF-premultiplied: box (micrograph pixels) the CTF is applied in before the cut to extract_size; PREMULTIPLY_AUTO: per particle from its CTF (autoPremultiplySize); -1 if not premultiplied
	bool   ctf_intact_first_peak; ///< premultiplied with --ctf_intact_first_peak
	double ctf_angpix;     ///< micrograph pixel size the CTF is computed at

	Recipe();

	/// Width and height of the particles this recipe produces.
	int outputSize() const;
	int outputSizeY() const;
	bool rectangular() const { return extract_size_y > 0 && extract_size_y != extract_size; }
	bool premultiplied() const { return premultiply_size > 0 || premultiply_size == PREMULTIPLY_AUTO; }
	static const int PREMULTIPLY_AUTO = -2;
};

/// The CTF a premultiplied particle is multiplied with (what CTF::readByGroup gives).
struct ParticleCtf {
	double defU, defV, angle, kV, Cs, Q0, bfac, scale, phase;
	/// Its optics group's anisotropic magnification and symmetric aberrations, which the CTF
	/// includes: empty, or image pixel size, MagMat00, 01, 10, 11, then the even Zernike coefficients
	std::vector<double> aberr;
};

/// ParticleCtf::aberr of optics group `og` (0-based).
std::vector<double> opticsAberrations(const ObservationModel& obs, int og);

/// --premultiply_extract_size auto: the extraction box plus twice the largest CTF
/// delocalisation |lambda*defocus*s - Cs*lambda^3*s^3| up to the output Nyquist
/// (output_size pixels across the extract_size box), rounded up to an even size
/// with factors 2, 3 and 5 only, at most 4 * extract_size. `angpix`: micrograph pixel size.
int autoPremultiplySize(const ParticleCtf& c, double angpix, int extract_size, int output_size);

/// The CTF image (s/2+1 wide, s high, as CTF::getFftwImage gives it) of a particle with this CTF, at
/// pixel size `angpix`, as Polish multiplies its particles with it (--ctf_multiply).
void ctfImage(const ParticleCtf& c, int s, double angpix, MultidimArray<RFLOAT>& out);

/// How Polish (relion_motion_refine --combine_frames) recombines the frames of one micrograph's
/// movie into particles: what a virtual polished stack records (descriptor version 4).
struct PolishRecipe {
	std::string corr_mic;          ///< corrected micrographs STAR file (micrograph -> motion record)
	std::string meta_fn;           ///< this micrograph's motion record (names the gain reference and defect file)
	int first_frame, last_frame;   ///< frames combined (0-based, inclusive)
	int eer_upsampling, eer_grouping;   ///< -1: from the motion record
	double movie_angpix, coords_angpix, data_angpix, hot_cutoff;
	int s;                         ///< box the frames are extracted and combined in (output pixels)
	double angpix;                 ///< output pixel size
	int out_size;                  ///< box the particles are cut to (--crop), or s
	bool float16;
	std::vector<gravis::d2Vector> bk;   ///< dose weight per frame: sigma (pixels at box s) and scale
};

/// Write a virtual polished stack: the particles of `particles` (one micrograph; their coordinates
/// are used, after any recentring) as Polish would recombine them with `tracks` (pixels at
/// r.angpix, per particle and frame) and, if `ctf` is not empty, multiply them with it. `windows`, if not
/// empty: the box each particle is combined in (even, from r.out_size to r.s) in place of r.s for all.
void writePolishedDescriptor(const std::string& fn_vstack, const std::string& fn_movie, const PolishRecipe& r,
                             const MetaDataTable& particles,
                             const std::vector<std::vector<gravis::d2Vector> >& tracks,
                             const std::vector<ParticleCtf>& ctf,
                             const std::vector<int>& windows = std::vector<int>());

/// Identity of what a polished stack is recombined from: the movie, the motion record, and the gain
/// reference and defect file the record names (a changed gain changes every pixel).
std::string polishSourceChecksum(const std::string& movie, const std::string& meta_fn);

/// True for the format extension of a virtual stack ("vstack").
bool isVirtualStackFormat(const std::string& ext);

/// True if the file is a descriptor whatever its name. Stacks converted by
/// relion_stacks_to_virtual keep their .mrcs names, so that no STAR file that
/// refers to them has to change; this is how the reader recognises them.
bool isVirtualStackFile(int fd);
bool isVirtualStackFile(const std::string& path);

/// Every particle of a descriptor, computed from the micrograph without
/// touching the cache (for verification before a stack is replaced).
/// With round false the pixels are left as computed, before the rounding to the
/// stack's float32 or float16 (polished particles are stored rounded already).
void computeParticles(const std::string& fn_vstack, std::vector<MultidimArray<RFLOAT> >& out, bool round = true);

/// Hash of a particle's pixels as a stack of its type (float16 or float32) holds them.
std::string particleChecksum(const MultidimArray<RFLOAT>& particle, bool float16);

/// A descriptor's particles computed now, against the checksums recorded when its stack was converted.
struct RecordedCheck {
	long n = 0;           ///< particles
	long recorded = 0;    ///< ... that have a checksum
	long differing = 0;   ///< ... whose pixels are no longer the same
	std::string fftw;     ///< the FFTW library of the program that wrote the descriptor ("": not recorded)
};
RecordedCheck checkRecorded(const std::string& fn_vstack);

/// Add to a descriptor written before they were recorded the checksums of its particles as they come out now,
/// and the FFTW library of this process; nothing else in it changes. Returns false, and leaves it alone, if it
/// has checksums. An error if it names another FFTW library than this process uses: its particles were made
/// with that one.
bool addChecksums(const std::string& fn_vstack);

/// Drop a descriptor from this process's memo (after it was renamed or replaced).
void forget(const std::string& fn_vstack);

/// Identity of a micrograph file: its size and a hash of its header and of
/// samples of its data. Recorded at extraction, checked before extracting.
std::string micrographChecksum(const std::string& fn_mic);

/// Write a descriptor. `centres` are the whole-pixel particle centres the
/// extraction windows around: rlnCoordinateX/Y rounded (or, for stacks cut by
/// an upstream relion_preprocess, truncated);
/// storing those rather than the raw coordinates means text round-off in the
/// STAR file can never move a particle by a pixel.
/// For helical recipes `psi` holds each segment's in-plane angle (the tube
/// mask's orientation); otherwise it is empty.
/// For rotated recipes `cx`, `cy` hold each particle's exact centre and `angle`
/// the angle its box is turned by (degrees); otherwise they are empty.
/// `checksums`, if not empty: particleChecksum() of each particle, for checkRecorded().
/// The FFTW library of this process is recorded with the recipe.
void writeDescriptor(const std::string& fn_vstack, const std::string& fn_mic,
                     const Recipe& recipe,
                     const std::vector<std::pair<long, long> >& centres,
                     const std::vector<double>& psi = std::vector<double>(),
                     const std::vector<double>& cx = std::vector<double>(),
                     const std::vector<double>& cy = std::vector<double>(),
                     const std::vector<double>& angle = std::vector<double>(),
                     const std::vector<ParticleCtf>& ctf = std::vector<ParticleCtf>(),
                     const std::vector<std::string>& checksums = std::vector<std::string>());

/// Premultiplied virtual particles follow the CTF their particle STAR file gives
/// now: ObservationModel::loadSafely hands every particle of a premultiplied
/// optics group to this, and a particle whose CTF differs from the one recorded
/// at extraction is recomputed with the new one (under a new cache key).
/// Particles never registered keep the recorded CTF.
void setCurrentCtfs(const MetaDataTable& particles, ObservationModel& obs);

/// MPI ranks that will all read the same virtual polished particles: write the cache
/// entries that are missing, each micrograph by one rank (the shares are made alike on
/// every rank from this table), so that the readers find them instead of each
/// recombining every micrograph itself. Call it on all ranks, then barrier. Does
/// nothing without a cache, with one rank, or with RELION_VPARTICLE_PREBUILD=0.
void prebuildEntries(const MetaDataTable& particles, int rank, int nr_ranks);

/// Polished stacks keep each particle's frame sums (before the CTF) in the cache, so that a reader, or a
/// new CTF, does not need the movie again. Polish writes them while it has the movie: true if it should
/// (a cache is in use and RELION_VPOLISH_SUMS is not 0), and the call that stores one micrograph's sums
/// of the descriptor just written, made with Polish's own movie reader `mh` exactly as a reader would make them.
bool polishedSumsWanted();
void storePolishedSum(const std::string& fn_vstack, MicrographHandler& mh, int threads);

/// From now on, premultiplied virtual particles are read as the plain particles
/// the same extraction gives without --premultiply_ctf (CTF refinement fits
/// those: the defocus cannot be fitted well on the premultiplied ones). Call it
/// before the first read of any virtual stack.
void readUnpremultiplied();

/// What a header-only read needs.
struct Header {
	long   n;        ///< number of particles
	int    box;      ///< output width (the side length of a square box)
	int    box_y;    ///< output height
	double angpix;
	bool   float16;
};
Header readHeader(const std::string& fn_vstack);

/// Particle `index` (0-based) of a virtual stack, into `out` (box_y rows of box).
/// Thread-safe.
void readParticle(const std::string& fn_vstack, long index, MultidimArray<RFLOAT>& out);

/// Pixel size of the micrograph the particles of a virtual stack were cut from.
double micrographPixelSize(const std::string& fn_vstack);

/// Box (width, height) of the same physical size as the stack's particles at
/// pixel size `angpix`, rounded up to even numbers.
void sameExtentBox(const std::string& fn_vstack, double angpix, int& nx, int& ny);

/// Fused extraction (see fused_extract.h): the Fourier transform of particle
/// `index` on a box of nx x ny pixels of size `angpix`, evaluated directly from
/// the micrograph pixels, as FourierTransform() + CenterFFTbySign() would give
/// for the particle cut at that pixel size. The recipe's normalisation applies,
/// with its radii converted to the new pixel size. Thread-safe.
void readParticleFourier(const std::string& fn_vstack, long index, double angpix, int nx, int ny,
                         MultidimArray<Complex>& F2D);

/// Fused extraction without a virtual stack: what relion_preprocess's options
/// would have said. Radii are in output pixels, except the helical diameter (A).
struct DirectRecipe {
	bool   normalise = false, ramp = true, invert_contrast = false;
	bool   helical = false;      ///< tube-shaped background (needs psi prior)
	bool   rotate = false;       ///< turn each box to put its tube horizontal (--rotate_to_horizontal)
	double bg_radius = -1.;
	double helical_diameter = -1.;
	double mic_angpix = -1.;
};

/// Same as readParticleFourier, for a particle given by its micrograph, its
/// coordinate (micrograph pixels), box angle (degrees; turned boxes) and psi prior (degrees; helical segments).
void readParticleFourierDirect(const std::string& fn_mic, double cx, double cy, double box_angle, double psi_prior,
                               const DirectRecipe& d, double angpix, int nx, int ny,
                               MultidimArray<Complex>& F2D);

/// Work split by micrograph. `group` is the micrograph (or stack) each particle
/// comes from, `y` and `x` its position there. `order` lists all particles sorted
/// by (group, y, x), so that reading them in turn walks each micrograph once, top
/// to bottom. `cut` (nr_ranks + 1 entries) cuts `order` into one contiguous piece
/// per rank, balanced by particle count; a cut moves to the nearest micrograph
/// boundary unless that would unbalance the ranks by over a quarter of a share, so
/// a rank normally owns whole micrographs, and a micrograph is split (into strips
/// of consecutive y) only when there are too few of them.
void orderByMicrograph(const std::vector<std::string>& group, const std::vector<double>& y,
                       const std::vector<double>& x, int nr_ranks,
                       std::vector<long>& order, std::vector<long>& cut);

/// Where the cache lives by default, relative to the project root.
const char PROJECT_CACHE_DIR[] = "Cache/virtual_particles";

/// Cache directory in use, or "" when caching is off: RELION_VPARTICLE_CACHE
/// (a directory, or "off"), else PROJECT_CACHE_DIR in the project. Its size is
/// capped by RELION_VPARTICLE_CACHE_MAX_GB (default 0, no limit),
/// evicting the least recently used entries.
std::string cacheDirectory();

/// Delete a project's own cache (PROJECT_CACHE_DIR), as the clean-up tools do.
/// A cache placed elsewhere with RELION_VPARTICLE_CACHE may be shared between
/// projects and is left alone. Returns true if there was one to remove.
bool removeProjectCache(const std::string& project_dir);

/// Wait until the cache entries queued for the background builders are written.
void finishCacheBuilds();

/// Forget memoised descriptors, mappings and cache state (for tests).
void clearProcessState();

} // namespace vparticles

#endif // VIRTUAL_PARTICLES_H
