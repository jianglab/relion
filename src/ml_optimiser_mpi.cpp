/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include "src/rank_launcher.h"
#include "src/ml_optimiser_mpi.h"
#include "src/parallel_hint.h"
#include <chrono>
#include "src/gpu_reconstruct.h"
#include "src/gpu_switch.h"
#include "src/mps_auto.h"
#include "src/virtual_particles.h"
#include "src/async_file_writer.h"
#include "src/ml_optimiser.h"
#ifdef _CUDA_ENABLED
	#include "src/acc/cuda/cuda_ml_optimiser.h"
#elif _HIP_ENABLED
	#include "src/acc/hip/hip_ml_optimiser.h"
#elif _SYCL_ENABLED
    #include <vector>
	#include <cstring>
	#include <tuple>
    #include <algorithm>
    #include "src/acc/sycl/sycl_ml_optimiser.h"
#elif ALTCPU
	#include <tbb/tbb.h>
	#include "src/acc/cpu/cpu_ml_optimiser.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <limits>
#include "src/cache_manager.h"
#include "src/cache_init.h"
#include "src/align_map_to_map.h"
#include "src/symmetries.h"
#include <map>
#include <set>
#include <iomanip>

//#define PRINT_GPU_MEM_INFO
//#define DEBUG
//#define DEBUG_MPIEXP2

#ifdef TIMING
        int TIMING_MPIPACK, TIMING_MPIWAIT, TIMING_MPICOMBINEDISC, TIMING_MPICOMBINENETW, TIMING_MPISLAVEWORK;
        int TIMING_MPISLAVEWAIT1, TIMING_MPISLAVEWAIT2, TIMING_MPISLAVEWAIT3;
		#define RCTIC(timer,label) (timer.tic(label))
		#define RCTOC(timer,label) (timer.toc(label))
#else
		#define RCTIC(timer,label)
    	#define RCTOC(timer,label)
#endif

void MlOptimiserMpi::read(int argc, char **argv)
{
#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::read Entering "<<std::endl;
#endif

    // Define a new MpiNode
    node = new MpiNode(argc, argv);

    // Before any process creates a CUDA context: let the GPU workers of each node share
    // their GPUs through NVIDIA MPS when that helps (mps_auto.h)
    {
        bool uses_gpu = false;
        for (int i = 1; i < argc; i++)
            if (std::string(argv[i]) == "--gpu") uses_gpu = true;
        const std::string note = mpsauto::start(MPI_COMM_WORLD, uses_gpu, node->rank);
        if (note != "")
            std::cout << " " << note << std::endl;
    }

    if (node->isLeader())
    	PRINT_VERSION_INFO();

    // First read in non-parallelisation-dependent variables
    skip_cache_init_in_read_ = true;
    MlOptimiser::read(argc, argv, node->rank);

    int mpi_section = parser.addSection("MPI options");
    halt_all_followers_except_this = textToInteger(parser.getOption("--halt_all_followers_except", "For debugging: keep all followers except this one waiting", "-1"));
    do_keep_debug_reconstruct_files  = parser.checkOption("--keep_debug_reconstruct_files", "For debugging: keep temporary data and weight files for debug-reconstructions.");

    // Don't put any output to screen for mpi followers
    ori_verb = verb;
    if (verb != 0)
        verb = (node->isLeader()) ? ori_verb : 0;

    // MPI-guarded cache init: leader copies, barrier, then followers register
    if (fn_cache != "" && !do_preread_images)
    {
        CacheInitializer::initializeCacheMpi(fn_cache, cache_copy_threads, mydata.MDimg, verb, &mydata.obsModel, node->isLeader(), (intptr_t)MPI_COMM_WORLD);
        mydata.cacheMode = true;
        mydata.cacheCopyThreads = cache_copy_threads;
        keep_scratch = true;
    }

//#define DEBUG_BODIES
#ifdef DEBUG_BODIES
    verb = (node->rank==1) ? ori_verb : 0;
#endif

    // TMP for debugging only
    //if (node->rank==1)
    //	verb = 1;
    // Possibly also read parallelisation-dependent variables here

#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::read done"<<std::endl;
#endif

}
void MlOptimiserMpi::finalise()
{
	delete node;
}

// --j not given: a thread per CPU core a worker may use, where the workers of a node that may
// use the same cores share them. All processes get the same number, the smallest over the
// workers, because the mapping of threads to GPUs assumes one number for all.
void MlOptimiserMpi::resolveAutoThreads()
{
	cpu_set_t mine;
	CPU_ZERO(&mine);
	if (sched_getaffinity(0, sizeof(mine), &mine) != 0)
		CPU_ZERO(&mine);
	const int cores = std::max(1, CPU_COUNT(&mine));

	MPI_Comm local;
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &local);
	int nlocal;
	MPI_Comm_size(local, &nlocal);
	std::vector<cpu_set_t> sets(nlocal);
	std::vector<int> ranks(nlocal);
	MPI_Allgather(&mine, sizeof(cpu_set_t), MPI_BYTE, sets.data(), sizeof(cpu_set_t), MPI_BYTE, local);
	MPI_Allgather(&node->rank, 1, MPI_INT, ranks.data(), 1, MPI_INT, local);
	MPI_Comm_free(&local);

	int sharing = 0;
	for (int i = 0; i < nlocal; i++)
		if (ranks[i] != 0 && CPU_EQUAL(&sets[i], &mine))
			sharing++;
	// GPUs this node offers and their free memory (a GPU job only), and the particles per worker
	// (when the input file is known now): see parhint::autoThreads for the limits
	int gpus = 0;
	double free_gpu_bytes = 0;
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	if (do_gpu && !node->isLeader() && accGPUGetDeviceCount(&gpus) == 0 && gpus > 0)
	{
		for (int d = 0; d < gpus; d++)
		{
			size_t f = 0, t = 0;
			if (accGPUSetDevice(d) == 0 && accGPUMemGetInfo(&f, &t) == 0)
				free_gpu_bytes += (double)f;
		}
		accGPUSetDevice(0);
	}
	else
		gpus = 0;
#endif
	long nr_particles = 0;
	if (node->isLeader() && fn_data != "")
		nr_particles = parhint::countParticlesInStar(fn_data);
	MPI_Bcast(&nr_particles, 1, MPI_LONG, 0, MPI_COMM_WORLD);
	const long per_worker = nr_particles / std::max(1, node->size - 1);
	const int cap = parhint::autoThreadsCapFromEnv();
	const bool limits_on = (cap > 0);       // RELION_AUTO_THREADS_CAP=off: cores only
	const int by_cores = parhint::autoThreads(cores, sharing, 0);
	const int by_cap = parhint::autoThreads(cores, sharing, gpus, cap);
	const int mine_n = limits_on ? parhint::autoThreads(cores, sharing, gpus, cap, free_gpu_bytes, per_worker) : by_cores;
	int my_threads = node->isLeader() ? std::numeric_limits<int>::max() : mine_n;
	int my_cores = node->isLeader() ? std::numeric_limits<int>::max() : by_cores;
	int my_cap = node->isLeader() ? std::numeric_limits<int>::max() : by_cap;
	MPI_Allreduce(MPI_IN_PLACE, &my_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &my_cores, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &my_cap, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
	double min_free_mb = node->isLeader() ? 1e30 : free_gpu_bytes / 1e6;
	MPI_Allreduce(MPI_IN_PLACE, &min_free_mb, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
	nr_threads = (my_threads == std::numeric_limits<int>::max()) ? cores : my_threads;

	auto_threads_note = " Using " + integerToString(nr_threads) + " threads per process: --j was not given, and that is the number of CPU cores"
	                    " each worker process may use (the fewest of any worker)";
	if (my_threads < my_cores)
	{
		if (my_cap < my_cores)
			auto_threads_note += ", limited to " + integerToString(cap) + " per GPU because more threads do not speed up GPU jobs";
		if (my_threads < my_cap)
			auto_threads_note += (my_cap < my_cores ? ", and further" : ", limited") + std::string(" by the free GPU memory (") +
			                     integerToString((int)std::min(min_free_mb, 1e9)) + " MB seen by one worker) or the number of particles ("
			                     + integerToString((int)nr_particles) + ")";
		auto_threads_note += " (RELION_AUTO_THREADS_CAP=off removes the limits)";
	}
	auto_threads_note += ".";
}

void MlOptimiserMpi::initialise()
{

#ifdef DEBUG
	std::cerr<<"MlOptimiserMpi::initialise Entering"<<std::endl;
#endif

	if (nr_threads < 1)
		resolveAutoThreads();

	// Print information about MPI nodes:
	printMpiNodesMachineNames(*node, nr_threads);

	if (gradient_refine && !do_split_random_halves) {
		if (node->isLeader())
			REPORT_ERROR("Gradient refinement is not supported together with MPI. \nPlease rerun with Number of MPI processes: 1");
		else
			exit(1);
	}

	grad_pseudo_halfsets = gradient_refine && !do_split_random_halves;
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
    /************************************************************************/
	//Setup GPU related resources
	int devCount, deviceAffinity;
	bool is_split(false);

	if (do_gpu)
	{
		MPI_Status status;

		std::vector<std::string> deviceIdentifiers;
		std::vector<std::string> uniqueDeviceIdentifiers;
		std::vector<int> deviceCounts(node->size,0);

		std::vector<std::string> uniqueHosts;
		std::vector<int>  hostId(node->size);
		std::vector<int>         ranksOnHost;
		std::vector<int>       devicesOnHost;


		// ------------------------------ FIGURE OUT GLOBAL DEVICE MAP------------------------------------------
		if (!node->isLeader())
		{
			accGPUDeviceProp deviceProp;
			int compatibleDevices(0);
			// Send device count seen by this follower
			HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
			for(int i=0; i<devCount; i++ )
			{
				HANDLE_ERROR(accGPUGetDeviceProperties(&deviceProp, i));
			#ifdef _CUDA_ENABLED
				if(deviceProp.major>CUDA_CC_MAJOR)
					compatibleDevices+=1;
				else if(deviceProp.major==CUDA_CC_MAJOR && deviceProp.minor>=CUDA_CC_MINOR)
					compatibleDevices+=1;
			#elif _HIP_ENABLED
				compatibleDevices+=1;
			#endif
				//else
				//std::cout << "Rank " << node->rank  << " found a " << deviceProp.name << " GPU with compute-capability " << deviceProp.major << "." << deviceProp.minor << std::endl;
			}
			if(compatibleDevices==0)
				REPORT_ERROR("You have no GPUs compatible with RELION (CUDA/HIP-capable with supported GPU targets");
			else if(compatibleDevices!=devCount)
				std::cerr << "WARNING : at least one of your GPUs is not compatible with RELION (CUDA/HIP-capable with supported GPU targets)" << std::endl;


			node->relion_MPI_Send(&devCount, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);

			// Send host-name seen by this follower
			char buffer[BUFSIZ];
			int len;
			MPI_Get_processor_name(buffer, &len);
			std::string didS(buffer, len);
			node->relion_MPI_Send(buffer, didS.length()+1, MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);

		}
		else
		{

			for (int follower = 1; follower < node->size; follower++)
			{
				// Receive device count seen by this follower
				node->relion_MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD, status);
				deviceCounts[follower] = devCount;

				// Receive host-name seen by this follower
				char buffer[BUFSIZ];
				node->relion_MPI_Recv(&buffer, BUFSIZ, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, status);
				std::string hostName(buffer);

				// push_back unique host names and count followers on them
				int idi(-1);

				//check for novel host
				for (int j = 0; j < uniqueHosts.size(); j++)
					if (uniqueHosts[j] == hostName)
						idi = j;

				if (idi >= 0)// if known, increment counter and assign host-id to follower
				{
					ranksOnHost[idi]++;
					hostId[follower] = idi;
				}
				else // if unknown, push new name and counter, and assign host-id to follower
				{
					uniqueHosts.push_back(hostName);
					ranksOnHost.push_back(1);
					hostId[follower] = ranksOnHost.size()-1;
				}
			}
		}

		MPI_Barrier(MPI_COMM_WORLD);



		// ------------------------------ SET DEVICE INDICES BASED ON HOST DEVICE-COUNTS ------------------------------------------
		if (node->isLeader())
		{
			for (int i = 0; i < uniqueHosts.size(); i++)
			{
				std::cout << " uniqueHost " << uniqueHosts[i] << " has " << ranksOnHost[i] << " ranks." << std::endl;
			}
			std::vector < std::vector < std::string > > allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);

			/*if(allThreadIDs.size()==1) // if devices are specified for exactly one rank, use it for all ranks
			{
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[0];
			}*/
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			// Sequential initialisation of GPUs on all ranks
			bool fullAutomaticMapping(true);
			bool semiAutomaticMapping(true);
			for (int rank = 1; rank < node->size; rank++)
			{
				fullAutomaticMapping = true;
				semiAutomaticMapping = true; // possible to set fully manual for specific ranks

				if ((allThreadIDs.size()<rank) || allThreadIDs[0].size()==0 || (!std::isdigit(*gpu_ids.begin())) )
				{
					std::cout << "GPU-ids not specified for this rank, threads will automatically be mapped to available devices."<< std::endl;
				}
				else
				{
					fullAutomaticMapping=false;
					if(allThreadIDs[rank-1].size()!=nr_threads)
					{
						std::cout << " Follower " << rank << " will distribute threads over devices ";
						for (int j = 0; j < allThreadIDs[rank-1].size(); j++)
							std::cout << " "  << allThreadIDs[rank-1][j];
						std::cout  << std::endl;
					}
					else
					{
						semiAutomaticMapping = false;
						std::cout << " Using explicit indexing on follower " << rank << " to assign devices ";
						for (int j = 0; j < allThreadIDs[rank-1].size(); j++)
							std::cout << " "  << allThreadIDs[rank-1][j];
						std::cout  << std::endl;
					}
				}

				for (int i = 0; i < nr_threads; i ++)
				{
					int dev_id;
					if (semiAutomaticMapping)
					{
						if (fullAutomaticMapping)
						{
							int ranksOnThisHost = ranksOnHost[hostId[rank]];
							//std::cout << rank << ", " << hostId[rank] << ", "  << hostId.size()  << std::endl;
							if(ranksOnThisHost > 1)
								dev_id = (deviceCounts[rank]*(  ((rank-1)%ranksOnThisHost)*nr_threads + i ) )  / (ranksOnThisHost*nr_threads);
							else
								dev_id = deviceCounts[rank]*i / nr_threads;
							//std::cout << deviceCounts[rank] << "," << (rank-1) << "," << ranksOnThisHost << "," << nr_threads << "," << i << "," << dev_id << std::endl;
						}
						else
						{
							dev_id = textToInteger(allThreadIDs[rank-1][i % (allThreadIDs[rank-1]).size()].c_str());
						}
					}
					else
					{
						dev_id = textToInteger(allThreadIDs[rank-1][i].c_str());
					}

					std::cout << " Thread " << i << " on follower " << rank << " mapped to device " << dev_id << std::endl;
					node->relion_MPI_Send(&dev_id, 1, MPI_INT, rank, MPITAG_INT, MPI_COMM_WORLD);
				}
			}
		}
		else
		{
			for (int i = 0; i < nr_threads; i ++)
			{
				node->relion_MPI_Recv(&deviceAffinity, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD, status);

				//Only make a new bundle of not existing on device
				int bundleId(-1);

				for (int j = 0; j < gpuDevices.size(); j++)
					if (gpuDevices[j] == deviceAffinity)
						bundleId = j;

				if (bundleId == -1)
				{
					bundleId = gpuDevices.size();
					gpuDevices.push_back(deviceAffinity);
					gpuDeviceShares.push_back(1);
				}
				HANDLE_ERROR(accGPUSetDevice(deviceAffinity));
				gpuOptimiserDeviceMap.push_back(bundleId);
			}
		}


		MPI_Barrier(MPI_COMM_WORLD);


        if (! node->isLeader())
        {
            int devCount = gpuDevices.size();
            node->relion_MPI_Send(&devCount, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);

            for (int i = 0; i < devCount; i++)
            {
                char buffer[BUFSIZ];
                int len;
				MPI_Get_processor_name(buffer, &len);
				std::string didS(buffer, len);
				std::stringstream didSs;

				didSs << "Device " << gpuDevices[i] << " on " << didS;
				didS = didSs.str();

//				std::cout << "SENDING: " << didS << std::endl;

				strcpy(buffer, didS.c_str());
				node->relion_MPI_Send(buffer, didS.length()+1, MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);
			}

            for (int i = 0; i < devCount; i++)
			{
	        	node->relion_MPI_Recv(&gpuDeviceShares[i], 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD, status);
//	        	std::cout << "Received: " << bundle->rank_shared_count << std::endl;
            }
		}
        else
		{
			int devCount;
			std::vector<std::string> deviceIdentifiers;
			std::vector<std::string> uniqueDeviceIdentifiers;
			std::vector<int> uniqueDeviceIdentifierCounts;
			std::vector<int> deviceCounts(node->size-1,0);

		        for (int follower = 1; follower < node->size; follower++)
		        {
	        	node->relion_MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD, status);

	        	deviceCounts[follower-1] = devCount;

				for (int i = 0; i < devCount; i++)
				{
					char buffer[BUFSIZ];
			        	node->relion_MPI_Recv(&buffer, BUFSIZ, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, status);
					std::string deviceIdentifier(buffer);

					deviceIdentifiers.push_back(deviceIdentifier);

					int idi(-1);

					for (int j = 0; j < uniqueDeviceIdentifiers.size(); j++)
						if (uniqueDeviceIdentifiers[j] == deviceIdentifier)
							idi = j;

					if (idi >= 0)
						uniqueDeviceIdentifierCounts[idi] ++;
					else
					{
						uniqueDeviceIdentifiers.push_back(deviceIdentifier);
						uniqueDeviceIdentifierCounts.push_back(1);
					}

//					std::cout << "RECEIVING: " << deviceIdentifier << std::endl;
				}
	        }

			for (int i = 0; i < uniqueDeviceIdentifiers.size(); i++)
				if (uniqueDeviceIdentifierCounts[i] > 1)
				{
					std::cout << uniqueDeviceIdentifiers[i] << " is split between " << uniqueDeviceIdentifierCounts[i] << " followers" << std::endl;
					is_split = true;
				}
	        int global_did = 0;

	        for (int follower = 1; follower < node->size; follower++)
	        {
	        	devCount = deviceCounts[follower - 1];

				for (int i = 0; i < devCount; i++)
				{
					int idi(-1);

					for (int j = 0; j < uniqueDeviceIdentifiers.size(); j++)
						if (uniqueDeviceIdentifiers[j] == deviceIdentifiers[global_did])
							idi = j;

					node->relion_MPI_Send(&uniqueDeviceIdentifierCounts[idi], 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD);

					global_did ++;
				}
	        }
		}
		MPI_Barrier(MPI_COMM_WORLD);

		if(do_auto_refine)
		{
			if (!node->isLeader())
			{
				unsigned long long boxLim (10000);
				for (int i = 0; i < gpuDevices.size(); i ++)
				{
					MlDeviceBundle b(this);
					b.setDevice(gpuDevices[i]);
					unsigned long long t = b.checkFixedSizedObjects(gpuDeviceShares[i]);
					boxLim = ((t < boxLim) ? t : boxLim );
				}
				node->relion_MPI_Send(&boxLim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPITAG_INT, MPI_COMM_WORLD);
			}
			else
			{
				unsigned long long boxLim, LowBoxLim(10000);
				for(int follower = 1; follower < node->size; follower++)
				{
					node->relion_MPI_Recv(&boxLim, 1, MPI_UNSIGNED_LONG_LONG, follower, MPITAG_INT, MPI_COMM_WORLD, status);
					LowBoxLim = (boxLim < LowBoxLim ? boxLim : LowBoxLim );
				}

				Experiment temp;
				temp.read(fn_data, fn_tomo, fn_motion, true, true);

				int t_ori_size = temp.getOpticsNominalImageSize(0);
				//temp.MDopt.getValue(EMDL_IMAGE_SIZE, t_ori_size, 0);

				if(LowBoxLim < t_ori_size)
				{
					anticipate_oom = true;
					std::cerr << "\n\n                         ***WARNING***\n\nWith the current settings and hardware, you will be able to \n\
use an estimated image-size of " << LowBoxLim << " pixels during the last iteration...\n\n\
...but your input box-size (image_size) is however " << t_ori_size << ". This means that \n\
you will likely run out of memory on the GPU(s), and will have to then re-start \n\
from the last completed iteration (i.e. continue from it) *without* the use of GPUs.\n " << std::endl;

					if(is_split)
					{
						std::cerr << "You are also splitting at least one GPU between two or more mpi-followers, which \n\
might be the limiting factor, since each mpi-follower that shares a GPU increases the \n\
use of memory. In this case we recommend running a single mpi-follower per GPU, which \n\
will still yield good performance and possibly a more stable execution. \n" << std::endl;
					}
#ifdef ACC_DOUBLE_PRECISION
					int sLowBoxLim = (int)((float)LowBoxLim*pow(2,1.0/3.0));
					std::cerr << "You are also using double precison on the GPU. If you were using single precision\n\
(which in all tested cases is perfectly fine), then you could use an box-size of ~"  << sLowBoxLim << "." << std::endl;
#endif
					std::cerr << std::endl << std::endl;
				}
			}
		}
		mymodel.do_gpu = do_gpu;
	}
	/************************************************************************/
#endif // _CUDA_ENABLED or _HIP_ENABLED
#ifdef _SYCL_ENABLED
	/************************************************************************/
	//Setup SYCL
	/************************************************************************/
	if (do_sycl)
	{
		if (node->isLeader())
		{
			if (! std::isdigit(*gpu_ids.begin()))
			{
				std::cout << std::string(80, '*') << std::endl;
				std::cout << "GPU-ids not specified and MPI/threads will automatically be mapped to available devices."<< std::endl;
			}

			std::vector<std::vector<std::string>> allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				const int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			MPI_Status status;
			int nHead, cSize, nodeSize, devCount;
			std::cout << std::string(80, '*') << std::endl;
			for (int follower = 1; follower < node->size; follower++)
			{
				if (allThreadIDs[follower-1].size() == 0)
				{
					std::cout << std::string(80, '*') << std::endl;
					std::cout << "GPU-ids not specified for this rank, threads will automatically be mapped to available devices."<< std::endl;
				}

				MPI_Probe(follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, &status);
				MPI_Get_count(&status, MPI_CHAR, &cSize);
				char *hName = (char*)malloc((cSize+1) * sizeof(char));
				MPI_Recv(hName, cSize, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, &status);
				hName[cSize] = '\0';

				MPI_Recv(&nHead, 1, MPI_INT, follower, MPITAG_INT+100, MPI_COMM_WORLD, &status);
				if (nHead == 1)
				{
					MPI_Recv(&nodeSize, 1, MPI_INT, follower, MPITAG_INT+200, MPI_COMM_WORLD, &status);
					std::cout << "Host " << hName << " has " << nodeSize << " rank(s).\n";
				}

				if(allThreadIDs[follower-1].size() != nr_threads)
				{
					std::cout << " Follower " << follower << " @ " << hName << " will distribute threads over devices: ";
					for (int j = 0; j < allThreadIDs[follower-1].size(); j++)
						std::cout << " "  << allThreadIDs[follower-1][j];
					std::cout  << std::endl;
				}
				else
				{
					std::cout << " Follower " << follower << " @ " << hName << " will use explicit mapping to assign devices: ";
					for (int j = 0; j < allThreadIDs[follower-1].size(); j++)
						std::cout << " "  << allThreadIDs[follower-1][j];
					std::cout  << std::endl;
				}

				MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT+300, MPI_COMM_WORLD, &status);
				for (int k = 0; k < devCount; k++)
				{
					int devIndex;
					MPI_Recv(&devIndex, 1, MPI_INT, follower, MPITAG_INT+400, MPI_COMM_WORLD, &status);
					int nSplit;
					MPI_Recv(&nSplit, 1, MPI_INT, follower, MPITAG_INT+500, MPI_COMM_WORLD, &status);
					std::cout << "  Device " << devIndex << " on follower " << follower << " is split between " << nSplit << " thread(s).\n";
				}
				for (int j = 0; j < nr_threads; j++)
				{
					MPI_Probe(follower, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD, &status);
					MPI_Get_count(&status, MPI_CHAR, &cSize);
					char *dName = (char*)malloc((cSize+1) * sizeof(char));
					MPI_Recv(dName, cSize, MPI_CHAR, follower, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD, &status);
					dName[cSize] = '\0';

					std::cout << "   Thread " << j << " on follower " << follower << " mapped to device " << dName << std::endl;
					free(dName);
				}
				free(hName);
			}
			std::cout << std::string(80, '*') << std::endl << std::flush;
		}
		else
		{
			char* pEnvSubSub = std::getenv("relionSyclUseSubSubDevice");
			char* pEnvInOrderQueue = std::getenv("relionSyclUseInOrderQueue");
			char* pEnvAsyncSubmission = std::getenv("relionSyclUseAsyncSubmission");

			std::string strSubSub = (pEnvSubSub == nullptr) ? "0" : pEnvSubSub;
			std::string strInOrderQueue = (pEnvInOrderQueue == nullptr) ? "0" : pEnvInOrderQueue;
			std::string strAsyncSubmission = (pEnvAsyncSubmission == nullptr) ? "0" : pEnvAsyncSubmission;

			std::transform(strSubSub.begin(), strSubSub.end(), strSubSub.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
			std::transform(strInOrderQueue.begin(), strInOrderQueue.end(), strInOrderQueue.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
			std::transform(strAsyncSubmission.begin(), strAsyncSubmission.end(), strAsyncSubmission.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});

			const bool isSubSub = (strSubSub == "1" || strSubSub == "on") ? true : false;
			const bool isInOrderQueue = (strInOrderQueue == "1" || strInOrderQueue == "on") ? true : false;
			const bool isAsyncSubmission = (strAsyncSubmission == "1" || strAsyncSubmission == "on") ? true : false;
			const auto syclOpt = std::make_tuple(isSubSub, isInOrderQueue, isAsyncSubmission);

			if (node->rank == 1)
			{	// Only MPI rank 1 prints SYCL device information
				if (do_sycl_levelzero)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero, true);
				else if (do_sycl_cuda)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA, true);
				else if (do_sycl_hip)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP, true);
				else if (do_sycl_opencl)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL, true);
				else
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL, true);
			}
			else
			{
				if (do_sycl_levelzero)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero, false);
				else if (do_sycl_cuda)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA, false);
				else if (do_sycl_hip)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP, false);
				else if (do_sycl_opencl)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL, false);
				else
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL, false);
			}

			const int devCount = syclDeviceList.size();
			if (devCount == 0)
				REPORT_ERROR("You have no SYCL device available");

			std::vector<std::vector<std::string>> allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				const int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			bool fullAutomaticMapping;
			bool semiAutomaticMapping;
			if (allThreadIDs[node->rank-1].size()==0 || ! std::isdigit(*gpu_ids.begin()) )
			{
				fullAutomaticMapping = true;
				semiAutomaticMapping = true;
			}
			else
			{
				fullAutomaticMapping=false;
				if(allThreadIDs[node->rank-1].size() != nr_threads)
					semiAutomaticMapping = true;
				else
					semiAutomaticMapping = false;
			}

			// MPI-3 standard support this MPI_COMM_TYPE_SHARED type
			MPI_Comm nodeComm;
			MPI_Comm_split_type(node->followerC, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);

			int nodeRank, nodeSize;
			MPI_Comm_rank(nodeComm, &nodeRank);
			MPI_Comm_size(nodeComm, &nodeSize);

			for (int i = 0; i < nr_threads; i ++)
			{
				int dev_id;
				if (semiAutomaticMapping)
				{
					if (fullAutomaticMapping)
					{
#if 1
						// Do not span multiple devices between threads for automatic mapping
						dev_id = devCount * ((node->rank-1)%nodeSize) / nodeSize;
#else
						if (nodeSize > 1)
							dev_id = (devCount*( ((node->rank-1)%nodeSize)*nr_threads + i )) / (nodeSize*nr_threads);
						else
							dev_id = devCount*i / nr_threads;
#endif
					}
					else
						dev_id = textToInteger(allThreadIDs[node->rank-1][i % (allThreadIDs[node->rank-1]).size()].c_str());
				}
				else
					dev_id = textToInteger(allThreadIDs[node->rank-1][i].c_str());

				if (dev_id < 0 || dev_id > devCount-1)
					REPORT_ERROR("You have specified SYCL device number which is not available");

				//Only make a new bundle of not existing on device
				int bundleId(-1);

				for (int j = 0; j < gpuDevices.size(); j++)
					if (gpuDevices[j] == dev_id)
						bundleId = j;

				if (bundleId == -1)
				{
					bundleId = gpuDevices.size();
					gpuDevices.push_back(dev_id);
				}
				gpuOptimiserDeviceMap.push_back(bundleId);
			}

			std::string hostName = node->getHostName();
			MPI_Send(hostName.c_str(), hostName.size(), MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);
			if (nodeRank == 0)  // Print only once per node
			{
				const int nHead = 1;
				MPI_Send(&nHead, 1, MPI_INT, 0, MPITAG_INT+100, MPI_COMM_WORLD);
				MPI_Send(&nodeSize, 1, MPI_INT, 0, MPITAG_INT+200, MPI_COMM_WORLD);
			}
			else
			{
				const int nHead = 0;
				MPI_Send(&nHead, 1, MPI_INT, 0, MPITAG_INT+100, MPI_COMM_WORLD);
			}

			const int usedDeviceCount = gpuDevices.size();
			MPI_Send(&usedDeviceCount, 1, MPI_INT, 0, MPITAG_INT+300, MPI_COMM_WORLD);
			for (int k = 0; k < usedDeviceCount; k++)
			{
				MPI_Send(&gpuDevices[k], 1, MPI_INT, 0, MPITAG_INT+400, MPI_COMM_WORLD);
				const int nSplit = std::count(gpuOptimiserDeviceMap.cbegin(), gpuOptimiserDeviceMap.cend(), k);
				MPI_Send(&nSplit, 1, MPI_INT, 0, MPITAG_INT+500, MPI_COMM_WORLD);
			}

			for (int j = 0; j < nr_threads; j++)
			{
				std::string devName = syclDeviceList[gpuDevices[gpuOptimiserDeviceMap[j]]]->getName();
				MPI_Send(devName.c_str(), devName.size(), MPI_CHAR, 0, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD);
			}
		}
		node->barrierWait();
	}
#endif	// End of SYCL

	// Split the data into two random halves
	if (do_split_random_halves)
	{
		my_halfset = node->myRandomSubset();
		// If a halfmap file is passed we read the proper halfset number
		fn_ref.getHalf(fn_ref, my_halfset);
	}

	// Enable multi-threaded FFTW, and let plans before the expectation use the threads
	relionFftwInitThreads();
	relionFftwPlanThreads(nr_threads);

	MlOptimiser::initialiseGeneral(node->rank);

	vparticles::prebuildEntries(mydata.MDimg, node->rank, node->size);
	MPI_Barrier(MPI_COMM_WORLD);

	initialiseWorkLoad();

	// Only the first follower calculates the sigma2_noise spectra (and if fn_ref == None, later sets initial guesses for Iref)
	if (node->rank == 1) MlOptimiser::initialiseSigma2Noise();

        // Fresh fixed-class references must be finalized only where they were
        // reconstructed, then broadcast; other ranks still have zero images.
        const bool fresh_fixed = do_fix_classes && fn_ref == "None" && iter == 0;
        if (!fresh_fixed || node->rank == 1) MlOptimiser::initialiseReferences();

	// Now the first follower broadcasts resulting sigma2_noise to everyone else
	for (int i = 0; i < mymodel.sigma2_noise.size(); i++)
	{
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_noise[i]),
							   MULTIDIM_SIZE(mymodel.sigma2_noise[i]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
	}

        if (fresh_fixed)
            node->relion_MPI_Bcast(mymodel.pdf_class.data(), mymodel.pdf_class.size(), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
	// Also broadcast Iref if that was set in initialiseSigma2Noise
        if (fn_ref == "None")
        {
            for (int i = 0; i < mymodel.Iref.size(); i++)
            {
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[i]),
                                       MULTIDIM_SIZE(mymodel.Iref[i]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
            }
        }
        
	// Initialise the data_versus_prior ratio to get the initial current_size right
	if (iter == 0 && !do_initialise_bodies && !node->isLeader())
		mymodel.initialiseDataVersusPrior(fix_tau); // fix_tau was set in initialiseGeneral

	// Only leader writes out initial mymodel (do not gather metadata yet)
	int my_nr_subsets = (do_split_random_halves) ? 2 : 1;
	if (node->isLeader())
	{
		MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
    }
	else if (node->rank <= my_nr_subsets)
	{
		//Only the first_follower of each subset writes model to disc
		MlOptimiser::write(DO_WRITE_SAMPLING, DONT_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, node->rank);
	}

#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::initialise Done"<<std::endl;
#endif
}

void MlOptimiserMpi::initialiseWorkLoad()
{
	if (do_split_random_halves)
	{
		if (node->size <= 2)
			REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: at least 3 MPI processes are required when splitting data into random halves");
		if (node->size % 2 == 0)
			REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: the number of MPI processes must be an odd number when gold-standard seperation is applied.");
	}
	else if (node->size <= 1)
		REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: at least 2 MPI processes are required, otherwise use the sequential program");

	// Get the same random number generator seed for all mpi nodes
	if (random_seed == -1)
	{
#ifdef USE_MPI_COLLECTIVE
		if (node->isLeader())
			random_seed = time(NULL);

		node->relion_MPI_Bcast(&random_seed, 1, MPI_INT, 0, MPI_COMM_WORLD);
#else
		if (node->isLeader())
		{
			random_seed = time(NULL);
		        for (int follower = 1; follower < node->size; follower++)
	        		node->relion_MPI_Send(&random_seed, 1, MPI_INT, follower, MPITAG_RANDOMSEED, MPI_COMM_WORLD);
		}
		else
		{
			MPI_Status status;
			node->relion_MPI_Recv(&random_seed, 1, MPI_INT, 0, MPITAG_RANDOMSEED, MPI_COMM_WORLD, status);
		}
#endif
	}

	// Also randomize random-number-generator for perturbations on the angles
	init_random_generator(random_seed);

	// Split the data into two random halves
	if (do_split_random_halves)
	{
		mydata.divideParticlesInRandomHalves(random_seed, do_helical_refine, do_halves_by_micrograph, verb);
	}

	// Set the number of particles per group, but only Leader has full data.star in memory!
	// Pre-relion-4-onesigma-branch, mymodel.nr_particles_per_group was set in initial noise estimation, but this is no longer the case...
	if (do_split_random_halves)
	{
		// First do half-set 1
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, 1);
#ifdef USE_MPI_COLLECTIVE
		if (node->myRandomSubset() != 2)
			node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, node->root_oddC);
#else
		for (int follower = 1; follower < node->size; follower+=2)
		{
			MPI_Status status;
			if (node->isLeader()) node->relion_MPI_Send(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, follower, MPITAG_METADATA, MPI_COMM_WORLD);
			else if (node->rank == follower) node->relion_MPI_Recv(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		}
#endif

		// Then do half-set 2
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, 2);
#ifdef USE_MPI_COLLECTIVE
		if (node->myRandomSubset() != 1)
			node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, node->root_evenC);
#else
		for (int follower = 2; follower < node->size; follower+=2)
		{
			MPI_Status status;
			if (node->isLeader()) node->relion_MPI_Send(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, follower, MPITAG_METADATA, MPI_COMM_WORLD);
			else if (node->rank == follower) node->relion_MPI_Recv(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		}
#endif
	}
	else
	{
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group);
		node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPI_COMM_WORLD);
	}

	if (node->isLeader())
	{
		// The leader never participates in any actual work
		my_first_particle_id = 0;
		my_last_particle_id = -1;
	}
	else
	{
		if (do_split_random_halves)
		{
			int nr_followers_halfset1 = (node->size - 1) / 2;
			int nr_followers_halfset2 = nr_followers_halfset1;
			if ((node->size - 1) % 2 != 0)
				nr_followers_halfset1 += 1;
		    	if (node->myRandomSubset() == 1)
		    	{
	 			// Divide first half of the images
				divide_equally(mydata.numberOfParticles(1), nr_followers_halfset1, node->rank / 2, my_first_particle_id, my_last_particle_id);
			}
			else
			{
				// Divide second half of the images
				divide_equally(mydata.numberOfParticles(2), nr_followers_halfset2, node->rank / 2 - 1, my_first_particle_id, my_last_particle_id);
				my_first_particle_id += mydata.numberOfParticles(1);
				my_last_particle_id += mydata.numberOfParticles(1);
			}
		}
		else
		{
			int nr_followers = (node->size - 1);
			divide_equally(mydata.numberOfParticles(), nr_followers, node->rank - 1, my_first_particle_id, my_last_particle_id);
		}
	}

	// Now copy particle stacks to scratch if needed
	// --cache_dir takes priority over --scratch_dir
	// Cache init already done in read(); skip if cacheMode is set
	if (fn_cache != "" && !do_preread_images && !mydata.cacheMode)
	{
		char cwdBuf[4096];
		std::string projectRoot;
		if (node->isLeader())
		{
			if (::getcwd(cwdBuf, sizeof(cwdBuf)) != NULL)
				projectRoot = cwdBuf;
			else
				projectRoot = fn_out;
		}

		// Broadcast project root
		char projectRootBuf[4096];
		memset(projectRootBuf, 0, sizeof(projectRootBuf));
		if (node->isLeader())
			strncpy(projectRootBuf, projectRoot.c_str(), sizeof(projectRootBuf) - 1);
		MPI_Bcast(projectRootBuf, sizeof(projectRootBuf), MPI_CHAR, 0, MPI_COMM_WORLD);
		projectRoot = projectRootBuf;

		char proc_name[MPI_MAX_PROCESSOR_NAME];
		int name_len;
		MPI_Get_processor_name(proc_name, &name_len);
		std::string node_name = std::string(proc_name, name_len);
		std::string cache_label = node_name + ":" + fn_cache;

		if (verb > 0 && node->isLeader())
			std::cout << " Using cache directory: " << cache_label << std::endl;

		// Leader discovers source jobs and broadcasts
		int nrSources = 0;
		char sourceJobsBuf[4096];
		memset(sourceJobsBuf, 0, sizeof(sourceJobsBuf));
		if (node->isLeader())
		{
			std::vector<FileName> srcJobs = CacheManager::findSourceJobs(mydata);
			nrSources = (int)srcJobs.size();
			size_t pos = 0;
			for (int i = 0; i < nrSources && pos < sizeof(sourceJobsBuf) - 1; i++)
			{
				if (i > 0) sourceJobsBuf[pos++] = '\n';
				for (size_t c = 0; c < srcJobs[i].length() && pos < sizeof(sourceJobsBuf) - 1; c++)
					sourceJobsBuf[pos++] = srcJobs[i][c];
			}
			sourceJobsBuf[pos] = '\0';
		}
		MPI_Bcast(&nrSources, 1, MPI_INT, 0, MPI_COMM_WORLD);
		MPI_Bcast(sourceJobsBuf, sizeof(sourceJobsBuf), MPI_CHAR, 0, MPI_COMM_WORLD);

		// Deserialize source jobs on all ranks
		std::vector<FileName> sourceJobs;
		{
			std::string buf(sourceJobsBuf);
			size_t start = 0, end;
			while ((end = buf.find('\n', start)) != std::string::npos)
			{
				sourceJobs.push_back(buf.substr(start, end - start));
				start = end + 1;
			}
			if (start < buf.length())
				sourceJobs.push_back(buf.substr(start));
		}

		CacheManager cm;
		cm.setCacheDir(fn_cache);
		cm.setRegistryDir(projectRoot);

		if (!sourceJobs.empty())
		{
			if (verb > 0 && node->isLeader())
			{
				std::cout << " Found " << sourceJobs.size() << " source job(s):";
				for (size_t si = 0; si < sourceJobs.size(); si++)
					std::cout << " " << sourceJobs[si];
				std::cout << std::endl;
			}

			// Group stacks by source job directory
			std::map<FileName, std::vector<FileName> > stacksBySource;
			for (long int p = 0; p < mydata.numberOfParticles(); p++)
			{
				long int imgno;
				FileName fn_stack;
				mydata.particles[p].name.decompose(imgno, fn_stack);
				FileName dirPart = fn_stack.beforeLastOf("/");
				if (dirPart == fn_stack)
					dirPart = ".";
				stacksBySource[dirPart].push_back(fn_stack);
			}

			std::map<FileName, std::vector<FileName> > uniqueStacksBySource;
			for (std::map<FileName, std::vector<FileName> >::const_iterator it = stacksBySource.begin();
			     it != stacksBySource.end(); ++it)
			{
				std::set<FileName> uniq(it->second.begin(), it->second.end());
				uniqueStacksBySource[it->first] = std::vector<FileName>(uniq.begin(), uniq.end());
			}

			// Process each source job
			std::map<FileName, std::string> keyForSource;
			for (size_t si = 0; si < sourceJobs.size(); si++)
			{
				const FileName &srcDir = sourceJobs[si];
				std::string cacheKey = cm.computeKey(projectRoot, srcDir);
				keyForSource[srcDir] = cacheKey;
				std::vector<FileName> &relPaths = uniqueStacksBySource[srcDir];

				if (verb > 0 && node->isLeader())
					std::cout << " Source job: " << srcDir << "  key=" << cacheKey << std::endl;

				if (!cm.isCached(cacheKey, relPaths))
				{
					if (node->isLeader())
						cm.acquireLock(cacheKey);
					MPI_Barrier(MPI_COMM_WORLD);

					if (!cm.isCached(cacheKey, relPaths))
					{
					int copyVerb = (node->rank == 1) ? ori_verb : 0;
						// Rank 1 does the copy; all others wait
						if (node->rank == 1)
						{
							cm.populateCache(cacheKey, relPaths, projectRoot, copyVerb, cache_copy_threads);
						}
						MPI_Barrier(MPI_COMM_WORLD);
					}
					else
					{
						if (verb > 0 && node->isLeader())
							std::cout << "  Reusing cache " << cacheKey
								  << " (" << node_name << ":" << cm.getCacheDirForKey(cacheKey)
								  << ") — cached by another process" << std::endl;
					}

					MPI_Barrier(MPI_COMM_WORLD);
					if (node->isLeader())
					{
						cm.touchRegistry(cacheKey, srcDir, (int)mydata.numberOfParticles(),
								 mydata.numberOfOpticsGroups(), projectRoot);
						cm.evictIfFull();
						cm.releaseLock(cacheKey);
					}
				}
				else
				{
					if (verb > 0 && node->isLeader())
						std::cout << "  Reusing cache " << cacheKey
							  << " (" << node_name << ":" << cm.getCacheDirForKey(cacheKey) << ")" << std::endl;
					if (node->isLeader())
						cm.touchRegistry(cacheKey, srcDir, -1, -1, projectRoot);
				}
				MPI_Barrier(MPI_COMM_WORLD);
			}

			// All ranks rewrite particle names to point to cache
			mydata.cacheMode = true;
			mydata.cacheCopyThreads = cache_copy_threads;
			for (long int p = 0; p < mydata.numberOfParticles(); p++)
			{
				long int imgno;
				FileName fn_stack;
				mydata.particles[p].name.decompose(imgno, fn_stack);
				FileName dirPart = fn_stack.beforeLastOf("/");
				if (dirPart == fn_stack)
					dirPart = ".";
				std::string cacheKey = keyForSource[dirPart];
				FileName cachePath = cm.getCachePathForKey(cacheKey, fn_stack);
				mydata.particles[p].name.compose(imgno, cachePath);
			}

			if (verb > 0 && node->isLeader())
				std::cout << " " << node_name << ": Rewrote " << mydata.numberOfParticles()
					  << " particle names to point to cache." << std::endl;
		}

		keep_scratch = true;
	}
	else if (fn_scratch != "" && !do_preread_images)
	{
		mydata.setScratchDirectory(fn_scratch, do_reuse_scratch, verb);

		if (!do_reuse_scratch)
		{
			bool also_do_ctfimage = (mymodel.data_dim == 3 && do_ctf_correction);
			if (do_parallel_disc_io)
			{
				FileName fn_lock = mydata.initialiseScratchLock(fn_scratch, fn_out);
				bool need_to_copy = false;
				for (int inode = 0; inode < node->size; inode++)
				{
					if (inode == 0)
						need_to_copy = false;
					if (inode > 0 && inode == node->rank)
						need_to_copy = mydata.prepareScratchDirectory(fn_scratch, fn_lock);
					MPI_Barrier(MPI_COMM_WORLD);
				}

				int myverb = (node->rank == 1) ? ori_verb : 0;
				if (need_to_copy)
					mydata.copyParticlesToScratch(myverb, true, also_do_ctfimage, keep_free_scratch_Gb);

				MPI_Barrier(MPI_COMM_WORLD);
				if (!need_to_copy)
				{
					mydata.setScratchDirectory(fn_scratch, true, verb);
					keep_scratch=true;
				}
			}
			else
			{
				if (node->isLeader())
				{
					mydata.prepareScratchDirectory(fn_scratch);
					mydata.copyParticlesToScratch(1, true, also_do_ctfimage, keep_free_scratch_Gb);
				}
				else
				{
					mydata.copyParticlesToScratch(0, false, also_do_ctfimage, keep_free_scratch_Gb);
				}
			}
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if(!do_split_random_halves)
	{
		if(!node->isLeader())
		{
			/* Set up a bool-array with reference responsibilities for each rank. That is;
			 * if(PPrefRank[i]==true)  //on this rank
			 * 		(set up reference vol and MPI_Bcast)
			 * else()
			 * 		(prepare to receive from MPI_Bcast)
			 */
			mymodel.PPrefRank.assign(mymodel.PPref.size(),true);

			for(int i=0; i<mymodel.PPref.size(); i++)
				mymodel.PPrefRank[i] = ((i)%(node->size-1) == node->rank-1);
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
//#define DEBUG_WORKLOAD
#ifdef DEBUG_WORKLOAD
	std::cerr << " node->rank= " << node->rank << " my_first_particle_id= " << my_first_particle_id << " my_last_particle_id= " << my_last_particle_id << std::endl;
#endif
}

void MlOptimiserMpi::expectation()
{
#ifdef TIMING
	timer.tic(TIMING_EXP_1);
#endif
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::expectation: Entering " << std::endl;
#endif

	MultidimArray<long int> first_last_nr_images(8);
	int first_follower = 1;
	// Use maximum of 100 particles for 3D and 10 particles for 2D estimations
	int n_trials_acc = (mymodel.ref_dim==3 && (mymodel.data_dim != 3|| mydata.is_tomo) ) ? 100 : 10;
	n_trials_acc = XMIPP_MIN(n_trials_acc, mydata.numberOfParticles());
	MPI_Status status;

	const bool exp_tm_on = getenv("RELION_ITER_TIMING") != NULL;
	auto exp_tm_last = std::chrono::steady_clock::now();
	auto exp_tm = [&](const char *what)
	{
		if (!exp_tm_on) return;
		auto now = std::chrono::steady_clock::now();
		fprintf(stderr, "MPI_TIMING it%d rank%d exp_%s ms %.0f\n", iter, node->rank, what, 1e3 * std::chrono::duration<double>(now - exp_tm_last).count());
		exp_tm_last = now;
	};
	// Allow parallel FFTW execution
	relionFftwPlanThreads(nr_threads);

	// Initialise some stuff
	// A. Update current size (may have been changed to ori_size in autoAdjustAngularSampling) and resolution pointers
	updateImageSizeAndResolutionPointers();
	setupPrepAhead();

	// B. Set the PPref Fourier transforms, initialise wsum_model, etc.
	// The leader only holds metadata, it does not set up the wsum_model (to save memory)
#ifdef TIMING
	timer.tic(TIMING_EXP_1a);
#endif
	if (!node->isLeader())
	{
		MlOptimiser::expectationSetup();

		mydata.MDimg.clear();

#if !defined(__APPLE__)
		malloc_trim(0);
#endif
	}
	exp_tm("setup");

	MPI_Barrier(MPI_COMM_WORLD);
	exp_tm("setup_barrier");
#ifdef TIMING
	timer.toc(TIMING_EXP_1a);
#endif

	if(!do_split_random_halves)
	{
		if (!node->isLeader())
		{
			for(int i=0; i<mymodel.PPref.size(); i++)
			{
				/* NOTE: the first follower has rank 0 on the follower communicator node->followerC,
				 *       that's why we don't have to add 1, like this;
				 *       int sender = (i)%(node->size - 1)+1 ;
				 */

				int sender = (i)%(node->size - 1); // which rank did the heavy lifting? -> sender of information
				{
#ifdef MPI_DEBUG
					std::cout << "relion_MPI_Bcast debug: rank = " << node->rank << " i = " << i << " MULTIDIM_SIZE(mymodel.PPref[i].data) = " << MULTIDIM_SIZE(mymodel.PPref[i].data) << " sender = " << sender << " followerC = " << node->followerC << std::endl;
#endif
					// Communicating over all followers means we don't have to allocate on the leader.
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.PPref[i].data),
					                       MULTIDIM_SIZE(mymodel.PPref[0].data), MY_MPI_COMPLEX, sender, node->followerC);
					// For multibody refinement with overlapping bodies, there may be more PPrefs than bodies!
					if (i < mymodel.nr_classes * mymodel.nr_bodies)
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.tau2_class[i]),
						                       MULTIDIM_SIZE(mymodel.tau2_class[0]), MY_MPI_DOUBLE, sender, node->followerC);
				}
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
	exp_tm("ppref_bcast");
#ifdef DEBUG
	if(node->rank==2)
	{
		for(int i=0; i<mymodel.PPref.size(); i++)
		{
			FileName fn_tmp;
			fn_tmp.compose("PPref_", i,"dat");
			std::ofstream f;
			f.open(fn_tmp.c_str());
			for (unsigned long j = 0; j < mymodel.PPref[i].data.nzyxdim; j++)
				f << mymodel.PPref[i].data.data[j].real << std::endl;
			f.close();
		}
	}
#endif

#ifdef TIMING
	timer.toc(TIMING_EXP_1);
	timer.tic(TIMING_EXP_2);
#endif
	// C. Calculate expected angular errors
	// Skip for maxCC
	// Skip if not doing alignment
	// During gradient refinement only do this every 10 iterations
	if (!((iter==1 && do_firstiter_cc) || do_always_cc) && !(do_skip_align && do_skip_rotate || do_only_sample_tilt) &&
       (do_auto_refine || !do_grad || iter % 10 == 0 || iter == nr_iter || iter <= 1))
		calculateExpectedAngularErrors(0, n_trials_acc - 1);
	exp_tm("accuracy");

#ifdef TIMING
		timer.toc(TIMING_EXP_2);
		timer.tic(TIMING_EXP_3);
#endif
	applyCoarseEarly(node->rank == 1);

	// D. Update the angular sampling (all nodes except leader)
	if (!do_grad && !node->isLeader() && ( (do_auto_refine || do_auto_sampling) && iter > 1 || (mymodel.nr_classes > 1 && allow_coarser_samplings) ))
		updateAngularSampling(node->rank == 1);

	// D. Update the angular sampling (all nodes except leader) for gradient refinement, only once every 10 iters
	if (do_grad && ( (do_auto_refine || do_auto_sampling) && iter > 1 && iter % 10 == 0 ))
		updateAngularSamplingGrad(0, n_trials_acc - 1, node->rank == 1);

	// The leader needs to know about the updated parameters from updateAngularSampling
	node->relion_MPI_Bcast(&auto_subset_size_order, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&grad_suspended_finer_sampling_iter, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&grad_suspended_local_searches_iter, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&has_fine_enough_angular_sampling, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_resol_gain, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_large_hidden_variable_changes, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_classes, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_offsets, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_orientations, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	if (mymodel.nr_bodies > 1)
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			node->relion_MPI_Bcast(&mymodel.keep_fixed_bodies[ibody], 1, MPI_INT, first_follower, MPI_COMM_WORLD);

	// Feb15,2016 - Shaoda - copy the following variables to the leader
	if ( (do_helical_refine) && (!(helicalSigmaDistanceAngst() < 0.)) )
	{
		node->relion_MPI_Bcast(&sampling.healpix_order, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_rot, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_tilt, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_psi, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_offset, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.orientational_prior_mode, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	}

	// For multi-body refinement: check if all bodies are fixed. If so, don't loop over all particles, but just return
	if (mymodel.nr_bodies > 1)
	{
		int all_fixed = 1;
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			all_fixed *= mymodel.keep_fixed_bodies[ibody];
		if (all_fixed > 0)
			return;
	}

	// E. All nodes, except the leader, check memory and precalculate AB-matrices for on-the-fly shifts
	if (!node->isLeader())
	{
		// Check whether everything fits into memory
		int myverb = (node->rank == first_follower) ? 1 : 0;
		MlOptimiser::expectationSetupCheckMemory(myverb);

	}
	// Follower 1 sends has_converged to everyone else (in particular the leader needs it!)
	node->relion_MPI_Bcast(&has_converged, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&do_join_random_halves, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
#ifdef TIMING
	timer.toc(TIMING_EXP_3);
	timer.tic(TIMING_EXP_4);
	timer.tic(TIMING_EXP_4a);
#endif

	// Wait until expected angular errors have been calculated
	MPI_Barrier(MPI_COMM_WORLD);
#ifdef TIMING
	timer.toc(TIMING_EXP_4a);
#endif

	// Initialise per-class orientation tracking on the leader (followers were initialised in expectationSetup)
	if (node->isLeader() && needPerClassMetadata())
		exp_per_class_metadata_.initZeros(mydata.numberOfParticles(), mymodel.nr_classes * METADATA_NR_CLASS_PARAMS);

	// Now perform real expectation step in parallel, use an on-demand leader-follower system
#define JOB_FIRST (first_last_nr_images(0))
#define JOB_LAST  (first_last_nr_images(1))
#define JOB_NIMG  (first_last_nr_images(2))
#define JOB_LEN_FN_IMG  (first_last_nr_images(3))
#define JOB_LEN_FN_CTF  (first_last_nr_images(4))
#define JOB_LEN_FN_RECIMG  (first_last_nr_images(5))
#define JOB_NEXT_FIRST  (first_last_nr_images(6)) // the pool reserved for the follower's next request (-1: none)
#define JOB_NEXT_LAST   (first_last_nr_images(7))
#define JOB_NPAR  (JOB_LAST - JOB_FIRST + 1)

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	/************************************************************************/
	//GPU memory setup

	std::vector<size_t> allocationSizes;
	MPI_Barrier(MPI_COMM_WORLD);

	if (do_gpu && ! node->isLeader())
	{
		for (int i = 0; i < gpuDevices.size(); i ++)
		{
#ifdef TIMING
		timer.tic(TIMING_EXP_4b);
#endif
			MlDeviceBundle *b = new MlDeviceBundle(this);
			b->setDevice(gpuDevices[i]);
			b->setupFixedSizedObjects();
			accDataBundles.push_back((void*)b);
#ifdef TIMING
		timer.toc(TIMING_EXP_4b);
#endif
		}

		std::vector<unsigned> threadcountOnDevice(accDataBundles.size(),0);

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i ++)
		{
			std::stringstream didSs;
			didSs << "RRr" << node->rank << "t" << i;
			MlOptimiserAccGPU *b = new MlOptimiserAccGPU(this, (MlDeviceBundle*) accDataBundles[gpuOptimiserDeviceMap[i]],didSs.str().c_str());
			b->resetData();
			gpuOptimisers.push_back((void*)b);
			threadcountOnDevice[gpuOptimiserDeviceMap[i]] ++;
		}

		int devCount;
		HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
		HANDLE_ERROR(accGPUDeviceSynchronize());

		for (int i = 0; i < accDataBundles.size(); i ++)
		{
			if(((MlDeviceBundle*)accDataBundles[i])->device_id >= devCount || ((MlDeviceBundle*)accDataBundles[i])->device_id < 0 )
			{
				//std::cerr << " using device_id=" << ((MlDeviceBundle*)accDataBundles[i])->device_id << " (device no. " << ((MlDeviceBundle*)accDataBundles[i])->device_id+1 << ") which is not within the available device range" << devCount << std::endl;
				CRITICAL(ERR_GPUID);
			}
			else
				HANDLE_ERROR(accGPUSetDevice(((MlDeviceBundle*)accDataBundles[i])->device_id));

			size_t free, total, allocationSize;
			HANDLE_ERROR(accGPUMemGetInfo( &free, &total ));

			free = (float) free / (float)gpuDeviceShares[i];
			size_t required_free = requested_free_gpu_memory + GPU_THREAD_MEMORY_OVERHEAD_MB*1000*1000*threadcountOnDevice[i];

			if (free < required_free)
			{
				printf("WARNING: Ignoring required free GPU memory amount of %zu MB, due to space insufficiency.\n", required_free/1000000);
				#ifdef _CUDA_ENABLED
					allocationSize = (double)free *0.7;
				#elif defined _HIP_ENABLED
					allocationSize = (double)free *0.7;
				#endif
			}
			else
			{
				#ifdef _CUDA_ENABLED	
					allocationSize = free - required_free;
				#elif defined _HIP_ENABLED
					allocationSize = free - required_free;
					// allocationSize = (double)free *0.5;
					// #ifdef DEBUG_HIP
					// 	printf("WARNING: due to 296623 ticket, use 50%% of free GPU memory as allocationSize %zu MB.\n", allocationSize/1000000);
					// #else
					// 	printf("WARNING: Using 50%% of free GPU memory as allocationSize %zu MB.\n", allocationSize/1000000);
					// #endif
				#endif
			}

			if (allocationSize < 200000000)
				printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", allocationSize/1000000);

#ifdef PRINT_GPU_MEM_INFO
			printf("INFO: Projector model size %dx%dx%d\n", (int)mymodel.PPref[0].data.xdim, (int)mymodel.PPref[0].data.ydim, (int)mymodel.PPref[0].data.zdim );
			printf("INFO: Free memory for Custom Allocator of device bundle %d of rank %d is %d MB\n", i, node->rank, (int) ( ((float)allocationSize)/1000000.0 ) );
#endif
			allocationSizes.push_back(allocationSize);
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if (do_gpu && ! node->isLeader())
	{
		for (int i = 0; i < accDataBundles.size(); i ++)
		{
			((MlDeviceBundle*)accDataBundles[i])->rank_shared_count = gpuDeviceShares[i];
			((MlDeviceBundle*)accDataBundles[i])->setupTunableSizedObjects(allocationSizes[i]);
		}
	}
#endif // _CUDA_ENABLED or _HIP_ENABLED
#ifdef _SYCL_ENABLED
	if (do_sycl && ! node->isLeader())
	{
		char* pEnvStream = std::getenv("relionSyclUseStream");
		std::string strStream = (pEnvStream == nullptr) ? "0" : pEnvStream;
		std::transform(strStream.begin(), strStream.end(), strStream.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		const bool isStream = (strStream == "1" || strStream == "on") ? true : false;

		for (int i = 0; i < gpuDevices.size(); i++)
		{
			accDataBundles.push_back((void*)(new MlSyclDataBundle(syclDeviceList[gpuDevices[i]])));
			((MlSyclDataBundle*)accDataBundles[i])->setup(this);
		}

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i++)
		{
			MlOptimiserSYCL *b = new MlOptimiserSYCL(this, (MlSyclDataBundle*)accDataBundles[gpuOptimiserDeviceMap[i]], isStream, "sycl_optimiser");
			b->resetData();
			b->threadID = i;
			gpuOptimisers.push_back((void*)b);
		}
	}
#endif
#ifdef ALTCPU
	/************************************************************************/
	//CPU memory setup
	if (do_cpu  && ! node->isLeader())
	{
		unsigned nr_classes = mymodel.PPref.size();
		// Allocate Array of complex arrays for this class
		if (posix_memalign((void **)&mdlClassComplex, MEM_ALIGN, nr_classes * sizeof (std::complex<XFLOAT> *)))
			CRITICAL(RAMERR);

		// Set up XFLOAT complex array shared by all threads for each class
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			int mdlX = mymodel.PPref[iclass].data.xdim;
			int mdlY = mymodel.PPref[iclass].data.ydim;
			int mdlZ = mymodel.PPref[iclass].data.zdim;
			size_t mdlXYZ;
			if(mdlZ == 0)
				mdlXYZ = (size_t)mdlX*(size_t)mdlY;
			else
				mdlXYZ = (size_t)mdlX*(size_t)mdlY*(size_t)mdlZ;

			try
			{
				mdlClassComplex[iclass] = new std::complex<XFLOAT>[mdlXYZ];
			}
			catch (std::bad_alloc& ba)
			{
				CRITICAL(RAMERR);
			}

			std::complex<XFLOAT> *pData = mdlClassComplex[iclass];

			// Copy results into complex number array
			for (size_t i = 0; i < mdlXYZ; i ++)
			{
				std::complex<XFLOAT> arrayval(
					(XFLOAT) mymodel.PPref[iclass].data.data[i].real,
					(XFLOAT) mymodel.PPref[iclass].data.data[i].imag
				);
				pData[i] = arrayval;
			}
		}

		MlDataBundle *b = new MlDataBundle();
		b->setup(this);
		accDataBundles.push_back((void*)b);
	}  // do_cpu
#endif // ALTCPU
	/************************************************************************/

	// Single-threaded FFTW execution for code inside parallel processing loop
	relionFftwPlanThreads(1);

#ifdef TIMING
	timer.toc(TIMING_EXP_4);
#endif
	long int my_nr_particles = (subset_size > 0) ? subset_size : mydata.numberOfParticles();
	if (node->isLeader())
	{
#ifdef TIMING
		timer.tic(TIMING_EXP_5);
#endif
		try
		{
			long int progress_bar_step_size = XMIPP_MAX(1, my_nr_particles / 60);
			long int prev_barstep = 0;
			long int my_first_particle = 0.;
			long int my_last_particle = my_nr_particles - 1;
			long int my_first_particle_halfset1 = 0;
			long int my_last_particle_halfset1 = mydata.numberOfParticles(1) - 1;
			long int my_first_particle_halfset2 = mydata.numberOfParticles(1);
			long int my_last_particle_halfset2 = mydata.numberOfParticles() - 1;

			if (subset_size > 0)
			{
				my_last_particle_halfset1 = my_nr_particles;
				my_last_particle_halfset2 = mydata.numberOfParticles(1) + my_nr_particles;

			}

			if (verb > 0)
			{
				if (do_grad)
				{
					std::cout << " Gradient optimisation iteration " << iter;
					if (!do_auto_refine)
						std::cout << " of " << nr_iter;
					if (my_nr_particles < mydata.numberOfParticles())
						std::cout << " with " << my_nr_particles << " particles";
					std::cout << " (Step size " << (float) ( (int) (grad_current_stepsize * 100 + .5) ) / 100 << ")";
				}
				else
				{
					std::cout << " Expectation iteration " << iter;
					if (!do_auto_refine)
						std::cout << " of " << nr_iter;
					if (my_nr_particles < mydata.numberOfParticles())
						std::cout << " (with " << my_nr_particles << " particles)";
				}
				std::cout << std::endl;
				init_progress_bar(my_nr_particles);
			}

			// Leader distributes all packages of SomeParticles
			int nr_followers_done = 0;
			int random_halfset = 0;
			long int nr_particles_done = 0;
			std::vector<long int> reserved_first, reserved_last;   // per follower: the pool reserved for its next request
			const bool mpi_reserve = !(getenv("RELION_MPI_RESERVE") != NULL && atoi(getenv("RELION_MPI_RESERVE")) == 0);
			// An idle follower may take a pool reserved for a busy one (RELION_MPI_STEAL=0: never)
			const bool mpi_steal = !(getenv("RELION_MPI_STEAL") != NULL && atoi(getenv("RELION_MPI_STEAL")) == 0);
			auto leader_now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
			std::vector<double> job_start(node->size, 0.);   // per follower: when it was handed its current job
			double job_time_sum = 0.;
			long int nr_jobs_timed = 0, nr_steals = 0;
			long int nr_particles_done_halfset1 = 0;
			long int nr_particles_done_halfset2 = 0;


			// SHWS10052021: reduce frequency of abort check 10-fold
			long int icheck= 0;
			while (nr_followers_done < node->size - 1)
			{

				if (icheck%10 == 0)
				{
					if (pipeline_control_check_abort_job()) MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
				}
				icheck++;

				// Receive a job request from a follower
				node->relion_MPI_Recv(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, MPI_ANY_SOURCE, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
				// Which follower sent this request?
				int this_follower = status.MPI_SOURCE;

//#define DEBUG_MPIEXP2
#ifdef DEBUG_MPIEXP2
				std::cerr << " MASTER RECEIVING from follower= " << this_follower<< " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST
						<< " JOB_NIMG= "<<JOB_NIMG<< " JOB_NPAR= "<<JOB_NPAR<< std::endl;
#endif
				// The first time a follower reports it only asks for input, but does not send output of a previous processing task. In that case JOB_NIMG==0
				// Otherwise, the leader needs to receive and handle the updated metadata from the followers
				if (JOB_NIMG > 0)
				{
					job_time_sum += leader_now() - job_start[this_follower];
					nr_jobs_timed++;
					int nr_class_params = needPerClassMetadata() ? mymodel.nr_classes * METADATA_NR_CLASS_PARAMS : 0;
					exp_metadata.resize(JOB_NIMG, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS + nr_class_params);
					node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, this_follower, MPITAG_METADATA, MPI_COMM_WORLD, status);

					// The leader monitors the changes in the optimal orientations and classes
					monitorHiddenVariableChanges(JOB_FIRST, JOB_LAST);

					// The leader then updates the mydata.MDimg table
					MlOptimiser::setMetaDataSubset(JOB_FIRST, JOB_LAST);
					if (verb > 0 && nr_particles_done - prev_barstep> progress_bar_step_size)
					{
						prev_barstep = nr_particles_done;
						if (subset_size > 0 && do_split_random_halves)
							progress_bar(nr_particles_done/2);
						else
							progress_bar(nr_particles_done + JOB_NPAR);
					}
				}

				// The job: the pool reserved for this follower with its last job, else the next free pool of its half set.
				// Then the next free pool is reserved for it, so that it can read those images while it works on this
				// one (RELION_MPI_RESERVE=0: no reservations). Pools still go to whichever follower asks first.
				random_halfset = do_split_random_halves ? ((this_follower % 2 == 1) ? 1 : 2) : 0;
				auto takeFree = [&](long int &f, long int &l)
				{
					long int &done = (random_halfset == 1) ? nr_particles_done_halfset1 : (random_halfset == 2) ? nr_particles_done_halfset2 : nr_particles_done;
					const long int todo = (random_halfset == 1) ? my_last_particle_halfset1 - my_first_particle_halfset1 + 1 :
					                      (random_halfset == 2) ? my_last_particle_halfset2 - my_first_particle_halfset2 + 1 : my_last_particle - my_first_particle + 1;
					if (done >= todo) return false;
					f = (random_halfset == 2) ? mydata.numberOfParticles(1) + done : done;
					l = XMIPP_MIN((random_halfset == 1) ? my_last_particle_halfset1 : (random_halfset == 2) ? my_last_particle_halfset2 : my_last_particle,
					              f + nr_pool - 1);
					done += l - f + 1;
					if (random_halfset != 0) nr_particles_done += l - f + 1;
					return true;
				};
				if ((long int) reserved_first.size() < node->size)
				{
					reserved_first.assign(node->size, -1);
					reserved_last.assign(node->size, -1);
				}
				long int job_first = -1, job_last = -1;
				if (reserved_first[this_follower] >= 0)
				{
					job_first = reserved_first[this_follower];
					job_last = reserved_last[this_follower];
				}
				else if (!takeFree(job_first, job_last))
				{
					job_first = -1;
					// No free pool left: take the reserved pool of the follower of this half set that started its
					// current job last, if it is less than half way through it (an average job). Its owner has not
					// started that pool (it gets it only with its next request), so each pool is still done once;
					// this follower reads it without read-ahead, which pays only while the owner has a lot left.
					int owner = -1;
					for (int f = 1; mpi_steal && f < node->size; f++)
						if (f != this_follower && reserved_first[f] >= 0 &&
						    (!do_split_random_halves || f % 2 == this_follower % 2) &&
						    (owner < 0 || job_start[f] > job_start[owner]))
							owner = f;
					if (owner > 0 && nr_jobs_timed > 0 &&
					    leader_now() - job_start[owner] < 0.5 * job_time_sum / nr_jobs_timed)
					{
						job_first = reserved_first[owner];
						job_last = reserved_last[owner];
						reserved_first[owner] = reserved_last[owner] = -1;
						nr_steals++;
					}
				}
				reserved_first[this_follower] = reserved_last[this_follower] = -1;
				if (job_first >= 0 && mpi_reserve)
					takeFree(reserved_first[this_follower], reserved_last[this_follower]);
				JOB_FIRST = job_first;
				JOB_LAST = job_last;
				JOB_NEXT_FIRST = reserved_first[this_follower];
				JOB_NEXT_LAST = reserved_last[this_follower];

				// Now send out a new job
				if (job_first >= 0)
				{
					job_start[this_follower] = leader_now();
					MlOptimiser::getMetaAndImageDataSubset(JOB_FIRST, JOB_LAST, !do_parallel_disc_io);
					JOB_NIMG = YSIZE(exp_metadata);
					JOB_LEN_FN_IMG = exp_fn_img.length() + 1; // +1 to include \0 at the end of the string
					JOB_LEN_FN_CTF = exp_fn_ctf.length() + 1;
					JOB_LEN_FN_RECIMG = exp_fn_recimg.length() + 1;
				}
				else
				{
					// There are no more particles in the list
					JOB_FIRST = -1;
					JOB_LAST = -1;
					JOB_NIMG = 0;
					JOB_LEN_FN_IMG = 0;
					JOB_LEN_FN_CTF = 0;
					JOB_LEN_FN_RECIMG = 0;
					JOB_NEXT_FIRST = JOB_NEXT_LAST = -1;
					exp_metadata.clear();
					exp_imagedata.clear();

					// No more particles, this follower is done now
					nr_followers_done++;
				}

				//std::cerr << "subset= " << subset << " half-set= " << random_halfset
				//		<< " nr_subset_particles_done= " << nr_subset_particles_done
				//		<< " nr_particles_todo=" << nr_particles_todo << " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST << std::endl;

#ifdef DEBUG_MPIEXP2
				std::cerr << " MASTER SENDING to follower= " << this_follower<< " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST
								<< " JOB_NIMG= "<<JOB_NIMG<< " JOB_NPAR= "<<JOB_NPAR<< std::endl;
#endif
				node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, this_follower, MPITAG_JOB_REPLY, MPI_COMM_WORLD);

				//806 Leader also sends the required metadata and imagedata for this job
				if (JOB_NIMG > 0)
				{
					node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
					if (do_parallel_disc_io)
					{
						node->relion_MPI_Send((void*)exp_fn_img.c_str(), JOB_LEN_FN_IMG, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
						// Send filenames of images to the followers
						if (JOB_LEN_FN_CTF > 1)
							node->relion_MPI_Send((void*)exp_fn_ctf.c_str(), JOB_LEN_FN_CTF, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
						if (JOB_LEN_FN_RECIMG > 1)
							node->relion_MPI_Send((void*)exp_fn_recimg.c_str(), JOB_LEN_FN_RECIMG, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
					}
					else
					{
						// new in 3.1: first send the image_size of these particles (as no longer necessarily the same as mymodel.ori_size...)
						int my_image_size = mydata.getOpticsNominalImageSize(mydata.getOpticsGroup(JOB_FIRST));
						node->relion_MPI_Send(&my_image_size, 1, MPI_INT, this_follower, MPITAG_IMAGE_SIZE, MPI_COMM_WORLD);

						// Send imagedata to the followers
						node->relion_MPI_Send(MULTIDIM_ARRAY(exp_imagedata), MULTIDIM_SIZE(exp_imagedata), MY_MPI_DOUBLE, this_follower, MPITAG_IMAGE, MPI_COMM_WORLD);
					}
				}

				// (the counts of particles handed out were updated by takeFree)
			}
			if (getenv("RELION_ITER_TIMING") != NULL)
				std::cerr << " MPI: " << nr_steals << " reserved pool(s) handed to an idle follower" << std::endl;
		}
		catch (RelionError XE)
		{
			std::cerr << "leader encountered error: " << XE;
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		}
#ifdef TIMING
		timer.toc(TIMING_EXP_5);
#endif
	}
	else  // if not Leader
	{
#ifdef TIMING
		timer.tic(TIMING_EXP_6);
#endif
		try
		{
			if (halt_all_followers_except_this > 0)
			{
				// Let all followers except this one sleep forever
				if (node->rank != halt_all_followers_except_this)
					while (true)
						sleep(1000);
			}

			// Followers do the real work (The follower does not need to know to which random_halfset he belongs)
			// Start off with an empty job request
			JOB_FIRST = 0;
			JOB_LAST = -1; // So that initial nr_particles (=JOB_LAST-JOB_FIRST+1) is zero!
			JOB_NIMG = 0;
			JOB_LEN_FN_IMG = 0;
			JOB_LEN_FN_CTF = 0;
			JOB_LEN_FN_RECIMG = 0;
			node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);

			const bool fw_timing = getenv("RELION_ITER_TIMING") != NULL;
			double fw_wait_job = 0., fw_recv = 0., fw_work = 0., fw_report = 0.;
			exp_time_serial_s = exp_time_par_s = 0.;
			image_wait_s_ = 0.;
			prefetch_next_first_ = prefetch_next_last_ = -1;
			auto fw_now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
			const double estep_t0 = fw_now();
			// Read the next pool's images in the background while this pool is processed. The leader hands a
			// follower consecutive pools of its half set, so the pool after JOB_LAST is guessed; a wrong guess
			// costs only the wasted read (expectationSomeParticles checks it and gives up on repeated misses)
			// (RELION_MPI_PREFETCH=0 switches this off)
			{
				const char *pe = getenv("RELION_MPI_PREFETCH");
				prefetch_speculative_ = do_prefetch && do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3 && !(pe != NULL && atoi(pe) == 0);
			}
			if (prefetch_speculative_)
			{
				int max_readers = XMIPP_MAX(nr_threads, XMIPP_MIN(32, 4 * nr_threads));   // as in MlOptimiser::expectation
				if (const char *e = getenv("RELION_PREFETCH_THREADS"))
					max_readers = XMIPP_MAX(1, atoi(e));
				prefetch_global_last_ = mydata.numberOfParticles() - 1;
				prefetch_hits_ = prefetch_misses_ = 0;
				prefetcher_ = new AsyncImagePrefetcher(&mydata, max_readers);
			}
			double fw_t = fw_now();
			while (true)
			{
#ifdef TIMING
				timer.tic(TIMING_MPISLAVEWAIT1);
#endif
				//Receive a new bunch of particles
				node->relion_MPI_Recv(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REPLY, MPI_COMM_WORLD, status);
				if (fw_timing) { double t = fw_now(); fw_wait_job += t - fw_t; fw_t = t; }
#ifdef TIMING
				timer.toc(TIMING_MPISLAVEWAIT1);
#endif

				//Check whether I am done
				if (JOB_NIMG <= 0)
				{
#ifdef DEBUG
					std::cerr <<" follower "<< node->rank << " has finished expectation.."<<std::endl;
#endif
					exp_imagedata.clear();
					exp_metadata.clear();
					{
						// the first follower speaks for the others (they read the same way)
						const double estep = fw_now() - estep_t0;
						if (node->rank == 1 && estep > 60. && image_wait_s_ > 0.3 * estep)
							std::cout << readingAdvice(100. * image_wait_s_ / estep) << std::endl;
					}
					if (prefetcher_ != NULL)
					{
						if (fw_timing)
							fprintf(stderr, "MPI_TIMING it%d rank%d prefetch: hits %d misses %d wait %.2f s, pool read %.2f s, readers %d depth %d\n", iter, node->rank,
							        prefetch_hits_, prefetch_misses_, prefetcher_->waitTimeUs() / 1.e6, prefetcher_->poolReadTimeUs() / 1.e6,
							        prefetcher_->readers(), prefetcher_->depth());
						delete prefetcher_;
						prefetcher_ = NULL;
					}
					prefetch_speculative_ = false;
					if (fw_timing)
						fprintf(stderr, "MPI_TIMING it%d rank%d follower_loop s: wait_for_job %.2f recv_job_data %.2f expect_total %.2f (serial_setup_read %.2f threaded %.2f) report %.2f\n",
						        iter, node->rank, fw_wait_job, fw_recv, fw_work, exp_time_serial_s, exp_time_par_s, fw_report);
					break;
				}
				else
				{
#ifdef TIMING
					timer.tic(TIMING_MPISLAVEWAIT2);
#endif
					// Also receive the imagedata and the metadata for these images from the leader
					int nr_class_params = needPerClassMetadata() ? mymodel.nr_classes * METADATA_NR_CLASS_PARAMS : 0;
					exp_metadata.resize(JOB_NIMG, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS + nr_class_params);
					node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);

					// Receive the image filenames or the exp_imagedata
					if (do_parallel_disc_io)
					{
						// Resize the exp_fn_img strings
						char* rec_buf;
						rec_buf = (char *) malloc(JOB_LEN_FN_IMG);
						node->relion_MPI_Recv(rec_buf, JOB_LEN_FN_IMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
						exp_fn_img = rec_buf;
						free(rec_buf);
						if (JOB_LEN_FN_CTF > 1)
						{
							char* rec_buf2;
							rec_buf2 = (char *) malloc(JOB_LEN_FN_CTF);
							node->relion_MPI_Recv(rec_buf2, JOB_LEN_FN_CTF, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
							exp_fn_ctf = rec_buf2;
							free(rec_buf2);
						}
						if (JOB_LEN_FN_RECIMG > 1)
						{
							char* rec_buf3;
							rec_buf3 = (char *) malloc(JOB_LEN_FN_RECIMG);
							node->relion_MPI_Recv(rec_buf3, JOB_LEN_FN_RECIMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
							exp_fn_recimg = rec_buf3;
							free(rec_buf3);
						}
					}
					else
					{
						int mysize;
						node->relion_MPI_Recv(&mysize, 1, MPI_INT, 0, MPITAG_IMAGE_SIZE, MPI_COMM_WORLD, status);
						if (mysize <= 0 || mysize > 10000 || JOB_NIMG <= 0 || JOB_NIMG > 10000)
						{
							REPORT_ERROR("Invalid image size or JOB_NIMG received from leader");
						}
						// resize the exp_imagedata array
						if (mymodel.data_dim == 3)
						{
							if (do_ctf_correction)
							{
								if (has_converged && do_use_reconstruct_images)
									exp_imagedata.resize(3*mysize, mysize, mysize);
								else
									exp_imagedata.resize(2*mysize, mysize, mysize);
							}
							else
							{
								if (has_converged && do_use_reconstruct_images)
									exp_imagedata.resize(2*mysize, mysize, mysize);
								else
									exp_imagedata.resize(mysize, mysize, mysize);
							}
						}
						else
						{
							if (has_converged && do_use_reconstruct_images)
								exp_imagedata.resize(2*JOB_NIMG, mysize, mysize);
							else
								exp_imagedata.resize(JOB_NIMG, mysize, mysize);
						}
						node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_imagedata), MULTIDIM_SIZE(exp_imagedata), MY_MPI_DOUBLE, 0, MPITAG_IMAGE, MPI_COMM_WORLD, status);
					}

					// Now process these images
#ifdef DEBUG_MPIEXP
					std::cerr << " SLAVE EXECUTING node->rank= " << node->rank << " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST << std::endl;
#endif
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT2);
					timer.tic(TIMING_MPISLAVEWORK);
#endif
					if (fw_timing) { double t = fw_now(); fw_recv += t - fw_t; fw_t = t; }
					prefetch_next_first_ = JOB_NEXT_FIRST;
					prefetch_next_last_ = JOB_NEXT_LAST;
					expectationSomeParticles(JOB_FIRST, JOB_LAST);
					if (fw_timing) { double t = fw_now(); fw_work += t - fw_t; fw_t = t; }
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWORK);
					timer.tic(TIMING_MPISLAVEWAIT3);
#endif

					// Report to the leader how many particles I have processed
					node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
					// Also send the metadata belonging to those
					node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD);

#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT3);
#endif
					if (fw_timing) { double t = fw_now(); fw_report += t - fw_t; fw_t = t; }
				}
			}
//		TODO: define MPI_COMM_SLAVES!!!!	MPI_Barrier(node->MPI_COMM_SLAVES);

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
			if (do_gpu)
			{
				for (int i = 0; i < accDataBundles.size(); i ++)
				{
#ifdef TIMING
		timer.tic(TIMING_EXP_7);
#endif
					MlDeviceBundle* b = ((MlDeviceBundle*)accDataBundles[i]);
					b->syncAllBackprojects();
#ifdef _CUDA_ENABLED
					// Spread the per-orientation back-projection sums into the volumes before they are read back
					b->flushBackprojectAccumulator();
#endif
					waitForWsumZeroing();

					for (int j = 0; j < b->projectors.size(); j++)
						b->projectors[j].clear();

					const int nbp = b->backprojectors.size();
					size_t total_vox = 0;
					for (int j = 0; j < nbp; j++)
						total_vox += b->backprojectors[j].mdlXYZ;
					const int nt_post = (nbp > 1 && total_vox >= 262144) ? std::max(1, std::min(nr_threads, nbp)) : 1;
					const int nt_inner = (nt_post == 1) ? std::max(1, nr_threads) : 1;
					#pragma omp parallel for schedule(dynamic, 1) num_threads(nt_post) if(nt_post > 1)
					for (int j = 0; j < nbp; j++)
					{
						if (nt_post > 1) b->bindThreadToDevice();
						b->backprojectors[j].addMdlDataToHost(
								wsum_model.BPref[j].data.data,
								wsum_model.BPref[j].weight.data,
								nt_inner);
						b->backprojectors[j].clear();
					}

					for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
						b->coarseProjectionPlans[j].clear();
#ifdef TIMING
		timer.toc(TIMING_EXP_7);
#endif
				}
#ifdef TIMING
		timer.tic(TIMING_EXP_8);
#endif
				for (int i = 0; i < gpuOptimisers.size(); i ++)
					delete (MlOptimiserAccGPU*) gpuOptimisers[i];

				gpuOptimisers.clear();


				for (int i = 0; i < accDataBundles.size(); i ++)
				{

					((MlDeviceBundle*)accDataBundles[i])->allocator->syncReadyEvents();
					((MlDeviceBundle*)accDataBundles[i])->allocator->freeReadyAllocs();

#if defined DEBUG_CUDA || defined DEBUG_HIP
					if (((MlDeviceBundle*) accDataBundles[i])->allocator->getNumberOfAllocs() != 0)
					{
						printf("DEBUG_ERROR: Non-zero allocation count encountered in custom allocator between iterations.\n");
						((MlDeviceBundle*) accDataBundles[i])->allocator->printState();
						fflush(stdout);
						CRITICAL(ERR_CANZ);
					}
#endif
				}

				for (int i = 0; i < accDataBundles.size(); i ++)
					delete (MlDeviceBundle*) accDataBundles[i];

				accDataBundles.clear();
#ifdef TIMING
		timer.toc(TIMING_EXP_8);
#endif
			}
#endif // DEBUG_CUDA or DEBUG_HIP
#ifdef _SYCL_ENABLED
			/************************************************************************/
			if (do_sycl)
			{
				for (int i = 0; i < accDataBundles.size(); i++)
				{
					MlSyclDataBundle *b = (MlSyclDataBundle*)accDataBundles[i];
					b->syncAllBackprojects();

					for (int j = 0; j < b->projectors.size(); j++)
						b->projectors[j].clear();

					for (int j = 0; j < b->backprojectors.size(); j++)
					{
						unsigned long s = wsum_model.BPref[j].data.nzyxdim;
						deviceStream_t stream = b->backprojectors[j].stream;
						XFLOAT *reals = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
						XFLOAT *imags = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
						XFLOAT *weights = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));

						b->backprojectors[j].getMdlData(reals, imags, weights);

						for (unsigned long n = 0; n < s; n++)
						{
							wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
							wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
							wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
						}

						stream->syclFree(reals);
						stream->syclFree(imags);
						stream->syclFree(weights);

						b->backprojectors[j].clear();
					}

					for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
						b->coarseProjectionPlans[j].clear();
				}

				for (int i = 0; i < gpuOptimisers.size(); i++)
					delete (MlOptimiserSYCL*)gpuOptimisers[i];

				gpuOptimisers.clear();

				for (int i = 0; i < accDataBundles.size(); i++)
					delete (MlSyclDataBundle*)accDataBundles[i];

				accDataBundles.clear();
			}
#endif
#ifdef ALTCPU
			if (do_cpu)
			{
				MlDataBundle* b = (MlDataBundle*) accDataBundles[0];

#ifdef DEBUG
				std::cerr << "Faux thread id: " << b->thread_id << std::endl;
#endif

				for (int j = 0; j < b->projectors.size(); j++)
					b->projectors[j].clear();

				for (int j = 0; j < b->backprojectors.size(); j++)
				{
					unsigned long s = wsum_model.BPref[j].data.nzyxdim;
					XFLOAT *reals = NULL;
					XFLOAT *imags = NULL;
					XFLOAT *weights = NULL;

					b->backprojectors[j].getMdlDataPtrs(reals, imags, weights);

					for (unsigned long n = 0; n < s; n++)
					{
						wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
						wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
						wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
					}

					b->backprojectors[j].clear();
				}

				for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
					b->coarseProjectionPlans[j].clear();

				delete b;
				accDataBundles.clear();

				// Now clean up
				unsigned nr_classes = mymodel.nr_classes;
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					delete [] mdlClassComplex[iclass];
				}
				free(mdlClassComplex);

				tbbCpuOptimiser.clear();
			}
#endif  // ALTCPU
		}
		catch (RelionError XE)
		{
			std::cerr << "follower "<< node->rank << " encountered error: " << XE;
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		}
#ifdef TIMING
		timer.toc(TIMING_EXP_6);
#endif
	}  // Follower node

	// Allow parallel FFTW execution to continue now that we are outside the parallel
	// portion of expectation
	relionFftwPlanThreads(nr_threads);

	waitForWsumZeroing();

	// Just make sure the temporary arrays are empty...
	exp_imagedata.clear();
	exp_metadata.clear();

	if (verb > 0)
	{
		progress_bar(my_nr_particles);
	}

	// Filament context: gather every segment's scores and visited mask to the leader,
	// solve the per-filament hidden Markov priors on the leader, and broadcast only
	// `filctx_logprior` so every rank sees identical HMM priors during the E-step.
	if (needFilamentLoglik())
	{
		if (node->isLeader()) // the leader does not score particles (and must not add last iteration's scores)
		{
			filctx_loglik.assign((size_t)mydata.numberOfParticles() * mymodel.nr_classes, 0.f);
			filctx_visited.assign((size_t)mydata.numberOfParticles(), 0);
		}
		const long int chunk = 1L << 26;
		const long int n = (long int)filctx_loglik.size();
		for (long int off = 0; off < n; off += chunk)
			MPI_Reduce(node->isLeader() ? MPI_IN_PLACE : &filctx_loglik[off], &filctx_loglik[off],
			           (int)std::min(chunk, n - off), MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
		const long int nv = (long int)filctx_visited.size();
		for (long int off = 0; off < nv; off += chunk)
			MPI_Reduce(node->isLeader() ? MPI_IN_PLACE : &filctx_visited[off], &filctx_visited[off],
			           (int)std::min(chunk, nv - off), MPI_UNSIGNED_CHAR, MPI_MAX, 0, MPI_COMM_WORLD);
		if (filctx_opt.mode != filctx::OFF)
		{
			if (node->isLeader())
				updateFilamentContext();
			int have_prior = (node->isLeader() && !filctx_logprior.empty()) ? 1 : 0;
			MPI_Bcast(&have_prior, 1, MPI_INT, 0, MPI_COMM_WORLD);
			if (have_prior)
			{
				filctx_logprior.resize((size_t)mydata.numberOfParticles() * mymodel.nr_classes);
				const long int np = (long int)filctx_logprior.size();
				for (long int off = 0; off < np; off += chunk)
					MPI_Bcast(&filctx_logprior[off], (int)std::min(chunk, np - off), MPI_FLOAT, 0, MPI_COMM_WORLD);
			}
			else
				filctx_logprior.clear();
		}
	}

	// If requested, enforce that all segments from the same filament have the same class
	// Only the leader has the full MDimg; broadcast the updated classes to followers
	if (node->isLeader())
		enforceFilamentConsistency();

#ifdef TIMING
	// Measure how long I have to wait for the rest
	timer.tic(TIMING_MPIWAIT);
	node->barrierWait();
	timer.toc(TIMING_MPIWAIT);
#endif

	// Wait until expected angular errors have been calculated
	MPI_Barrier(MPI_COMM_WORLD);

	// All followers reset the size of their projector to zero to save memory
	if (!node->isLeader() && !keepProjectorHostData())
	{
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			mymodel.PPref[iclass].initialiseData(0);
	}


#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::expectation: done" << std::endl;
#endif
}

void MlOptimiserMpi::combineAllWeightedSumsViaFile()
{

#ifdef TIMING
	timer.tic(TIMING_MPICOMBINEDISC);
#endif
	MultidimArray<RFLOAT> Mpack;
	FileName fn_pack;

	int nr_halfsets = (do_split_random_halves) ? 2 : 1;

	// Only need to combine if there are more than one followers per subset!
	if ((node->size - 1)/nr_halfsets > 1)
	{
		// A. First all followers pack up their wsum_model (this is done simultaneously)
		if (!node->isLeader())
		{
			wsum_model.pack(Mpack); // use negative piece and nr_pieces to only make a single Mpack, i.e. do not split into multiple pieces
		}

		// B. All followers write their Mpack to disc. Do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				Mpack.writeBinary(fn_pack);
				//std::cerr << "Rank "<< node->rank <<" has written: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// C. First follower of each subset reads all other followers' Mpack; sum; and write sum to disc
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int first_follower = 1; first_follower <= nr_halfsets; first_follower++)
		{
			if (node->rank == first_follower)
			{
				for (int other_follower = first_follower + nr_halfsets; other_follower < node->size; other_follower+= nr_halfsets )
				{
					fn_pack.compose(fn_out+"_rank", other_follower, "tmp");
					Mpack.readBinaryAndSum(fn_pack);
					//std::cerr << "Follower "<<node->rank<<" has read "<<fn_pack<< " sum= "<<Mpack.sum() << std::endl;
				}
				// After adding all Mpacks together: write the sum to disc
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				Mpack.writeBinary(fn_pack);
				//std::cerr << "Follower "<<node->rank<<" is writing total SUM in "<<fn_pack << std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// D. All other followers read the summed Mpack from their first_follower
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = nr_halfsets + 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				// Find out who is the first follower in this subset
				int first_follower;
				if (!do_split_random_halves)
					first_follower = 1;
				else
					first_follower = (this_follower % 2 == 1) ? 1 : 2;

				// Read the corresponding Mpack (which now contains the sum of all Mpacks)
				fn_pack.compose(fn_out+"_rank", first_follower, "tmp");
				Mpack.readBinary(fn_pack);
				//std::cerr << "Rank "<< node->rank <<" has read: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// E. All followers delete their own temporary file
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				remove((fn_pack).c_str());
				//std::cerr << "Rank "<< node->rank <<" has deleted: "<<fn_pack << std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}

		// F. Finally all followers unpack Msum into their wsum_model (do this simultaneously)
		if (!node->isLeader())
			wsum_model.unpack(Mpack);

	} // end if ((node->size - 1)/nr_halfsets > 1)
#ifdef TIMING
	timer.toc(TIMING_MPICOMBINEDISC);
#endif

}

void MlOptimiserMpi::combineAllWeightedSums()
{
#ifdef TIMING
	timer.tic(TIMING_MPICOMBINENETW);
#endif

	// Pack all weighted sums in Mpack
	MultidimArray<RFLOAT> Mpack, Msum;
	MPI_Status status;

	// First follower manually sums over all other followers of it's subset
	// And then sends results back to all those followers
	// When splitting the data into two random halves, perform two passes: one for each subset
	int nr_halfsets = (do_split_random_halves) ? 2 : 1;
#ifdef DEBUG
	std::cerr << " starting combineAllWeightedSums..." << std::endl;
#endif
	// Only combine weighted sums if there are more than one followers per subset!
	if ((node->size - 1)/nr_halfsets > 1)
	{
#ifdef USE_MPI_COLLECTIVE
		if (!node->isLeader())
		{
			// First all followers pack up their wsum_model
			wsum_model.pack(Mpack);
			Msum.initZeros(Mpack);

			if (do_split_random_halves)
				node->relion_MPI_Allreduce(MULTIDIM_ARRAY(Mpack), MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM, node->splitC);
			else
				node->relion_MPI_Allreduce(MULTIDIM_ARRAY(Mpack), MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM, node->followerC);
 #ifdef DEBUG
			if (node->rank == 1) std::cerr << " MPI_Allreduce MULTIDIM_SIZE(Mpack)= "<< MULTIDIM_SIZE(Mpack) << std::endl;
 #endif

			Mpack.clear();
			wsum_model.unpack(Msum);
		}
#else
		const bool use_allreduce = gpuswitch::on("RELION_MPI_ALLREDUCE");
		// Loop over possibly multiple instances of Mpack of maximum size
		int piece = 0;
		int nr_pieces = 1;
		while (piece < nr_pieces)
		{
			// All nodes except those who will reset nr_pieces piece will pass while loop in next pass
			nr_pieces = 0;

			if (use_allreduce)
			{
				if (!node->isLeader())
				{
					wsum_model.pack(Mpack, piece, nr_pieces);
					node->relion_MPI_Allreduce_inplace(
							MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM,
							do_split_random_halves ? node->splitC : node->followerC);
					wsum_model.unpack(Mpack, piece - 1);
					Mpack.clear();
				}
				continue;
			}

			// First all followers pack up their wsum_model
			if (!node->isLeader())
			{
				wsum_model.pack(Mpack, piece, nr_pieces);
				// The first follower(s) set Msum equal to Mpack, the others initialise to zero
				if (node->rank <= nr_halfsets)
					Msum = Mpack;
				else
					Msum.initZeros(Mpack);
			}


			// Loop through all followers: each follower sends its Msum to the next follower for its subset.
			// Each next follower sums its own Mpack to the received Msum and sends it on to the next follower
			for (int this_follower = 1; this_follower < node->size; this_follower++ )
			{
				// Find out who is the first follower in this subset
				int first_follower;
				if (!do_split_random_halves)
					first_follower = 1;
				else
					first_follower = (this_follower % 2 == 1) ? 1 : 2;

				// Find out who is the next follower in this subset
				int other_follower = this_follower + nr_halfsets;

				if (other_follower < node->size)
				{
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " AA SEND node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == other_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " AA RECV node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						// Add my own Mpack to send onwards in the next step
						Msum += Mpack;
					}
				}
				else
				{
					// Now this_follower has reached the last follower, which passes the final Msum to the first one (i.e. first_follower)
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " BB SEND node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " first_follower= "<<first_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, first_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == first_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " BB RECV node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " first_follower= "<<first_follower << std::endl;
#endif
					}
				}
			} // end for this_follower

			// Now loop through all followers again to pass around the Msum
			for (int this_follower = 1; this_follower < node->size; this_follower++ )
			{
				// Find out who is the next follower in this subset
				int other_follower = this_follower + nr_halfsets;

				// Do not send to the last follower, because it already had its Msum from the cycle above, therefore subtract nr_halfsets from node->size
				if (other_follower < node->size - nr_halfsets)
				{
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " CC SEND node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == other_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " CC RECV node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
					}
				}
			} // end for this_follower


			// Finally all followers unpack Msum into their wsum_model
			if (!node->isLeader())
			{
				// Subtract 1 from piece because it was incremented already...
				wsum_model.unpack(Msum, piece - 1);
			}


		} // end for piece

		MPI_Barrier(MPI_COMM_WORLD);
#endif
	}

#ifdef TIMING
	timer.toc(TIMING_MPICOMBINENETW);
#endif
}

void MlOptimiserMpi::combineWeightedSumsTwoRandomHalvesViaFile()
{
	// Just sum the weighted halves from follower 1 and follower 2 and Bcast to everyone else
	if (!do_split_random_halves)
		REPORT_ERROR("MlOptimiserMpi::combineWeightedSumsTwoRandomHalvesViaFile BUG: you cannot combineWeightedSumsTwoRandomHalves if you have not split random halves");

	MultidimArray<RFLOAT> Mpack;
	FileName fn_pack = fn_out + ".tmp";

	// Everyone packs up his wsum_model (simultaneously)
	// The followers from 3 and onwards also need this in order to have the correct Mpack size to be able to read in the summed Mpack
	if (!node->isLeader())
		wsum_model.pack(Mpack);

	// Rank 2 writes it Mpack to file
	if (node->rank == 2)
	{
		Mpack.writeBinary(fn_pack);
		//std::cerr << "Rank "<< node->rank <<" has written: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
	}

	// Wait until rank2 is ready
	MPI_Barrier(MPI_COMM_WORLD);

	// Now rank1 reads the file of rank2 and adds it to its own Mpack and (over)write the sum to disc
	if (node->rank == 1)
	{
		Mpack.readBinaryAndSum(fn_pack);
		Mpack.writeBinary(fn_pack);
	}

	// Now all followers read the sum and unpack
	// Do this sequentially in order not to have very heavy disc I/O
	for (int this_follower = 2; this_follower < node->size; this_follower++)
	{
		if (node->rank == this_follower)
			Mpack.readBinary(fn_pack);
		if (!do_parallel_disc_io)
			MPI_Barrier(MPI_COMM_WORLD);
	}

	// in case we're doing do_parallel_disc_io
	MPI_Barrier(MPI_COMM_WORLD);

	// Remove temporary file
	if (node->rank == 1)
		remove(fn_pack.c_str());

	// Then everyone except the leader unpacks
	if (!node->isLeader())
		wsum_model.unpack(Mpack);
}

void MlOptimiserMpi::combineWeightedSumsTwoRandomHalves()
{
	// Just sum the weighted halves from follower 1 and follower 2 and Bcast to everyone else
	if (!do_split_random_halves)
		REPORT_ERROR("MlOptimiserMpi::combineWeightedSumsTwoRandomHalves BUG: you cannot combineWeightedSumsTwoRandomHalves if you have not split random halves");

	MultidimArray<RFLOAT> Mpack, Msum;
	MPI_Status status;

#ifdef USE_MPI_COLLECTIVE
	// The leader does not have a wsum_model!
	if (!node->isLeader())
	{
		if (node->rank == 1)
		{
			if (verb > 0) std::cout << " Combining two random halves ..."<< std::endl;
			wsum_model.pack(Mpack);
			Msum.resize(wsum_model.getPackSize());
			node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, 2, MPITAG_PACK, MPI_COMM_WORLD, status);
			Mpack += Msum;
			Msum.clear();
		}
		else if (node->rank == 2)
		{
			wsum_model.pack(Mpack);
			node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD);
		}
		else
			Mpack.resize(wsum_model.getPackSize());

		// rank one sends Mpack to everyone else
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 0, node->followerC);

		// Everyone unpacks the new Mpack
		wsum_model.unpack(Mpack);
	}
#else
	const bool jt_on = getenv("RELION_ITER_TIMING") != NULL;
	double jt_last = MPI_Wtime();
	double jt_pack = 0., jt_comm = 0., jt_sum = 0., jt_unpack = 0.;
	auto jt_now = [&]() { return MPI_Wtime(); };
	auto jt_lap = [&](const char *what)
	{
		if (!jt_on) return;
		double t = MPI_Wtime();
		fprintf(stderr, "MPI_TIMING it%d rank%d join_lap %s ms %.0f\n", iter, node->rank, what, 1e3 * (t - jt_last));
		jt_last = t;
	};
	int piece = 0;
	int nr_pieces = 1;
	long int pack_size;
	while (piece < nr_pieces)
	{
		// All nodes except those who will reset nr_pieces will pass while next time
		nr_pieces = 0;

		if (node->rank == 2)
		{
			double t0 = jt_now();
			wsum_model.pack(Mpack, piece, nr_pieces, false); // do not clear the model!
			double t1 = jt_now();
			node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD);
			Mpack.clear();
			jt_pack += t1 - t0; jt_comm += jt_now() - t1;
		}
		else if (node->rank == 1)
		{
			if (verb > 0) std::cout << " Combining two random halves ..."<< std::endl;
			double t0 = jt_now();
			wsum_model.pack(Mpack, piece, nr_pieces);
			Msum.initZeros(Mpack);
			double t1 = jt_now();
			node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, 2, MPITAG_PACK, MPI_COMM_WORLD, status);
			double t2 = jt_now();
			Msum += Mpack;
			double t3 = jt_now();
			// Unpack the sum (subtract 1 from piece because it was incremented already...)
			wsum_model.unpack(Msum, piece - 1);
			Msum.clear();
			Mpack.clear();
			jt_pack += t1 - t0; jt_comm += t2 - t1; jt_sum += t3 - t2; jt_unpack += jt_now() - t3;
		}
	}

	jt_lap("gather_sum");
	if (jt_on) fprintf(stderr, "MPI_TIMING it%d rank%d join_gather pack %.0f comm %.0f sum %.0f unpack %.0f ms\n", iter, node->rank, 1e3*jt_pack, 1e3*jt_comm, 1e3*jt_sum, 1e3*jt_unpack);
	jt_pack = jt_comm = jt_sum = jt_unpack = 0.;
	// Now follower 1 has the sum of the two halves
	MPI_Barrier(MPI_COMM_WORLD);
	jt_lap("gather_barrier");

	// With two followers, rank 2 only reads back its own unregularised half when auto-refine has
	// converged, which overwrites BPref, so the summed BPref need not be sent back to it (and
	// rank 1 keeps its sum as it is). On unless RELION_JOIN_SKIP_BPREF=0.
	const bool skip_bpref = gpuswitch::on("RELION_JOIN_SKIP_BPREF") && node->size == 3 && do_auto_refine && has_converged &&
			do_join_random_halves && !do_grad && !do_external_reconstruct && !do_blush && mymodel.nr_bodies == 1;
	if (!node->isLeader())
		wsum_model.pack_skip_bpref = skip_bpref;
	if (skip_bpref && verb > 0 && jt_on)
		std::cerr << " Join: the summed back-projection arrays are not sent back to rank 2 (RELION_JOIN_SKIP_BPREF)" << std::endl;

	// Bcast to everyone
	const bool use_coll_bcast = gpuswitch::on("RELION_MPI_ALLREDUCE");
	piece = 0;
	nr_pieces = 1;
	while (piece < nr_pieces)
	{

		// All nodes except those who will reset nr_pieces will pass while next time
		nr_pieces = 0;

		// The leader does not have a wsum_model!
		if (!node->isLeader())
		{
			// Let's have everyone repack their Mpack, so we know the size etc
			double t0 = jt_now();
			wsum_model.pack(Mpack, piece, nr_pieces);
			double t1 = jt_now();
			jt_pack += t1 - t0;

			// rank one sends Mpack to everyone else
			if (use_coll_bcast && node->size > 3)
			{
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 0, node->followerC);
			}
			else if (node->rank == 1)
			{
				for (int other_follower = 2; other_follower < node->size; other_follower++)
					node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
			}
			else
			{
				node->relion_MPI_Recv(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD, status);
			}

			double t2 = jt_now();
			jt_comm += t2 - t1;
			// Everyone unpacks the new Mpack
			wsum_model.unpack(Mpack, piece - 1);
			Mpack.clear();
			jt_unpack += jt_now() - t2;
		}
	}
	wsum_model.pack_skip_bpref = false;
	if (jt_on) fprintf(stderr, "MPI_TIMING it%d rank%d join_scatter pack %.0f comm %.0f unpack %.0f ms\n", iter, node->rank, 1e3*jt_pack, 1e3*jt_comm, 1e3*jt_unpack);
	jt_lap("scatter_sum");
#endif
}

void MlOptimiserMpi::maximization()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::maximization: Entering " << std::endl;
#endif

#ifdef TIMING
	timer.tic(TIMING_RECONS);
#endif

	// For multi-body refinement: check if all bodies are fixed. If so, just return
	if (mymodel.nr_bodies > 1)
	{
		int all_fixed = 1;
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			all_fixed *= mymodel.keep_fixed_bodies[ibody];
		if (all_fixed > 0)
			return;
	}

	if (verb > 0)
	{
        if (do_blush && skip_spectral_trailing)
            std::cout << " Maximization (using Blush regularization without spectral trailing)..." << std::endl;
        else if (do_blush)
            std::cout << " Maximization (with Blush regularization)..." << std::endl;
        else
            std::cout << " Maximization..." << std::endl;
		init_progress_bar(mymodel.nr_classes);
	}

	const bool mt_on = getenv("RELION_ITER_TIMING") != NULL;
	double mt_last = MPI_Wtime();
	auto mt_lap = [&](const char *what)
	{
		if (!mt_on) return;
		double t = MPI_Wtime();
		fprintf(stderr, "MPI_TIMING it%d rank%d max_lap %s ms %.0f\n", iter, node->rank, what, 1e3 * (t - mt_last));
		mt_last = t;
	};
	RFLOAT helical_twist_half1, helical_rise_half1, helical_twist_half2, helical_rise_half2;
	helical_twist_half1 = helical_twist_half2 = helical_twist_initial;
	helical_rise_half1 = helical_rise_half2 = helical_rise_initial;

	if (do_grad)
	{
		if (do_split_random_halves)
			maximizationGradientParametersRandomHalves();
		else
		{
			maximizationSyncGradientParameters();
			maximizationGradientParameters();
		}
	}

    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    MultidimArray<RFLOAT> avgctf2;
    bool do_correct_tau2_by_avgctf2 = setAverageCTF2(avgctf2);

	// First reconstruct all classes in parallel
	gpurec::ScopedReconstructCache gpu_rec_cache(gpurec::requested() && gpurec::gpuRequested() && mymodel.ref_dim == 3);
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			RCTIC(timer,RCT_1);
			// either ibody or iclass can be larger than 0, never 2 at the same time!
			int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

			if (wsum_model.pdf_class[iclass] > 0.)
			{
				// Parallelise: each MPI-node has a different reference
				int reconstruct_rank1;
				if (do_split_random_halves)
					reconstruct_rank1 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 1;
				else
					reconstruct_rank1 = ith_recons % (node->size - 1) + 1;

				if (node->rank == reconstruct_rank1)
				{

					if ((wsum_model.BPref[ith_recons].weight).sum() > XMIPP_EQUAL_ACCURACY)
					{

						MultidimArray<RFLOAT> Iref_old;

						(wsum_model.BPref[ith_recons]).updateSSNRarrays(mymodel.tau2_fudge_factor,
								mymodel.tau2_class[ith_recons],
								mymodel.sigma2_class[ith_recons],
								mymodel.data_vs_prior_class[ith_recons],
								mymodel.fourier_coverage_class[ith_recons],
								mymodel.fsc_halves_class[ibody],
                                avgctf2,
								do_split_random_halves,
								(do_join_random_halves || do_always_join_random_halves),
                                do_correct_tau2_by_avgctf2);

						if (do_external_reconstruct || do_blush)
						{
							FileName fn_ext_root;
							if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
							else fn_ext_root = fn_out;
							if (do_split_random_halves && !do_join_random_halves) fn_ext_root += "_half1";
							if (mymodel.nr_bodies > 1) fn_ext_root.compose(fn_ext_root+"_body", ibody+1, "", 3);
							else fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
							(wsum_model.BPref[ith_recons]).externalReconstruct(mymodel.Iref[ith_recons],
									fn_ext_root,
									mymodel.fsc_halves_class[ith_recons],
									mymodel.tau2_class[ith_recons],
									mymodel.sigma2_class[ith_recons],
									mymodel.data_vs_prior_class[ith_recons],
									mymodel.pixel_size,
									particle_diameter,
									(do_join_random_halves || do_always_join_random_halves),
									do_blush,
									blush_args,
									mymodel.tau2_fudge_factor,
									node->rank==1); // only first followers is verbose
						}
						else
						{
							if(do_grad)
							{
								(wsum_model.BPref[ith_recons]).reconstructGrad(
										mymodel.Iref[ith_recons],
										mymodel.fsc_halves_class[ith_recons],
										grad_current_stepsize,
										mymodel.tau2_fudge_factor,
										mymodel.getPixelFromResolution(1./grad_min_resol),
										do_split_random_halves,
										node->rank==1);
							}
							else
							{
								(wsum_model.BPref[ith_recons]).reconstruct(
										mymodel.Iref[ith_recons],
										gradient_refine ? 0: gridding_nr_iter,
										do_map,
										mymodel.tau2_class[ith_recons],
										mymodel.tau2_fudge_factor,
										wsum_model.pdf_class[iclass],
										minres_map,
										false);
							}
						}
					}

					mt_lap("h1_reconstruct");
					// Apply the body mask
					if (mymodel.nr_bodies > 1)
					{
						// 19may2015 translate the reconstruction back to its C.O.M.
						selfTranslate(mymodel.Iref[ibody], mymodel.com_bodies[ibody], DONT_WRAP);

//#define DEBUG_BODIES_SPI
#ifdef DEBUG_BODIES_SPI
						// Also write out unmasked body reconstruction
						FileName fn_tmp;
						fn_tmp.compose(fn_out + "_unmasked_half1_body", ibody+1,"spi");
						Image<RFLOAT> Itmp;
						Itmp()=mymodel.Iref[ibody];
						Itmp.write(fn_tmp);
#endif

					}

					// Apply local symmetry according to a list of masks and their operators
					if ( (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) && (!has_converged) )
						applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);

					// Shaoda Jul26,2015 - Helical symmetry local refinement
					if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) && mymodel.ref_dim != 2)
					{
						RFLOAT rmin, rmax, tmin, tmax, rstep, tstep;
						helicalSearchRange(ith_recons, rmin, rmax, tmin, tmax);
						helicalSearchStep(ith_recons, rstep, tstep);
						localSearchHelicalSymmetry(
								mymodel.Iref[ith_recons],
								mymodel.pixel_size,
								(particle_diameter / 2.),
								(classTubeDiameter(ith_recons, false) / 2.),
								(classTubeDiameter(ith_recons, true) / 2.),
								helical_z_percentage,
								rmin,
								rmax,
								rstep,
								mymodel.helical_rise[ith_recons],
								tmin,
								tmax,
								tstep,
								mymodel.helical_twist[ith_recons],
								NULL,
								rectMaskAlongLength(),
								nr_threads);
					}
					// Sjors & Shaoda Apr 2015 - Apply real space helical symmetry and real space Z axis expansion.
					if ( (do_helical_refine) && (!ignore_helical_symmetry) && (!has_converged) && mymodel.ref_dim != 2)
					{
						imposeHelicalSymmetryInRealSpace(
								mymodel.Iref[ith_recons],
								mymodel.pixel_size,
								(particle_diameter / 2.),
								(classTubeDiameter(ith_recons, false) / 2.),
								(classTubeDiameter(ith_recons, true) / 2.),
								helical_z_percentage,
								mymodel.helical_rise[ith_recons],
								mymodel.helical_twist[ith_recons],
								width_mask_edge,
								rectMaskAlongLength(),
								nr_threads,
								helical_cylindrical_mask);
					}
					helical_rise_half1 = mymodel.helical_rise[ith_recons];
					helical_twist_half1 = mymodel.helical_twist[ith_recons];

					// Also perform the unregularized reconstruction
					mt_lap("h1_post");
					if (do_auto_refine && has_converged)
						readTemporaryDataAndWeightArraysAndReconstruct(ith_recons, 1);
					mt_lap("h1_unreg");

				}

				// In some cases there is not enough memory to reconstruct two random halves in parallel
				// Therefore the following option exists to perform them sequentially
				if (do_sequential_halves_recons)
					MPI_Barrier(MPI_COMM_WORLD);

				// When splitting the data into two random halves, perform two reconstructions in parallel: one for each subset
				if (do_split_random_halves)
				{
					int reconstruct_rank2 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 2;

					if (node->rank == reconstruct_rank2)
					{
						// Rank 2 does not need to do the joined reconstruction
						if (!do_join_random_halves)
						{
							(wsum_model.BPref[ith_recons]).updateSSNRarrays(mymodel.tau2_fudge_factor,
									mymodel.tau2_class[ith_recons],
									mymodel.sigma2_class[ith_recons],
									mymodel.data_vs_prior_class[ith_recons],
									mymodel.fourier_coverage_class[ith_recons],
									mymodel.fsc_halves_class[ibody],
                                    avgctf2,
									do_split_random_halves,
									(do_join_random_halves || do_always_join_random_halves),
                                    do_correct_tau2_by_avgctf2);

							if (do_external_reconstruct || do_blush)
							{
								FileName fn_ext_root;
								if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
								else fn_ext_root = fn_out;
								if (do_split_random_halves && !do_join_random_halves) fn_ext_root += "_half2";
								if (mymodel.nr_bodies > 1) fn_ext_root.compose(fn_ext_root+"_body", ibody+1, "", 3);
								else fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
								(wsum_model.BPref[ith_recons]).externalReconstruct(mymodel.Iref[ith_recons],
										fn_ext_root,
										mymodel.fsc_halves_class[ith_recons],
										mymodel.tau2_class[ith_recons],
										mymodel.sigma2_class[ith_recons],
										mymodel.data_vs_prior_class[ith_recons],
										mymodel.pixel_size,
										particle_diameter,
										(do_join_random_halves || do_always_join_random_halves),
										do_blush,
										blush_args,
										mymodel.tau2_fudge_factor);
							}
							else
							{
								if(do_grad)
								{
									(wsum_model.BPref[ith_recons]).reconstructGrad(
											mymodel.Iref[ith_recons],
											mymodel.fsc_halves_class[ith_recons],
											grad_current_stepsize,
											mymodel.tau2_fudge_factor,
											mymodel.getPixelFromResolution(1./grad_min_resol),
											do_split_random_halves,
											false);
								}
								else
								{
									(wsum_model.BPref[ith_recons]).reconstruct(mymodel.Iref[ith_recons],
                                            gradient_refine ? 0: gridding_nr_iter,
											do_map,
											mymodel.tau2_class[ith_recons],
											mymodel.tau2_fudge_factor,
											wsum_model.pdf_class[iclass],
											minres_map,
											false);
								}
							}

							mt_lap("h2_reconstruct");
					// Apply the body mask
							if (mymodel.nr_bodies > 1)
							{
								// 19may2015 translate the reconstruction back to its C.O.M.
								selfTranslate(mymodel.Iref[ibody], mymodel.com_bodies[ibody], DONT_WRAP);

#ifdef DEBUG_BODIES_SPI
								FileName fn_tmp;
								fn_tmp.compose(fn_out + "_unmasked_half2_body", ibody+1,"spi");
								Image<RFLOAT> Itmp;
								Itmp()=mymodel.Iref[ibody];
								Itmp.write(fn_tmp);
#endif
							}

							// Apply local symmetry according to a list of masks and their operators
							if ( (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) && (!has_converged) )
								applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);

							// Shaoda Jul26,2015 - Helical symmetry local refinement
							if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) && mymodel.ref_dim != 2 )
							{
								RFLOAT rmin, rmax, tmin, tmax, rstep, tstep;
								helicalSearchRange(ith_recons, rmin, rmax, tmin, tmax);
								helicalSearchStep(ith_recons, rstep, tstep);
								localSearchHelicalSymmetry(
										mymodel.Iref[ith_recons],
										mymodel.pixel_size,
										(particle_diameter / 2.),
										(classTubeDiameter(ith_recons, false) / 2.),
										(classTubeDiameter(ith_recons, true) / 2.),
										helical_z_percentage,
										rmin,
										rmax,
										rstep,
										mymodel.helical_rise[ith_recons],
										tmin,
										tmax,
										tstep,
										mymodel.helical_twist[ith_recons],
										NULL,
										rectMaskAlongLength(),
										nr_threads);
							}
							// Sjors & Shaoda Apr 2015 - Apply real space helical symmetry and real space Z axis expansion.
							if( (do_helical_refine) && (!ignore_helical_symmetry) && (!has_converged) && mymodel.ref_dim != 2 )
							{
								imposeHelicalSymmetryInRealSpace(
										mymodel.Iref[ith_recons],
										mymodel.pixel_size,
										(particle_diameter / 2.),
										(classTubeDiameter(ith_recons, false) / 2.),
										(classTubeDiameter(ith_recons, true) / 2.),
										helical_z_percentage,
										mymodel.helical_rise[ith_recons],
										mymodel.helical_twist[ith_recons],
										width_mask_edge,
										rectMaskAlongLength(),
										nr_threads,
										helical_cylindrical_mask);
							}
						} // end if !do_join_random_halves

                        // Rank 2 still updates the estimated twist and rise
                        helical_rise_half2 = mymodel.helical_rise[ith_recons];
                        helical_twist_half2 = mymodel.helical_twist[ith_recons];

						// But rank 2 always does the unfiltered reconstruction
						mt_lap("h2_post");
						if (do_auto_refine && has_converged)
							readTemporaryDataAndWeightArraysAndReconstruct(ith_recons, 2);
						mt_lap("h2_unreg");

					}
				}

			} // endif pdf_class[iclass] > 0.
			else
			{
				// When not doing SGD, initialise to zero, but when doing SGD just keep the previous reference
				if (!do_grad)
					mymodel.Iref[ith_recons].initZeros();
			}
			RCTOC(timer,RCT_1);
//#define DEBUG_RECONSTRUCT
#ifdef DEBUG_RECONSTRUCT
			MPI_Barrier( MPI_COMM_WORLD);
#endif
		} // end for iclass
	} // end for ibody

#ifdef DEBUG
	std::cerr << "rank= "<<node->rank<<" has reached barrier of reconstruction" << std::endl;
#endif
	mt_lap("recon_end");
	MPI_Barrier(MPI_COMM_WORLD);
	mt_lap("recon_barrier");

#ifdef DEBUG
	std::cerr << "All classes have been reconstructed" << std::endl;
#endif
	RCTIC(timer,RCT_2);
	// Once reconstructed, broadcast new models to all other nodes
	// This cannot be done in the reconstruction loop itself because then it will be executed sequentially
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			// either ibody or iclass can be larger than 0, never 2 at the same time!
			int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

			if (do_split_random_halves)
			{
				if (!do_join_random_halves)
				{
#ifdef USE_MPI_COLLECTIVE
					if (!node->isLeader())
					{
						// first pass halfset1, second pass halfset2
						int reconstruct_rank = 2 * (ith_recons % ((node->size-1)/2)) + node->myRandomSubset();

						// This is MPI rank in splitC communicator(split random halves run)
						int split_rank = node->getSplitRank(reconstruct_rank);

						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						if (do_grad)
						{
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]), MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]), MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						}
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
//						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, split_rank, node->splitC);
					}
#else
					MPI_Status status;
					// Make sure I am sending from the rank where the reconstruction was done (see above) to all other followers of this subset
					// Loop twice through this, as each class was reconstructed by two different followers!!
					int nr_halfsets = 2;
					for (int ihalfset = 1; ihalfset <= nr_halfsets; ihalfset++)
					{
						if (node->myRandomSubset() == ihalfset)
						{
							int reconstruct_rank = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + ihalfset; // first pass halfset1, second pass halfset2
							int my_first_recv = node->myRandomSubset();

							for (int recv_node = my_first_recv; recv_node < node->size; recv_node += nr_halfsets)
							{
								if (node->rank == reconstruct_rank && recv_node != node->rank)
								{
#ifdef DEBUG
									std::cerr << "ihalfset= "<<ihalfset<<" Sending iclass="<<iclass<<" Sending ibody="<<ibody<<" from node "<<reconstruct_rank<<" to node "<<recv_node << std::endl;
#endif
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);

									if (do_grad) {
										node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE,
										                      recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);
										node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE,
										                      recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);
									}

									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_METADATA, MPI_COMM_WORLD);
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_METADATA, MPI_COMM_WORLD);
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_RFLOAT, MPI_COMM_WORLD);
									//node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, recv_node, MPITAG_RANDOMSEED, MPI_COMM_WORLD);
								}
								else if (node->rank != reconstruct_rank && node->rank == recv_node)
								{
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);

									if (do_grad) {
										node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE,
										                      reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);
										node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE,
										                      reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);
									}

									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_METADATA, MPI_COMM_WORLD, status);
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_METADATA, MPI_COMM_WORLD, status);
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_RFLOAT, MPI_COMM_WORLD, status);
									//node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_RANDOMSEED, MPI_COMM_WORLD, status);
#ifdef DEBUG
									std::cerr << "ihalfset= "<<ihalfset<< " Received!!!="<<iclass<<" ibody="<<ibody<<" from node "<<reconstruct_rank<<" at node "<<node->rank<< std::endl;
#endif
								}
							}
						}
					}
#endif
					// No one should continue until we're all here
					MPI_Barrier(MPI_COMM_WORLD);

					// Now all followers have all relevant reconstructions to continue
				}
			}
			else
			{
				int reconstruct_rank = (ith_recons % (node->size - 1) ) + 1;
				// Broadcast the reconstructed references to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]),
						MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				if (do_grad) {
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
					                       MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank,
					                       MPI_COMM_WORLD);
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
					                       MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank,
					                       MPI_COMM_WORLD);
				}
				// Broadcast the data_vs_prior spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast the fourier_coverage spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast the sigma2_class spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast helical rise and twist of this 3D class
				if ( (do_helical_refine) && (!ignore_helical_symmetry) )
				{
					node->relion_MPI_Bcast(&mymodel.helical_rise[iclass], 1, MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
					node->relion_MPI_Bcast(&mymodel.helical_twist[iclass], 1, MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				}
			}

			// Re-set the origin (this may be lost in some cases??)
			mymodel.Iref[ith_recons].setXmippOrigin();
			//if (do_grad)
			//	mymodel.Igrad[ith_recons].setXmippOrigin();

			// Aug05,2015 - Shaoda, helical symmetry refinement, broadcast refined helical parameters
			if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) )
			{
				int reconstruct_rank1;
				if (do_split_random_halves)
					reconstruct_rank1 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 1;
				else
					reconstruct_rank1 = ith_recons % (node->size - 1) + 1;
				node->relion_MPI_Bcast(&helical_twist_half1, 1, MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);
				node->relion_MPI_Bcast(&helical_rise_half1, 1, MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);

				// When splitting the data into two random halves, perform two reconstructions in parallel: one for each subset
				if (do_split_random_halves)
				{
					int reconstruct_rank2 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 2;
					node->relion_MPI_Bcast(&helical_twist_half2, 1, MY_MPI_DOUBLE, reconstruct_rank2, MPI_COMM_WORLD);
					node->relion_MPI_Bcast(&helical_rise_half2, 1, MY_MPI_DOUBLE, reconstruct_rank2, MPI_COMM_WORLD);
				}
			}
		}
	}
	RCTOC(timer,RCT_2);
	mt_lap("model_bcast");
#ifdef TIMING
		timer.toc(TIMING_RECONS);
#endif

	if (node->isLeader())
	{
		RCTIC(timer,RCT_4);
		// The leader also updates the changes in hidden variables
		updateOverallChangesInHiddenVariables();
		RCTOC(timer,RCT_4);
	}
	else
	{
		// Now do the maximisation of all other parameters (and calculate the tau2_class-spectra of the reconstructions
		// The lazy leader never does this: it only handles metadata and does not have the weighted sums
		RCTIC(timer,RCT_3);
		maximizationOtherParameters();
		RCTOC(timer,RCT_3);
	}

	if (node->size > 1 && mymodel.nr_classes > 0)
	{
		node->relion_MPI_Bcast(&mymodel.pdf_class[0], mymodel.nr_classes, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_offset, 1, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
	}

	mt_lap("other_params");
	// The leader broadcasts the changes in hidden variables to all other nodes
	node->relion_MPI_Bcast(&current_changes_optimal_classes, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&current_changes_optimal_orientations, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&current_changes_optimal_offsets, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_large_hidden_variable_changes, 1, MPI_INT, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_classes, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_offsets, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_orientations, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);

	if (verb > 0)
		progress_bar(mymodel.nr_classes);

	if ( (verb > 0) && (do_helical_refine) && (!ignore_helical_symmetry) && mymodel.ref_dim != 2 )
	{
		outputHelicalSymmetryStatus(
				iter,
				helical_rise_initial,
				mymodel.helical_rise_min,
				mymodel.helical_rise_max,
				helical_twist_initial,
				mymodel.helical_twist_min,
				mymodel.helical_twist_max,
				do_helical_symmetry_local_refinement,
				mymodel.helical_rise,
				mymodel.helical_twist,
				helical_rise_half1,
				helical_rise_half2,
				helical_twist_half1,
				helical_twist_half2,
				do_split_random_halves, // TODO: && !join_random_halves ???
				std::cout);
	}
	if ( (do_helical_refine) && (!ignore_helical_symmetry) && (do_split_random_halves))
	{
		mymodel.helical_rise[0] = (helical_rise_half1 + helical_rise_half2) / 2.;
		mymodel.helical_twist[0] = (helical_twist_half1 + helical_twist_half2) / 2.;
	}

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::maximization: done" << std::endl;
#endif
}

void MlOptimiserMpi::maximizationSyncGradientParameters()
{
	MPI_Status status;
	for (int ibody = 0; ibody < wsum_model.BPref.size(); ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray< Complex > data_other_half(wsum_model.BPref[ibody].data);
			MultidimArray< RFLOAT > weight_other_half(wsum_model.BPref[ibody].weight);

			// Fetch the back-projetcion from the other half
			if (node->rank == reconstruct_rank2)
			{
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(data_other_half),
						2*MULTIDIM_SIZE(data_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].weight),
						MULTIDIM_SIZE(wsum_model.BPref[ibody].weight),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(weight_other_half),
						MULTIDIM_SIZE(weight_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
			}
			else if (node->rank == reconstruct_rank1)
			{
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(data_other_half),
						2*MULTIDIM_SIZE(data_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(weight_other_half),
						MULTIDIM_SIZE(weight_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].weight),
						MULTIDIM_SIZE(wsum_model.BPref[ibody].weight),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
			}
			FOR_ALL_ELEMENTS_IN_ARRAY1D(data_other_half)
				DIRECT_A1D_ELEM(wsum_model.BPref[ibody].data, i) =
						DIRECT_A1D_ELEM(wsum_model.BPref[ibody].data, i) + DIRECT_A1D_ELEM(data_other_half, i);
			wsum_model.BPref[ibody].weight = wsum_model.BPref[ibody].weight + weight_other_half;
		}
	}
}

void MlOptimiserMpi::maximizationGradientParametersRandomHalves()
{
	MPI_Status status;
	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray< Complex > other_half(wsum_model.BPref[ibody].data);

			wsum_model.BPref[ibody].reweightGrad();
			wsum_model.BPref[ibody].getFristMoment(
					mymodel.Igrad1[ibody]);

			// Fetch the back-projetcion from the other half
			if (node->rank == reconstruct_rank2)
			{
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(other_half),
						2*MULTIDIM_SIZE(other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
			}
			else if (node->rank == reconstruct_rank1)
			{
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(other_half),
						2*MULTIDIM_SIZE(other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
			}

			wsum_model.BPref[ibody].getSecondMoment(
					mymodel.Igrad2[ibody],
					other_half);

			MultidimArray< Complex > dummy;
			wsum_model.BPref[ibody].applyMomenta(
					mymodel.Igrad1[ibody],
					dummy,
					mymodel.Igrad2[ibody]);
		}
	}
}

void MlOptimiserMpi::joinTwoHalvesAtLowResolution()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::joinTwoHalvesAtLowResolution: Entering " << std::endl;
#endif

	if (!do_split_random_halves)
		REPORT_ERROR("BUG: you should not be in MlOptimiserMpi::joinTwoHalvesAtLowResolution!");

	// Loop over all classes (this will be just one class for now...)
	RFLOAT myres = XMIPP_MAX(low_resol_join_halves, 1./mymodel.current_resolution);
	int lowres_r_max = CEIL(mymodel.ori_size * mymodel.pixel_size / myres);

	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
#ifdef DEBUG
		std::cerr << " ibody= " << ibody << " node->rank= " << node->rank << " mymodel.keep_fixed_bodies[ibody]= " << mymodel.keep_fixed_bodies[ibody] << std::endl;
#endif

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;
#ifdef DEBUG
		std::cerr << " ibody= " << ibody << " node->rank= " << node->rank << " reconstruct_rank1= " << reconstruct_rank1 << " reconstruct_rank2= " << reconstruct_rank2 << std::endl;
#endif

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray<Complex > lowres_data;
			MultidimArray<RFLOAT > lowres_weight;
			wsum_model.BPref[ibody].getLowResDataAndWeight(lowres_data, lowres_weight, lowres_r_max);

			if (node->rank == reconstruct_rank2)
			{
				MPI_Status status;

#ifdef DEBUG
				std::cerr << " RANK2A: node->rank= " << node->rank << std::endl;
				std::cerr << "AAArank=2 lowresdata: "; lowres_data.printShape();
#endif
				// The second follower sends its lowres_data and lowres_weight to the first follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_IMAGE, MPI_COMM_WORLD);
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_RFLOAT, MPI_COMM_WORLD);

				// Now the first follower is calculating the average....
#ifdef DEBUG
				std::cerr << " RANK2B: node->rank= " << node->rank << std::endl;
				std::cerr << "BBBrank=2 lowresdata: "; lowres_data.printShape();
#endif

				// Then the second follower receives the average back from the first follower
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_RFLOAT, MPI_COMM_WORLD, status);


			}
			else if (node->rank == reconstruct_rank1)
			{

#ifdef DEBUG
				std::cerr << " RANK1A: node->rank= " << node->rank << std::endl;
#endif
				std::cout << " Averaging half-reconstructions up to " << myres << " Angstrom resolution to prevent diverging orientations ..." << std::endl;
				std::cout << " Note that only for higher resolutions the FSC-values are according to the gold-standard!" << std::endl;
				MPI_Status status;
				MultidimArray<Complex > lowres_data_half2;
				MultidimArray<RFLOAT > lowres_weight_half2;
				lowres_data_half2.resize(lowres_data);
				lowres_weight_half2.resize(lowres_weight);
#ifdef DEBUG
				std::cerr << "AAArank=1 lowresdata: "; lowres_data.printShape();
				std::cerr << "AAArank=1 lowresdata_half2: "; lowres_data_half2.printShape();
				std::cerr << "RANK1B: node->rank= " << node->rank << std::endl;
#endif
				// The first follower receives the average from the second follower
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_data_half2), 2*MULTIDIM_SIZE(lowres_data_half2), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_weight_half2), MULTIDIM_SIZE(lowres_weight_half2), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_RFLOAT, MPI_COMM_WORLD, status);

				// The first follower calculates the average of the two lowres_data and lowres_weight arrays
#ifdef DEBUG
				std::cerr << "BBBrank=1 lowresdata: "; lowres_data.printShape();
				std::cerr << "BBBrank=1 lowresdata_half2: "; lowres_data_half2.printShape();
#endif
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(lowres_data)
				{
					DIRECT_MULTIDIM_ELEM(lowres_data, n)   += DIRECT_MULTIDIM_ELEM(lowres_data_half2, n) ;
					DIRECT_MULTIDIM_ELEM(lowres_data, n)   /= 2.;
					DIRECT_MULTIDIM_ELEM(lowres_weight, n) += DIRECT_MULTIDIM_ELEM(lowres_weight_half2, n) ;
					DIRECT_MULTIDIM_ELEM(lowres_weight, n) /= 2.;
				}

				// The first follower sends the average lowres_data and lowres_weight also back to the second follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_IMAGE, MPI_COMM_WORLD);
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_RFLOAT, MPI_COMM_WORLD);

			}

			// Now that both followers have the average lowres arrays, set them back into the backprojector
			wsum_model.BPref[ibody].setLowResDataAndWeight(lowres_data, lowres_weight, lowres_r_max);
		}
	}

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::joinTwoHalvesAtLowResolution: done" << std::endl;
#endif
}

void MlOptimiserMpi::alignClassesMpi()
{
	// Same scope as MlOptimiser::alignClasses(): 3D classes of an ordinary run
	if (mymodel.nr_bodies > 1 || do_split_random_halves || mymodel.nr_classes <= 1 || mymodel.ref_dim != 3)
		return;

	const int nr_freedom = classAlignmentFreedom();
	if (nr_freedom == 0)
		return;

	// Every rank holds every class map here (the references are broadcast after the
	// reconstruction), but only the followers keep an up-to-date pdf_class: the leader
	// never runs maximizationOtherParameters. So rank 1 picks the largest class and tells all.
	int iclass_ref = 0;
	if (node->rank == 1)
	{
		RFLOAT max_pdf = mymodel.pdf_class[0];
		for (int iclass = 1; iclass < mymodel.nr_classes; iclass++)
			if (mymodel.pdf_class[iclass] > max_pdf)
			{
				max_pdf = mymodel.pdf_class[iclass];
				iclass_ref = iclass;
			}
	}
	node->relion_MPI_Bcast(&iclass_ref, 1, MPI_INT, 1, MPI_COMM_WORLD);

	if (verb > 0)
		std::cout << " Aligning " << mymodel.nr_classes << " classes to class " << iclass_ref + 1
				<< " (largest) with " << ((nr_freedom == 2) ? "2" : "6") << " DOF ..." << std::endl;

	const RFLOAT maxres = mymodel.current_resolution;
	const int nr_followers = node->size - 1;
	gpurec::ScopedDownsampleCache gpu_ds_cache(gpurec::requested() && gpurec::gpuRequested() && !node->isLeader());
	AlignMapReference prepared_ref;

	// Class i is searched by the follower that reconstructed it; all ranks then get the
	// parameters and apply them to their own copy of the map, so the maps stay identical.
	for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
	{
		if (iclass == iclass_ref) continue;
		// pdf_class is only trustworthy on followers; a class without particles is left alone
		int skip = 0;
		if (node->rank == 1 && do_fix_classes && mymodel.pdf_class[iclass] == 0.)
			skip = 1;
		node->relion_MPI_Bcast(&skip, 1, MPI_INT, 1, MPI_COMM_WORLD);
		if (skip) continue;

		const int owner = (iclass % nr_followers) + 1;
		RFLOAT params[6] = {0., 0., 0., 0., 0., 0.};
		if (node->rank == owner)
		{
			if (!prepared_ref.valid())
				prepared_ref = prepareAlignReference(mymodel.Iref[iclass_ref], mymodel.pixel_size, maxres, nr_threads, false);
			alignCuboidMapToMap(mymodel.Iref[iclass], mymodel.Iref[iclass_ref], nr_freedom,
					mymodel.pixel_size, maxres, 3, 1., 1.,
					params[0], params[1], params[2], params[3], params[4], params[5],
					nr_threads, false, false, &prepared_ref);
		}
		node->relion_MPI_Bcast(params, 6, MY_MPI_DOUBLE, owner, MPI_COMM_WORLD);

		if (verb > 0)
			std::cout << "  Class " << iclass + 1 << " to class " << iclass_ref + 1
					<< ": rot=" << params[0] << " tilt=" << params[1] << " psi=" << params[2]
					<< " dx=" << params[3] << " dy=" << params[4] << " dz=" << params[5] << std::endl;

		applyMapTransformation(mymodel.Iref[iclass], params[0], params[1], params[2],
				params[3], params[4], params[5], mymodel.pixel_size);

		// The leader's metadata is the authoritative copy that is written to the data star file
		if (node->isLeader())
			applyClassAlignmentToParticles(iclass, nr_freedom, params[0], params[1], params[2],
					params[3], params[4], params[5]);
	}
}

int MlOptimiserMpi::alignHalvesFreedom() const
{
	if (!do_split_random_halves || mymodel.nr_classes > 1)
		return 0;

	// alignMapToMap is a 3D search throughout - a 3D Projector, ZYZ Euler angles
	// and 4x4 matrices - so it cannot be pointed at 2D references, where it aborts
	// in applyGeometry with "2D transformation matrix is not 3x3".  Same guard as
	// MlOptimiser::alignClasses().
	if (mymodel.ref_dim != 3)
		return 0;

	// Determine search DOF from symmetry
	int nr_freedom = 6;
	if ((do_helical_refine) && (!ignore_helical_symmetry))
	{
		nr_freedom = 2;
	}
	else if (sampling.fn_sym != "C1" && sampling.fn_sym != "c1")
	{
		SymList SL;
		int pgGroup, pgOrder;
		if (SL.isSymmetryGroup(sampling.fn_sym, pgGroup, pgOrder))
		{
			if (pgGroup == pg_CN && pgOrder >= 2)
				nr_freedom = 2;
			else if (pgGroup != pg_CN && pgGroup != pg_CI && pgGroup != pg_CS)
				nr_freedom = 0; // Dn, T, O, I: skip
		}
	}
	return nr_freedom;
}

bool MlOptimiserMpi::alignHalvesAxial() const
{
	return alignHalvesFreedom() == 2;
}

RFLOAT MlOptimiserMpi::alignHalvesMaxres() const
{
	const RFLOAT current = 1. / mymodel.current_resolution;
	// Helices and Cn: the place along the axis shows only at the axial repeat (4.75 A for amyloids),
	// which the low-resolution join does not tie between the halves
	// and which must stay in view when the resolution estimate falls back because of an offset
	if (do_helical_refine && !ignore_helical_symmetry && helical_rise_initial > 0.)
		return XMIPP_MIN(current, 0.8 * helical_rise_initial);
	if (alignHalvesAxial())
		return current;
	return XMIPP_MAX(low_resol_join_halves, current);
}

// Rank 2 sends its map to rank 1; rank 1 aligns and broadcasts params.  For a cubic map
// the search works on a 64-cube, so each rank reduces its own map (in parallel) and only
// the small cubes travel; the parameters found are the same as for the full-size maps.
void MlOptimiserMpi::alignHalvesExchange(int ibody, int reconstruct_rank1, int reconstruct_rank2, HalvesCubes &cubes)
{
	MPI_Status status;
	// Helices and Cn are searched at full size (see alignHalvesMaxres)
	const int work_size = alignHalvesAxial() ? XSIZE(mymodel.Iref[ibody]) : alignWorkSize(XSIZE(mymodel.Iref[ibody]));
	const bool reduce_first = XSIZE(mymodel.Iref[ibody]) == YSIZE(mymodel.Iref[ibody])
			&& XSIZE(mymodel.Iref[ibody]) == ZSIZE(mymodel.Iref[ibody])
			&& work_size != XSIZE(mymodel.Iref[ibody]);
	cubes.angpix = reduce_first
			? mymodel.pixel_size * XSIZE(mymodel.Iref[ibody]) / work_size
			: mymodel.pixel_size;
	const bool align_timing = getenv("RELION_ALIGN_TIMING") != NULL;
	const double t_align0 = align_timing ? MPI_Wtime() : 0.;
	if (node->rank == reconstruct_rank2)
	{
		MultidimArray<RFLOAT> half2_small;
		if (reduce_first)
		{
			half2_small = mymodel.Iref[ibody];
			reduceMapForAlignment(half2_small);
		}
		if (align_timing)
			fprintf(stderr, "ALIGN_TIMING rank %d reduce %.3f s\n", node->rank, MPI_Wtime() - t_align0);
		const MultidimArray<RFLOAT> &to_send = reduce_first ? half2_small : mymodel.Iref[ibody];
		node->relion_MPI_Send(MULTIDIM_ARRAY(to_send), MULTIDIM_SIZE(to_send),
				MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_IMAGE, MPI_COMM_WORLD);
	}
	else if (node->rank == reconstruct_rank1)
	{
		cubes.half1 = mymodel.Iref[ibody];
		if (reduce_first)
			reduceMapForAlignment(cubes.half1);
		if (align_timing)
			fprintf(stderr, "ALIGN_TIMING rank %d reduce %.3f s\n", node->rank, MPI_Wtime() - t_align0);
		cubes.half2.resize(cubes.half1);
		node->relion_MPI_Recv(MULTIDIM_ARRAY(cubes.half2),
				MULTIDIM_SIZE(cubes.half2),
				MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_IMAGE, MPI_COMM_WORLD, status);
		if (align_timing)
			fprintf(stderr, "ALIGN_TIMING rank %d received at %.3f s\n", node->rank, MPI_Wtime() - t_align0);
	}
}

void MlOptimiserMpi::alignHalvesSearch(int nr_freedom, RFLOAT maxres, const HalvesCubes &cubes, int threads, RFLOAT params[6])
{
	RFLOAT best_rot = 0., best_tilt = 0., best_psi = 0.;
	RFLOAT best_dx = 0., best_dy = 0., best_dz = 0.;
	// alignCuboidMapToMap leaves its inputs as they are when it does not apply the result
	MultidimArray<RFLOAT> half2(cubes.half2);
	// Helices and Cn: full-size maps and a local search only (one step each way, then halved steps)
	const bool helical = alignHalvesAxial();
	alignCuboidMapToMap(half2, cubes.half1, nr_freedom,
			cubes.angpix, maxres,
			helical ? 1 : 3, 1., 1.,
			best_rot, best_tilt, best_psi,
			best_dx, best_dy, best_dz,
			threads, false, helical);
	params[0] = best_rot; params[1] = best_tilt; params[2] = best_psi;
	params[3] = best_dx;  params[4] = best_dy;  params[5] = best_dz;
}

void MlOptimiserMpi::startAlignHalvesAsync()
{
	AlignHalvesJob &job = halves_job_;
	if (!asyncserial::enabled() || job.disabled || job.running)
		return;
	// The followers run with verbosity 0, so the leader reports for them (once)
	if (node->isLeader() && verb > 0 && do_gpu && !wsum_zero_reported_)
	{
		wsum_zero_reported_ = true;
		std::cout << " RELION_ASYNC_SERIAL: on the GPU the weighted sums are zeroed in the background ("
				<< asyncserial::helperThreads(nr_threads) << " threads, lowest priority) while the E-step runs" << std::endl;
	}
	if (!do_split_random_halves || !do_align_halves || mymodel.nr_bodies != 1 || node->size < 3)
		return;
	const int nr_freedom = alignHalvesFreedom();
	// Helices and Cn are aligned after maximization, on the new maps (see iterate())
	if (nr_freedom == 0 || alignHalvesAxial())
		return;
	// Both ranks of the pair run MPI from the background thread
	if (node->thread_level < MPI_THREAD_MULTIPLE)
	{
		job.disabled = true;
		if (verb > 0)
			std::cout << " RELION_ASYNC_SERIAL: this MPI does not grant MPI_THREAD_MULTIPLE, so the half-map alignment stays in its place after the E-step" << std::endl;
		return;
	}
	if (node->isLeader() && verb > 0 && !job.reported)
	{
		job.reported = true;
		std::cout << " RELION_ASYNC_SERIAL: the half-map alignment runs in the background during the E-step ("
				<< asyncserial::helperThreads(nr_threads) << " threads, lowest priority; RELION_ASYNC_SERIAL_THREADS overrides)" << std::endl;
	}
	if (node->rank != 1 && node->rank != 2)
		return;

	job.nr_freedom = nr_freedom;
	job.maxres = alignHalvesMaxres();
	job.exchange_failed = job.search_failed = false;
	job.exchange_error.clear();
	job.cubes = HalvesCubes();
	const int threads = asyncserial::helperThreads(nr_threads);
	const int plan_threads = nr_threads;
	const int rank = node->rank;
	try
	{
		job.start_time = MPI_Wtime();
		job.th = std::thread([this, &job, threads, plan_threads, rank]()
		{
			asyncserial::lowerThreadPriority();
			// Plan FFTs as the code after the E-step would, whatever the E-step has set meanwhile
			relionFftwSetThreadPlanThreads(plan_threads);
			try
			{
				alignHalvesExchange(0, 1, 2, job.cubes);
			}
			catch (std::exception &e)
			{
				job.exchange_failed = true;
				job.exchange_error = e.what();
			}
			catch (...)
			{
				job.exchange_failed = true;
				job.exchange_error = "unknown error";
			}
			if (rank == 1 && !job.exchange_failed)
			{
				try
				{
					alignHalvesSearch(job.nr_freedom, job.maxres, job.cubes, threads, job.params);
				}
				catch (...)
				{
					job.search_failed = true; // alignHalves() redoes it in place
				}
			}
			job.busy_seconds = MPI_Wtime() - job.start_time;
		});
	}
	catch (...)
	{
		// No thread: the search stays in its place after the E-step
		return;
	}
	job.running = true;
}

void MlOptimiserMpi::joinAlignHalvesAsync()
{
	if (halves_job_.running)
	{
		halves_job_.th.join();
		halves_job_.running = false;
	}
}

void MlOptimiserMpi::alignHalves()
{
	const int nr_freedom = alignHalvesFreedom();
	// Not in the last iteration, where the halves are joined: the final map is made from the poses
	// before the alignment, and turning the half-2 poses afterwards wrote poses that do not fit it.
	// (A search started in the background is joined and discarded: ranks 1 and 2 learn that this is
	// the last iteration only from the broadcast in expectationSetup, after the search was started.)
	if (nr_freedom == 0 || do_join_random_halves)
	{
		joinAlignHalvesAsync();
		return;
	}

	RFLOAT maxres = alignHalvesMaxres();

	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ((node->size - 1)/2)) + 1;
		int reconstruct_rank2 = 2 * (ibody % ((node->size - 1)/2)) + 2;

		RFLOAT best_rot = 0., best_tilt = 0., best_psi = 0.;
		RFLOAT best_dx = 0., best_dy = 0., best_dz = 0.;
		RFLOAT params[6] = {0, 0, 0, 0, 0, 0};

		if (halves_job_.running)
		{
			// The search ran beside the E-step: wait for what is left of it
			AlignHalvesJob &job = halves_job_;
			const double t_wait0 = MPI_Wtime();
			joinAlignHalvesAsync();
			const double waited = MPI_Wtime() - t_wait0;
			if (job.exchange_failed)
				REPORT_ERROR("Background exchange of the half-maps for alignment failed: " + job.exchange_error);
			if (node->rank == 1)
			{
				if (job.search_failed)
					alignHalvesSearch(nr_freedom, maxres, job.cubes, nr_threads, job.params);
				for (int i = 0; i < 6; i++)
					params[i] = job.params[i];
			}
			if (getenv("RELION_ITER_TIMING") != NULL || getenv("RELION_ALIGN_TIMING") != NULL)
				fprintf(stderr, "ASYNC_SERIAL it%d rank %d halves_busy %.3f s waited %.3f s\n", iter, node->rank, job.busy_seconds, waited);
			// No gain when the search is waited for in full: stop running it in the background
			if (job.busy_seconds > 0.5 && waited > 0.9 * job.busy_seconds)
			{
				if (++job.no_gain_count >= 2)
				{
					job.disabled = true;
					if (verb > 0)
						std::cout << " RELION_ASYNC_SERIAL: the half-map alignment was waited for in full twice; it stays in its place after the E-step from now on" << std::endl;
				}
			}
			else
				job.no_gain_count = 0;
			job.cubes = HalvesCubes();
		}
		else
		{
			HalvesCubes cubes;
			alignHalvesExchange(ibody, reconstruct_rank1, reconstruct_rank2, cubes);
			if (node->rank == reconstruct_rank1)
				alignHalvesSearch(nr_freedom, maxres, cubes, nr_threads, params);
		}

		// rank 1 is a follower, whose verb is 0: the line is only reachable through RELION_ALIGN_TIMING
		if (node->rank == reconstruct_rank1 && (verb > 0 || getenv("RELION_ALIGN_TIMING") != NULL))
			std::cout << " Aligning half2 to half1: rot=" << params[0]
				<< " tilt=" << params[1] << " psi=" << params[2]
				<< " dx=" << params[3] << " dy=" << params[4] << " dz=" << params[5]
				<< std::endl;

		// Broadcast best params from rank 1 to all
		node->relion_MPI_Bcast(params, 6, MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);
		best_rot = params[0]; best_tilt = params[1]; best_psi = params[2];
		best_dx  = params[3]; best_dy  = params[4]; best_dz  = params[5];

		// The half2 map is moved as well (see moveHalf2Maps). Moving only the particles left the map of
		// this iteration, made from the poses before the move, in the old place: the next search found
		// the same offset again, applied it twice, and the halves kept turning (~0.7 degrees per
		// iteration with nothing to correct).
		halves_move_.resize(6 * mymodel.nr_bodies, 0.);
		for (int i = 0; i < 6; i++)
			halves_move_[6 * ibody + i] = params[i];

		// Adjust the leader's authoritative metadata for half2. Followers receive
		// these updated values when expectation distributes the next set of jobs.
		if (node->isLeader())
		{
			// Determine which particles belong to half2 via random split
			// sorted_idx is ordered by random subset, but the two subsets need
			// not contain exactly the same number of particles.
			long int nr_half1 = mydata.numberOfParticles(1);
			// Only adjust particles past the half1 boundary (half2)
			for (long int part_id_sorted = nr_half1; part_id_sorted < (long int)mydata.sorted_idx.size(); part_id_sorted++)
			{
				long int part_id = mydata.sorted_idx[part_id_sorted];

				applyMapAlignmentToParticle(part_id, nr_freedom,
						best_rot, best_tilt, best_psi, best_dx, best_dy, best_dz);
			}
		}
	}
}

// What alignHalves() found on ranks 1 and 2 is applied to the half2 map on every rank of half2.
void MlOptimiserMpi::moveHalf2Maps()
{
	if (!node->isLeader() && node->rank % 2 == 0)
		for (int ibody = 0; 6 * ibody < (int) halves_move_.size(); ibody++)
		{
			const RFLOAT *p = &halves_move_[6 * ibody];
			applyMapTransformation(mymodel.Iref[ibody], p[0], p[1], p[2], p[3], p[4], p[5], mymodel.pixel_size);
		}
	halves_move_.clear();
}

void MlOptimiserMpi::reportFinalHalvesOffset()
{
	if (!do_split_random_halves || !do_align_halves || !do_auto_refine || !has_converged
			|| mymodel.nr_bodies != 1 || mymodel.nr_classes != 1 || node->size < 3)
		return;
	const int nr_freedom = alignHalvesFreedom();
	if (nr_freedom == 0)
		return;

	// The two maps are written in maximization() by ranks 1 and 2
	MPI_Barrier(MPI_COMM_WORLD);
	RFLOAT params[7] = {0., 0., 0., 0., 0., 0., 0.}; // params[6]: 1 when the search ran
	if (node->rank == 1)
	{
		try
		{
			HalvesCubes maps;
			Image<RFLOAT> img;
			img.read(fn_out + "_half1_class001_unfil.mrc");
			maps.half1 = img();
			img.read(fn_out + "_half2_class001_unfil.mrc");
			maps.half2 = img();
			maps.half1.setXmippOrigin();
			maps.half2.setXmippOrigin();
			maps.angpix = mymodel.pixel_size;
			alignHalvesSearch(nr_freedom, alignHalvesMaxres(), maps, nr_threads, params);
			params[6] = 1.;
		}
		catch (RelionError &e)
		{
			std::cerr << " WARNING: could not measure the offset between the final half maps: " << e.msg << std::endl;
		}
	}
	node->relion_MPI_Bcast(params, 7, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);

	if (node->isLeader() && verb > 0 && params[6] > 0.)
	{
		// How far the offset moves the edge of the mask: rotation about the centre plus the shift
		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(params[0], params[1], params[2], A);
		const RFLOAT cos_angle = XMIPP_MIN(1., XMIPP_MAX(-1., (A(0, 0) + A(1, 1) + A(2, 2) - 1.) / 2.));
		const RFLOAT radius = (particle_diameter > 0.) ? particle_diameter / (2. * mymodel.pixel_size)
				: XSIZE(mymodel.Iref[0]) / 2.;
		const RFLOAT shift = sqrt(params[3] * params[3] + params[4] * params[4] + params[5] * params[5]) / mymodel.pixel_size;
		const RFLOAT edge = 2. * radius * sin(acos(cos_angle) / 2.) + shift;
		std::cout << " Auto-refine: offset of half 2 from half 1 in the final unfiltered half maps (not applied): rot= "
				<< params[0] << " tilt= " << params[1] << " psi= " << params[2] << " dx= " << params[3]
				<< " dy= " << params[4] << " dz= " << params[5] << " A; it moves the edge of the mask by "
				<< edge << " pixels" << std::endl;
		if (edge > 0.25)
			std::cout << " Auto-refine: + more than a quarter pixel: joining the halves after correcting half 2 would sharpen the final map" << std::endl;
	}
}

void MlOptimiserMpi::reconstructUnregularisedMapAndCalculateSolventCorrectedFSC()
{
	if (!do_grad && subset_size > 0)
		REPORT_ERROR("BUG! You cannot do solvent-corrected FSCs and subsets!");

	if (fn_mask == "")
		return;

	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;
		if (mymodel.ref_dim == 3 && (node->rank == reconstruct_rank1 || (do_split_random_halves && node->rank == reconstruct_rank2) ) )
		{
			Image<RFLOAT> Iunreg;
			MultidimArray<RFLOAT> dummy;
			FileName fn_root;
			if (iter > -1)
				fn_root.compose(fn_out+"_it", iter, "", 3);
			else
				fn_root = fn_out;
			int random_halfset = (node->rank % 2 == 1) ? 1 : 2;
			fn_root += "_half" + integerToString(random_halfset);;
			if (mymodel.nr_bodies > 1)
				fn_root.compose(fn_root+"_body", ibody+1, "", 3);
			else
				fn_root.compose(fn_root+"_class", 1, "", 3);

			if (do_grad) {
				Iunreg() = mymodel.Iref[ibody];
			}
			else {
				BackProjector BPextra(wsum_model.BPref[ibody]);
				BPextra.reconstruct(Iunreg(), gridding_nr_iter, false, dummy);
			}

			if (mymodel.nr_bodies > 1)
			{
				// 19may2015 translate the reconstruction back to its C.O.M.
				selfTranslate(Iunreg(), mymodel.com_bodies[ibody], DONT_WRAP);
			}

			// Update header information
			Iunreg().setXmippOrigin();
			Iunreg.setStatisticsInHeader();
			Iunreg.setSamplingRateInHeader(mymodel.pixel_size);
			// And write the resulting model to disc
			Iunreg.write(fn_root+"_unfil.mrc");
		}

		// reconstruct_rank1 also sends the current_size to the leader, so that it knows where to cut the FSC to zero
		MPI_Status status;
		if (node->rank == reconstruct_rank1)
			node->relion_MPI_Send(&mymodel.current_size, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);
		if (node->rank == 0)
			node->relion_MPI_Recv(&mymodel.current_size, 1, MPI_INT, reconstruct_rank1, MPITAG_INT, MPI_COMM_WORLD, status);

		MPI_Barrier(MPI_COMM_WORLD);

		if (node->rank == 0) // Let's do this on the leader (hopefully it has more memory)
		{
			if (mymodel.nr_bodies > 1)
				std::cout << " Calculating solvent-corrected gold-standard FSC for " << ibody+1 << "th body ..."<< std::endl;
			else
				std::cout << " Calculating solvent-corrected gold-standard FSC ..."<< std::endl;

			// Read in the half-reconstruction from rank2 and perform the postprocessing-like FSC correction
			Image<RFLOAT> Iunreg1, Iunreg2;
			FileName fn_root1, fn_root2;
			if (iter > -1)
				fn_root1.compose(fn_out+"_it", iter, "", 3);
			else
				fn_root1 = fn_out;
			if (mymodel.nr_bodies > 1)
			{
				fn_root2.compose(fn_root1+"_half2_body", ibody+1, "", 3);
				fn_root1.compose(fn_root1+"_half1_body", ibody+1, "", 3);
			}
			else
			{
				fn_root2.compose(fn_root1+"_half2_class", 1, "", 3);
				fn_root1.compose(fn_root1+"_half1_class", 1, "", 3);
			}
			fn_root1 += "_unfil.mrc";
			fn_root2 += "_unfil.mrc";
			Iunreg1.read(fn_root1);
			Iunreg2.read(fn_root2);
			Iunreg1().setXmippOrigin();
			Iunreg2().setXmippOrigin();

			// Now do phase-randomisation FSC-correction for the solvent mask
			MultidimArray<RFLOAT> fsc_unmasked, fsc_masked, fsc_random_masked, fsc_true;

			// Calculate FSC of the unmasked maps
			getFSC(Iunreg1(), Iunreg2(), fsc_unmasked);

			Image<RFLOAT> Imask;
			if (mymodel.nr_bodies > 1)
			{
				Imask() = mymodel.masks_bodies[ibody];
			}
			else if (fn_mask == "None")
			{
				// The automatic mask of the previous iteration
				Imask() = auto_masks[0];
			}
			else
			{
				Imask.read(fn_mask);
			}
			Imask().setXmippOrigin();
			Iunreg1() *= Imask();
			Iunreg2() *= Imask();
			getFSC(Iunreg1(), Iunreg2(), fsc_masked);

			// To save memory re-read the same input maps again and randomize phases before masking
			Iunreg1.read(fn_root1);
			Iunreg2.read(fn_root2);
			Iunreg1().setXmippOrigin();
			Iunreg2().setXmippOrigin();

			// Check at which resolution shell the FSC drops below 0.8
			int randomize_at = -1;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
			{
				if (i > 0 && DIRECT_A1D_ELEM(fsc_unmasked, i) < 0.8)
				{
					randomize_at = i;
					break;
				}
			}
			if (randomize_at > 0)
			{
				if (verb > 0)
				{
					std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << XSIZE(Iunreg1())* mymodel.pixel_size / randomize_at << " Angstroms" << std::endl;
				}
				randomizePhasesBeyond(Iunreg1(), randomize_at);
				randomizePhasesBeyond(Iunreg2(), randomize_at);
				// Mask randomized phases maps and calculated fsc_random_masked
				Iunreg1() *= Imask();
				Iunreg2() *= Imask();
				getFSC(Iunreg1(), Iunreg2(), fsc_random_masked);

				// Now that we have fsc_masked and fsc_random_masked, calculate fsc_true according to Richard's formula
				// FSC_true = FSC_t - FSC_n / ( )
				fsc_true.resize(fsc_masked);
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
				{
					// 29jan2015: let's move this 2 shells upwards, because of small artefacts near the resolution of randomisation!
					if (i < randomize_at + 2)
					{
						DIRECT_A1D_ELEM(fsc_true, i) = DIRECT_A1D_ELEM(fsc_masked, i);
					}
					else
					{
						RFLOAT fsct = DIRECT_A1D_ELEM(fsc_masked, i);
						RFLOAT fscn = DIRECT_A1D_ELEM(fsc_random_masked, i);
						if (fscn > fsct)
							DIRECT_A1D_ELEM(fsc_true, i) = 0.;
						else
							DIRECT_A1D_ELEM(fsc_true, i) = (fsct - fscn) / (1. - fscn);
					}
				}
				mymodel.fsc_halves_class[ibody] = fsc_true;
			}
			else
			{
				std::cerr << " WARNING: FSC curve between unmasked maps never drops below 0.8. Using unmasked FSC as FSC_true... "<<std::endl;
				std::cerr << " WARNING: This message should go away during the later stages of refinement!" << std::endl;

				mymodel.fsc_halves_class[ibody] = fsc_unmasked;
			}

			// Set fsc_halves_class explicitly to zero beyond the current_size
			for (int idx = mymodel.current_size / 2 + 1; idx < MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]); idx++)
				DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], idx) = 0.;

		}

		// Now the leader sends the fsc curve to everyone else
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);

	} // end loop over all bodies
}

void MlOptimiserMpi::writeTemporaryDataAndWeightArrays()
{
	if ( (node->rank == 1 || (do_split_random_halves && node->rank == 2) ) )
	{
		Image<RFLOAT> It;

		// Keep the arrays in memory instead of on the disc when the host has room for them
		// (the copy is single precision, exactly what the files hold).  RELION_UNREG_VIA_DISC=1
		// forces the disc path; the debug option that keeps the files needs them on disc.
		bool keep_in_memory = false;
		bool unreg_check = false;
		{
			double need_gb = 0.;
			for (int ib = 0; ib < mymodel.nr_bodies; ib++)
				for (int ic = 0; ic < mymodel.nr_classes; ic++)
				{
					int ir = (mymodel.nr_bodies > 1) ? ib : ic;
					need_gb += 4. * (2. * MULTIDIM_SIZE(wsum_model.BPref[ir].data) + MULTIDIM_SIZE(wsum_model.BPref[ir].weight)) / 1e9;
				}
			double avail_gb = -1.;
			if (FILE *fm = fopen("/proc/meminfo", "r"))
			{
				char line[256];
				while (fgets(line, sizeof(line), fm))
				{
					long kb;
					if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1)
					{
						avail_gb = kb / 1e6;
						break;
					}
				}
				fclose(fm);
			}
			const char *via_disc = getenv("RELION_UNREG_VIA_DISC");
			// RELION_UNREG_VIA_DISC=check keeps the copies and also writes the files; the read then
			// compares the two and reports any difference (a self-test)
			unreg_check = (via_disc != NULL && strcmp(via_disc, "check") == 0);
			const bool forced = (via_disc != NULL && !unreg_check && atoi(via_disc) != 0) || do_keep_debug_reconstruct_files;
			// Two ranks may share the host and the regularised reconstruction needs room too
			keep_in_memory = !forced && avail_gb > 0. && avail_gb > 4. * need_gb;
			if (node->rank == 1 && verb > 0)
				std::cout << " Unregularised reconstruction arrays (" << need_gb << " GB): "
					<< (keep_in_memory ? "kept in memory" : "written to disc")
					<< (forced ? " (forced)" : "") << " [available " << avail_gb << " GB]" << std::endl;
		}
//#define DEBUG_RECONSTRUCTION
#ifdef DEBUG_RECONSTRUCTION
		FileName fn_root = fn_out + "_it" + integerToString(iter, 3) + "_half" + integerToString(node->rank);
#else
		FileName fn_root = fn_out + "_half" + integerToString(node->rank);;
#endif

		// Write out temporary arrays for all classes
		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			{
				int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

				FileName fn_tmp;
				if (mymodel.nr_bodies > 1)
					fn_tmp.compose(fn_root+"_body", ibody+1, "", 3);
				else
					fn_tmp.compose(fn_root+"_class", iclass+1, "", 3);
				if (mymodel.pdf_class[iclass] > 0.)
				{
					if (keep_in_memory)
					{
						const MultidimArray<Complex> &bd = wsum_model.BPref[ith_recons].data;
						const MultidimArray<RFLOAT> &bw = wsum_model.BPref[ith_recons].weight;
						const long int nd = MULTIDIM_SIZE(bd), nw = MULTIDIM_SIZE(bw);
						if ((int)unreg_keep_re.size() <= ith_recons)
						{
							unreg_keep_re.resize(ith_recons + 1);
							unreg_keep_im.resize(ith_recons + 1);
							unreg_keep_w.resize(ith_recons + 1);
						}
						unreg_keep_re[ith_recons].resize(nd);
						unreg_keep_im[ith_recons].resize(nd);
						unreg_keep_w[ith_recons].resize(nw);
						for (long int n = 0; n < nd; n++)
						{
							unreg_keep_re[ith_recons][n] = (float)DIRECT_MULTIDIM_ELEM(bd, n).real;
							unreg_keep_im[ith_recons][n] = (float)DIRECT_MULTIDIM_ELEM(bd, n).imag;
						}
						for (long int n = 0; n < nw; n++)
							unreg_keep_w[ith_recons][n] = (float)DIRECT_MULTIDIM_ELEM(bw, n);
						if (!unreg_check)
							continue;
					}
					It().resize(wsum_model.BPref[ith_recons].data);
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
					{
						DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(wsum_model.BPref[ith_recons].data, n)).real;
					}
					It.write(fn_tmp+"_data_real.mrc");
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
					{
						DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(wsum_model.BPref[ith_recons].data, n)).imag;
					}
					It.write(fn_tmp+"_data_imag.mrc");
					It()=wsum_model.BPref[ith_recons].weight;
					It.write(fn_tmp+"_weight.mrc");
				}
			}
		}
	 }

	MPI_Barrier(MPI_COMM_WORLD);
}

void MlOptimiserMpi::readTemporaryDataAndWeightArraysAndReconstruct(int iclass, int ihalf)
{
	MultidimArray<RFLOAT> dummy;
	Image<RFLOAT> Iunreg, Itmp;

#ifdef DEBUG_RECONSTRUCTION
	FileName fn_root = fn_out + "_it" + integerToString(iter, 3) + "_half" + integerToString(node->rank);;
#else
	FileName fn_root = fn_out + "_half" + integerToString(ihalf);;
#endif
	if (mymodel.nr_bodies > 1)
		fn_root.compose(fn_root+"_body", iclass+1, "", 3);
	else
		fn_root.compose(fn_root+"_class", iclass+1, "", 3);

	const bool has_copy = iclass < (int)unreg_keep_re.size() && !unreg_keep_re[iclass].empty();
	const char *via_disc_env = getenv("RELION_UNREG_VIA_DISC");
	const bool check_copy = has_copy && via_disc_env != NULL && strcmp(via_disc_env, "check") == 0;
	const bool from_memory = has_copy && !check_copy;
	if (from_memory)
	{
		MultidimArray<Complex> &bd = wsum_model.BPref[iclass].data;
		MultidimArray<RFLOAT> &bw = wsum_model.BPref[iclass].weight;
		if ((long int)unreg_keep_re[iclass].size() != MULTIDIM_SIZE(bd) || (long int)unreg_keep_w[iclass].size() != MULTIDIM_SIZE(bw))
			REPORT_ERROR("Incompatible size of the in-memory data and weight arrays");
		for (long int n = 0; n < MULTIDIM_SIZE(bd); n++)
		{
			DIRECT_MULTIDIM_ELEM(bd, n).real = unreg_keep_re[iclass][n];
			DIRECT_MULTIDIM_ELEM(bd, n).imag = unreg_keep_im[iclass][n];
		}
		for (long int n = 0; n < MULTIDIM_SIZE(bw); n++)
			DIRECT_MULTIDIM_ELEM(bw, n) = unreg_keep_w[iclass][n];
		std::vector<float>().swap(unreg_keep_re[iclass]);
		std::vector<float>().swap(unreg_keep_im[iclass]);
		std::vector<float>().swap(unreg_keep_w[iclass]);
	}
	else
	{
	// Read temporary arrays back in
	Itmp.read(fn_root+"_data_real.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit=0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].data))
	{
		wsum_model.BPref[iclass].data.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of "+fn_root+"_data_real.mrc");
	}
	FOR_ALL_ELEMENTS_IN_ARRAY3D(Itmp())
	{
		A3D_ELEM(wsum_model.BPref[iclass].data, k, i, j).real = A3D_ELEM(Itmp(), k, i, j);
	}

	Itmp.read(fn_root+"_data_imag.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit=0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].data))
	{
		wsum_model.BPref[iclass].data.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of "+fn_root+"_data_imag.mrc");
	}
	FOR_ALL_ELEMENTS_IN_ARRAY3D(Itmp())
	{
		A3D_ELEM(wsum_model.BPref[iclass].data, k, i, j).imag = A3D_ELEM(Itmp(), k, i, j);
	}

	Itmp.read(fn_root+"_weight.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit=0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].weight))
	{
		wsum_model.BPref[iclass].weight.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of "+fn_root+"_weight.mrc");
	}
	FOR_ALL_ELEMENTS_IN_ARRAY3D(Itmp())
	{
		A3D_ELEM(wsum_model.BPref[iclass].weight, k, i, j) = A3D_ELEM(Itmp(), k, i, j);
	}
	if (check_copy)
	{
		const MultidimArray<Complex> &bd = wsum_model.BPref[iclass].data;
		const MultidimArray<RFLOAT> &bw = wsum_model.BPref[iclass].weight;
		long int nbad = 0;
		for (long int n = 0; n < MULTIDIM_SIZE(bd); n++)
			if (DIRECT_MULTIDIM_ELEM(bd, n).real != unreg_keep_re[iclass][n] || DIRECT_MULTIDIM_ELEM(bd, n).imag != unreg_keep_im[iclass][n])
				nbad++;
		for (long int n = 0; n < MULTIDIM_SIZE(bw); n++)
			if (DIRECT_MULTIDIM_ELEM(bw, n) != unreg_keep_w[iclass][n])
				nbad++;
		std::cerr << "UNREG_CHECK rank " << node->rank << " class " << iclass << ": " << nbad
			<< " of " << (2 * MULTIDIM_SIZE(bd) + MULTIDIM_SIZE(bw)) << " values differ between memory copy and disc" << std::endl;
		std::vector<float>().swap(unreg_keep_re[iclass]);
		std::vector<float>().swap(unreg_keep_im[iclass]);
		std::vector<float>().swap(unreg_keep_w[iclass]);
	}
	}

	// Now perform the unregularized reconstruction
	wsum_model.BPref[iclass].reconstruct(Iunreg(), gridding_nr_iter, false, dummy);

	if (mymodel.nr_bodies > 1)
	{
		// 19may2015 translate the reconstruction back to its C.O.M.
		selfTranslate(Iunreg(), mymodel.com_bodies[iclass], DONT_WRAP);
	}

	// Update header information
	Iunreg.setStatisticsInHeader();
	Iunreg.setSamplingRateInHeader(mymodel.pixel_size);
	// And write the resulting model to disc
	Iunreg.write(fn_root+"_unfil.mrc");


	// remove temporary arrays from the disc
#ifndef DEBUG_RECONSTRUCTION
	if (!from_memory && !do_keep_debug_reconstruct_files)
	{
		remove((fn_root+"_data_real.mrc").c_str());
		remove((fn_root+"_data_imag.mrc").c_str());
		remove((fn_root+"_weight.mrc").c_str());
	}
#endif
}

void MlOptimiserMpi::compareTwoHalves()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::compareTwoHalves: Entering " << std::endl;
#endif

	if (!do_split_random_halves)
		REPORT_ERROR("ERROR: you should not be in MlOptimiserMpi::compareTwoHalves if !do_split_random_halves");

	if (mymodel.nr_classes > 1)
		REPORT_ERROR("ERROR: you should not be in MlOptimiserMpi::compareTwoHalves if mymodel.nr_classes > 1");

	// Only do gold-standard FSC comparisons for single-class refinements
	// TODO: Rank 0 and 1 do all bodies sequentially here... That parallelisation could be improved...
	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		// The first two followers calculate the sum of the downsampled average of all bodies
		if (node->rank == 1 || node->rank == 2)
		{
			MultidimArray<Complex > avg1;
			if (do_grad)
			{
				MultidimArray<RFLOAT> dummy;
				Projector PPref(mymodel.ori_size, mymodel.interpolator, 1, mymodel.r_min_nn, mymodel.data_dim);
				PPref.computeFourierTransformMap(mymodel.Iref[ibody], dummy, wsum_model.BPref[ibody].r_max*2, 1, false);
				avg1 = PPref.data;
			} else
				wsum_model.BPref[ibody].getDownsampledAverage(avg1);

//#define DEBUG_FSC
#ifdef DEBUG_FSC
			MultidimArray<Complex > avg;
			MultidimArray<RFLOAT> Mavg;
			if (mymodel.ref_dim == 2)
				Mavg.resize(mymodel.ori_size, mymodel.ori_size);
			else
				Mavg.resize(mymodel.ori_size, mymodel.ori_size, mymodel.ori_size);

			FourierTransformer transformer_debug;
			transformer_debug.setReal(Mavg);
			transformer_debug.getFourierAlias(avg);
			wsum_model.BPref[0].decenter(avg1, avg, wsum_model.BPref[0].r_max * wsum_model.BPref[0].r_max);
			transformer_debug.inverseFourierTransform();
			FileName fnt;
			fnt.compose("downsampled_avg_half",node->rank,"spi");
			Image<RFLOAT> It;
			CenterFFT(Mavg, true);
			It()=Mavg;
			It.write(fnt);
#endif

			if (node->rank == 2)
			{
				// The second follower sends its average to the first follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(avg1), 2*MULTIDIM_SIZE(avg1), MY_MPI_DOUBLE, 1, MPITAG_IMAGE, MPI_COMM_WORLD);
			}
			else if (node->rank == 1)
			{

				if (mymodel.nr_bodies > 1)
					std::cout << " Calculating gold-standard FSC for " << ibody+1 << "th body ..."<< std::endl;
				else
					std::cout << " Calculating gold-standard FSC ..."<< std::endl;
				// The first follower receives the average from the second follower and calculates the FSC between them
				MPI_Status status;
				MultidimArray<Complex > avg2;
				avg2.resize(avg1);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(avg2), 2*MULTIDIM_SIZE(avg2), MY_MPI_DOUBLE, 2, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				wsum_model.BPref[ibody].calculateDownSampledFourierShellCorrelation(avg1, avg2, mymodel.fsc_halves_class[ibody]);
			}

		}

		// Now follower 1 sends the fsc curve to everyone else
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);

	} // end loop over bodies

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::compareTwoHalves: done" << std::endl;
#endif
}

void MlOptimiserMpi::updateAutoMasks()
{
	if (!autoMaskThisIteration())
		return;

	if ((int)auto_masks.size() != mymodel.nr_classes)
		auto_masks.resize(mymodel.nr_classes);

	// What the output says about each mask: lowpass, threshold, mass, soft edge, optimised, resolution
	const int nr_stats = 6;
	std::vector<RFLOAT> stats(nr_stats);
	auto packReport = [&](const AutoMaskReport &r)
	{
		stats[0] = r.lowpass; stats[1] = r.threshold; stats[2] = r.mass;
		stats[3] = r.soft_edge; stats[4] = r.soft_edge_optimised ? 1. : 0.; stats[5] = r.resolution;
	};
	auto unpackReport = [&](AutoMaskReport &r)
	{
		r.lowpass = stats[0]; r.threshold = stats[1]; r.mass = stats[2];
		r.soft_edge = stats[3]; r.soft_edge_optimised = (stats[4] > 0.5); r.resolution = stats[5];
	};

	if (do_split_random_halves)
	{
		// The half-maps of the (single) class meet on the first follower, which makes the mask of both
		MultidimArray<RFLOAT> &half1 = mymodel.Iref[0];
		if (verb > 0)
			std::cout << " Making the automatic mask from the two half-maps ..." << std::endl;
		if (node->rank == 2)
		{
			node->relion_MPI_Send(MULTIDIM_ARRAY(half1), MULTIDIM_SIZE(half1), MY_MPI_DOUBLE, 1, MPITAG_IMAGE, MPI_COMM_WORLD);
		}
		else if (node->rank == 1)
		{
			MPI_Status status;
			MultidimArray<RFLOAT> half2(half1);
			node->relion_MPI_Recv(MULTIDIM_ARRAY(half2), MULTIDIM_SIZE(half2), MY_MPI_DOUBLE, 2, MPITAG_IMAGE, MPI_COMM_WORLD, status);

			AutoMaskOptions opt;
			opt.mass = auto_mask_mass;
			opt.soft_edge = (auto_mask_soft_edge >= 0.) ? auto_mask_soft_edge / mymodel.pixel_size : -1.;
			// The references carry no signal beyond the current image size
			opt.max_shell = mymodel.current_size / 2;
			AutoMaskReport report;
			autoMaskFromHalfMaps(half1, half2, mymodel.pixel_size, opt, auto_masks[0], &report, nr_threads);
			packReport(report);
		}

		if (node->rank != 1)
			auto_masks[0].resize(mymodel.Iref[0]);
		auto_masks[0].setXmippOrigin();
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(auto_masks[0]), MULTIDIM_SIZE(auto_masks[0]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&stats[0], nr_stats, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
		if (node->isLeader())
		{
			AutoMaskReport report;
			unpackReport(report);
			if (verb > 0)
				printAutoMaskReport(0, report);
			writeAutoMask(0);
		}
	}
	else
	{
		// Every class on the follower that reconstructed it (all ranks have all references and spectra)
		std::vector<AutoMaskReport> reports(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			RFLOAT resolution, lowpass;
			if (!autoMaskClassResolution(iclass, resolution, lowpass))
			{
				if (iclass < (int)auto_masks.size())
					auto_masks[iclass].clear();
				continue;
			}
			const int class_rank = iclass % (node->size - 1) + 1;
			if (node->rank == class_rank)
				calculateAutoMaskOfClass(iclass, resolution, lowpass, reports[iclass]);
		}
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			RFLOAT resolution, lowpass;
			if (!autoMaskClassResolution(iclass, resolution, lowpass))
				continue;
			const int class_rank = iclass % (node->size - 1) + 1;
			if (node->rank != class_rank)
				auto_masks[iclass].resize(mymodel.Iref[iclass]);
			auto_masks[iclass].setXmippOrigin();
			node->relion_MPI_Bcast(MULTIDIM_ARRAY(auto_masks[iclass]), MULTIDIM_SIZE(auto_masks[iclass]), MY_MPI_DOUBLE, class_rank, MPI_COMM_WORLD);
			if (node->rank == class_rank)
				packReport(reports[iclass]);
			node->relion_MPI_Bcast(&stats[0], nr_stats, MY_MPI_DOUBLE, class_rank, MPI_COMM_WORLD);
			if (node->isLeader())
			{
				AutoMaskReport report;
				unpackReport(report);
				if (verb > 0)
					printAutoMaskReport(iclass, report);
				writeAutoMask(iclass);
			}
		}
	}
}

void MlOptimiserMpi::calculateExpectedAngularErrors(long int my_first_part_id, long int my_last_part_id)
{
	MPI_Status status;
	int first_follower = 1;
	int my_nr_images, length_fn_ctf;

	// The trials are the first particles: in random order, not a few micrographs or filaments
	mydata.swapInRandomOrder();
	if (node->isLeader())
	{
		// Leader sends metadata (but not imagedata) for first 100 particles to first_follower (for calculateExpectedAngularErrors)
		MlOptimiser::getMetaAndImageDataSubset(my_first_part_id, my_last_part_id, false);
		my_nr_images = YSIZE(exp_metadata);
		node->relion_MPI_Send(&my_nr_images, 1, MPI_INT, first_follower, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
		node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, first_follower, MPITAG_METADATA, MPI_COMM_WORLD);
		// Also send exp_fn_ctfs if necessary
		length_fn_ctf = exp_fn_ctf.length() + 1; // +1 to include \0 at the end of the string
		node->relion_MPI_Send(&length_fn_ctf, 1, MPI_INT, first_follower, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
		if (length_fn_ctf > 1)
			node->relion_MPI_Send((void*)exp_fn_ctf.c_str(), length_fn_ctf, MPI_CHAR, first_follower, MPITAG_METADATA, MPI_COMM_WORLD);
	}
	else if (node->rank == first_follower)
	{
		// Follower has to receive all metadata from the leader!
		node->relion_MPI_Recv(&my_nr_images, 1, MPI_INT, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
		int nr_class_params = needPerClassMetadata() ? mymodel.nr_classes * METADATA_NR_CLASS_PARAMS : 0;
		exp_metadata.resize(my_nr_images, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS + nr_class_params);
		node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		node->relion_MPI_Recv(&length_fn_ctf, 1, MPI_INT, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
		if (length_fn_ctf > 1)
		{
			char* rec_buf2;
			rec_buf2 = (char *) malloc(length_fn_ctf);
			node->relion_MPI_Recv(rec_buf2, length_fn_ctf, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
			exp_fn_ctf = rec_buf2;
			free(rec_buf2);
		}
		MlOptimiser::calculateExpectedAngularErrors(my_first_part_id, my_last_part_id);
	}
	mydata.swapInRandomOrder();

	// The reconstructing follower Bcast acc_rottilt, acc_psi, acc_trans to all other nodes!
	node->relion_MPI_Bcast(&acc_rot, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&acc_trans, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	// Also Bcast full per-body/class vectors, e.g. for synching body fixing logic during multibody refinement
	node->relion_MPI_Bcast(&mymodel.acc_rot[0], mymodel.acc_rot.size(), MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&mymodel.acc_trans[0], mymodel.acc_trans.size(), MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
}

void MlOptimiserMpi::updateAngularSamplingGrad(long int my_first_part_id, long int my_last_part_id, bool myverb)
{
	if (mymodel.ref_dim != 3)
		REPORT_ERROR("MlOptimiser::updateAngularSamplingGrad should only be called for 3D reconstruction");

	if (grad_suspended_finer_sampling_iter > 0)
		grad_suspended_finer_sampling_iter --;
	else
	{
		int current_healpix_order, new_healpix_order;
		current_healpix_order = new_healpix_order = sampling.healpix_order;

		RFLOAT current_offset_step, new_offset_step;
		current_offset_step = new_offset_step = sampling.offset_step;

		if (iter == 1)
		{
			new_healpix_order = sampling.healpix_order_ori;
			new_offset_step = sampling.offset_step_ori;
		}

		if (grad_suspended_local_searches_iter < 0) // If transition to local searches has not started
		{
			if (nr_iter_wo_resol_gain >= 2)
			{
				// DETERMINE ORIENTATIONAL SAMPLING -------------------------------------------------------------------

				calculateExpectedAngularErrors(my_first_part_id, my_last_part_id);

				RFLOAT min_angle_step = (iter == 1 && do_firstiter_cc) ?
				                        360. / CEIL(PI * particle_diameter * mymodel.current_resolution) : acc_rot;

				current_healpix_order = sampling.healpix_order;
				sampling.healpix_order++;
				if (sampling.getAngularSampling(adaptive_oversampling) < 0.9 * min_angle_step)
					sampling.healpix_order--;

				new_healpix_order = sampling.healpix_order;
				sampling.healpix_order = current_healpix_order;

				// DETERMINE TRANSLATIONAL SAMPLING -------------------------------------------------------------------

				// Stay a bit on the safe side: 90% of estimated accuracy
				RFLOAT min_offset_step = 0.9 * acc_trans * std::pow(2., adaptive_oversampling);
				// Don't go coarser than the 95% of the offset_range (so at least 5 samplings are done)
				min_offset_step = XMIPP_MIN(min_offset_step, 0.95 * sampling.offset_range);
				new_offset_step = XMIPP_MAX(current_offset_step * 0.75, min_offset_step);
			}

			if (mymodel.orientational_prior_mode == NOPRIOR &&  // If still doing global sampling
			    grad_suspended_local_searches_iter < 0 && // If no transition to global searches has started
			    new_healpix_order >= autosampling_hporder_local_searches) // If transition to local searches should start
			{
				if (myverb)
					std::cout << "Auto-refine: Switch to local searches suspended for two iteration. " << std::endl;

				new_healpix_order = current_healpix_order;
				grad_suspended_local_searches_iter = 2;
			}
		}
		else // If transition to local searches has started
		{
			grad_suspended_local_searches_iter--;

			if (grad_suspended_local_searches_iter == 0)
				new_healpix_order = autosampling_hporder_local_searches;

			nr_iter_wo_resol_gain = 0;
		}

		// UPDATE SAMPLING -------------------------------------------------------------------------------------------

		// Increase subset size with orientational sampling
		if (current_healpix_order != new_healpix_order)
			auto_subset_size_order ++;

		if (current_healpix_order != new_healpix_order ||
		    current_offset_step != new_offset_step)
		{
			has_fine_enough_angular_sampling = false;

			// Jun08,2015 Shaoda & Sjors, Helical refinement
			RFLOAT new_helical_offset_step = sampling.helical_offset_step;
			if (mymodel.ref_dim == 3)
			{
				if (new_offset_step < new_helical_offset_step)
					new_helical_offset_step /= 2.;
			}

			// B. Use twice as fine angular sampling
			if (mymodel.ref_dim == 3)
			{
				RFLOAT new_psi_step = 360. / (6 * ROUND(std::pow(2., new_healpix_order + adaptive_oversampling)));

				// Set the new sampling in the sampling-object
				sampling.setOrientations(new_healpix_order, new_psi_step * std::pow(2., adaptive_oversampling));

				// Resize the pdf_direction arrays to the correct size and fill with an even distribution
				mymodel.initialisePdfDirection(sampling.NrDirections());

				// Also reset the nr_directions in wsum_model
				wsum_model.nr_directions = mymodel.nr_directions;

				// Also resize and initialise wsum_model.pdf_direction for each class!
				for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
					wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);

			} else if (mymodel.ref_dim == 2)
			{
				sampling.psi_step /= 2.;
			} else
				REPORT_ERROR("MlOptimiser::autoAdjustAngularSampling BUG: ref_dim should be two or three");

			// Jun08,2015 Shaoda & Sjors, Helical refinement
			bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
			                                  (sampling.healpix_order >= autosampling_hporder_local_searches));

			sampling.setTranslations(
					new_offset_step,
					sampling.offset_range,
					do_local_searches_helical,
					(do_helical_refine) && (!ignore_helical_symmetry),
					new_helical_offset_step,
					helical_rise_initial,
					helical_twist_initial
			);

			// Reset smallest changes hidden variables
			smallest_changes_optimal_classes = 9999999;
			smallest_changes_optimal_offsets = 999.;
			smallest_changes_optimal_orientations = 999.;

			// If the angular sampling is smaller than autosampling_hporder_local_searches, then use local searches of +/- 6 times the angular sampling
			if (mymodel.ref_dim == 3 && new_healpix_order >= autosampling_hporder_local_searches)
			{
				RFLOAT new_rottilt_step = 360. / (6 * ROUND(std::pow(2., new_healpix_order + adaptive_oversampling)));
				// Switch ON local angular searches
				mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
				mymodel.sigma2_rot = mymodel.sigma2_psi = 2. * 2. * new_rottilt_step * new_rottilt_step;
				if (!(do_helical_refine && helical_keep_tilt_prior_fixed))
					mymodel.sigma2_tilt = mymodel.sigma2_rot;

				// Aug20,2015 - Shaoda, Helical refinement
				if ((do_helical_refine) && (!ignore_helical_symmetry))
					mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial,
					                                         sampling.helical_offset_step, new_rottilt_step,
					                                         mymodel.sigma2_rot);
			}

			// Reset iteration counter
			nr_iter_wo_resol_gain = 0;

			// Suspend finer sampling for a few iterations if no transition to local searches has started
			if (grad_suspended_local_searches_iter < 0)
				grad_suspended_finer_sampling_iter = 5;
		}
	}

	// PRINT OUT ---------------------------------------------------------------------------------------------

	if (myverb)
	{
		std::cout << " Auto-refine: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees; local searches= ";
		if (mymodel.orientational_prior_mode == NOPRIOR)
			std:: cout << "false" << std::endl;
		else
			std:: cout << "true" << std::endl;
		// Jun08,2015 Shaoda & Sjors, Helical refine
		if ( (do_helical_refine) && (!ignore_helical_symmetry) )
		{
			std::cout << " Auto-refine: Helical refinement... Local translational searches along helical axis= ";
			if ( (mymodel.ref_dim == 3) && (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches) )
				std:: cout << "true" << std::endl;
			else
				std:: cout << "false" << std::endl;
		}
		std::cout << " Auto-refine: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms";
		if ( (do_helical_refine) && (!ignore_helical_symmetry) )
			std::cout << "; offset step along helical axis= " << sampling.getHelicalTranslationalSampling(adaptive_oversampling) << " pixels";
		std::cout << std::endl;
	}
}

void MlOptimiserMpi::gatherResourceReport(const resrep::ProcessStats &mine)
{
	if (!resrep::enabled())
		return;
	const std::string str = resrep::serialise(mine);
	int len = (int)str.size();
	std::vector<int> lens(node->size), offs(node->size, 0);
	MPI_Gather(&len, 1, MPI_INT, &lens[0], 1, MPI_INT, 0, MPI_COMM_WORLD);
	std::vector<char> all(1);
	if (node->isLeader())
	{
		for (int r = 1; r < node->size; r++) offs[r] = offs[r - 1] + lens[r - 1];
		all.resize(offs[node->size - 1] + lens[node->size - 1] + 1);
	}
	MPI_Gatherv((void*)str.data(), len, MPI_CHAR, &all[0], &lens[0], &offs[0], MPI_CHAR, 0, MPI_COMM_WORLD);
	if (node->isLeader())
	{
		std::vector<resrep::ProcessStats> procs;
		for (int r = 0; r < node->size; r++)
			procs.push_back(resrep::deserialise(std::string(&all[offs[r]], lens[r])));
		reportResources(procs, true);
		const std::string learned = rlaunch::learnFromRun(procs, true, mydata.numberOfParticles(), resource_nr_steps_);
		if (!learned.empty() && verb > 0)
			std::cout << learned << std::endl;
	}
}

// RELION_ITER_TIMING=1: wall time of each stage of every iteration, one line per stage and rank, on stderr
#include <chrono>
struct MpiStageClock
{
	bool on = getenv("RELION_ITER_TIMING") != NULL;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	void mark(const char *stage, int iter, int rank)
	{
		if (!on) return;
		auto now = std::chrono::steady_clock::now();
		fprintf(stderr, "MPI_TIMING it%d rank%d %s ms %.0f\n", iter, rank, stage, 1e3 * std::chrono::duration<double>(now - last).count());
		last = now;
	}
};

void MlOptimiserMpi::iterate()
{
#ifdef TIMING
	// MPI-specific timing stuff goes here...
	TIMING_MPIWAIT= timer.setNew("mpiWaitEndOfExpectation");
	TIMING_MPICOMBINEDISC= timer.setNew("mpiCombineThroughDisc");
	TIMING_MPICOMBINENETW= timer.setNew("mpiCombineThroughNetwork");
	TIMING_MPISLAVEWORK= timer.setNew("mpiFollowerWorking");
	TIMING_MPISLAVEWAIT1= timer.setNew("mpiFollowerWaiting1");
	TIMING_MPISLAVEWAIT2= timer.setNew("mpiFollowerWaiting2");
	TIMING_MPISLAVEWAIT3= timer.setNew("mpiFollowerWaiting3");
#endif

	MpiStageClock sclock;

	// Launch threads etc.
	MlOptimiser::iterateSetup();

	// Filament context / polarity / track smoothing: every rank builds the chains (the followers still have the metadata here)
	if (mymodel.ref_dim == 2 && (do_helical_context || do_helical_polarity || do_helical_track_smooth))
		initialiseHelicalContext();
	else if (mymodel.ref_dim == 3)
		initialiseHelical3DContext();


	// Initialize the current resolution
	updateCurrentResolution();

	for (iter = iter + 1; iter <= nr_iter; iter++)
    {
		sclock.mark("between", iter, node->rank);
#ifdef TIMING
		timer.tic(TIMING_EXP);
#endif

		// Nobody can start the next iteration until everyone has finished
		MPI_Barrier(MPI_COMM_WORLD);

		if (gradient_refine && iter < 10)
			nr_iter_wo_resol_gain = 0;

		// Only first follower checks for convergence and prints stats to the stdout
		if (do_auto_refine)
			checkConvergence(node->rank == 1);

		if (gradient_refine)
		{
			if (do_auto_refine)
			{
				if (grad_stepsize <= 0)
					grad_current_stepsize = 0.9;
				else
					grad_current_stepsize = grad_stepsize;
			}
			do_grad = !(has_converged || iter > nr_iter - grad_em_iters) &&
			          !(do_firstiter_cc && iter == 1) &&
			          !grad_has_converged;
			int iter_next = iter + 1;
			do_grad_next_iter = !(has_converged || iter_next > nr_iter - grad_em_iters) &&
			                    !(do_firstiter_cc && iter_next == 1) &&
			                    !grad_has_converged;
		}

		selectMaximumSignificants(node->isLeader());

		// Update subset_size
		updateSubsetSize(node->isLeader());

		// Randomly take different subset of the particles each time we do a new "iteration" in SGD
		if (random_seed != 0)
		{
			mydata.randomiseParticlesOrder(random_seed+iter, do_split_random_halves,  subset_size);
		}
		else if (verb > 0)
		{
			std::cerr << " WARNING: skipping randomisation of particle order because random_seed equals zero..." << std::endl;
		}

		if (mymodel.ref_dim == 2 && (do_helical_context || do_helical_polarity))
			helical_context.resetEvidence();
		sclock.mark("pre_expectation", iter, node->rank);
		// RELION_ASYNC_SERIAL: the half-map alignment of this iteration runs beside the E-step
		startAlignHalvesAsync();
		startResourceMonitor();
		expectation();
		stopResourceMonitor();
		sclock.mark("expectation", iter, node->rank);
#ifdef DEBUG
		std::cerr << " finished expectation..." << std::endl;
#endif

		MPI_Barrier(MPI_COMM_WORLD);

		if (do_skip_maximization)
		{
			joinAlignHalvesAsync();
			// Only write data.star file and break from the iteration loop
			if (node->isLeader())
			{
				// The leader only writes the data file (he's the only one who has and manages these data!)
				iter = -1; // write output file without iteration number
				MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
				if (verb > 0)
					std::cout << " Auto-refine: Skipping maximization step, so stopping now... " << std::endl;
			}
			break;
		}

		// Now combine all weighted sums
		// Leave the option to both for a while. Then, if there are no problems with the system via files keep that one and remove the MPI version from the code
#ifdef DEBUG
		std::cerr << " before combineAllWeightedSums..." << std::endl;
#endif
		if (combine_weights_thru_disc)
			combineAllWeightedSumsViaFile();
		else
			combineAllWeightedSums();
		sclock.mark("combine_sums", iter, node->rank);
#ifdef DEBUG
		std::cerr << " after combineAllWeightedSums..." << std::endl;
#endif

		MPI_Barrier(MPI_COMM_WORLD);

		// Sjors & Shaoda Apr 2015
		// This function does enforceHermitianSymmetry, applyHelicalSymmetry and applyPointGroupSymmetry sequentially.
		// First it enforces Hermitian symmetry to the back-projected Fourier 3D matrix.
		// Then helical symmetry is applied in Fourier space. It does rise and twist for all asymmetrical units in Fourier space.
		// Finally it applies point group symmetry (such as Cn, ...).
		// DEBUG
		if ( (verb > 0) && (node->isLeader()) )
		{
			if ( (do_helical_refine) && (!ignore_helical_symmetry) && mymodel.ref_dim != 2 )
			{
				if (mymodel.helical_nr_asu > 1)
					std::cout << " Applying helical symmetry from the last iteration for all asymmetrical units in Fourier space..." << std::endl;
				if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
				{
					std::cout << " Refining helical symmetry in real space..." << std::endl;
					std::cout << " Applying refined helical symmetry in real space..." << std::endl;
				}
				else
					std::cout << " Applying helical symmetry from the last iteration in real space..." << std::endl;
			}
		}
		symmetrise_sharing_ranks = XMIPP_MAX(1, node->size - 1);
		symmetriseReconstructions();
		sclock.mark("symmetrise", iter, node->rank);

		if ( (verb > 0) && (node->isLeader()) && (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) )
			std::cout << " Applying local symmetry in real space..." << std::endl;

		// Write out data and weight arrays to disc in order to also do an unregularized reconstruction
#ifndef DEBUG_RECONSTRUCTION
		if ((do_auto_refine && has_converged) || do_keep_debug_reconstruct_files)
#endif
			writeTemporaryDataAndWeightArrays();

		// Inside iterative refinement: do FSC-calculation BEFORE the solvent flattening, otherwise over-estimation of resolution
		// anyway, now that this is done inside BPref, there would be no other way...
		if (do_split_random_halves)
		{

			// Align the two half-maps and adjust per-particle orientations
			// to prevent divergence at all resolutions
			if (do_align_halves && !alignHalvesAxial())
				alignHalves();
		sclock.mark("align_halves", iter, node->rank);

			// For asymmetric molecules, join 2 half-reconstructions at the lowest resolutions to prevent them from diverging orientations
			if (low_resol_join_halves > 0.)
				joinTwoHalvesAtLowResolution();
		sclock.mark("join_lowres", iter, node->rank);

			//If doing GD, do an exponenetial averaged FSC
			std::vector<MultidimArray<RFLOAT> > old_fscs(mymodel.nr_bodies);
			if (do_grad)
				for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
				{
					old_fscs[ibody] = mymodel.fsc_halves_class[ibody];
					if (iter == 1) {
						RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / ini_high;
						radius -= WIDTH_FMASK_EDGE / 2.;
						RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;

						FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody]) {
							if (i > radius_p)
								DIRECT_A1D_ELEM(old_fscs[ibody], i) = 0;
							else
								DIRECT_A1D_ELEM(old_fscs[ibody], i) = 1;
						}
					}
				}


			// Sjors 27-oct-2015
			// Calculate gold-standard FSC curve
			if (do_phase_random_fsc && (fn_mask != "None" || mymodel.nr_bodies > 1 ||
			    (!auto_masks.empty() && MULTIDIM_SIZE(auto_masks[0]) > 0)))
				reconstructUnregularisedMapAndCalculateSolventCorrectedFSC();
			else
				compareTwoHalves();
		sclock.mark("compare_halves", iter, node->rank);
#ifdef DEBUG
			std::cerr << " after compareHalves..." << std::endl;
#endif

			//If doing GD, do an exponenetial averaged FSC
			if (do_grad)
				for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++)
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody]) {
						DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) =
								DIRECT_A1D_ELEM(old_fscs[ibody], i) * mu +
								DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) * (1 - mu);
						DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) =
								XMIPP_MAX(XMIPP_MIN(DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i), 1), 0);
					}

			// For automated sampling procedure
			if (!node->isLeader()) // the leader does not have the correct mymodel.current_size, it only handles metadata!
			{

				// Check that incr_size is at least the number of shells as between FSC=0.5 and FSC=0.143
				for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++)
				{

					if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
						continue;

					int fsc05   = -1;
					int fsc0143 = -1;
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody])
					{
						if (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) < 0.5 && fsc05 < 0)
							fsc05 = i;
						if (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) < 0.143 && fsc0143 < 0)
							fsc0143 = i;
					}

					// At least fsc05 - fsc0143 + 5 shells as incr_size
					incr_size = XMIPP_MAX(incr_size, fsc0143 - fsc05 + 5);
					if (!has_high_fsc_at_limit)
						has_high_fsc_at_limit = (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], mymodel.current_size/2 - 1) > 0.2);
				}
			}

			// Upon convergence join the two random halves
			if (do_join_random_halves || do_always_join_random_halves)
			{
				if (combine_weights_thru_disc)
					combineWeightedSumsTwoRandomHalvesViaFile();
				else
					combineWeightedSumsTwoRandomHalves();

			}
		}

#ifdef TIMING
		timer.toc(TIMING_EXP);
		timer.tic(TIMING_MAX);
#endif

		maximization();
		// Helices and Cn: measure the half-map offset on the maps just made and move the half2 map by
		// it. Measured on the maps of the previous iteration, the correction lagged one iteration
		// behind the map it was applied to and kept overshooting.
		if (do_split_random_halves && do_align_halves && alignHalvesAxial())
			alignHalves();
		moveHalf2Maps();
		reportFinalHalvesOffset();
		sclock.mark("maximization", iter, node->rank);

		// Make sure all nodes have the same resolution, set the data_vs_prior array from half1 also for half2
		// Because there is an if-statement on ave_Pmax to set the image size, also make sure this one is the same for both halves
		if (do_split_random_halves)
		{
			node->relion_MPI_Bcast(&mymodel.ave_Pmax, 1, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
			if (mymodel.nr_bodies > 1)
			{
				// Multiple bodies may have been reconstructed on rank other than 1!
				for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
				{
					int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ibody]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ibody]), MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);
				}

			}
			else
			{
				for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[iclass]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[iclass]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
			}
		}

#ifdef TIMING
		timer.toc(TIMING_MAX);
#endif

		MPI_Barrier(MPI_COMM_WORLD);

#ifdef TIMING
		timer.tic(TIMING_ITER_HELICALREFINE);
#endif
		if (node->isLeader())
		{
			if ( (do_helical_refine) && (!do_skip_align) && (!do_skip_rotate) && mymodel.ref_dim == 3)
			{
                // Only update rot priors in local averaging for 1-start filaments, otherwise centre around rot from previous iteration
                updatePriorsForHelicalReconstruction(
							mydata.MDimg,
							helicalSigmaDistanceAngst(),
							mymodel.helical_rise,
							mymodel.helical_twist,
							helical_nstart,
							(mymodel.data_dim == 3),
							(do_auto_refine || do_auto_sampling),
							mymodel.sigma2_rot,
							mymodel.sigma2_tilt,
							mymodel.sigma2_psi,
							mymodel.sigma2_offset,
							helical_keep_tilt_prior_fixed,
							verb);
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// Skip center classes in the final stages of gradient refinement
		if (do_center_classes && (!do_grad_next_iter || iter < grad_ini_iter + grad_inbetween_iter))
		{
			// The leader has the metadata, from which helical classes may be turned and centred
			if (mymodel.ref_dim == 2 && helical_tube_outer_diameter > 0.)
			{
				helical_class_angles.resize(mymodel.nr_classes);
				if (node->isLeader())
					helicalClassAngles(helical_class_angles);
				node->relion_MPI_Bcast(&helical_class_angles[0], helical_class_angles.size(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
			}
			centerClasses();
		}

		// Align all classes to the largest class at the last iteration
		if (do_align_classes && mymodel.nr_classes > 1 && iter == nr_iter)
			alignClassesMpi();

		// Directly use fn_out, without "_it" specifier, so unmasked refs will be overwritten at every iteration
		if (do_write_unmasked_refs && node->rank == 1)
			mymodel.write(fn_out+"_unmasked", sampling, false, true, true);

		// Mask the reconstructions to get rid of noisy solvent areas
		// Skip masking upon convergence (for validation purposes)
#ifdef TIMING
        timer.toc(TIMING_ITER_HELICALREFINE);
        timer.tic(TIMING_SOLVFLAT);
#endif
        // With --write_unmasked_maps: the maps as they are before the mask, by the ranks that write the model
        if (node->rank == 1 || (do_split_random_halves && !do_join_random_halves && node->rank == 2))
        	writeUnmaskedMaps(node->rank);
        if (do_auto_mask && do_solvent && !has_converged)
        	updateAutoMasks();
		sclock.mark("auto_mask", iter, node->rank);
        if (do_solvent && !has_converged)
        	solventFlatten();
		sclock.mark("solvent_flatten", iter, node->rank);
#ifdef TIMING
        timer.toc(TIMING_SOLVFLAT);
        timer.tic(TIMING_UPDATERES);
#endif
        // Re-calculate the current resolution, do this before writing to get the correct values in the output files
        updateCurrentResolution();
		sclock.mark("update_resolution", iter, node->rank);

		if (mymodel.ref_dim == 2 && (do_helical_context || do_helical_polarity || do_helical_track_smooth))
			updateHelicalContextMpi();
		else if (mymodel.ref_dim == 3 && node->isLeader())
			updateHelical3DContextAfterIter();

		if (do_sort_classes && iter == nr_iter && mymodel.ref_dim == 2)
		{
			// every rank renumbers the same way: rank 1's class sizes (the model it writes); the
			// resolutions come from data_vs_prior_class, which every rank has, and the types from the leader
			node->relion_MPI_Bcast(&mymodel.pdf_class[0], mymodel.nr_classes, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
			sortClasses();
		}
#ifdef TIMING
        timer.toc(TIMING_UPDATERES);
        timer.tic(TIMING_ITER_WRITE);
#endif

		// If we are joining random halves, then do not write an optimiser file so that it cannot be restarted!
                // SHWS 11052020: from release-3.2 optimiser.star is an output node, so always write it out....
		//bool do_write_optimiser = !do_join_random_halves;
		// Write out final map without iteration number in the filename
		if (do_join_random_halves)
                {
			iter = -1;
                        do_split_random_halves = false;
                }

		if (node->rank == 1 || (do_split_random_halves && !do_join_random_halves && node->rank == 2))
		{
			//Only the first_follower of each subset writes model to disc (do not write the data.star file, only leader will do this)
			MlOptimiser::write(DO_WRITE_SAMPLING, DONT_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, node->rank);
		}
		else if (node->isLeader())
		{
			// The leader only writes the data file (he's the only one who has and manages these data!)
			MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
		}

		// Files per helical type: wait until async writers on rank 1 have finished flushing _classes.mrcs
		if (do_helical_context)
		{
			AsyncFileWriter::instance().wait();
			MPI_Barrier(MPI_COMM_WORLD);
			if (node->isLeader())
				writeHelicalTypeFiles();
		}

		// Every rank has written its part of this iteration: the older ones can go
		if (!keep_all_iterations)
		{
			MPI_Barrier(MPI_COMM_WORLD);
			if (node->isLeader())
				pruneOldIterations(iter);
		}

		sclock.mark("write_prune", iter, node->rank);
#ifdef TIMING
		timer.toc(TIMING_ITER_WRITE);
#endif

		if (do_auto_refine && has_converged)
		{
			if (verb > 0)
			{
				std::cout << " Auto-refine: Refinement has converged, stopping now... " << std::endl;

				if (mymodel.nr_bodies == 1)
					std::cout << " Auto-refine: + Final reconstruction from all particles is saved as: " <<  fn_out << "_class001.mrc" << std::endl;
				else
					std::cout << " Auto-refine: + Final reconstructions of each body from all particles are saved as " <<  fn_out << "_bodyNNN.mrc, where NNN is the body number" << std::endl;

				std::cout << " Auto-refine: + Final model parameters are stored in: " << fn_out << "_model.star" << std::endl;
				std::cout << " Auto-refine: + Final data parameters are stored in: " << fn_out << "_data.star" << std::endl;

				if (mymodel.tau2_fudge_factor > 1.)
				{
					std::cout << " Auto-refine: + SEVERE WARNING: Because you used a tau2_fudge of " << mymodel.tau2_fudge_factor << " your resolution during this refinement will be inflated!" << std::endl;
					std::cout << " Auto-refine: + SEVERE WARNING: You have to run a postprocessing on the unfil.mrc maps to get a gold-standard resolution estimate!"  << std::endl;
				}
				else if (do_phase_random_fsc)
				{
					std::cout << " Auto-refine: + Final resolution (already with masking) is: " << 1./mymodel.current_resolution << std::endl;
				}
				else
				{
					std::cout << " Auto-refine: + Final resolution (without masking) is: " << 1./mymodel.current_resolution << std::endl;
					std::cout << " Auto-refine: + But you may want to run relion_postprocess to mask the unfil.mrc maps and calculate a higher resolution FSC" << std::endl;
				}

				if (acc_rot > 10.)
				{
					std::cout << " Auto-refine: + WARNING: The angular accuracy is worse than 10 degrees, so basically you cannot align your particles!" << std::endl;
					std::cout << " Auto-refine: + WARNING: This has been observed to lead to spurious FSC curves, so be VERY wary of inflated resolution estimates..." << std::endl;
					std::cout << " Auto-refine: + WARNING: You most probably do NOT want to publish these results!" << std::endl;
					std::cout << " Auto-refine: + WARNING: Sometimes it is better to tune resolution yourself by adjusting T in a 3D-classification with a single class." << std::endl;
				}

				if (do_use_reconstruct_images)
					std::cout << " Auto-refine: + Used rlnReconstructImageName images for final reconstruction. Ignore filtered map, and only assess the unfiltered half-reconstructions!" << std::endl;
			}
			break;
		}

#ifdef TIMING
		// Only first follower prints it timing information
		if (node->rank == 1)
			timer.printTimes(false);
#endif

		if (do_auto_refine && has_converged)
			break;

		if (1. / mymodel.current_resolution < abort_at_resolution)
		{
			if (node->isLeader())
				std::cout << "Current resolution " << 1. / mymodel.current_resolution << " exceeds --abort_at_resolution " << abort_at_resolution << std::endl;
			break;
		}

    } // end loop iters

	if (resrep::enabled())
	{
		resrep::finish(resource_total_);
		gatherResourceReport(resource_total_);
	}

	// Hopefully this barrier will prevent some bus errors
	MPI_Barrier(MPI_COMM_WORLD);

	if (node->isLeader())
		reportHelicalSymmetry();

	// delete threads etc.
	MlOptimiser::iterateWrapUp();
	MPI_Barrier(MPI_COMM_WORLD);
}

// Sum the per-segment evidence of all ranks (each segment is seen by exactly one follower; NaN: not seen)
static void helicalContextAllreduce(MpiNode *node, std::vector<float> &v, long int N, int K)
{
	std::vector<float> buf(v.size()), seen(N, 0.f);
	for (long int i = 0; i < N; i++)
	{
		bool has = !std::isnan(v[i * K]);
		seen[i] = has ? 1.f : 0.f;
		for (int k = 0; k < K; k++)
			buf[i * K + k] = has ? v[i * K + k] : 0.f;
	}
	std::vector<float> sum_buf(v.size()), sum_seen(N);
	MPI_Allreduce(&buf[0], &sum_buf[0], (int)buf.size(), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&seen[0], &sum_seen[0], (int)N, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
	for (long int i = 0; i < N; i++)
		for (int k = 0; k < K; k++)
			v[i * K + k] = (sum_seen[i] > 0.f) ? sum_buf[i * K + k] / sum_seen[i] : std::numeric_limits<float>::quiet_NaN();
}

void MlOptimiserMpi::updateHelicalContextMpi()
{
	long int N = helical_context.N;
	if (do_helical_context)
		helicalContextAllreduce(node, helical_context.loglik, N, helical_context.K);
	if (do_helical_polarity)
		helicalContextAllreduce(node, helical_context.pol_llr, N, 1);

	// The leader has the metadata; the followers have the references
	if (do_helical_polarity)
	{
		std::vector<int> sc(mymodel.nr_classes, 1);
		if (node->isLeader())
			helicalPolarityGaugeSigns(sc);
		node->relion_MPI_Bcast(&sc[0], sc.size(), MPI_INT, 0, MPI_COMM_WORLD);
		helicalPolarityGaugeModel(sc);
		if (node->isLeader())
		{
			helicalPolarityGaugeData(sc);
			updateHelicalPolarity();
		}
		node->relion_MPI_Bcast(&helical_context.pol_prior[0], N, MPI_FLOAT, 0, MPI_COMM_WORLD);
		helical_context.pol_class_weight.resize(mymodel.nr_classes, 1.f);
		if (mymodel.nr_classes > 0)
			node->relion_MPI_Bcast(&helical_context.pol_class_weight[0], mymodel.nr_classes, MPI_FLOAT, 0, MPI_COMM_WORLD);
	}
	if (do_helical_context)
	{
		if (node->isLeader())
			updateHelicalContext();
		int have = helical_context.have_prior ? 1 : 0;
		node->relion_MPI_Bcast(&have, 1, MPI_INT, 0, MPI_COMM_WORLD);
		helical_context.have_prior = (have == 1);
		node->relion_MPI_Bcast(&helical_context.prior[0], helical_context.prior.size(), MPI_FLOAT, 0, MPI_COMM_WORLD);
		// the class types are computed by the leader, the model is written by a follower
		mymodel.helical_type_class.resize(mymodel.nr_classes, 0);
		mymodel.helical_type_class_frac.resize(mymodel.nr_classes, 0.);
		node->relion_MPI_Bcast(&mymodel.helical_type_class[0], mymodel.nr_classes, MPI_INT, 0, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.helical_type_class_frac[0], mymodel.nr_classes, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
		// and the junk classes, which --sort_classes puts last on every rank
		helical_context.junk_class.resize(mymodel.nr_classes, 0);
		node->relion_MPI_Bcast(&helical_context.junk_class[0], mymodel.nr_classes, MPI_CHAR, 0, MPI_COMM_WORLD);
		helical_context.class_owner.resize(mymodel.nr_classes, -1);
		if (mymodel.nr_classes > 0)
			node->relion_MPI_Bcast(&helical_context.class_owner[0], mymodel.nr_classes, MPI_INT, 0, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&helical_context.nr_types, 1, MPI_INT, 0, MPI_COMM_WORLD);
		int sel_flag = helical_context_types_selected ? 1 : 0;
		node->relion_MPI_Bcast(&sel_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
		helical_context_types_selected = (sel_flag != 0);
		node->relion_MPI_Bcast(&helical_context_types_last_iter, 1, MPI_INT, 0, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&helical_context.temper, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&helical_context.exclude_angst, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
		const size_t kt_sz = (size_t)std::max(0, mymodel.nr_classes) * (size_t)std::max(1, helical_context.nr_types);
		helical_context.class_allowed.resize(kt_sz, 0);
		if (kt_sz > 0)
			node->relion_MPI_Bcast(&helical_context.class_allowed[0], (int)kt_sz, MPI_CHAR, 0, MPI_COMM_WORLD);
		int sh = (node->isLeader() && helical_split_happened) ? 1 : 0;
		node->relion_MPI_Bcast(&sh, 1, MPI_INT, 0, MPI_COMM_WORLD);
		if (sh != 0 && mymodel.nr_classes > 0)
		{
			const int K = mymodel.nr_classes;
			for (int k = 0; k < K; k++)
			{
				if (k < (int)mymodel.Iref.size() && MULTIDIM_SIZE(mymodel.Iref[k]) > 0)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[k]), MULTIDIM_SIZE(mymodel.Iref[k]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
				if (k < (int)mymodel.data_vs_prior_class.size() && MULTIDIM_SIZE(mymodel.data_vs_prior_class[k]) > 0)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[k]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[k]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
				if (k < (int)mymodel.sigma2_class.size() && MULTIDIM_SIZE(mymodel.sigma2_class[k]) > 0)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_class[k]), MULTIDIM_SIZE(mymodel.sigma2_class[k]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
				if (k < (int)mymodel.fourier_coverage_class.size() && MULTIDIM_SIZE(mymodel.fourier_coverage_class[k]) > 0)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[k]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[k]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
			}
			node->relion_MPI_Bcast(&mymodel.pdf_class[0], K, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
			node->relion_MPI_Bcast(&mymodel.estimated_resolution[0], K, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
			if ((int)helical_class_diameter.size() == K)
				node->relion_MPI_Bcast(&helical_class_diameter[0], K, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
			if ((int)mymodel.class_settings.outer_diameter.size() == K)
				node->relion_MPI_Bcast(&mymodel.class_settings.outer_diameter[0], K, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
			helical_context.initialised_model = false;
			helical_split_happened = false;
		}
	}
	else if (do_helical_track_smooth && node->isLeader())
		helical_context.smoothFilamentTracks(mydata.MDimg, helical_context_rows, mymodel.pixel_size,
		                                     (offset_range_x > 0. ? (RFLOAT)offset_range_x : std::max((RFLOAT)12., (RFLOAT)(1.5 * sampling.offset_range * mymodel.pixel_size))), iter);
	MPI_Barrier(MPI_COMM_WORLD);
}
