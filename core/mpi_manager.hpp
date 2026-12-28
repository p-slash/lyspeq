#ifndef MPI_MANAGER_H
#define MPI_MANAGER_H

#include <algorithm>
#include <vector>

#if defined(ENABLE_MPI)
#include "mpi.h"

namespace mympi {
    inline int this_pe = 0, total_pes = 1;
    inline const extern bool MPI_ENABLED = true;
    inline void init(int argc, char *argv[]) {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &this_pe);
        MPI_Comm_size(MPI_COMM_WORLD, &total_pes);
    }
    inline void finalize() { MPI_Finalize(); }
    inline void abort() { MPI_Abort(MPI_COMM_WORLD, 1); }
    inline void barrier() { MPI_Barrier(MPI_COMM_WORLD); }

    // These function can only be used under #if defined(ENABLE_MPI) block
    template<class T>
    inline MPI_Datatype getMpiDataType();
    template<> inline MPI_Datatype getMpiDataType<double>() { return MPI_DOUBLE; }
    template<> inline MPI_Datatype getMpiDataType<int>() { return MPI_INT; }
    template<> inline MPI_Datatype getMpiDataType<bool>() { return MPI_CXX_BOOL; }
    template<> inline MPI_Datatype getMpiDataType<long>() { return MPI_LONG; }
    // template<> inline MPI_Datatype getMpiDataType<unsigned long>() { return MPI_UNSIGNED_LONG; }

    template<class T>
    inline void allreduceInplace(T *x, int N, MPI_Op op=MPI_SUM) {
        MPI_Allreduce(MPI_IN_PLACE, x, N, getMpiDataType<T>(), op, MPI_COMM_WORLD);
    }

    template<class T>
    inline void reduceInplace(T *x, int N, MPI_Op op=MPI_SUM) {
        MPI_Datatype mpi_dtype = getMpiDataType<T>();
        if (this_pe != 0)
            MPI_Reduce(x, nullptr, N, mpi_dtype, op, 0, MPI_COMM_WORLD);
        else
            MPI_Reduce(MPI_IN_PLACE, x, N, mpi_dtype, op, 0, MPI_COMM_WORLD);
    }

    template<class T>
    inline void reduceToOther(T *source, T *target, int N, MPI_Op op=MPI_SUM) {
        MPI_Reduce(source, target, N, getMpiDataType<T>(), op, 0, MPI_COMM_WORLD);
    }

    template<class T>
    inline void gather(T x, std::vector<T> &result) {
        result.resize(total_pes);
        MPI_Gather(
            &x, 1, getMpiDataType<T>(), result.data(), 1, getMpiDataType<T>(),
            0, MPI_COMM_WORLD);
    }
    template<class T>
    inline void gatherSimple(const T* x, int one_size, T* out) {
        MPI_Gather(
            x, one_size, getMpiDataType<T>(),
            this_pe == 0 ? out : nullptr, one_size, getMpiDataType<T>(),
            0, MPI_COMM_WORLD);
    }

    template<class T>
    inline void gatherv(
            const std::vector<T>& local, std::vector<T>& result,
            std::vector<int>& counts, std::vector<int>& displs
    ) {
        const int local_count = static_cast<int>(local.size());

        if (this_pe == 0)
            counts.resize(total_pes);

        MPI_Gather(
            &local_count, 1, MPI_INT,
            this_pe == 0 ? counts.data() : nullptr, 1, MPI_INT,
            0, MPI_COMM_WORLD);

        if (this_pe == 0) {
            displs.resize(total_pes);
            int total_count = 0;
            for (int pe = 0; pe < total_pes; ++pe) {
                displs[pe] = total_count;
                total_count += counts[pe];
            }
            result.resize(total_count);
        }

        MPI_Gatherv(
            local.data(), local_count, getMpiDataType<T>(),
            this_pe == 0 ? result.data() : nullptr,
            this_pe == 0 ? counts.data() : nullptr,
            this_pe == 0 ? displs.data() : nullptr,
            getMpiDataType<T>(), 0, MPI_COMM_WORLD);
    }
    template<class T>
    inline void gatherv(const std::vector<T>& local, std::vector<T>& result)
    {
        std::vector<int> counts, displs;
        gatherv(local, result, counts, displs);
    }

    template<class T>
    inline void allgatherv(const std::vector<T>& local, std::vector<T>& result)
    {
        const int local_count = static_cast<int>(local.size());
        std::vector<int> counts(total_pes), displs(total_pes);

        MPI_Allgather(
            &local_count, 1, MPI_INT,
            counts.data(), 1, MPI_INT,
            MPI_COMM_WORLD);

        int total_count = 0;
        for (int pe = 0; pe < total_pes; ++pe) {
            displs[pe] = total_count;
            total_count += counts[pe];
        }
        result.resize(total_count);

        MPI_Allgatherv(
            local.data(), local_count, getMpiDataType<T>(),
            result.data(), counts.data(), displs.data(),
            getMpiDataType<T>(), MPI_COMM_WORLD);
    }

    template<class T>
    inline void bcast(T *x, int N=1) {
        MPI_Bcast(x, N, getMpiDataType<T>(), 0, MPI_COMM_WORLD);
    }
}

#else
namespace mympi {
    inline int this_pe = 0, total_pes = 1;
    inline const extern bool MPI_ENABLED = false;
    inline void init(int argc, char *argv[]) {};
    inline void finalize() {};
    inline void abort() {};
    inline void barrier() {};
    inline void reduceInplace(...) {};
    inline void reduceToOther(...) {};
    inline void gatherv(...) {};
    inline void bcast(...) {};

    template<class T>
    inline void gather(T x, std::vector<T> &result) {
        result.resize(total_pes);
        result[0] = x;
    }
    template<class T>
    inline void gatherSimple(const T* x, int one_size, T* out) {
        std::copy(x, x + one_size, out);
    }
    template<class T>
    inline void gatherv(
            const std::vector<T>& local, std::vector<T>& result,
            std::vector<int>& counts, std::vector<int>& displs
    ) {
        result = local;
        counts.assign(1, static_cast<int>(local.size()));
        displs.assign(1, 0);
    }
    template<class T>
    inline void allgatherv(const std::vector<T>& local, std::vector<T>& result) {
        result = local;
    };

    template<class T>
    inline void reduceToOther(T *source, T *target, int N) {
        std::copy_n(source, N, target);
    }
}
#endif

#endif
