#ifndef QU3D_FILE_H
#define QU3D_FILE_H

#include "io/myfitsio.hpp"
#include "core/mpi_manager.hpp"


namespace ioh {
    class Qu3dFile {
    public:
        Qu3dFile(const std::string &base, int thispe) {
            status = 0; fits_file = nullptr;

            if (thispe != 0)
                return;

            std::string out_fname = "!" + base + "-qu3d.fits";

            fitsfile_ptr = create_unique_fitsfile_ptr(out_fname);
            fits_file = fitsfile_ptr.get();
        }

        void write(
                const double *data, int ndata, const std::string ext,
                int num_mc=-1
        ) {
            if (fits_file == nullptr)
                return;

            int bitpix = DOUBLE_IMG;
            long naxis = 1, naxes[1] = {ndata};
            fits_create_img(fits_file, bitpix, naxis, naxes, &status);
            checkFitsStatus(status);

            fits_update_key_str(
                fits_file, "EXTNAME", ext.c_str(), nullptr, &status);

            if (num_mc > 0)
                fits_write_key(
                    fits_file, TUINT, "NUM_MCS", &num_mc, nullptr, &status
                );

            fits_write_img(
                fits_file, TDOUBLE, 1, ndata, (void *) data, &status);
            checkFitsStatus(status);
        }

        void flush() {
            if (fits_file == nullptr)
                return;

            fits_flush_buffer(fits_file, 0, &status);
            checkFitsStatus(status);
        }
    private:
        int status;
        unique_fitsfile_ptr fitsfile_ptr;
        fitsfile *fits_file;
    };

    class ConvergenceFile {
    public:
        ConvergenceFile(const std::string &base) {
            status = 0; fits_file = nullptr; num_ext = 0;

            if (mympi::this_pe != 0) return;

            std::string out_fname = "!" + base + "-convergence.fits";

            fitsfile_ptr = create_unique_fitsfile_ptr(out_fname);
            fits_file.set(fitsfile_ptr.get());
        }
        double calculateSmoothDescentRate(int window=10) {
            if (conv_vec.size() < 2) return 0.0;

            size_t i0 = (conv_vec.size() > window) ? conv_vec.size() - window : 1;

            double sum = 0.0, weights = 0.0;
            for (size_t i = i0; i < conv_vec.size(); ++i) {
                if (conv_vec[i] < 0)  continue;
                double w = (i - i0 + 1.0);
                sum += exp(-log(conv_vec[i]) / i) * w;
                weights += w;
            }
            return sum / weights;
        };
        void addConvergenceValue(double val) { conv_vec.push_back(val); }
        void resetConvergenceValues() { conv_vec.clear(); }
        void writeConvergenceValues() {
            std::vector<double> all_conv;
            std::vector<int> counts, displs;
            mympi::gatherv(conv_vec, all_conv, counts, displs);
            resetConvergenceValues();
            if (mympi::this_pe != 0)
                return;

            // Reshape to (total_pes, max_count). Short rows are padded with -1
            size_t max_count = static_cast<size_t>(
                *std::max_element(counts.begin(), counts.end()));
            size_t total_count = max_count * mympi::total_pes;
            if (all_conv.size() != total_count) {
                std::vector<double> padded(total_count, -1.0);
                for (int pe = 0; pe < mympi::total_pes; ++pe)
                    std::copy_n(all_conv.begin() + displs[pe], counts[pe],
                                padded.begin() + pe * max_count);
                all_conv = std::move(padded);
            }
            long naxes[2] = {static_cast<long>(max_count),
                             static_cast<long>(mympi::total_pes)};
            num_ext++;
            std::string extname = "CGD" + std::to_string(num_ext);
            fits_file.createImage(2, naxes, extname.c_str());
            fits_file.writeImage(all_conv.size(), all_conv.data());
            fits_file.check();
            fits_file.flush();
        }
    private:
        std::vector<double> conv_vec;
        int status, num_ext;
        unique_fitsfile_ptr fitsfile_ptr;
        FitsFileSlim fits_file;
    };
}

#endif
