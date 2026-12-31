// bk3_sycl.cpp -- BK3 (Poisson operator) kernel variants in SYCL, one order
// per build (-DNQ=nq, nq = p + 2), every variant timed and checked against
// the double-precision CPU reference.  The kernels run in bk::real (float,
// or double with -DBK_REAL=double).  G stays in BK3's factor-major layout
// G(e, f, p, q, r); the steps are in include/bk3_gpu_steps.h.
//
//   scripts/build.sh bk3_sycl_<p>       (-> build/a770/bk3_sycl_<p>)
//   scripts/run.sh bk3_sycl_<p> [nelmt] [ntests]
//   BK_KERNEL="sf_b1cr_sg8 cu_b2_sg8"  run a subset (default: all; -name excludes)
//   BK_TEAMS=n                          cu: n work-groups stride over the batches
//
// Variants (b<batch>: elements per work-group):
//   cu_b<batch>    port of the CUDA kernel: BK1's interpolation steps around
//                  the derivative and flux steps, four nq^3 SLM boxes per
//                  element, B and D in SLM.  The CUDA source pairs rr with qt
//                  (Grr*qt + ... + Grt*qr); here the fluxes are BK3's.
//   sf_b<batch>    register-column sweeps through three SLM boxes, one
//                  work-item per (q, r) column; flags:
//                    c  carry the column in registers between steps 3, 5, 7
//                    p  box strides with the fewest bank conflicts
//                    r  B and D held in registers (pays off at SIMD8 only)
//   _sg<n>         sub-group size n = BK_SG_NARROW: 8 by default (SIMD8: twice the registers per
//                  work-item; IGC picks SIMD16 otherwise)
// A variant whose batch is clamped to an earlier one's is the same kernel and
// is reported as such instead of being run again.
//
// Data: pseudo-random in and G (bk::fill_random_test_data), B(i,p) =
// cos(i * nq + p), D(n,p) = cos(n * nq + p).  GB/s counts in + out + G.

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>

#include "bk_common.h"
#include "bk_harness.h"
#include "bk_sycl.h"
#include "bk3_gpu_steps.h"

#ifndef NQ
#define NQ 6
#endif
#ifndef BK_SG_NARROW
#define BK_SG_NARROW 8
#endif

namespace {

using bk::real;

using local = sycl::local_accessor<real, 1>;

real* ptr(const local& a) { return a.get_multi_ptr<sycl::access::decorated::no>().get(); }

// ---------------------------------------------------------------------------
// cu: one accessor per SLM array, so the compiler knows that a store to a
// work box leaves B and D unchanged
// ---------------------------------------------------------------------------
template <int nq, int batch>
struct cu_kernel {
    static constexpr int nm = nq - 1;
    static constexpr int nq2 = nq * nq;
    static constexpr int nq3 = nq2 * nq;
    static constexpr int nm3 = nm * nm * nm;
    static_assert((nm * nq + nq2 + 4 * batch * nq3) * bk::real_bytes <= 61440, "SLM within 60 KB");
    using interp = bk1gpu::gs_steps<real, nq>;
    using steps = bk3gpu::cu_steps<real, nq>;

    const real* basis;
    const real* dbasis;
    const real* G;
    const real* in;
    real* out;
    int nelmt;
    local l_basis;
    local l_dbasis;
    local l_wsp0;
    local l_wsp1;
    local l_rqr;
    local l_rqs;

    void operator()(sycl::nd_item<1> it) const
    {
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lsz = static_cast<int>(it.get_local_range(0));
        real* s_basis = ptr(l_basis);
        real* s_dbasis = ptr(l_dbasis);
        real* w0 = ptr(l_wsp0);
        real* w1 = ptr(l_wsp1);
        real* rqr = ptr(l_rqr);
        real* rqs = ptr(l_rqs);
        real* rqt = w0;
        const auto bar = [&]() { it.barrier(sycl::access::fence_space::local_space); };
        for (int t = lid; t < nm * nq; t += lsz) {
            s_basis[t] = basis[t];
        }
        for (int t = lid; t < nq2; t += lsz) {
            s_dbasis[t] = dbasis[t];
        }
        bar();
        const int nbatches = (nelmt + batch - 1) / batch;
        for (int eb = static_cast<int>(it.get_group(0)); eb < nbatches; eb += static_cast<int>(it.get_group_range(0))) {
            const int cb = std::min(batch, nelmt - eb * batch);
            const real* b_in = in + std::size_t(eb) * (batch * nm3);
            const real* b_G = G + std::size_t(eb) * (batch * 6 * nq3);
            real* b_out = out + std::size_t(eb) * (batch * nm3);
            for (int x = lid; x < cb * nm3; x += lsz) {
                w0[x] = b_in[x];
            }
            bar();
            for (int t = lid; t < cb * nm * nm; t += lsz) {
                interp::s2(t, s_basis, w0, w1);
            }
            bar();
            for (int t = lid; t < cb * nq * nm; t += lsz) {
                interp::s3(t, s_basis, w1, w0);
            }
            bar();
            for (int t = lid; t < cb * nq2; t += lsz) {
                interp::s4u(t, s_basis, w0, w1);
            }
            bar();
            for (int t = lid; t < cb * nq2; t += lsz) {
                steps::fluxes(t, s_dbasis, b_G, w1, rqr, rqs, rqt);
            }
            bar();
            for (int t = lid; t < cb * nq2; t += lsz) {
                steps::divergence(t, s_dbasis, rqr, rqs, rqt, w1);
            }
            bar();
            for (int t = lid; t < cb * nq2; t += lsz) {
                interp::s6(t, s_basis, w1, w0);
            }
            bar();
            for (int t = lid; t < cb * nm * nq; t += lsz) {
                interp::s7(t, s_basis, w0, w1);
            }
            bar();
            for (int t = lid; t < cb * nm * nm; t += lsz) {
                interp::s8(t, s_basis, w1, w0);
            }
            bar();
            for (int x = lid; x < cb * nm3; x += lsz) {
                b_out[x] = w0[x];
            }
            bar();
        }
    }
};

// ---------------------------------------------------------------------------
// sf: one batch per work-group, one accessor per box
// ---------------------------------------------------------------------------
template <int nq, int batch, bool carry, bool padded, bool breg>
struct sf_kernel {
    using steps = bk3gpu::sf_steps<real, nq, padded>;
    static constexpr int nm = nq - 1;
    static constexpr int nq2 = nq * nq;
    static constexpr int nm3 = nm * nm * nm;
    static_assert(3 * batch * steps::ebox * bk::real_bytes <= 61440, "three SLM boxes within 60 KB");

    const real* gB;
    const real* gD;
    const real* G;
    const real* in;
    real* out;
    int nelmt;
    local lU;
    local lR;
    local lS;

    void operator()(sycl::nd_item<1> it) const
    {
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lsz = static_cast<int>(it.get_local_range(0));
        const int eb = static_cast<int>(it.get_group(0));
        const int cb = std::min(batch, nelmt - eb * batch);
        const real* b_in = in + std::size_t(eb) * (batch * nm3);
        const real* b_G = G + std::size_t(eb) * (batch * 6 * nq2 * nq);
        real* b_out = out + std::size_t(eb) * (batch * nm3);
        real* U = ptr(lU);
        real* R = ptr(lR);
        real* S = ptr(lS);
        const auto bar = [&]() { it.barrier(sycl::access::fence_space::local_space); };
        real Bv[nm * nq];
        real Dv[nq2];
        if constexpr (breg) {
            bk3gpu::load_basis<real, nq>(gB, gD, Bv, Dv);
        }
        const real* B = breg ? Bv : gB;
        const real* D = breg ? Dv : gD;
        real ucol[nq];   // carry: this work-item's (q, r) column

        for (int x = lid; x < cb * nm3; x += lsz) {
            steps::load(x, b_in, S);
        }
        bar();
        for (int t = lid; t < cb * nm * nm; t += lsz) {
            steps::s1(t, B, S, R);
        }
        bar();
        for (int t = lid; t < cb * nm * nq; t += lsz) {
            steps::s2(t, B, R, S);
        }
        bar();
        for (int t = lid; t < cb * nq2; t += lsz) {
            steps::template s3<carry>(t, B, S, U, ucol);
        }
        bar();
        for (int t = lid; t < 2 * cb * nq2; t += lsz) {
            steps::s4(t, cb, D, U, R, S);
        }
        bar();
        for (int t = lid; t < cb * nq2; t += lsz) {
            steps::template s5<carry>(t, D, b_G, U, R, S, ucol);
        }
        bar();
        for (int t = lid; t < 2 * cb * nq2; t += lsz) {
            steps::s6(t, cb, D, R, S);
        }
        bar();
        for (int t = lid; t < cb * nq2; t += lsz) {
            steps::template s7<carry>(t, B, U, R, S, ucol);
        }
        bar();
        for (int t = lid; t < cb * nm * nq; t += lsz) {
            steps::s8(t, B, U, R);
        }
        bar();
        for (int t = lid; t < cb * nm * nm; t += lsz) {
            steps::s9(t, B, R, S);
        }
        bar();
        for (int x = lid; x < cb * nm3; x += lsz) {
            steps::store(x, S, b_out);
        }
    }
};

// the kernel with its work-group size fixed at compile time (wg, as the
// oneAPI GPU guide advises) and a required sub-group size sg (0: IGC's choice)
template <typename K, int sg, int wg>
struct with_sg {
    K k;
    [[sycl::reqd_work_group_size(wg), sycl::reqd_sub_group_size(sg), intel::kernel_args_restrict]] void operator()(
        sycl::nd_item<1> it) const
    {
        k(it);
    }
};
template <typename K, int wg>
struct with_sg<K, 0, wg> {
    K k;
    [[sycl::reqd_work_group_size(wg), intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> it) const { k(it); }
};

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------
struct device_data {
    real* basis;
    real* D;
    real* G;
    real* in;
    real* out;
    int nelmt;
};

using launch_fn = sycl::event (*)(sycl::queue&, const device_data&);

inline int g_grid = 0;   // BK_TEAMS

template <int batch, int sg>
sycl::event launch_cu(sycl::queue& q, const device_data& d)
{
    using K = cu_kernel<NQ, batch>;
    constexpr int block = bk3gpu::cu_block(NQ, batch);
    static_assert(block <= 1024, "at most 1024 work-items");
    constexpr int nq3 = NQ * NQ * NQ;
    const int nbatches = (d.nelmt + batch - 1) / batch;
    const int ngroups = (g_grid > 0 && g_grid < nbatches) ? g_grid : nbatches;
    const sycl::nd_range<1> range{std::size_t(ngroups) * block, std::size_t(block)};
    return q.submit([&](sycl::handler& cgh) {
        const K k{d.basis, d.D, d.G, d.in, d.out, d.nelmt,
                  local((NQ - 1) * NQ, cgh), local(NQ * NQ, cgh), local(batch * nq3, cgh), local(batch * nq3, cgh),
                  local(batch * nq3, cgh), local(batch * nq3, cgh)};
        cgh.parallel_for(range, with_sg<K, sg, block>{k});
    });
}

template <int batch, int sg, bool carry, bool padded, bool breg>
sycl::event launch_sf(sycl::queue& q, const device_data& d)
{
    using K = sf_kernel<NQ, batch, carry, padded, breg>;
    constexpr int block = bk3gpu::sf_block(NQ, batch);
    static_assert(!carry || block >= batch * NQ * NQ, "carry: one work-item per column");
    constexpr int ebox = bk3gpu::box_layout(NQ, padded).se;
    const int ngroups = (d.nelmt + batch - 1) / batch;
    const sycl::nd_range<1> range{std::size_t(ngroups) * block, std::size_t(block)};
    return q.submit([&](sycl::handler& cgh) {
        const K k{d.basis, d.D, d.G, d.in, d.out, d.nelmt,
                  local(batch * ebox, cgh), local(batch * ebox, cgh), local(batch * ebox, cgh)};
        cgh.parallel_for(range, with_sg<K, sg, block>{k});
    });
}

struct variant {
    const char* name;
    launch_fn fn;
};

// SG: 0 (IGC's choice) or N, the narrow sub-group size BK_SG_NARROW (8 by
// default; 16 on GPUs without SIMD8 such as the Data Center GPU Max).  The
// variant names carry the size: _sg8 or _sg16.
#define BK_STR2(x) #x
#define BK_STR(x) BK_STR2(x)
#define SG_NAME "_sg" BK_STR(BK_SG_NARROW)
#define SG_SUFFIX_0 ""
#define SG_SUFFIX_N SG_NAME
#define SG_VALUE_0 0
#define SG_VALUE_N BK_SG_NARROW
#define CU(B) {"cu_b" #B SG_NAME, &launch_cu<bk3gpu::cu_batch(NQ, B), BK_SG_NARROW>}
// FLAGS spells the bools: c (carry), p (padded), r (breg)
#define SF(B, FLAGS, SG, C, P, R) \
    {"sf_b" #B FLAGS SG_SUFFIX_##SG, &launch_sf<bk3gpu::sf_batch(NQ, B, P), SG_VALUE_##SG, C, P, R>}

const variant variants[] = {
    CU(1), CU(2), CU(4),
    SF(1, "", 0, false, false, false), SF(2, "", 0, false, false, false),
    SF(2, "c", 0, true, false, false), SF(4, "c", 0, true, false, false),
    SF(1, "r", N, false, false, true), SF(2, "r", N, false, false, true),
    SF(1, "cr", N, true, false, true), SF(2, "cr", N, true, false, true), SF(4, "cr", N, true, false, true),
    SF(1, "cpr", N, true, true, true), SF(2, "cpr", N, true, true, true),
};

} // namespace

int main(int argc, char** argv)
{
    constexpr int nq = NQ;
    constexpr int nm = nq - 1;
    const std::size_t nelmt = (argc > 1) ? std::size_t(std::atoll(argv[1])) : std::size_t(1) << 17;
    const int ntests = (argc > 2) ? std::atoi(argv[2]) : 10;
    g_grid = bk::env_int("BK_TEAMS", 0);

    sycl::queue q{bk::select_device(), sycl::property_list{sycl::property::queue::enable_profiling{}}};
    std::printf("BK3 SYCL: p = %d, nq = %d, nelmt = %zu (%zu DoFs), ntests = %d, device %s, real = %s\n", nq - 2, nq,
                nelmt, nelmt * nm * nm * nm, ntests, q.get_device().get_info<sycl::info::device::name>().c_str(),
                bk::real_name());

    const std::vector<real> basis = bk::make_test_basis<real>(nm, nq);
    const std::vector<real> D = bk::make_test_basis<real>(nq, nq);
    std::vector<real> in(nelmt * nm * nm * nm);
    std::vector<real> G(nelmt * 6 * nq * nq * nq);
    bk::fill_random_test_data(in, G);   // in in [-1, 1], G = 1.5 + [-1, 1]
    std::vector<double> ref(in.size());
    bk::reference_bk3(nq, nelmt, basis, D, G, in, ref);
    const double big = bk::max_abs(ref);

    device_data d{sycl::malloc_device<real>(basis.size(), q), sycl::malloc_device<real>(D.size(), q),
                  sycl::malloc_device<real>(G.size(), q), sycl::malloc_device<real>(in.size(), q),
                  sycl::malloc_device<real>(in.size(), q), static_cast<int>(nelmt)};
    q.copy(basis.data(), d.basis, basis.size());
    q.copy(D.data(), d.D, D.size());
    q.copy(G.data(), d.G, G.size());
    q.copy(in.data(), d.in, in.size());
    q.wait_and_throw();

    const double bytes = sizeof(real) * (2.0 * in.size() + G.size());
    std::vector<real> out(in.size());
    for (std::size_t v = 0; v < std::size(variants); ++v) {
        const variant& var = variants[v];
        if (!bk::selected(var.name)) {
            continue;
        }
        if (const variant* same = bk::same_kernel(variants, v)) {
            std::printf("%-12s = %s\n", var.name, same->name);
            continue;
        }
        q.memset(d.out, 0, out.size() * sizeof(real)).wait();
        bk::launch_times t{};
        if (!bk::time_variant(var.name, ntests, [&] { return var.fn(q, d); }, t)) {
            continue;
        }
        q.copy(d.out, out.data(), out.size()).wait();
        const double relerr = bk::rel_maxdiff(out, ref, big);
        std::printf("%-12s GDoF/s = %7.3f  GB/s = %6.1f  (device: GDoF/s = %7.3f  GB/s = %6.1f)  relerr = %.1e%s\n",
                    var.name, 1e-9 * in.size() / t.host, 1e-9 * bytes / t.host, 1e-9 * in.size() / t.device,
                    1e-9 * bytes / t.device, relerr, bk::fail_mark<real>(relerr));
    }
    sycl::free(d.basis, q);
    sycl::free(d.D, q);
    sycl::free(d.G, q);
    sycl::free(d.in, q);
    sycl::free(d.out, q);
    return 0;
}
